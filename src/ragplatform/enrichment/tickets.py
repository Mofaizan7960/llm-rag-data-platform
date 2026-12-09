"""Gold layer: LLM enrichment of support tickets (the LLM as an ETL transformation).

For each silver ticket the LLM returns a validated ``TicketEnrichment`` (category, priority,
sentiment, summary, error codes, churn risk).

Data-engineering concerns handled here:
* **Incremental & idempotent** - results are cached by ``(ticket_id, content_hash,
  prompt_version, model)``. A re-run only calls the LLM for new tickets, edited tickets or
  after a prompt/model change. Status changes (CDC updates) do not trigger re-enrichment.
* **Parallelism** - bounded thread pool (``LLM_MAX_CONCURRENCY``) to respect rate limits.
* **Dead-lettering** - a failed call marks that row ``enrichment_status='failed'`` with the
  error instead of failing the batch; failed rows are retried automatically next run.
* **Lineage** - model, prompt version and timestamp are stored with every enrichment.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from ragplatform.config import Settings
from ragplatform.llm import BaseLLM, LLMError
from ragplatform.llm import prompts as P
from ragplatform.llm.schemas import TicketEnrichment
from ragplatform.utils import utc_now_iso

log = logging.getLogger(__name__)

ENRICHMENT_FIELDS = ["category", "priority_llm", "sentiment", "summary", "error_codes",
                     "churn_risk"]
META_FIELDS = ["enrichment_status", "enrichment_error", "enrichment_model", "prompt_version",
               "enriched_at"]
CACHE_KEY = ["ticket_id", "content_hash", "prompt_version", "enrichment_model"]


@dataclass
class EnrichmentResult:
    tickets: int
    llm_calls: int
    cache_hits: int
    failed: int
    output_path: str


def _enrich_one(llm: BaseLLM, row: dict, effort: str) -> dict:
    base = {"ticket_id": row["ticket_id"], "content_hash": row["content_hash"],
            "prompt_version": P.ENRICHMENT_PROMPT_VERSION, "enrichment_model": llm.model,
            "enriched_at": utc_now_iso()}
    try:
        e: TicketEnrichment = llm.structured(
            system=P.ENRICHMENT_SYSTEM,
            prompt=P.enrichment_prompt(row["subject_redacted"] or "", row["body_redacted"] or "",
                                       row["channel"], row["plan"]),
            schema=TicketEnrichment,
            task="ticket_enrichment",
            effort=effort,
        )
        return {**base, "category": e.category, "priority_llm": e.priority,
                "sentiment": e.sentiment, "summary": e.summary.strip(),
                "error_codes": ",".join(sorted({c.upper() for c in e.error_codes})) or None,
                "churn_risk": bool(e.churn_risk), "enrichment_status": "ok",
                "enrichment_error": None}
    except LLMError as exc:  # dead-letter this row, keep the batch going
        log.warning("enrichment failed for %s: %s", row["ticket_id"], exc)
        return {**base, **dict.fromkeys(ENRICHMENT_FIELDS), "enrichment_status": "failed",
                "enrichment_error": str(exc)[:500]}


def enrich_tickets(settings: Settings, llm: BaseLLM) -> EnrichmentResult:
    silver = pd.read_parquet(settings.silver_dir / "tickets.parquet")
    out_path = settings.gold_dir / "tickets_enriched.parquet"

    keyed = silver.assign(prompt_version=P.ENRICHMENT_PROMPT_VERSION, enrichment_model=llm.model)
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        cache = prev.loc[prev["enrichment_status"] == "ok",
                         CACHE_KEY + ENRICHMENT_FIELDS + ["enrichment_status",
                                                          "enrichment_error", "enriched_at"]]
        # Inner join on the cache key = rows whose enrichment is still valid.
        hits = keyed.merge(cache, on=CACHE_KEY, how="inner")
    else:
        hits = keyed.iloc[0:0]
    todo = keyed[~keyed["ticket_id"].isin(hits["ticket_id"])]

    log.info("enrichment: %d tickets, %d cache hits, %d LLM calls needed (provider=%s)",
             len(silver), len(hits), len(todo), llm.provider)
    rows = todo.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max(1, settings.llm_max_concurrency)) as pool:
        fresh = list(pool.map(lambda r: _enrich_one(llm, r, settings.llm_enrichment_effort),
                              rows))

    fresh_df = pd.DataFrame(fresh)
    if not fresh_df.empty:
        fresh_df = keyed.merge(fresh_df, on=CACHE_KEY, how="inner")
    parts = [df for df in (hits, fresh_df) if not df.empty]
    gold = pd.concat(parts, ignore_index=True) if parts else hits.copy()
    for col in ENRICHMENT_FIELDS + META_FIELDS:
        if col not in gold.columns:
            gold[col] = None
    gold = gold.sort_values("ticket_id").reset_index(drop=True)
    gold["churn_risk"] = gold["churn_risk"].astype("boolean")

    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    gold.to_parquet(out_path, index=False)
    failed = int((gold["enrichment_status"] == "failed").sum())
    log.info("gold/tickets_enriched: %d rows (%d failed)", len(gold), failed)
    return EnrichmentResult(len(gold), len(todo), len(hits), failed, str(out_path))

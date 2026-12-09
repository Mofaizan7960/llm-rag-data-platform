"""Pipeline orchestration.

Each stage is a plain function ``(settings, run_id) -> dict`` so the same code runs from the
CLI (``ragp run-pipeline``), from tests, and as individual Airflow tasks
(``orchestration/airflow/dags/llm_rag_platform_dag.py``).

    ingest -> silver -> quality -> enrich -> chunk -> index -> warehouse

Every run is recorded in ``data/logs/pipeline_runs.jsonl`` (run id, per-step status, row
counts, duration) and surfaced in the warehouse as ``ops_pipeline_runs``.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ragplatform.analytics.warehouse import build_warehouse
from ragplatform.config import Settings, get_settings
from ragplatform.enrichment.tickets import enrich_tickets
from ragplatform.ingestion.bronze import ingest_docs, ingest_tickets
from ragplatform.llm import BaseLLM, get_llm
from ragplatform.processing.quality import check_silver
from ragplatform.processing.silver import build_silver_docs, build_silver_tickets
from ragplatform.retrieval.indexer import build_chunks, build_index
from ragplatform.utils import append_jsonl, utc_now, utc_now_iso

log = logging.getLogger(__name__)


def new_run_id() -> str:
    return f"{utc_now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


def step_ingest(settings: Settings, run_id: str, **_: Any) -> dict:
    t = ingest_tickets(settings, run_id)
    d = ingest_docs(settings, run_id)
    return {"tickets": asdict(t), "docs": asdict(d), "rows_out": t.rows + d.rows}


def step_silver(settings: Settings, run_id: str, **_: Any) -> dict:
    t = build_silver_tickets(settings)
    d = build_silver_docs(settings)
    return {"tickets": asdict(t), "docs": asdict(d), "rows_in": t.rows_in,
            "rows_out": t.rows_out + d.rows_out}


def step_quality(settings: Settings, run_id: str, **_: Any) -> dict:
    report = check_silver(settings, run_id, fail_on_error=True)
    return report.summary


def step_enrich(settings: Settings, run_id: str, llm: BaseLLM | None = None, **_: Any) -> dict:
    r = enrich_tickets(settings, llm or get_llm(settings))
    return {**asdict(r), "rows_out": r.tickets}


def step_chunk(settings: Settings, run_id: str, **_: Any) -> dict:
    r = build_chunks(settings)
    return {**asdict(r), "rows_out": r.doc_chunks + r.case_chunks}


def step_index(settings: Settings, run_id: str, embedder=None, store=None, **_: Any) -> dict:
    r = build_index(settings, embedder=embedder, store=store)
    return {**asdict(r), "rows_out": r.vectors}


def step_warehouse(settings: Settings, run_id: str, **_: Any) -> dict:
    r = build_warehouse(settings)
    return {**asdict(r), "rows_out": r.tables.get("fct_tickets", 0)}


STEPS: dict[str, Callable[..., dict]] = {
    "ingest": step_ingest,
    "silver": step_silver,
    "quality": step_quality,
    "enrich": step_enrich,
    "chunk": step_chunk,
    "index": step_index,
    "warehouse": step_warehouse,
}


@dataclass
class StepRun:
    step: str
    status: str
    duration_s: float
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class PipelineRun:
    run_id: str
    started_at: str
    finished_at: str | None = None
    status: str = "running"
    steps: list[StepRun] = field(default_factory=list)


def run_step(step: str, settings: Settings | None = None, run_id: str | None = None,
             **kwargs: Any) -> dict:
    """Run a single stage - used by Airflow tasks."""
    settings = settings or get_settings()
    return STEPS[step](settings, run_id or new_run_id(), **kwargs)


def run_pipeline(settings: Settings | None = None, steps: Sequence[str] | None = None,
                 llm: BaseLLM | None = None, embedder=None, store=None) -> PipelineRun:
    settings = settings or get_settings()
    selected = list(steps or STEPS)
    unknown = set(selected) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps: {sorted(unknown)}; choose from {list(STEPS)}")

    run = PipelineRun(run_id=new_run_id(), started_at=utc_now_iso())
    log.info("pipeline run %s: %s", run.run_id, " -> ".join(selected))
    try:
        for name in selected:
            t0 = time.perf_counter()
            try:
                details = STEPS[name](settings, run.run_id, llm=llm, embedder=embedder,
                                      store=store)
            except Exception as e:
                run.steps.append(StepRun(name, "failed", round(time.perf_counter() - t0, 2),
                                         error=f"{type(e).__name__}: {e}"))
                run.status = "failed"
                raise
            run.steps.append(StepRun(name, "success", round(time.perf_counter() - t0, 2),
                                     details))
            log.info("step %-9s ok in %.2fs", name, run.steps[-1].duration_s)
        run.status = "success"
    finally:
        run.finished_at = utc_now_iso()
        append_jsonl(settings.pipeline_runs_log, {
            "run_id": run.run_id, "started_at": run.started_at,
            "finished_at": run.finished_at, "status": run.status,
            "steps": [{"step": s.step, "status": s.status, "duration_s": s.duration_s,
                       "rows_out": s.details.get("rows_out"), "error": s.error}
                      for s in run.steps],
        })
    return run

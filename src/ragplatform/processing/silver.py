"""Silver layer: typed, cleaned, deduplicated, PII-safe data.

Silver is rebuilt from the full bronze history on every run, which keeps it idempotent and
lets us change cleaning rules and simply re-run (at larger scale this becomes an incremental
``MERGE`` on a table format such as Delta Lake or Apache Iceberg).

Ticket transformations
----------------------
1. Route corrupt JSON and records without a primary key to the quarantine table.
2. Normalise enums (channel/plan/status/priority) through explicit mapping tables.
3. Parse three timestamp formats into UTC; cast CSAT to a nullable integer in [1, 5].
4. CDC deduplication: keep the latest version of each ticket (by ``updated_at``).
5. Redact PII in free text, pseudonymise the customer email (SHA-256), drop raw PII.
6. Derive ``resolution_hours`` and a ``content_hash`` used for incremental LLM enrichment.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import pandas as pd

from ragplatform.config import Settings
from ragplatform.ingestion.bronze import read_bronze
from ragplatform.processing.pii import redact
from ragplatform.utils import sha256_text

log = logging.getLogger(__name__)

CHANNEL_MAP = {
    "email": "email", "e-mail": "email", "mail": "email",
    "chat": "chat", "live chat": "chat",
    "phone": "phone", "call": "phone",
    "web": "web", "web form": "web", "webform": "web",
}
PLAN_MAP = {"free": "free", "pro": "pro", "business": "business", "biz": "business"}
STATUS_MAP = {
    "open": "open", "new": "open",
    "pending": "pending", "in progress": "pending",
    "resolved": "resolved", "solved": "resolved",
    "closed": "closed",
}
PRIORITIES = {"low", "medium", "high", "urgent"}

SILVER_TICKET_COLUMNS = [
    "ticket_id", "customer_id", "customer_email_hash", "plan", "channel", "status",
    "priority", "subject_redacted", "body_redacted", "resolution_note_redacted", "csat",
    "created_at", "updated_at", "resolved_at", "resolution_hours", "pii_entities_redacted",
    "dq_flags", "content_hash", "_source_file", "_batch_id", "_ingested_at",
]


@dataclass
class SilverResult:
    rows_in: int
    rows_out: int
    quarantined: int
    duplicates_removed: int
    output_path: str


def _norm(series: pd.Series) -> pd.Series:
    """Trim + lowercase + collapse whitespace; empty strings become missing."""
    s = series.astype("object").where(series.notna(), None)
    s = s.map(lambda v: re.sub(r"\s+", " ", str(v)).strip().lower() if v is not None else None)
    return s.map(lambda v: v or None)


def _parse_ts(series: pd.Series) -> pd.Series:
    """Parse mixed-format timestamps to naive UTC datetimes (all timestamps are UTC)."""
    parsed = pd.to_datetime(series, utc=True, errors="coerce", format="mixed")
    return parsed.dt.tz_localize(None)


def _parse_csat(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    num = num.where((num >= 1) & (num <= 5))
    return num.round().astype("Int64")


def build_silver_tickets(settings: Settings) -> SilverResult:
    bronze = read_bronze(settings, "tickets")
    out_path = settings.silver_dir / "tickets.parquet"
    if bronze.empty:
        raise RuntimeError("No bronze ticket data found - run ingestion first.")
    rows_in = len(bronze)
    # Quarantined rows are stored exactly as they arrived in bronze, with a reason.
    quarantine_reasons = pd.Series(index=bronze.index, dtype="object")

    # 1. corrupt records and missing primary keys -> quarantine
    corrupt_mask = bronze["_corrupt_record"].notna()
    quarantine_reasons[corrupt_mask] = "corrupt_json"
    df = bronze[~corrupt_mask].copy()

    df["ticket_id"] = df["ticket_id"].astype("object").map(
        lambda v: str(v).strip().upper() if isinstance(v, str) and v.strip() else None
    )
    missing_id = df["ticket_id"].isna()
    quarantine_reasons[missing_id[missing_id].index] = "missing_ticket_id"
    df = df[~missing_id].copy()

    # 2. enum normalisation
    df["channel"] = _norm(df["channel"]).map(CHANNEL_MAP)
    df["plan"] = _norm(df["plan"]).map(PLAN_MAP)
    df["status"] = _norm(df["status"]).map(STATUS_MAP)
    df["priority"] = _norm(df["priority"]).where(_norm(df["priority"]).isin(PRIORITIES))

    # 3. types
    for col in ("created_at", "updated_at", "resolved_at"):
        df[col] = _parse_ts(df[col])
    df["csat"] = _parse_csat(df["csat"])
    df["_line_no"] = pd.to_numeric(df["_line_no"], errors="coerce")

    bad_created = df["created_at"].isna()
    quarantine_reasons[bad_created[bad_created].index] = "invalid_created_at"
    df = df[~bad_created].copy()
    df["updated_at"] = df["updated_at"].fillna(df["created_at"])

    # 4. CDC dedup: exact replays first, then keep the latest version per ticket
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if not c.startswith("_")])
    df = df.sort_values(["ticket_id", "updated_at", "_ingested_at", "_source_file", "_line_no"])
    df = df.drop_duplicates(subset=["ticket_id"], keep="last")
    duplicates_removed = before - len(df)

    # data-quality flags (kept, not dropped): impossible resolution timestamps
    flags = pd.Series([""] * len(df), index=df.index, dtype="object")
    bad_resolution = df["resolved_at"].notna() & (df["resolved_at"] < df["created_at"])
    flags[bad_resolution] = "resolved_before_created"
    df.loc[bad_resolution, "resolved_at"] = pd.NaT
    df["dq_flags"] = flags.map(lambda v: v or None)

    # 5. PII: redact free text, pseudonymise identifiers, drop raw values
    def _redact_row(row: pd.Series) -> pd.Series:
        names = [row["customer_name"]] if isinstance(row["customer_name"], str) else []
        subject = redact(row["subject"], names)
        body = redact(row["body"], names)
        note = redact(row["resolution_note"], names)
        return pd.Series(
            {
                "subject_redacted": subject.text or None,
                "body_redacted": body.text or None,
                "resolution_note_redacted": note.text or None,
                "pii_entities_redacted": subject.total + body.total + note.total,
            }
        )

    df = pd.concat([df, df.apply(_redact_row, axis=1)], axis=1)
    df["customer_email_hash"] = df["customer_email"].map(
        lambda e: sha256_text(str(e).strip().lower())[:16] if isinstance(e, str) and e else None
    )

    # 6. derived columns
    df["resolution_hours"] = (
        (df["resolved_at"] - df["created_at"]).dt.total_seconds() / 3600
    ).round(2)
    df["content_hash"] = [
        sha256_text(s, b)[:16] for s, b in zip(df["subject_redacted"], df["body_redacted"],
                                               strict=True)
    ]
    df["customer_id"] = df["customer_id"].astype("object")

    silver = df[SILVER_TICKET_COLUMNS].sort_values("ticket_id").reset_index(drop=True)
    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    silver.to_parquet(out_path, index=False)

    q_mask = quarantine_reasons.notna()
    q = bronze[q_mask].assign(_quarantine_reason=quarantine_reasons[q_mask])
    settings.quarantine_dir.mkdir(parents=True, exist_ok=True)
    q_path = settings.quarantine_dir / "tickets.parquet"
    if not q.empty:
        q.to_parquet(q_path, index=False)
    elif q_path.exists():
        q_path.unlink()

    log.info("silver/tickets: %d bronze rows -> %d tickets (%d duplicates, %d quarantined)",
             rows_in, len(silver), duplicates_removed, len(q))
    return SilverResult(rows_in, len(silver), len(q), duplicates_removed, str(out_path))


_H1 = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def build_silver_docs(settings: Settings) -> SilverResult:
    bronze = read_bronze(settings, "docs")
    out_path = settings.silver_dir / "docs.parquet"
    if bronze.empty:
        raise RuntimeError("No bronze docs found - run ingestion first.")
    rows_in = len(bronze)
    # Latest version of each document wins (documents are re-landed when they change).
    df = bronze.sort_values(["doc_id", "_ingested_at"]).drop_duplicates("doc_id", keep="last")

    def _clean(md: str) -> str:
        md = md.replace("\r\n", "\n")
        md = "\n".join(line.rstrip() for line in md.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"

    df = df.assign(
        content=df["raw_content"].map(_clean),
        title=df["raw_content"].map(lambda md: (m.group(1).strip() if (m := _H1.search(md))
                                                else None)),
    )
    df["title"] = df["title"].fillna(df["doc_id"])
    df["word_count"] = df["content"].str.split().str.len()
    silver = df[["doc_id", "title", "content", "word_count", "_content_hash", "_ingested_at"]]
    silver = silver.sort_values("doc_id").reset_index(drop=True)
    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    silver.to_parquet(out_path, index=False)
    log.info("silver/docs: %d documents", len(silver))
    return SilverResult(rows_in, len(silver), 0, rows_in - len(silver), str(out_path))

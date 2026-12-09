"""Bronze layer: land raw source data as-is, append-only, with lineage metadata.

Principles
----------
* **Schema-on-read** - every value is stored as a string exactly as received; typing and
  cleaning happen in silver. Re-processing is always possible from bronze.
* **Idempotent incremental loads** - a manifest records the SHA-256 of every landed file, so
  re-running ingestion never duplicates data and only new/changed files are loaded.
* **Permissive parsing** - corrupt JSON lines are not dropped; they are kept in a
  ``_corrupt_record`` column (like Spark's PERMISSIVE mode) and quarantined in silver.
* **Lineage columns** - ``_source_file``, ``_line_no``, ``_batch_id``, ``_ingested_at``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ragplatform.config import Settings
from ragplatform.utils import sha256_file, sha256_text, utc_now, utc_now_iso

log = logging.getLogger(__name__)

TICKET_FIELDS = [
    "ticket_id", "customer_id", "customer_name", "customer_email", "plan", "channel",
    "subject", "body", "priority", "status", "csat", "created_at", "updated_at",
    "resolved_at", "resolution_note",
]


@dataclass
class IngestionResult:
    source: str
    files_seen: int = 0
    files_loaded: list[str] = field(default_factory=list)
    rows: int = 0
    corrupt_rows: int = 0
    output_path: str | None = None


class Manifest:
    """File-level watermark: {source: {file_name: sha256}} persisted as JSON."""

    def __init__(self, path: Path):
        self.path = path
        self._data: dict[str, dict[str, str]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def is_new(self, source: str, key: str, digest: str) -> bool:
        return self._data.get(source, {}).get(key) != digest

    def mark(self, source: str, key: str, digest: str) -> None:
        self._data.setdefault(source, {})[key] = digest

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, sort_keys=True), encoding="utf-8")


def _to_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _write_bronze(df: pd.DataFrame, settings: Settings, source: str, batch_id: str) -> Path:
    ingest_date = utc_now().strftime("%Y-%m-%d")
    out_dir = settings.bronze_dir / source / f"ingest_date={ingest_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{batch_id}.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def ingest_tickets(settings: Settings, batch_id: str) -> IngestionResult:
    """Load new ticket export files from the landing zone into bronze."""
    source = "tickets"
    result = IngestionResult(source=source)
    landing = settings.landing_dir / source
    manifest = Manifest(settings.state_dir / "manifest.json")
    files = sorted(landing.glob("*.jsonl")) if landing.exists() else []
    result.files_seen = len(files)

    records: list[dict[str, str | None]] = []
    ingested_at = utc_now_iso()
    for path in files:
        digest = sha256_file(path)
        if not manifest.is_new(source, path.name, digest):
            continue
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row: dict[str, str | None] = dict.fromkeys(TICKET_FIELDS)
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise ValueError("record is not a JSON object")
                    for key in TICKET_FIELDS:
                        row[key] = _to_str(payload.get(key))
                    row["_corrupt_record"] = None
                except ValueError:  # json.JSONDecodeError is a ValueError
                    row["_corrupt_record"] = line.rstrip("\n")
                    result.corrupt_rows += 1
                row.update(
                    _source_file=path.name,
                    _line_no=str(line_no),
                    _batch_id=batch_id,
                    _ingested_at=ingested_at,
                )
                records.append(row)
        manifest.mark(source, path.name, digest)
        result.files_loaded.append(path.name)

    if records:
        df = pd.DataFrame.from_records(records).astype("object")
        result.output_path = str(_write_bronze(df, settings, source, batch_id))
        result.rows = len(df)
    manifest.save()
    log.info("bronze/tickets: %d new file(s), %d rows (%d corrupt)",
             len(result.files_loaded), result.rows, result.corrupt_rows)
    return result


def ingest_docs(settings: Settings, batch_id: str) -> IngestionResult:
    """Load new or changed markdown documents into bronze (change detection by content hash)."""
    source = "docs"
    result = IngestionResult(source=source)
    manifest = Manifest(settings.state_dir / "manifest.json")
    files = sorted(settings.docs_source_dir.glob("*.md"))
    result.files_seen = len(files)

    rows = []
    ingested_at = utc_now_iso()
    for path in files:
        content = path.read_text(encoding="utf-8")
        digest = sha256_text(content)
        if not manifest.is_new(source, path.name, digest):
            continue
        rows.append(
            {
                "doc_id": path.stem,
                "source_path": path.name,
                "raw_content": content,
                "_content_hash": digest,
                "_batch_id": batch_id,
                "_ingested_at": ingested_at,
            }
        )
        manifest.mark(source, path.name, digest)
        result.files_loaded.append(path.name)

    if rows:
        df = pd.DataFrame(rows)
        result.output_path = str(_write_bronze(df, settings, source, batch_id))
        result.rows = len(df)
    manifest.save()
    log.info("bronze/docs: %d new or changed document(s)", result.rows)
    return result


def read_bronze(settings: Settings, source: str) -> pd.DataFrame:
    """Read every bronze partition of a source into one DataFrame."""
    files = sorted((settings.bronze_dir / source).glob("ingest_date=*/*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

import json

import pandas as pd
import pytest

from ragplatform.ingestion.bronze import ingest_tickets
from ragplatform.processing.quality import DataQualityError, Expectations
from ragplatform.processing.silver import build_silver_tickets


def _write_landing(settings, name, records, raw_lines=()):
    d = settings.landing_dir / "tickets"
    d.mkdir(parents=True, exist_ok=True)
    with (d / name).open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        for line in raw_lines:
            f.write(line + "\n")


BASE = {
    "customer_id": "CUST-0001", "customer_name": "Liam Murphy",
    "customer_email": "liam.murphy7@example.com", "plan": "PRO ", "channel": "E-mail",
    "subject": "Sync error", "body": "Error E2002. Call me at +1 555-010-2222. Thanks, Liam",
    "priority": "High", "csat": None, "resolution_note": None,
}


def test_bronze_is_incremental_and_permissive(settings):
    _write_landing(settings, "day1.jsonl", [dict(BASE, ticket_id="TCK-00001",
                                                 status="open", created_at="2026-10-01 10:00:00")],
                   raw_lines=['{"ticket_id": "TCK-0000'])
    first = ingest_tickets(settings, "b1")
    assert first.rows == 2 and first.corrupt_rows == 1
    second = ingest_tickets(settings, "b2")  # same file again -> nothing new
    assert second.rows == 0 and second.files_loaded == []


def test_silver_cleans_dedups_and_redacts(settings):
    _write_landing(settings, "day1.jsonl", [
        dict(BASE, ticket_id="TCK-00001", status="Open", created_at="2026-10-01T10:00:00Z",
             updated_at="2026-10-01T10:00:00Z"),
        dict(BASE, ticket_id=None, status="open", created_at="2026-10-01 10:00:00"),
        dict(BASE, ticket_id="TCK-00002", status="solved", channel="Live Chat",
             created_at="10/02/2026 09:30", resolved_at="10/02/2026 12:30",
             updated_at="10/02/2026 12:30", csat="N/A"),
    ])
    _write_landing(settings, "day2.jsonl", [  # CDC update of TCK-00001
        dict(BASE, ticket_id="TCK-00001", status="Resolved", created_at="2026-10-01 10:00:00",
             resolved_at="2026-10-03 10:00:00", updated_at="2026-10-03 10:00:00", csat=7),
    ])
    ingest_tickets(settings, "b1")
    result = build_silver_tickets(settings)
    silver = pd.read_parquet(result.output_path).set_index("ticket_id")

    assert result.rows_out == 2 and result.quarantined == 1
    t1 = silver.loc["TCK-00001"]
    assert t1["status"] == "resolved"  # latest CDC version wins
    assert t1["resolution_hours"] == 48.0
    assert pd.isna(t1["csat"])  # 7 is out of range
    assert t1["plan"] == "pro" and t1["channel"] == "email" and t1["priority"] == "high"
    assert "555-010-2222" not in t1["body_redacted"] and "[PHONE]" in t1["body_redacted"]
    assert "Liam" not in t1["body_redacted"]
    assert silver.loc["TCK-00002", "channel"] == "chat"
    assert "customer_email" not in silver.columns and silver["customer_email_hash"].notna().all()

    q = pd.read_parquet(settings.quarantine_dir / "tickets.parquet")
    assert q["_quarantine_reason"].tolist() == ["missing_ticket_id"]


def test_expectations_flag_errors_and_warnings():
    df = pd.DataFrame({"id": [1, 1, None], "status": ["open", "bogus", "open"],
                       "body": ["ok", "mail a@b.co", "fine"]})
    suite = (Expectations("t", df).not_null("id").unique("id")
             .values_in("status", {"open"}, severity="warn").no_pii("body"))
    failed = {(r.check, r.severity) for r in suite.results if not r.passed}
    assert failed == {("not_null", "error"), ("unique", "error"), ("values_in", "warn"),
                      ("no_pii", "error")}


def test_quality_gate_raises_on_bad_silver(built_platform, tmp_path):
    from ragplatform.processing.quality import check_silver

    report = check_silver(built_platform, "test-run")
    assert report.passed
    # Corrupt the silver table and the gate must fail.
    path = built_platform.silver_dir / "tickets.parquet"
    original = pd.read_parquet(path)
    try:
        bad = pd.concat([original, original.head(1)])  # duplicate primary key
        bad.to_parquet(path, index=False)
        with pytest.raises(DataQualityError):
            check_silver(built_platform, "test-run-bad")
    finally:
        original.to_parquet(path, index=False)

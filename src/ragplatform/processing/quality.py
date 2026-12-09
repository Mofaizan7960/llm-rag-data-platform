"""Lightweight data-quality framework ("expectations") with a pipeline gate.

Each check produces a ``CheckResult``. Checks with ``severity="error"`` fail the quality gate
and stop the pipeline before bad data reaches gold, the LLM or the vector store; ``"warn"``
checks are reported but do not block. Reports are persisted as JSON for auditability.

This mirrors tools such as Great Expectations / Soda / dbt tests in ~150 lines so the
mechanics stay visible.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Literal

import pandas as pd

from ragplatform.config import Settings
from ragplatform.processing.pii import contains_pii
from ragplatform.utils import utc_now_iso

log = logging.getLogger(__name__)
Severity = Literal["error", "warn"]


class DataQualityError(RuntimeError):
    pass


@dataclass
class CheckResult:
    dataset: str
    check: str
    column: str | None
    severity: Severity
    passed: bool
    failed_rows: int
    details: str = ""


@dataclass
class QualityReport:
    run_id: str
    created_at: str
    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results if r.severity == "error")

    @property
    def summary(self) -> dict:
        return {
            "checks": len(self.results),
            "failed_errors": sum(not r.passed and r.severity == "error" for r in self.results),
            "failed_warnings": sum(not r.passed and r.severity == "warn" for r in self.results),
            "passed": self.passed,
        }

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "summary": self.summary,
            "results": [asdict(r) for r in self.results],
        }


class Expectations:
    """Fluent expectation suite for one DataFrame."""

    def __init__(self, dataset: str, df: pd.DataFrame):
        self.dataset = dataset
        self.df = df
        self.results: list[CheckResult] = []

    def _add(self, check: str, column: str | None, severity: Severity, failed: int,
             details: str = "") -> Expectations:
        self.results.append(
            CheckResult(self.dataset, check, column, severity, failed == 0, int(failed), details)
        )
        return self

    def row_count_between(self, low: int, high: int | None = None,
                          severity: Severity = "error") -> Expectations:
        n = len(self.df)
        ok = n >= low and (high is None or n <= high)
        return self._add("row_count_between", None, severity, 0 if ok else 1,
                         f"rows={n}, expected [{low}, {high if high is not None else 'inf'}]")

    def not_null(self, column: str, severity: Severity = "error") -> Expectations:
        return self._add("not_null", column, severity, int(self.df[column].isna().sum()))

    def unique(self, column: str, severity: Severity = "error") -> Expectations:
        return self._add("unique", column, severity,
                         int(self.df[column].dropna().duplicated().sum()))

    def values_in(self, column: str, allowed: Iterable, severity: Severity = "error",
                  allow_null: bool = True) -> Expectations:
        allowed = set(allowed)
        s = self.df[column]
        bad = ~s.isin(allowed)
        if allow_null:
            bad &= s.notna()
        return self._add("values_in", column, severity, int(bad.sum()),
                         f"allowed={sorted(allowed)}")

    def between(self, column: str, low: float, high: float, severity: Severity = "error",
                ) -> Expectations:
        s = pd.to_numeric(self.df[column], errors="coerce")
        bad = s.notna() & ((s < low) | (s > high))
        return self._add("between", column, severity, int(bad.sum()), f"range=[{low}, {high}]")

    def ordered(self, earlier: str, later: str, severity: Severity = "error") -> Expectations:
        a, b = self.df[earlier], self.df[later]
        bad = a.notna() & b.notna() & (b < a)
        return self._add("ordered", f"{earlier}<={later}", severity, int(bad.sum()))

    def no_pii(self, column: str, severity: Severity = "error") -> Expectations:
        """Governance check: redacted columns must not leak emails/phones/cards/secrets."""
        return self._add("no_pii", column, severity,
                         int(self.df[column].map(contains_pii).sum()))

    def matches(self, column: str, pattern: str, severity: Severity = "error") -> Expectations:
        rx = re.compile(pattern)
        s = self.df[column].dropna().astype(str)
        return self._add("matches", column, severity, int((~s.map(lambda v: bool(rx.fullmatch(v))
                                                                     )).sum()), pattern)

    def null_fraction_below(self, column: str, max_fraction: float,
                            severity: Severity = "warn") -> Expectations:
        frac = float(self.df[column].isna().mean()) if len(self.df) else 0.0
        return self._add("null_fraction_below", column, severity,
                         0 if frac <= max_fraction else 1, f"null_fraction={frac:.2%}")


def check_silver(settings: Settings, run_id: str, fail_on_error: bool = True) -> QualityReport:
    tickets = pd.read_parquet(settings.silver_dir / "tickets.parquet")
    docs = pd.read_parquet(settings.silver_dir / "docs.parquet")

    t = (
        Expectations("silver.tickets", tickets)
        .row_count_between(10)
        .not_null("ticket_id")
        .unique("ticket_id")
        .matches("ticket_id", r"TCK-\d{5}")
        .not_null("created_at")
        .values_in("status", {"open", "pending", "resolved", "closed"}, allow_null=False)
        .values_in("channel", {"email", "chat", "phone", "web"}, severity="warn")
        .values_in("plan", {"free", "pro", "business"}, severity="warn")
        .values_in("priority", {"low", "medium", "high", "urgent"})
        .between("csat", 1, 5)
        .ordered("created_at", "resolved_at")
        .no_pii("subject_redacted")
        .no_pii("body_redacted")
        .no_pii("resolution_note_redacted")
        .null_fraction_below("priority", 0.30)
        .null_fraction_below("body_redacted", 0.05, severity="error")
    )
    d = (
        Expectations("silver.docs", docs)
        .row_count_between(1)
        .not_null("doc_id")
        .unique("doc_id")
        .not_null("content")
        .between("word_count", 50, 20_000, severity="warn")
    )

    report = QualityReport(run_id=run_id, created_at=utc_now_iso(), results=t.results + d.results)
    settings.quality_dir.mkdir(parents=True, exist_ok=True)
    path = settings.quality_dir / f"silver_{run_id}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")

    for r in report.results:
        if not r.passed:
            log.warning("DQ %s %s.%s(%s): %d failing rows %s", r.severity.upper(), r.dataset,
                        r.check, r.column, r.failed_rows, r.details)
    log.info("data quality: %s", report.summary)
    if fail_on_error and not report.passed:
        raise DataQualityError(f"Data quality gate failed: {report.summary} (see {path})")
    return report

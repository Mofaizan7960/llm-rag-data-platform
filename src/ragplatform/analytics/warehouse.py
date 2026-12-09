"""DuckDB analytical warehouse built from the gold layer.

Tables / views
--------------
* ``fct_tickets``              - one row per ticket (latest state) with LLM enrichment
* ``dim_kb_chunks``            - knowledge-base chunk catalogue
* ``vw_daily_ticket_metrics``  - daily volume, resolution time, CSAT, negative share
* ``vw_category_summary``      - per-category KPIs
* ``ops_llm_calls``            - LLMOps: every LLM call with tokens, latency and cost
* ``ops_pipeline_runs``        - pipeline run history (lineage / observability)

The warehouse is fully rebuilt from gold on each run (``CREATE OR REPLACE``), so it is
always consistent with the lake and safe to delete.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import duckdb
import pandas as pd

from ragplatform.config import Settings
from ragplatform.utils import read_jsonl

log = logging.getLogger(__name__)

# Exposed to text-to-SQL. Descriptions double as the semantic layer given to the LLM.
TABLE_DESCRIPTIONS: dict[str, str] = {
    "fct_tickets": "One row per support ticket (latest state), enriched by the LLM.",
    "vw_daily_ticket_metrics": "Daily ticket KPIs aggregated from fct_tickets.",
    "vw_category_summary": "Per-category ticket KPIs aggregated from fct_tickets.",
}
COLUMN_DESCRIPTIONS: dict[str, str] = {
    "ticket_id": "Ticket identifier, e.g. TCK-00042",
    "customer_id": "Customer identifier",
    "plan": "Customer plan: free | pro | business",
    "channel": "Contact channel: email | chat | phone | web",
    "status": "open | pending | resolved | closed",
    "priority": "Priority set by the agent in the helpdesk (often missing)",
    "priority_llm": "Priority assigned by the LLM: low | medium | high | urgent",
    "category": "LLM category: billing | sync | sharing | security | api | account | mobile | "
                "other",
    "sentiment": "LLM sentiment: negative | neutral | positive",
    "churn_risk": "LLM flag: customer signals they may cancel (BOOLEAN)",
    "csat": "Customer satisfaction 1-5 (NULL if not rated)",
    "created_at": "Ticket creation time (UTC TIMESTAMP)",
    "resolved_at": "Resolution time (UTC TIMESTAMP, NULL if unresolved)",
    "resolution_hours": "Hours from creation to resolution",
    "summary": "LLM one-sentence summary of the issue",
    "error_codes": "Comma-separated AcmeCloud error codes mentioned (e.g. 'E2002')",
    "day": "Calendar day (DATE)",
}


@dataclass
class WarehouseResult:
    tables: dict[str, int]
    path: str


def connect(settings: Settings, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if read_only:
        # Defence in depth for text-to-SQL: read-only + no access to files/network/extensions.
        return duckdb.connect(str(settings.warehouse_path), read_only=True,
                              config={"enable_external_access": False})
    settings.warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(settings.warehouse_path))


def build_warehouse(settings: Settings) -> WarehouseResult:
    tickets = settings.gold_dir / "tickets_enriched.parquet"
    chunks = settings.gold_dir / "kb_chunks.parquet"
    con = connect(settings)
    try:
        con.execute(f"""
            CREATE OR REPLACE TABLE fct_tickets AS
            SELECT ticket_id, customer_id, plan, channel, status, priority, priority_llm,
                   category, sentiment, CAST(churn_risk AS BOOLEAN) AS churn_risk,
                   CAST(csat AS INTEGER) AS csat,
                   CAST(created_at AS TIMESTAMP) AS created_at,
                   CAST(resolved_at AS TIMESTAMP) AS resolved_at,
                   resolution_hours, summary, error_codes, enrichment_status, dq_flags
            FROM read_parquet('{tickets.as_posix()}')
        """)
        con.execute(f"""
            CREATE OR REPLACE TABLE dim_kb_chunks AS
            SELECT chunk_id, doc_id, source_type, title, section, char_count
            FROM read_parquet('{chunks.as_posix()}')
        """)
        con.execute("""
            CREATE OR REPLACE VIEW vw_daily_ticket_metrics AS
            SELECT CAST(created_at AS DATE) AS day,
                   COUNT(*) AS tickets,
                   ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
                   ROUND(AVG(csat), 2) AS avg_csat,
                   ROUND(AVG(CASE WHEN sentiment = 'negative' THEN 1 ELSE 0 END), 3)
                       AS negative_share,
                   COUNT(*) FILTER (WHERE churn_risk) AS churn_risk_tickets
            FROM fct_tickets GROUP BY 1
        """)
        con.execute("""
            CREATE OR REPLACE VIEW vw_category_summary AS
            SELECT category,
                   COUNT(*) AS tickets,
                   COUNT(*) FILTER (WHERE status IN ('open', 'pending')) AS open_tickets,
                   ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
                   ROUND(AVG(csat), 2) AS avg_csat,
                   ROUND(AVG(CASE WHEN sentiment = 'negative' THEN 1 ELSE 0 END), 3)
                       AS negative_share,
                   COUNT(*) FILTER (WHERE priority_llm = 'urgent') AS urgent_tickets
            FROM fct_tickets GROUP BY 1
        """)
        _snapshot_jsonl(con, "ops_llm_calls", read_jsonl(settings.llm_usage_log))
        _snapshot_jsonl(con, "ops_pipeline_runs", read_jsonl(settings.pipeline_runs_log))

        names = ["fct_tickets", "dim_kb_chunks", "vw_daily_ticket_metrics",
                 "vw_category_summary", "ops_llm_calls", "ops_pipeline_runs"]
        counts = {n: con.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in names}
    finally:
        con.close()
    log.info("warehouse: %s", counts)
    return WarehouseResult(counts, str(settings.warehouse_path))


def _snapshot_jsonl(con: duckdb.DuckDBPyConnection, table: str, rows: list[dict]) -> None:
    df = pd.DataFrame(rows) if rows else pd.DataFrame({"ts": pd.Series(dtype="str")})
    if "steps" in df.columns:  # nested JSON -> string column
        df["steps"] = df["steps"].astype(str)
    con.register("_snapshot", df)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _snapshot")
    con.unregister("_snapshot")


def describe_schema(settings: Settings, tables: list[str] | None = None,
                    sample_values: bool = True) -> str:
    """Render tables, columns, types, descriptions and example values for the LLM."""
    tables = tables or list(TABLE_DESCRIPTIONS)
    con = connect(settings, read_only=True)
    try:
        lines = []
        for t in tables:
            lines.append(f"TABLE {t} -- {TABLE_DESCRIPTIONS.get(t, '')}")
            cols = con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position", [t]).fetchall()
            for name, dtype in cols:
                desc = COLUMN_DESCRIPTIONS.get(name, "")
                example = ""
                if sample_values and dtype == "VARCHAR" and name in {
                        "plan", "channel", "status", "priority_llm", "category", "sentiment"}:
                    vals = [r[0] for r in con.execute(
                        f"SELECT DISTINCT {name} FROM {t} WHERE {name} IS NOT NULL "
                        f"ORDER BY 1 LIMIT 10").fetchall()]
                    example = f" e.g. {vals}"
                lines.append(f"  - {name} {dtype}: {desc}{example}")
            lines.append("")
        return "\n".join(lines).strip()
    finally:
        con.close()


def query_df(settings: Settings, sql: str, params: list | None = None) -> pd.DataFrame:
    con = connect(settings, read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()

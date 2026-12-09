"""Natural-language analytics: text-to-SQL with layered safety and self-correction.

    question
      -> schema context (tables, column descriptions, example values = semantic layer)
      -> LLM structured output: {sql, explanation}
      -> static validation with sqlglot (single SELECT, allow-listed tables, no file/system
         functions, LIMIT injected)
      -> execution on a READ-ONLY DuckDB connection with external access disabled
      -> on failure: the error is fed back to the LLM for one corrected attempt
      -> LLM summary of the result rows

Never trust generated SQL: the validator and the read-only connection are independent
layers, so a bypass of one is still stopped by the other.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp

from ragplatform.analytics.warehouse import TABLE_DESCRIPTIONS, connect, describe_schema
from ragplatform.config import Settings
from ragplatform.llm import BaseLLM, LLMError
from ragplatform.llm import prompts as P
from ragplatform.llm.schemas import SQLQuery

log = logging.getLogger(__name__)

ALLOWED_TABLES = frozenset(TABLE_DESCRIPTIONS)
MAX_ROWS = 200
BLOCKED_FUNCTION_PREFIXES = ("read_", "parquet_", "glob", "sniff_", "query", "duckdb_",
                             "pg_", "sqlite_", "postgres_", "mysql_", "getenv", "current_setting",
                             "install", "load", "attach", "copy", "export", "import")
# Resolved by name so the module works across sqlglot versions.
FORBIDDEN_NODES = tuple(
    getattr(exp, name) for name in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Merge",
        "TruncateTable", "Copy", "Attach", "Detach", "Set", "Pragma", "Use",
    ) if hasattr(exp, name)
)


class UnsafeSQLError(ValueError):
    pass


def validate_sql(sql: str, allowed_tables: frozenset[str] = ALLOWED_TABLES,
                 max_rows: int = MAX_ROWS) -> str:
    """Return a normalised, safe version of ``sql`` or raise ``UnsafeSQLError``."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("empty SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQLError(f"could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQLError("exactly one statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise UnsafeSQLError(f"only SELECT queries are allowed, got {stmt.key.upper()}")
    if any(stmt.find_all(*FORBIDDEN_NODES)):
        raise UnsafeSQLError("statement contains a forbidden operation")

    cte_names = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
    for table in stmt.find_all(exp.Table):
        name = table.name.lower()
        if not name:  # table-valued function such as read_csv('...')
            raise UnsafeSQLError("table functions are not allowed")
        if table.args.get("db") or table.args.get("catalog"):
            raise UnsafeSQLError("qualified table names are not allowed")
        if name not in allowed_tables and name not in cte_names:
            raise UnsafeSQLError(f"table '{name}' is not allowed; use {sorted(allowed_tables)}")

    for func in stmt.find_all(exp.Func):
        fname = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if fname.startswith(BLOCKED_FUNCTION_PREFIXES):
            raise UnsafeSQLError(f"function '{fname}' is not allowed")

    limit = stmt.args.get("limit")
    if isinstance(stmt, exp.Select) and limit is None:
        stmt = stmt.limit(max_rows)
    elif not isinstance(stmt, exp.Select):  # UNION/INTERSECT/EXCEPT: wrap to cap rows
        return f"SELECT * FROM ({stmt.sql(dialect='duckdb')}) AS q LIMIT {max_rows}"
    return stmt.sql(dialect="duckdb")


@dataclass
class SQLResult:
    question: str
    sql: str | None
    explanation: str | None
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    summary: str | None = None
    attempts: int = 0
    error: str | None = None
    latency_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TextToSQL:
    def __init__(self, settings: Settings, llm: BaseLLM, max_attempts: int = 2):
        self.settings = settings
        self.llm = llm
        self.max_attempts = max_attempts
        self._schema: str | None = None

    @property
    def schema(self) -> str:
        if self._schema is None:
            self._schema = describe_schema(self.settings)
        return self._schema

    def execute(self, sql: str) -> tuple[list[str], list[dict[str, Any]]]:
        con = connect(self.settings, read_only=True)
        try:
            df = con.execute(sql).df()
        finally:
            con.close()
        # JSON-friendly values for the API
        df = df.astype(object).where(df.notna(), None)
        records = [{k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()}
                   for r in df.to_dict(orient="records")]
        return list(df.columns), records

    def run(self, question: str, summarize: bool = True) -> SQLResult:
        start = time.perf_counter()
        result = SQLResult(question=question, sql=None, explanation=None)
        prev_sql = prev_err = None
        for attempt in range(1, self.max_attempts + 1):
            result.attempts = attempt
            try:
                q = self.llm.structured(
                    system=P.SQL_SYSTEM,
                    prompt=P.sql_prompt(self.schema, question, prev_sql, prev_err),
                    schema=SQLQuery, task="text_to_sql", effort="medium",
                )
            except LLMError as e:
                result.error = f"LLM error: {e}"
                break
            result.explanation = q.explanation
            try:
                safe_sql = validate_sql(q.sql)
                result.sql = safe_sql
                result.columns, result.rows = self.execute(safe_sql)
                result.row_count = len(result.rows)
                result.error = None
                break
            except (UnsafeSQLError, duckdb.Error) as e:
                log.info("text-to-SQL attempt %d failed: %s", attempt, e)
                result.sql, result.error = q.sql, str(e)
                prev_sql, prev_err = q.sql, str(e)

        if summarize and result.error is None:
            csv = "\n".join([",".join(result.columns)] + [
                ",".join("" if r[c] is None else str(r[c]) for c in result.columns)
                for r in result.rows[:50]])
            try:
                result.summary = self.llm.generate(
                    system=P.SQL_SUMMARY_SYSTEM,
                    prompt=P.sql_summary_prompt(question, result.sql or "", csv),
                    task="sql_summary", effort="low")
            except LLMError as e:
                log.warning("summary failed: %s", e)
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        return result

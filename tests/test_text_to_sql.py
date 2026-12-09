import pytest

from ragplatform.analytics.text_to_sql import TextToSQL, UnsafeSQLError, validate_sql
from ragplatform.llm.mock import MockLLM


@pytest.mark.parametrize("sql", [
    "DROP TABLE fct_tickets",
    "DELETE FROM fct_tickets",
    "INSERT INTO fct_tickets VALUES (1)",
    "UPDATE fct_tickets SET status = 'x'",
    "SELECT 1; DROP TABLE fct_tickets",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('data/gold/tickets_enriched.parquet')",
    "SELECT * FROM secret_table",
    "SELECT * FROM other_db.main.fct_tickets",
    "ATTACH 'evil.db' AS evil",
    "COPY fct_tickets TO 'out.csv'",
    "PRAGMA database_list",
    "SELECT getenv('HOME')",
    "INSTALL httpfs",
    "",
])
def test_validator_blocks_unsafe_sql(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_validator_allows_ctes_and_injects_limit():
    sql = validate_sql("WITH c AS (SELECT category, COUNT(*) n FROM fct_tickets GROUP BY 1) "
                       "SELECT * FROM c ORDER BY n DESC")
    assert "LIMIT 200" in sql
    assert validate_sql("SELECT * FROM vw_category_summary LIMIT 5").endswith("LIMIT 5")
    union = validate_sql("SELECT plan FROM fct_tickets UNION SELECT channel FROM fct_tickets")
    assert union.startswith("SELECT * FROM (") and union.endswith("LIMIT 200")
    filtered = validate_sql("SELECT category, COUNT(*) FILTER (WHERE churn_risk) AS n "
                            "FROM fct_tickets GROUP BY 1")
    assert "FILTER" in filtered.upper()


def test_text_to_sql_end_to_end(built_platform):
    t2s = TextToSQL(built_platform, MockLLM())
    assert "fct_tickets" in t2s.schema and "category" in t2s.schema
    result = t2s.run("How many tickets per category?")
    assert result.error is None
    assert result.columns == ["category", "tickets"]
    assert sum(r["tickets"] for r in result.rows) == 121  # 120 generated + 1 landmine record
    assert result.summary


def test_read_only_connection_blocks_writes_even_if_validator_is_bypassed(built_platform):
    import duckdb

    t2s = TextToSQL(built_platform, MockLLM())
    with pytest.raises(duckdb.Error):
        t2s.execute("CREATE TABLE hacked AS SELECT 1")
    with pytest.raises(duckdb.Error):
        t2s.execute(f"SELECT * FROM read_csv('{built_platform.data_dir.as_posix()}/x.csv')")

"""
### LLM RAG data platform - daily pipeline

`ensure_sample_data -> ingest -> silver -> quality -> enrich -> chunk -> index -> warehouse
-> evaluate`

* **ingest**   new helpdesk exports + changed docs -> bronze (idempotent, manifest-based)
* **silver**   clean, dedupe (CDC), PII redaction, quarantine
* **quality**  data-quality gate - fails the run before bad data reaches the LLM/vector DB
* **enrich**   LLM structured enrichment (incremental: only new/changed tickets)
* **chunk**    structure-aware chunking of docs + resolved cases
* **index**    embeddings -> Qdrant
* **warehouse** DuckDB marts + LLMOps tables
* **evaluate** retrieval metrics on the golden set (regression guard)

Every task wraps one function from `ragplatform.pipeline`, so the DAG contains no business
logic and the same code is unit-tested and runnable from the CLI.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:  # Airflow 3.x
    from airflow.sdk import dag, task
except ImportError:  # pragma: no cover - Airflow 2.x
    from airflow.decorators import dag, task

DEFAULT_ARGS = {
    "owner": "data-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "retry_exponential_backoff": True,
    "execution_timeout": timedelta(minutes=45),
}


def _summary(result: dict) -> dict:
    """Keep XComs small: only top-level scalar values."""
    return {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool))}


@dag(
    dag_id="llm_rag_data_platform",
    description="Medallion pipeline with LLM enrichment, RAG indexing and evaluation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["llm", "rag", "medallion", "duckdb", "qdrant"],
    doc_md=__doc__,
)
def llm_rag_data_platform():
    @task
    def ensure_sample_data() -> int:
        """Demo convenience: create synthetic exports if the landing zone is empty."""
        from ragplatform.config import get_settings
        from ragplatform.ingestion.generator import generate_tickets

        settings = get_settings()
        landing = settings.landing_dir / "tickets"
        if landing.exists() and any(landing.glob("*.jsonl")):
            return 0
        return generate_tickets(settings).records

    def pipeline_task(step: str):
        @task(task_id=step)
        def _run(run_id: str | None = None) -> dict:
            from ragplatform.pipeline import run_step

            return _summary(run_step(step, run_id=run_id))

        return _run()

    @task
    def evaluate() -> dict:
        from ragplatform.config import get_settings
        from ragplatform.evaluation.evaluate import run_evaluation

        report = run_evaluation(get_settings(), k=5, judge=False)
        r = report["retrieval"]
        if r["hit_rate"] < 0.7:
            raise ValueError(f"Retrieval regression: hit_rate={r['hit_rate']:.2f} < 0.70")
        return {"hit_rate": r["hit_rate"], "mrr": r["mrr"], "recall": r["recall"]}

    steps = [pipeline_task(s) for s in
             ("ingest", "silver", "quality", "enrich", "chunk", "index", "warehouse")]
    chain = ensure_sample_data()
    for step_task in steps:
        chain >> step_task
        chain = step_task
    chain >> evaluate()


llm_rag_data_platform()

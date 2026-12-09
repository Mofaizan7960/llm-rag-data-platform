import duckdb
import pandas as pd

from ragplatform.assistant import Assistant
from ragplatform.evaluation.evaluate import run_evaluation
from ragplatform.llm.mock import MockLLM
from ragplatform.pipeline import run_pipeline
from ragplatform.retrieval.rag import RAGPipeline
from ragplatform.utils import read_jsonl


def test_layers_are_materialised(built_platform):
    s = built_platform
    silver = pd.read_parquet(s.silver_dir / "tickets.parquet")
    gold = pd.read_parquet(s.gold_dir / "tickets_enriched.parquet")
    chunks = pd.read_parquet(s.gold_dir / "kb_chunks.parquet")
    quarantine = pd.read_parquet(s.quarantine_dir / "tickets.parquet")

    assert silver["ticket_id"].is_unique and len(silver) == 121
    assert set(quarantine["_quarantine_reason"]) == {"corrupt_json", "missing_ticket_id"}
    assert len(gold) == len(silver) and (gold["enrichment_status"] == "ok").all()
    assert set(chunks["source_type"]) == {"doc", "case"}
    assert chunks["chunk_id"].is_unique

    con = duckdb.connect(str(s.warehouse_path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert {"fct_tickets", "vw_category_summary", "ops_llm_calls"} <= tables
        assert con.execute("SELECT COUNT(*) FROM fct_tickets").fetchone()[0] == 121
    finally:
        con.close()


def test_rerun_is_incremental_and_idempotent(built_platform):
    s = built_platform
    before = len(read_jsonl(s.llm_usage_log))
    run = run_pipeline(s, steps=["ingest", "silver", "quality", "enrich"])
    steps = {st.step: st.details for st in run.steps}
    assert steps["ingest"]["tickets"]["rows"] == 0  # no new files landed
    assert steps["enrich"]["llm_calls"] == 0  # every enrichment served from cache
    assert steps["enrich"]["cache_hits"] == 121
    assert len(read_jsonl(s.llm_usage_log)) == before
    runs = read_jsonl(s.pipeline_runs_log)
    assert runs[-1]["status"] == "success"


def test_rag_answers_with_citations(built_platform):
    rag = RAGPipeline.from_settings(built_platform, MockLLM())
    try:
        resp = rag.answer("Can I get a refund on my annual plan renewal?")
        assert resp.grounded and resp.citations
        assert any(c.doc_id == "plans-and-billing" for c in resp.citations)
        assert "14 days" in resp.answer
        assert sum(r["source_type"] == "case" for r in resp.retrieved) <= 2

        rewritten = rag.answer("refund annual plan", rewrite=True, rerank=True)
        assert len(rewritten.queries) >= 1 and rewritten.retrieved
    finally:
        rag.close()


def test_assistant_routes_between_rag_and_sql(built_platform):
    assistant = Assistant(built_platform, MockLLM())
    try:
        docs = assistant.ask("How do I password protect a share link?")
        assert docs["route"] == "docs" and docs["details"]["citations"]
        analytics = assistant.ask("How many tickets per channel?")
        assert analytics["route"] == "analytics"
        assert analytics["details"]["columns"] == ["channel", "tickets"]
    finally:
        assistant.close()


def test_evaluation_report(built_platform):
    report = run_evaluation(built_platform, k=5, judge=True, llm=MockLLM())
    assert report["examples"] == 18
    assert report["retrieval"]["hit_rate"] >= 0.8
    assert report["generation"]["citation_rate"] > 0.5

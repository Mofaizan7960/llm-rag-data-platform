"""FastAPI serving layer.

Endpoints
---------
GET  /health                 liveness + readiness (is the knowledge base built?)
POST /ask                    routed question: RAG or text-to-SQL, chosen by the LLM router
POST /rag/query              RAG only (with optional query rewrite / rerank)
GET  /search                 hybrid search without generation (debug retrieval)
POST /analytics/query        text-to-SQL only
GET  /metrics/tickets        ticket KPIs from the warehouse
GET  /ops/llm-usage          LLM token / cost / latency by task (LLMOps)
GET  /ops/pipeline-runs      recent pipeline runs

Run:  uvicorn ragplatform.api.main:app --reload   (or: ragp serve)
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from ragplatform import __version__
from ragplatform.analytics.warehouse import query_df
from ragplatform.assistant import Assistant
from ragplatform.config import get_settings
from ragplatform.llm import LLMError, get_llm
from ragplatform.utils import read_jsonl, setup_logging

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000,
                          examples=["How do I get a refund on my annual plan?"])
    route: str | None = Field(default=None, pattern="^(docs|analytics)$",
                              description="Force a route instead of using the LLM router.")
    top_k: int | None = Field(default=None, ge=1, le=20)
    rewrite: bool | None = None
    rerank: bool | None = None


class AnalyticsRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000,
                          examples=["How many tickets per category?"])


class _State:
    """Lazily built, process-wide services (the vector store opens on first use)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._lock = threading.Lock()
        self._assistant: Assistant | None = None

    @property
    def assistant(self) -> Assistant:
        with self._lock:
            if self._assistant is None:
                self._assistant = Assistant(self.settings, get_llm(self.settings))
            return self._assistant

    def close(self) -> None:
        if self._assistant is not None:
            self._assistant.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    app.state.services = _State()
    yield
    app.state.services.close()


app = FastAPI(title="LLM RAG Data Platform", version=__version__, lifespan=lifespan,
              description="Support-intelligence API: RAG, text-to-SQL, metrics and LLMOps.")


def _services() -> _State:
    return app.state.services


def _require_kb():
    s = _services().settings
    if not (s.gold_dir / "kb_chunks.parquet").exists() or not s.warehouse_path.exists():
        raise HTTPException(503, "Knowledge base not built yet. Run: ragp run-pipeline")


def _safe(fn, *args, **kwargs) -> Any:
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except LLMError as e:
        raise HTTPException(502, f"LLM error: {e}") from e


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    df = df.astype(object).where(df.notna(), None)
    return [{k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()}
            for r in df.to_dict(orient="records")]


@app.get("/health")
def health() -> dict[str, Any]:
    s = _services().settings
    return {
        "status": "ok",
        "version": __version__,
        "knowledge_base_ready": (s.gold_dir / "kb_chunks.parquet").exists(),
        "warehouse_ready": s.warehouse_path.exists(),
        "llm_provider": s.llm_provider,
        "llm_model": s.llm_model,
        "embedding_provider": s.embedding_provider,
    }


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    _require_kb()
    opts = {k: v for k, v in {"top_k": req.top_k, "rewrite": req.rewrite,
                              "rerank": req.rerank}.items() if v is not None}
    return _safe(_services().assistant.ask, req.question, route=req.route, **opts)


@app.post("/rag/query")
def rag_query(req: AskRequest) -> dict[str, Any]:
    _require_kb()
    resp = _safe(_services().assistant.rag.answer, req.question, top_k=req.top_k,
                 rewrite=req.rewrite, rerank=req.rerank)
    return resp.to_dict()


@app.get("/search")
def search(q: str = Query(min_length=1, max_length=500),
           k: int = Query(5, ge=1, le=50)) -> list[dict[str, Any]]:
    _require_kb()
    hits = _services().assistant.rag.retriever.retrieve(q, top_k=k)
    return [{"chunk_id": h.chunk_id, "title": h.payload["title"],
             "section": h.payload["section"], "source_type": h.payload["source_type"],
             "rrf_score": h.score, "dense_score": h.dense_score, "ranks": h.ranks,
             "text": h.payload["text"]} for h in hits]


@app.post("/analytics/query")
def analytics_query(req: AnalyticsRequest) -> dict[str, Any]:
    _require_kb()
    return _safe(_services().assistant.sql.run, req.question).to_dict()


@app.get("/metrics/tickets")
def ticket_metrics() -> dict[str, Any]:
    _require_kb()
    s = _services().settings
    totals = query_df(s, """
        SELECT COUNT(*) AS tickets,
               COUNT(*) FILTER (WHERE status IN ('open', 'pending')) AS open_tickets,
               ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
               ROUND(AVG(csat), 2) AS avg_csat,
               COUNT(*) FILTER (WHERE churn_risk) AS churn_risk_tickets
        FROM fct_tickets""")
    by_category = query_df(s, "SELECT * FROM vw_category_summary ORDER BY tickets DESC")
    by_month = query_df(s, """
        SELECT CAST(date_trunc('month', created_at) AS DATE) AS month, COUNT(*) AS tickets,
               ROUND(AVG(csat), 2) AS avg_csat
        FROM fct_tickets GROUP BY 1 ORDER BY 1""")
    return {"totals": _records(totals)[0], "by_category": _records(by_category),
            "by_month": _records(by_month)}


@app.get("/ops/llm-usage")
def llm_usage() -> dict[str, Any]:
    rows = read_jsonl(_services().settings.llm_usage_log)
    if not rows:
        return {"calls": 0, "by_task": []}
    df = pd.DataFrame(rows)
    by_task = (df.groupby(["task", "model"], as_index=False)
                 .agg(calls=("task", "size"), input_tokens=("input_tokens", "sum"),
                      output_tokens=("output_tokens", "sum"),
                      avg_latency_ms=("latency_ms", "mean"), cost_usd=("cost_usd", "sum"))
                 .round({"avg_latency_ms": 1, "cost_usd": 4}))
    return {"calls": len(df), "total_cost_usd": round(float(df["cost_usd"].sum()), 4),
            "by_task": _records(by_task)}


@app.get("/ops/pipeline-runs")
def pipeline_runs(limit: int = Query(10, ge=1, le=100)) -> list[dict[str, Any]]:
    return read_jsonl(_services().settings.pipeline_runs_log)[-limit:][::-1]

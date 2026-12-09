import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(built_platform, monkeypatch):
    s = built_platform
    monkeypatch.setenv("DATA_DIR", str(s.data_dir))
    monkeypatch.setenv("DOCS_SOURCE_DIR", str(s.docs_source_dir))
    monkeypatch.setenv("EVAL_SET_PATH", str(s.eval_set_path))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    from ragplatform.api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["knowledge_base_ready"] and body["warehouse_ready"]


def test_ask_routes_docs_and_analytics(client):
    docs = client.post("/ask", json={"question": "What does error E2002 mean?"}).json()
    assert docs["route"] == "docs" and docs["answer"]
    sql = client.post("/ask", json={"question": "Average CSAT by plan"}).json()
    assert sql["route"] == "analytics" and sql["details"]["rows"]


def test_search_metrics_and_ops(client):
    hits = client.get("/search", params={"q": "webhook signature", "k": 3}).json()
    assert len(hits) == 3 and hits[0]["rrf_score"] > 0
    metrics = client.get("/metrics/tickets").json()
    assert metrics["totals"]["tickets"] == 121 and metrics["by_category"]
    usage = client.get("/ops/llm-usage").json()
    assert usage["calls"] > 0
    assert client.get("/ops/pipeline-runs").json()


def test_validation_errors(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "hi", "route": "nope"}).status_code == 422

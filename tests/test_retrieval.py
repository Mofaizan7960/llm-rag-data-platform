import numpy as np
import pytest

from ragplatform.retrieval.embeddings import HashingEmbedder
from ragplatform.retrieval.hybrid import (
    BM25Index,
    FusedHit,
    HybridRetriever,
    diversify,
    reciprocal_rank_fusion,
)
from ragplatform.retrieval.vector_store import QdrantVectorStore, SearchHit, point_id

CHUNKS = [
    {"chunk_id": "billing::000", "doc_id": "billing", "source_type": "doc", "title": "Billing",
     "section": "Refunds", "text": "Annual plans can be refunded within 14 days.",
     "embed_text": "Billing > Refunds\n\nAnnual plans can be refunded within 14 days."},
    {"chunk_id": "sync::000", "doc_id": "sync", "source_type": "doc", "title": "Sync",
     "section": "Error codes", "text": "E2002 means not enough local disk space.",
     "embed_text": "Sync > Error codes\n\nE2002 means not enough local disk space."},
    {"chunk_id": "mobile::000", "doc_id": "mobile", "source_type": "doc", "title": "Mobile",
     "section": "Camera uploads", "text": "Camera uploads back up photos automatically.",
     "embed_text": "Mobile > Camera uploads\n\nCamera uploads back up photos automatically."},
]


def test_rrf_rewards_agreement_between_lists():
    dense = [SearchHit("a", 0.9), SearchHit("b", 0.8), SearchHit("c", 0.7)]
    sparse = [SearchHit("b", 12.0), SearchHit("d", 9.0)]
    fused = reciprocal_rank_fusion({"dense": dense, "bm25": sparse}, k=60)
    assert fused[0].chunk_id == "b"  # ranked well in both lists
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)
    assert fused[0].ranks == {"dense": 2, "bm25": 1}
    assert {h.chunk_id for h in fused} == {"a", "b", "c", "d"}


def test_diversify_caps_and_dedups_cases():
    def hit(cid, src, title):
        return FusedHit(cid, 1.0, {"source_type": src, "title": title})

    hits = [hit("c1", "case", "Past case TCK-1: Refund"),
            hit("c2", "case", "Past case TCK-2: Refund"),
            hit("c3", "case", "Past case TCK-3: Sync"),
            hit("c4", "case", "Past case TCK-4: API"),
            hit("d1", "doc", "Billing"), hit("d2", "doc", "Sync")]
    out = [h.chunk_id for h in diversify(hits, top_k=4, max_per_source={"case": 2})]
    assert out == ["c1", "c3", "d1", "d2"]  # c2 duplicate subject, c4 over the cap


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(64)
    m = e.embed_documents(["refund annual plan", "refund annual plan", "camera photos"])
    assert m.shape == (3, 64)
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    assert np.allclose(m[0], m[1])
    assert m[0] @ e.embed_query("annual refund") > m[2] @ e.embed_query("annual refund")


def test_bm25_finds_exact_error_codes():
    hits = BM25Index(CHUNKS).search("what is E2002", limit=3)
    assert hits[0].chunk_id == "sync::000"


def test_hybrid_retriever_with_qdrant_in_memory():
    emb = HashingEmbedder(128)
    store = QdrantVectorStore("test", emb.dim, path=":memory:")
    store.recreate()
    store.upsert(CHUNKS, emb.embed_documents([c["embed_text"] for c in CHUNKS]))
    assert store.count() == 3
    retriever = HybridRetriever(emb, store, BM25Index(CHUNKS), candidate_k=3)
    hits = retriever.retrieve(["how do refunds work for annual plans", "refund"], top_k=2)
    assert hits[0].chunk_id == "billing::000"
    assert hits[0].dense_score is not None
    assert point_id("billing::000") == point_id("billing::000")  # idempotent upserts
    store.close()

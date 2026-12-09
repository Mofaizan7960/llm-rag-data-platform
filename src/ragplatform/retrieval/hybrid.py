"""Hybrid retrieval: dense vectors + BM25 keywords, fused with Reciprocal Rank Fusion.

Why hybrid?
* Dense embeddings capture meaning ("my photos stopped backing up" ~ "camera uploads").
* BM25 nails exact tokens that embeddings blur: error codes (E2002), HTTP 429, product names.

RRF (Cormack et al., 2009) merges ranked lists without calibrating their incompatible score
scales: ``score(d) = sum_i w_i / (k + rank_i(d))`` with ``k = 60``. Documents that rank well
in *either* list float to the top, and those ranked well in *both* win.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from ragplatform.retrieval.embeddings import Embedder
from ragplatform.retrieval.text import tokenize
from ragplatform.retrieval.vector_store import QdrantVectorStore, SearchHit


@dataclass
class FusedHit:
    chunk_id: str
    score: float
    payload: dict[str, Any]
    ranks: dict[str, int] = field(default_factory=dict)  # e.g. {"dense": 1, "bm25": 3}
    dense_score: float | None = None


class BM25Index:
    def __init__(self, chunks: Sequence[dict[str, Any]], text_key: str = "embed_text"):
        self.chunks = list(chunks)
        corpus = [tokenize(c[text_key]) for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        if self._bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:limit]
        return [SearchHit(self.chunks[i]["chunk_id"], float(scores[i]), dict(self.chunks[i]))
                for i in order if scores[i] > 0]


def reciprocal_rank_fusion(ranked_lists: dict[str, list[SearchHit]], k: int = 60,
                           weights: dict[str, float] | None = None) -> list[FusedHit]:
    weights = weights or {}
    fused: dict[str, FusedHit] = {}
    scores: dict[str, float] = defaultdict(float)
    for name, hits in ranked_lists.items():
        base = name.split("#")[0]  # "dense#2" -> "dense" (multi-query lists)
        w = weights.get(base, 1.0)
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] += w / (k + rank)
            item = fused.setdefault(hit.chunk_id, FusedHit(hit.chunk_id, 0.0, hit.payload))
            item.ranks[name] = min(rank, item.ranks.get(name, rank))
            if base == "dense":
                item.dense_score = max(item.dense_score or -1.0, hit.score)
    for chunk_id, s in scores.items():
        fused[chunk_id].score = round(s, 6)
    return sorted(fused.values(), key=lambda h: h.score, reverse=True)


def diversify(hits: list[FusedHit], top_k: int,
              max_per_source: dict[str, int] | None = None) -> list[FusedHit]:
    """Cap how many chunks of a source type (e.g. past cases) reach the top-k, and drop
    near-duplicate cases (same subject), so a pile of similar tickets cannot crowd out the
    documentation. Uncapped source types pass through untouched."""
    if not max_per_source:
        return hits[:top_k]
    out: list[FusedHit] = []
    counts: dict[str, int] = defaultdict(int)
    seen: set[tuple[str, str]] = set()
    for h in hits:
        src = h.payload.get("source_type", "")
        cap = max_per_source.get(src)
        if cap is not None:
            key = (src, str(h.payload.get("title", "")).split(": ", 1)[-1].lower())
            if counts[src] >= cap or key in seen:
                continue
            seen.add(key)
        counts[src] += 1
        out.append(h)
        if len(out) == top_k:
            break
    return out


class HybridRetriever:
    def __init__(self, embedder: Embedder, store: QdrantVectorStore, bm25: BM25Index,
                 candidate_k: int = 20, rrf_k: int = 60,
                 weights: dict[str, float] | None = None,
                 max_per_source: dict[str, int] | None = None):
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = weights or {"dense": 1.0, "bm25": 1.0}
        self.max_per_source = max_per_source

    def dense(self, query: str, limit: int | None = None) -> list[SearchHit]:
        return self.store.search(self.embedder.embed_query(query), limit or self.candidate_k)

    def sparse(self, query: str, limit: int | None = None) -> list[SearchHit]:
        return self.bm25.search(query, limit or self.candidate_k)

    def retrieve(self, queries: str | Sequence[str], top_k: int = 5) -> list[FusedHit]:
        queries = [queries] if isinstance(queries, str) else list(queries)
        lists: dict[str, list[SearchHit]] = {}
        for i, q in enumerate(queries):
            lists[f"dense#{i}"] = self.dense(q)
            lists[f"bm25#{i}"] = self.sparse(q)
        fused = reciprocal_rank_fusion(lists, k=self.rrf_k, weights=self.weights)
        return diversify(fused, top_k, self.max_per_source)

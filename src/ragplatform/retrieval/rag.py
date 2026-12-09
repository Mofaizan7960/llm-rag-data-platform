"""Retrieval-Augmented Generation pipeline.

    question
      -> [optional] LLM query rewriting (multi-query expansion)
      -> hybrid retrieval (dense + BM25, fused with RRF)
      -> [optional] LLM re-ranking of the candidates
      -> grounded generation with numbered passages and mandatory [n] citations
      -> citation parsing + groundedness flag

Guardrails: input validation, "no context -> no LLM call", answers restricted to the
retrieved context, retrieved text treated as untrusted data in the prompt.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from ragplatform.config import Settings
from ragplatform.llm import BaseLLM, LLMError, get_llm
from ragplatform.llm import prompts as P
from ragplatform.llm.schemas import QueryRewrite, RerankResult
from ragplatform.retrieval.embeddings import get_embedder
from ragplatform.retrieval.hybrid import BM25Index, FusedHit, HybridRetriever
from ragplatform.retrieval.indexer import load_chunks
from ragplatform.retrieval.vector_store import QdrantVectorStore

log = logging.getLogger(__name__)
NO_ANSWER = "I don't have enough information in the knowledge base to answer that."
MAX_QUESTION_CHARS = 2000


@dataclass
class Citation:
    index: int
    chunk_id: str
    doc_id: str
    source_type: str
    title: str
    section: str
    snippet: str
    score: float


@dataclass
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    retrieved: list[dict[str, Any]]
    queries: list[str]
    grounded: bool
    latency_ms: int
    llm: str
    steps: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hit_to_dict(hit: FusedHit) -> dict[str, Any]:
    p = hit.payload
    return {
        "chunk_id": hit.chunk_id, "doc_id": p["doc_id"], "source_type": p["source_type"],
        "title": p["title"], "section": p["section"], "text": p["text"],
        "rrf_score": hit.score, "dense_score": hit.dense_score, "ranks": hit.ranks,
    }


class RAGPipeline:
    def __init__(self, settings: Settings, llm: BaseLLM, retriever: HybridRetriever):
        self.settings = settings
        self.llm = llm
        self.retriever = retriever

    @classmethod
    def from_settings(cls, settings: Settings, llm: BaseLLM | None = None) -> RAGPipeline:
        chunks = load_chunks(settings)
        embedder = get_embedder(settings)
        store = QdrantVectorStore.from_settings(settings, embedder.dim)
        retriever = HybridRetriever(embedder, store, BM25Index(chunks),
                                    candidate_k=settings.rag_candidate_k,
                                    rrf_k=settings.rag_rrf_k,
                                    max_per_source={"case": settings.rag_max_case_chunks})
        return cls(settings, llm or get_llm(settings), retriever)

    def close(self) -> None:
        self.retriever.store.close()

    # ------------------------------------------------------------------ steps
    def rewrite(self, question: str) -> list[str]:
        try:
            out = self.llm.structured(system=P.REWRITE_SYSTEM, prompt=P.rewrite_prompt(question),
                                      schema=QueryRewrite, task="query_rewrite", effort="low")
            extra = [q.strip() for q in out.search_queries if q.strip()][:3]
        except LLMError:
            log.warning("query rewrite failed; using the original question", exc_info=True)
            extra = []
        # The original question always participates in retrieval.
        return list(dict.fromkeys([question, *extra]))

    def rerank(self, question: str, hits: list[FusedHit], top_k: int) -> list[FusedHit]:
        passages = [_hit_to_dict(h) for h in hits]
        try:
            out = self.llm.structured(system=P.RERANK_SYSTEM,
                                      prompt=P.rerank_prompt(question, passages),
                                      schema=RerankResult, task="rerank", effort="low")
        except LLMError:
            log.warning("rerank failed; keeping fusion order", exc_info=True)
            return hits[:top_k]
        relevance = {s.index: s.relevance for s in out.scores}
        # Stable sort: LLM relevance first, original fusion rank breaks ties.
        order = sorted(range(len(hits)), key=lambda i: (-relevance.get(i + 1, 0), i))
        kept = [hits[i] for i in order if relevance.get(i + 1, 0) > 0][:top_k]
        return kept or hits[:top_k]

    # ------------------------------------------------------------------ main
    def answer(self, question: str, top_k: int | None = None, rewrite: bool | None = None,
               rerank: bool | None = None) -> RAGResponse:
        start = time.perf_counter()
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question longer than {MAX_QUESTION_CHARS} characters")
        top_k = top_k or self.settings.rag_top_k
        rewrite = self.settings.rag_query_rewrite if rewrite is None else rewrite
        rerank = self.settings.rag_rerank if rerank is None else rerank
        steps: dict[str, Any] = {"rewrite": rewrite, "rerank": rerank}

        queries = self.rewrite(question) if rewrite else [question]
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(queries, top_k=self.settings.rag_candidate_k if rerank
                                       else top_k)
        steps["retrieval_ms"] = int((time.perf_counter() - t0) * 1000)
        if rerank and hits:
            hits = self.rerank(question, hits, top_k)

        retrieved = [_hit_to_dict(h) for h in hits]
        if not retrieved:  # guardrail: never ask the LLM to answer without context
            return RAGResponse(question, NO_ANSWER, [], [], queries, False,
                               int((time.perf_counter() - start) * 1000), self.llm.model, steps)

        t0 = time.perf_counter()
        answer = self.llm.generate(system=P.RAG_SYSTEM, prompt=P.rag_prompt(question, retrieved),
                                   task="rag_answer", effort=self.settings.llm_answer_effort)
        steps["generation_ms"] = int((time.perf_counter() - t0) * 1000)

        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)
                        if 1 <= int(n) <= len(retrieved)})
        citations = [
            Citation(index=n, chunk_id=retrieved[n - 1]["chunk_id"],
                     doc_id=retrieved[n - 1]["doc_id"],
                     source_type=retrieved[n - 1]["source_type"],
                     title=retrieved[n - 1]["title"], section=retrieved[n - 1]["section"],
                     snippet=retrieved[n - 1]["text"][:300],
                     score=retrieved[n - 1]["rrf_score"])
            for n in cited
        ]
        grounded = bool(citations) and NO_ANSWER not in answer
        return RAGResponse(question, answer, citations, retrieved, queries, grounded,
                           int((time.perf_counter() - start) * 1000), self.llm.model, steps)


def build_rag(settings: Settings, llm: BaseLLM | None = None) -> RAGPipeline:
    return RAGPipeline.from_settings(settings, llm)

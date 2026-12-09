"""Offline evaluation of the RAG system against a golden question set.

Retrieval metrics (deterministic, no LLM needed)
  * Hit rate@k - share of questions where at least one expected document is in the top k
  * MRR@k      - mean reciprocal rank of the first relevant document
  * Recall@k   - share of the expected documents that were retrieved

Generation metrics (LLM-as-judge with a structured verdict)
  * Faithfulness 1-5 - are the answer's claims supported by the retrieved context?
  * Correctness  1-5 - does it match the reference answer?
  * Citation rate    - share of answers that cite at least one passage

Reports are written to ``data/eval/`` so quality can be tracked across prompt, chunking and
model changes - and CI can fail a build when retrieval quality regresses.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from statistics import mean
from typing import Any

from ragplatform.config import Settings
from ragplatform.llm import BaseLLM, LLMError, get_llm
from ragplatform.llm import prompts as P
from ragplatform.llm.schemas import JudgeVerdict
from ragplatform.retrieval.rag import RAGPipeline
from ragplatform.utils import read_jsonl, utc_now

log = logging.getLogger(__name__)


@dataclass
class GoldenExample:
    id: str
    question: str
    expected_doc_ids: list[str]
    reference_answer: str


def load_golden_set(settings: Settings) -> list[GoldenExample]:
    return [GoldenExample(**row) for row in read_jsonl(settings.eval_set_path)]


def _ranked_doc_ids(hits: list[Any]) -> list[str]:
    """Distinct documentation pages in rank order (past-case chunks are not scored)."""
    seen: list[str] = []
    for h in hits:
        doc_id = h.payload["doc_id"]
        if h.payload["source_type"] == "doc" and doc_id not in seen:
            seen.append(doc_id)
    return seen


def retrieval_metrics(rag: RAGPipeline, examples: list[GoldenExample], k: int = 5) -> dict:
    per_question = []
    for ex in examples:
        # Over-fetch chunks so that k distinct *documents* can be ranked.
        docs = _ranked_doc_ids(rag.retriever.retrieve(ex.question, top_k=k * 4))[:k]
        expected = set(ex.expected_doc_ids)
        first = next((i for i, d in enumerate(docs, start=1) if d in expected), None)
        per_question.append({
            "id": ex.id, "retrieved": docs, "expected": ex.expected_doc_ids,
            "hit": first is not None, "reciprocal_rank": 1 / first if first else 0.0,
            "recall": len(expected & set(docs)) / len(expected),
        })
    return {
        "k": k,
        "hit_rate": round(mean(q["hit"] for q in per_question), 4),
        "mrr": round(mean(q["reciprocal_rank"] for q in per_question), 4),
        "recall": round(mean(q["recall"] for q in per_question), 4),
        "per_question": per_question,
    }


def generation_metrics(rag: RAGPipeline, judge: BaseLLM, examples: list[GoldenExample]) -> dict:
    rows = []
    for ex in examples:
        resp = rag.answer(ex.question)
        context = P.format_passages(resp.retrieved)
        try:
            verdict = judge.structured(
                system=P.JUDGE_SYSTEM,
                prompt=P.judge_prompt(ex.question, ex.reference_answer, context, resp.answer),
                schema=JudgeVerdict, task="llm_judge", effort="medium")
            faith = max(1, min(5, verdict.faithfulness))
            corr = max(1, min(5, verdict.correctness))
            reasoning = verdict.reasoning
        except LLMError as e:
            faith = corr = None
            reasoning = f"judge failed: {e}"
        rows.append({"id": ex.id, "question": ex.question, "answer": resp.answer,
                     "cited": bool(resp.citations), "faithfulness": faith,
                     "correctness": corr, "reasoning": reasoning})
    scored = [r for r in rows if r["faithfulness"] is not None]
    return {
        "faithfulness": round(mean(r["faithfulness"] for r in scored), 3) if scored else None,
        "correctness": round(mean(r["correctness"] for r in scored), 3) if scored else None,
        "citation_rate": round(mean(r["cited"] for r in rows), 3) if rows else None,
        "per_question": rows,
    }


def run_evaluation(settings: Settings, k: int = 5, judge: bool = True,
                   llm: BaseLLM | None = None) -> dict:
    llm = llm or get_llm(settings)
    examples = load_golden_set(settings)
    rag = RAGPipeline.from_settings(settings, llm)
    try:
        report: dict[str, Any] = {
            "created_at": utc_now().isoformat(timespec="seconds"),
            "llm": llm.model,
            "embedding_provider": settings.embedding_provider,
            "examples": len(examples),
            "retrieval": retrieval_metrics(rag, examples, k=k),
        }
        if judge:
            report["generation"] = generation_metrics(rag, llm, examples)
    finally:
        rag.close()

    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    path = settings.eval_dir / f"report_{utc_now():%Y%m%dT%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(path)
    r = report["retrieval"]
    log.info("eval: hit@%d=%.2f mrr=%.2f recall=%.2f", k, r["hit_rate"], r["mrr"], r["recall"])
    return report

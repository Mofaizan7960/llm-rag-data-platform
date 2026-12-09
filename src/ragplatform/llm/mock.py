"""Deterministic offline stand-in for the LLM.

It lets the entire platform (pipeline, RAG, text-to-SQL, evaluation, API, CI) run without
credentials or cost. It implements the same interface as ``ClaudeLLM`` using keyword rules
and extractive answering, so outputs are plausible but obviously less capable than Claude.
Every call is logged with zero cost so the LLMOps tables are populated in demos too.
"""

from __future__ import annotations

import re
import time
from typing import TypeVar

from pydantic import BaseModel

from ragplatform.llm.client import BaseLLM, LLMCall
from ragplatform.llm.schemas import (
    JudgeVerdict,
    PassageScore,
    QueryRewrite,
    RerankResult,
    RouteDecision,
    SQLQuery,
    TicketEnrichment,
)
from ragplatform.retrieval.text import tokenize
from ragplatform.utils import utc_now_iso

T = TypeVar("T", bound=BaseModel)

CATEGORY_KEYWORDS = {
    "billing": ["charge", "charged", "refund", "invoice", "payment", "billing", "vat",
                "subscription", "renewal", "prorated", "downgraded", "card"],
    "sync": ["sync", "syncing", "desktop", "indexing", "conflicted", "e1001", "e2002",
             "e3003", "e4004", "e5005", "uploading"],
    "sharing": ["share", "shared", "link", "ownership", "external", "permission",
                "collaborator"],
    "security": ["sso", "saml", "okta", "entra", "suspicious", "soc", "gdpr", "dpa", "eu",
                 "hacked", "compliance", "region"],
    "api": ["api", "429", "webhook", "signature", "hmac", "token", "401", "integration",
            "rate"],
    "account": ["password", "locked", "2fa", "authenticator", "recovery", "delete",
                "reset", "log"],
    "mobile": ["android", "iphone", "ios", "mobile", "camera", "photos", "phone", "offline",
               "app"],
}
URGENT_WORDS = ["can't log in at all", "hacked", "data loss", "nothing is syncing", "urgent",
                "asap", "suspicious login"]
HIGH_WORDS = ["error", "fails", "failed", "stopped", "crashes", "can't", "cannot", "not working",
              "never arrives", "locked", "401", "429"]
LOW_WORDS = ["how do i", "where do i", "how do we", "question", "wondering", "need your latest"]
NEGATIVE_WORDS = ["frustrating", "unacceptable", "disappointed", "switching", "cancelling",
                  "angry", "terrible", "worst"]
POSITIVE_WORDS = ["thanks so much", "love the product", "appreciate", "great"]
CHURN_WORDS = ["switching to another provider", "cancelling", "cancel my", "leave"]
ANALYTICS_WORDS = ["how many", "number of", "count", "average", "avg", "trend", "percentage",
                   "percent", "share of", "top ", "most common", "distribution", "breakdown",
                   "per month", "per day", "by month", "by category", "by channel", "by plan",
                   "by priority", "by sentiment", "total", "median", "csat", "statistics",
                   "metrics", "volume", "resolution time"]
NO_INFO = "I don't have enough information in the knowledge base to answer that."


def _tag(text: str, name: str) -> str:
    m = re.search(rf"<{name}>(.*?)</{name}>", text, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def _passages(text: str) -> list[tuple[int, str]]:
    return [(int(i), body.strip()) for i, body in re.findall(
        r'<passage index="(\d+)"[^>]*>(.*?)</passage>', text, flags=re.DOTALL)]


def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta) if ta else 0.0


class MockLLM(BaseLLM):
    provider = "mock"

    def __init__(self, usage_log=None):
        super().__init__("mock-heuristic-v1", usage_log)

    def _record(self, task: str, start: float) -> None:
        self._log_call(LLMCall(
            ts=utc_now_iso(), task=task, provider=self.provider, model=self.model,
            input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0,
            latency_ms=int((time.perf_counter() - start) * 1000), cost_usd=0.0, status="ok",
            stop_reason="end_turn",
        ))

    # ------------------------------------------------------------------ generate
    def generate(self, *, system: str, prompt: str, task: str, max_tokens: int = 16000,
                 effort: str | None = None) -> str:
        start = time.perf_counter()
        if task == "rag_answer":
            out = self._extractive_answer(prompt)
        elif task == "sql_summary":
            out = self._sql_summary(prompt)
        else:
            out = "This is a mock response. Set LLM_PROVIDER=anthropic to use Claude."
        self._record(task, start)
        return out

    def _extractive_answer(self, prompt: str) -> str:
        question = _tag(prompt, "question")
        passages = _passages(prompt)
        if not passages:
            return NO_INFO
        scored = []
        for idx, body in passages[:4]:
            # Re-join hard-wrapped markdown lines (but keep list items / table rows apart).
            body = re.sub(r"(?<!\n)\n(?!\n|\s*[-|*]|\s*\d+\.)", " ", body)
            for sent in re.split(r"(?<=[.!?])\s+|\n+", body):
                sent = " ".join(sent.split()).strip(" -|")
                if len(sent) > 25:
                    # earlier (higher-ranked) passages get a small bonus
                    scored.append((_overlap(question, sent) + 0.05 * (4 - idx), idx, sent))
        scored.sort(key=lambda x: -x[0])
        if not scored or scored[0][0] < 0.2:
            return NO_INFO
        picked, seen = [], set()
        for _, idx, sent in scored:
            if sent not in seen:
                picked.append(f"{sent.rstrip('.')}. [{idx}]")
                seen.add(sent)
            if len(picked) == 2:
                break
        return " ".join(picked)

    @staticmethod
    def _sql_summary(prompt: str) -> str:
        rows = [r for r in _tag(prompt, "results").splitlines() if r.strip()]
        if len(rows) <= 1:
            return "The query returned no rows."
        preview = "; ".join(rows[1:4])
        return f"The query returned {len(rows) - 1} row(s). Top results: {preview}."

    # ------------------------------------------------------------------ structured
    def structured(self, *, system: str, prompt: str, schema: type[T], task: str,
                   max_tokens: int = 16000, effort: str | None = None) -> T:
        start = time.perf_counter()
        handlers = {
            TicketEnrichment: self._enrich,
            RouteDecision: self._route,
            SQLQuery: self._sql,
            JudgeVerdict: self._judge,
            QueryRewrite: self._rewrite,
            RerankResult: self._rerank,
        }
        if schema not in handlers:
            raise NotImplementedError(f"MockLLM has no handler for {schema.__name__}")
        result = handlers[schema](prompt)
        self._record(task, start)
        return result  # type: ignore[return-value]

    @staticmethod
    def _enrich(prompt: str) -> TicketEnrichment:
        ticket = _tag(prompt, "ticket")
        low = ticket.lower()
        tokens = set(re.findall(r"[a-z0-9]+", low))
        scores = {c: sum(1 for k in kws if k in tokens or (" " in k and k in low))
                  for c, kws in CATEGORY_KEYWORDS.items()}
        category = max(scores, key=scores.get) if max(scores.values()) > 0 else "other"

        if any(w in low for w in URGENT_WORDS):
            priority = "urgent"
        elif any(w in low for w in HIGH_WORDS):
            priority = "high"
        elif any(w in low for w in LOW_WORDS):
            priority = "low"
        else:
            priority = "medium"

        neg = sum(w in low for w in NEGATIVE_WORDS)
        pos = sum(w in low for w in POSITIVE_WORDS)
        sentiment = "negative" if neg > pos else "positive" if pos > neg else "neutral"

        body = ticket.split("\n\n", 1)[-1]
        first_sentence = re.split(r"(?<=[.!?])\s+", body.strip())[0]
        summary = " ".join(first_sentence.split()[:25])
        return TicketEnrichment(
            category=category,
            priority=priority,
            sentiment=sentiment,
            summary=summary,
            error_codes=sorted(set(re.findall(r"\bE\d{4}\b", ticket))),
            churn_risk=any(w in low for w in CHURN_WORDS),
        )

    @staticmethod
    def _route(prompt: str) -> RouteDecision:
        q = _tag(prompt, "question").lower()
        hit = next((w for w in ANALYTICS_WORDS if w in q), None)
        if hit:
            return RouteDecision(route="analytics", reason=f"aggregate keyword '{hit.strip()}'")
        return RouteDecision(route="docs", reason="product / how-to question")

    @staticmethod
    def _sql(prompt: str) -> SQLQuery:
        q = _tag(prompt, "question").lower()
        dims = {
            "category": "category", "channel": "channel", "plan": "plan",
            "priority": "priority_llm", "sentiment": "sentiment", "status": "status",
        }
        dim = next((col for word, col in dims.items() if word in q), None)
        if any(w in q for w in ("month", "trend", "over time")):
            dim = "date_trunc('month', created_at)"

        if "resolution" in q:
            metric, label = "ROUND(AVG(resolution_hours), 2)", "avg_resolution_hours"
        elif "csat" in q or "satisfaction" in q:
            metric, label = "ROUND(AVG(csat), 2)", "avg_csat"
        elif "churn" in q:
            metric, label = "COUNT(*) FILTER (WHERE churn_risk)", "churn_risk_tickets"
        else:
            metric, label = "COUNT(*)", "tickets"

        filters = []
        for word, cond in [("urgent", "priority_llm = 'urgent'"),
                           ("negative", "sentiment = 'negative'"),
                           ("open", "status = 'open'"),
                           ("business", "plan = 'business'")]:
            if re.search(rf"\b{word}\b", q) and not (dim and word in dim):
                filters.append(cond)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""

        if dim:
            alias = "month" if "date_trunc" in dim else dim
            order = "1" if alias == "month" else "2 DESC"
            sql = (f"SELECT {dim} AS {alias}, {metric} AS {label} FROM fct_tickets{where} "
                   f"GROUP BY 1 ORDER BY {order} LIMIT 50")
        else:
            sql = f"SELECT {metric} AS {label} FROM fct_tickets{where}"
        return SQLQuery(sql=sql, explanation=f"Computes {label} from fct_tickets.")

    @staticmethod
    def _judge(prompt: str) -> JudgeVerdict:
        answer, context = _tag(prompt, "answer"), _tag(prompt, "context")
        reference = _tag(prompt, "reference")
        clean = re.sub(r"\[\d+\]", "", answer)

        def scale(x: float) -> int:
            return max(1, min(5, round(1 + 4 * x)))

        if NO_INFO in answer:
            return JudgeVerdict(faithfulness=5, correctness=1, reasoning="Abstained.")
        return JudgeVerdict(
            faithfulness=scale(_overlap(clean, context)),
            correctness=scale(_overlap(reference, clean)),
            reasoning="Heuristic token-overlap judgement (mock).",
        )

    @staticmethod
    def _rewrite(prompt: str) -> QueryRewrite:
        q = _tag(prompt, "question")
        keywords = " ".join(tokenize(q))
        return QueryRewrite(search_queries=[q, keywords] if keywords and keywords != q else [q])

    @staticmethod
    def _rerank(prompt: str) -> RerankResult:
        q = _tag(prompt, "question")
        scores = [PassageScore(index=i, relevance=min(3, int(_overlap(q, body) * 6)))
                  for i, body in _passages(prompt)]
        return RerankResult(scores=scores)

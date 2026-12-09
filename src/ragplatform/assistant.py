"""Semantic router + assistant facade.

One entry point for users: the LLM classifies each question (structured output) and routes
it to the right engine:

* ``docs``      -> RAG over documentation and past cases (unstructured data)
* ``analytics`` -> text-to-SQL over the warehouse (structured data)

Routing is a code-controlled workflow, not an autonomous agent: the model makes one bounded
decision and deterministic code does the rest, which keeps latency, cost and failure modes
predictable.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ragplatform.analytics.text_to_sql import TextToSQL
from ragplatform.config import Settings
from ragplatform.llm import BaseLLM, LLMError, get_llm
from ragplatform.llm import prompts as P
from ragplatform.llm.schemas import RouteDecision
from ragplatform.retrieval.rag import RAGPipeline

log = logging.getLogger(__name__)


class Assistant:
    def __init__(self, settings: Settings, llm: BaseLLM | None = None,
                 rag: RAGPipeline | None = None, sql: TextToSQL | None = None):
        self.settings = settings
        self.llm = llm or get_llm(settings)
        self._rag = rag
        self._sql = sql

    @property
    def rag(self) -> RAGPipeline:
        if self._rag is None:
            self._rag = RAGPipeline.from_settings(self.settings, self.llm)
        return self._rag

    @property
    def sql(self) -> TextToSQL:
        if self._sql is None:
            self._sql = TextToSQL(self.settings, self.llm)
        return self._sql

    def route(self, question: str) -> RouteDecision:
        try:
            return self.llm.structured(system=P.ROUTER_SYSTEM, prompt=P.router_prompt(question),
                                       schema=RouteDecision, task="routing", effort="low")
        except LLMError:
            log.warning("routing failed, defaulting to docs", exc_info=True)
            return RouteDecision(route="docs", reason="router unavailable; default route")

    def ask(self, question: str, route: str | None = None, **rag_options: Any) -> dict[str, Any]:
        start = time.perf_counter()
        decision = (RouteDecision(route=route, reason="forced by caller") if route
                    else self.route(question))
        if decision.route == "analytics":
            payload = self.sql.run(question).to_dict()
            answer = payload.get("summary") or payload.get("error") or ""
        else:
            payload = self.rag.answer(question, **rag_options).to_dict()
            answer = payload["answer"]
        return {
            "question": question,
            "route": decision.route,
            "route_reason": decision.reason,
            "answer": answer,
            "details": payload,
            "latency_ms": int((time.perf_counter() - start) * 1000),
        }

    def close(self) -> None:
        if self._rag is not None:
            self._rag.close()

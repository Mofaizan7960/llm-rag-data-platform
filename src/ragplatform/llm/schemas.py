"""Pydantic models used as LLM *structured outputs*.

The model's JSON is constrained to these schemas by the API (``output_config.format``) and
validated again by Pydantic, so downstream code receives typed objects instead of free text
it would have to parse. This is what makes an LLM safe to use as an ETL transformation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["billing", "sync", "sharing", "security", "api", "account", "mobile", "other"]
CATEGORIES: tuple[str, ...] = Category.__args__  # type: ignore[attr-defined]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TicketEnrichment(_Strict):
    category: Category = Field(description="Primary product area of the issue.")
    priority: Literal["low", "medium", "high", "urgent"] = Field(
        description="Business priority using the rubric in the instructions."
    )
    sentiment: Literal["negative", "neutral", "positive"]
    summary: str = Field(description="One sentence (max 25 words) describing the issue. No PII.")
    error_codes: list[str] = Field(description="AcmeCloud error codes mentioned, e.g. E2002.")
    churn_risk: bool = Field(description="True if the customer signals they may cancel or leave.")


class RouteDecision(_Strict):
    route: Literal["docs", "analytics"] = Field(
        description="docs = product/how-to/policy question; analytics = aggregate question "
        "about support ticket data."
    )
    reason: str = Field(description="Short justification.")


class QueryRewrite(_Strict):
    search_queries: list[str] = Field(
        description="1-3 standalone keyword-rich search queries for the knowledge base."
    )


class PassageScore(_Strict):
    index: int = Field(description="Passage index as given in the input.")
    relevance: int = Field(description="0 = irrelevant, 1 = related, 2 = partially answers, "
                           "3 = directly answers the question.")


class RerankResult(_Strict):
    scores: list[PassageScore]


class SQLQuery(_Strict):
    sql: str = Field(description="A single read-only DuckDB SELECT statement.")
    explanation: str = Field(description="One sentence explaining what the query computes.")


class JudgeVerdict(_Strict):
    faithfulness: int = Field(description="1-5: is every claim in the answer supported by the "
                              "context? 5 = fully supported, 1 = mostly unsupported.")
    correctness: int = Field(description="1-5: does the answer agree with the reference "
                             "answer? 5 = same facts, 1 = contradicts or misses them.")
    reasoning: str = Field(description="Brief justification for both scores.")

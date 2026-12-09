"""LLM abstraction with a Claude implementation and LLMOps telemetry.

``BaseLLM`` exposes two operations used throughout the platform:

* ``generate``   - free-text generation (RAG answers, SQL result summaries)
* ``structured`` - schema-constrained JSON parsed into a Pydantic model (classification,
                   routing, text-to-SQL, LLM-as-judge)

Every call is logged to ``data/logs/llm_calls.jsonl`` with task name, model, token usage,
latency and estimated cost. The warehouse exposes this as ``ops_llm_calls`` so token spend
can be analysed with SQL like any other dataset.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ragplatform.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per million tokens (input, output). Cache reads bill at 0.1x input, writes at 1.25x.
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    """The LLM call failed (network, API error, truncated or unparseable output)."""


class LLMRefusalError(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


@dataclass
class LLMCall:
    ts: str
    task: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    latency_ms: int
    cost_usd: float
    status: str
    stop_reason: str | None = None


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
                  cache_write: int = 0) -> float:
    price_in, price_out = PRICING.get(model, (0.0, 0.0))
    cost = (
        input_tokens * price_in
        + output_tokens * price_out
        + cache_read * price_in * 0.1
        + cache_write * price_in * 1.25
    ) / 1_000_000
    return round(cost, 6)


class BaseLLM(ABC):
    provider: str = "base"

    def __init__(self, model: str, usage_log: Path | None = None):
        self.model = model
        self.usage_log = usage_log

    @abstractmethod
    def generate(self, *, system: str, prompt: str, task: str, max_tokens: int = 16000,
                 effort: str | None = None) -> str: ...

    @abstractmethod
    def structured(self, *, system: str, prompt: str, schema: type[T], task: str,
                   max_tokens: int = 16000, effort: str | None = None) -> T: ...

    def _log_call(self, call: LLMCall) -> None:
        if self.usage_log is not None:
            append_jsonl(self.usage_log, asdict(call))


class ClaudeLLM(BaseLLM):
    """Claude via the official Anthropic Python SDK.

    * Structured outputs through ``client.beta.messages.parse(output_format=PydanticModel)``.
    * ``output_config.effort`` trades depth of reasoning for cost/latency per task.
    * The stable system prompt is marked with ``cache_control`` so repeated calls (e.g. bulk
      ticket enrichment) can reuse the cached prefix once it exceeds the minimum size.
    * Server-side ``fallbacks="default"``: if the model declines a request for policy
      reasons the API retries it on a fallback model inside the same call.
    * Retries/backoff for 429/5xx are handled by the SDK (``max_retries``).
    """

    provider = "anthropic"

    def __init__(self, model: str, usage_log: Path | None = None, use_fallbacks: bool = True,
                 max_retries: int = 3):
        super().__init__(model, usage_log)
        import anthropic  # imported lazily so mock mode needs no credentials

        self._anthropic = anthropic
        # Credentials: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
        self._client = anthropic.Anthropic(max_retries=max_retries)
        self.use_fallbacks = use_fallbacks

    def _request_kwargs(self, system: str, prompt: str, max_tokens: int,
                        effort: str | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
        }
        if effort:
            kwargs["output_config"] = {"effort": effort}
        if self.use_fallbacks:
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _call(self, task: str, fn, **kwargs):
        anthropic = self._anthropic
        start = time.perf_counter()
        try:
            response = fn(**kwargs)
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic authentication failed - set ANTHROPIC_API_KEY or run "
                           "`ant auth login`, or use LLM_PROVIDER=mock") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limited by the Anthropic API after retries") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not connect to the Anthropic API") from e

        usage = response.usage
        call = LLMCall(
            ts=utc_now_iso(),
            task=task,
            provider=self.provider,
            model=response.model,  # may differ from self.model if a fallback model served it
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            latency_ms=int((time.perf_counter() - start) * 1000),
            cost_usd=0.0,
            status="ok",
            stop_reason=response.stop_reason,
        )
        call.cost_usd = estimate_cost(call.model, call.input_tokens, call.output_tokens,
                                      call.cache_read_tokens, call.cache_write_tokens)

        if response.stop_reason == "refusal":
            call.status = "refusal"
            self._log_call(call)
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMRefusalError(f"Model declined the request (category={category})")
        if response.stop_reason == "max_tokens":
            call.status = "truncated"
            self._log_call(call)
            raise LLMError("Response truncated at max_tokens")
        self._log_call(call)
        return response

    def generate(self, *, system: str, prompt: str, task: str, max_tokens: int = 16000,
                 effort: str | None = None) -> str:
        response = self._call(task, self._client.beta.messages.create,
                              **self._request_kwargs(system, prompt, max_tokens, effort))
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def structured(self, *, system: str, prompt: str, schema: type[T], task: str,
                   max_tokens: int = 16000, effort: str | None = None) -> T:
        response = self._call(task, self._client.beta.messages.parse, output_format=schema,
                              **self._request_kwargs(system, prompt, max_tokens, effort))
        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"No structured output returned for task={task}")
        return parsed

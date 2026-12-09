from types import SimpleNamespace

import pytest

from ragplatform.llm import prompts as P
from ragplatform.llm.client import ClaudeLLM, LLMError, LLMRefusalError, estimate_cost
from ragplatform.llm.mock import MockLLM
from ragplatform.llm.schemas import RouteDecision, TicketEnrichment


def test_mock_enrichment_returns_valid_schema():
    llm = MockLLM()
    out = llm.structured(
        system=P.ENRICHMENT_SYSTEM,
        prompt=P.enrichment_prompt("Desktop client shows error E2002",
                                   "The desktop app shows E2002 and nothing is syncing. "
                                   "Unacceptable, I'm switching to another provider and "
                                   "cancelling.", "email", "pro"),
        schema=TicketEnrichment, task="ticket_enrichment")
    assert isinstance(out, TicketEnrichment)
    assert out.category == "sync"
    assert out.error_codes == ["E2002"]
    assert out.sentiment == "negative" and out.churn_risk
    assert out.priority == "urgent"


@pytest.mark.parametrize("question,route", [
    ("How many urgent tickets were opened per month?", "analytics"),
    ("Average CSAT by plan", "analytics"),
    ("How do I get a refund?", "docs"),
    ("What does error E2002 mean?", "docs"),
])
def test_mock_router(question, route):
    out = MockLLM().structured(system=P.ROUTER_SYSTEM, prompt=P.router_prompt(question),
                               schema=RouteDecision, task="routing")
    assert out.route == route


def test_cost_estimate():
    # 1M input + 1M output tokens on Opus 5.5 = $4 + $20
    assert estimate_cost("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert estimate_cost("unknown-model", 1000, 1000) == 0.0


class _FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response

    parse = create


def _claude_with(response, tmp_path) -> tuple[ClaudeLLM, _FakeMessages]:
    llm = ClaudeLLM.__new__(ClaudeLLM)  # skip real client construction
    import anthropic

    llm.model, llm.usage_log, llm.use_fallbacks = "claude-opus-5-5", tmp_path / "u.jsonl", True
    llm._anthropic = anthropic
    fake = _FakeMessages(response)
    llm._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return llm, fake


def _response(stop_reason="end_turn", text="hello", parsed=None):
    usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(
        model="claude-opus-5-5", stop_reason=stop_reason, stop_details=None, usage=usage,
        content=[SimpleNamespace(type="thinking", thinking=""),
                 SimpleNamespace(type="text", text=text)],
        parsed_output=parsed)


def test_claude_request_shape_and_usage_logging(tmp_path):
    llm, fake = _claude_with(_response(text=" Answer [1] "), tmp_path)
    assert llm.generate(system="sys", prompt="q", task="rag_answer", effort="low") == "Answer [1]"
    kw = fake.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"] == {"effort": "low"}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in kw  # adaptive thinking is the default on this model
    log = (tmp_path / "u.jsonl").read_text()
    assert '"task": "rag_answer"' in log and '"input_tokens": 100' in log


def test_claude_structured_and_stop_reasons(tmp_path):
    parsed = RouteDecision(route="docs", reason="how-to")
    llm, fake = _claude_with(_response(parsed=parsed), tmp_path)
    assert llm.structured(system="s", prompt="p", schema=RouteDecision, task="routing") is parsed
    assert fake.kwargs["output_format"] is RouteDecision

    llm, _ = _claude_with(_response(stop_reason="refusal"), tmp_path)
    with pytest.raises(LLMRefusalError):
        llm.generate(system="s", prompt="p", task="t")
    llm, _ = _claude_with(_response(stop_reason="max_tokens"), tmp_path)
    with pytest.raises(LLMError):
        llm.generate(system="s", prompt="p", task="t")

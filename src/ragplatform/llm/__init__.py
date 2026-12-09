"""LLM providers. Use :func:`get_llm` to obtain the configured implementation."""

from __future__ import annotations

import logging
import os

from ragplatform.config import Settings, get_settings
from ragplatform.llm.client import BaseLLM, ClaudeLLM, LLMError, LLMRefusalError

log = logging.getLogger(__name__)

__all__ = ["BaseLLM", "ClaudeLLM", "LLMError", "LLMRefusalError", "get_llm"]


def get_llm(settings: Settings | None = None) -> BaseLLM:
    settings = settings or get_settings()
    provider = settings.llm_provider
    if provider == "auto":
        has_creds = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
        provider = "anthropic" if has_creds else "mock"
        if provider == "mock":
            log.warning("No Anthropic credentials found: using the offline MockLLM. "
                        "Set ANTHROPIC_API_KEY (or LLM_PROVIDER=anthropic after "
                        "`ant auth login`) to use Claude.")
    if provider == "anthropic":
        return ClaudeLLM(
            model=settings.llm_model,
            usage_log=settings.llm_usage_log,
            use_fallbacks=settings.llm_use_fallbacks,
            max_retries=settings.llm_max_retries,
        )
    from ragplatform.llm.mock import MockLLM

    return MockLLM(usage_log=settings.llm_usage_log)

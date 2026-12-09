"""Centralised, environment-driven configuration (12-factor style).

Every setting can be overridden with an environment variable of the same name
(case-insensitive), e.g. ``LLM_PROVIDER=mock`` or ``QDRANT_URL=http://qdrant:6333``.
A local ``.env`` file is also read if present.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---- storage -------------------------------------------------------------------------
    data_dir: Path = Path("data")
    docs_source_dir: Path = Path("sample_data/docs")
    eval_set_path: Path = Path("sample_data/eval/golden_qa.jsonl")

    # ---- LLM -----------------------------------------------------------------------------
    # "auto" uses Claude when ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN is set, otherwise the
    # offline heuristic mock (so the whole platform runs without credentials, e.g. in CI).
    llm_provider: Literal["auto", "anthropic", "mock"] = "auto"
    llm_model: str = "claude-opus-5-5"
    llm_enrichment_effort: Effort = "low"  # bulk classification: cheap and fast
    llm_answer_effort: Effort = "medium"  # user-facing answers
    llm_max_concurrency: int = 4
    llm_use_fallbacks: bool = True  # server-side fallback model if a request is declined
    llm_max_retries: int = 3

    # ---- embeddings ----------------------------------------------------------------------
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # used by the hashing embedder

    # ---- vector store --------------------------------------------------------------------
    qdrant_url: str | None = None  # e.g. http://localhost:6333 (server mode)
    qdrant_path: str | None = None  # local embedded mode; defaults to <data_dir>/qdrant
    qdrant_collection: str = "knowledge_base"

    # ---- chunking & retrieval ------------------------------------------------------------
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120
    rag_top_k: int = 5
    rag_candidate_k: int = 20
    rag_rrf_k: int = 60
    rag_max_case_chunks: int = 2  # cap on "past case" chunks in the final context
    rag_query_rewrite: bool = False
    rag_rerank: bool = False

    # ---- serving -------------------------------------------------------------------------
    api_url: str = "http://localhost:8000"

    # ---- derived paths -------------------------------------------------------------------
    @property
    def landing_dir(self) -> Path:
        return self.data_dir / "landing"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "_state"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def quality_dir(self) -> Path:
        return self.data_dir / "quality"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse.duckdb"

    @property
    def llm_usage_log(self) -> Path:
        return self.logs_dir / "llm_calls.jsonl"

    @property
    def pipeline_runs_log(self) -> Path:
        return self.logs_dir / "pipeline_runs.jsonl"

    @property
    def resolved_qdrant_path(self) -> str:
        return self.qdrant_path or str(self.data_dir / "qdrant")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

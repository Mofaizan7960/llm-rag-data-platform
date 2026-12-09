from __future__ import annotations

from pathlib import Path

import pytest

from ragplatform.config import Settings, get_settings

ROOT = Path(__file__).resolve().parents[1]


def make_settings(data_dir: Path, **overrides) -> Settings:
    return Settings(
        data_dir=data_dir,
        docs_source_dir=ROOT / "sample_data" / "docs",
        eval_set_path=ROOT / "sample_data" / "eval" / "golden_qa.jsonl",
        llm_provider="mock",
        embedding_provider="hash",
        qdrant_url=None,
        qdrant_path=None,
        **overrides,
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path / "data")


@pytest.fixture(scope="session")
def built_platform(tmp_path_factory) -> Settings:
    """Generate data and run the full pipeline once (offline: mock LLM + hashing embedder)."""
    from ragplatform.ingestion.generator import generate_tickets
    from ragplatform.pipeline import run_pipeline

    s = make_settings(tmp_path_factory.mktemp("platform") / "data")
    generate_tickets(s, n_tickets=120, n_batches=3, seed=7)
    run = run_pipeline(s)
    assert run.status == "success"
    return s


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

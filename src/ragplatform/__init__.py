"""LLM + RAG data platform.

Layers (see docs/ARCHITECTURE.md):
  ingestion  -> bronze (raw, append-only)
  processing -> silver (clean, deduplicated, PII-redacted) + data quality gates
  enrichment -> gold (LLM structured outputs) + knowledge-base chunks
  retrieval  -> embeddings, vector store, BM25, hybrid search, RAG
  analytics  -> DuckDB warehouse + text-to-SQL
  serving    -> FastAPI + Streamlit
"""

__version__ = "1.0.0"

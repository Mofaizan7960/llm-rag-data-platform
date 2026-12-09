"""Build the knowledge base: chunk documents + resolved cases, embed, load the vector store."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from ragplatform.config import Settings
from ragplatform.processing.chunking import case_chunk, chunk_markdown
from ragplatform.retrieval.embeddings import Embedder, get_embedder
from ragplatform.retrieval.vector_store import QdrantVectorStore

log = logging.getLogger(__name__)

KB_CHUNKS_FILE = "kb_chunks.parquet"


@dataclass
class ChunkResult:
    doc_chunks: int
    case_chunks: int
    output_path: str


@dataclass
class IndexResult:
    vectors: int
    embedding_model: str
    collection: str


def build_chunks(settings: Settings) -> ChunkResult:
    docs = pd.read_parquet(settings.silver_dir / "docs.parquet")
    chunks = []
    for row in docs.itertuples(index=False):
        chunks.extend(chunk_markdown(row.doc_id, row.title, row.content,
                                     size=settings.chunk_size, overlap=settings.chunk_overlap))
    n_docs = len(chunks)

    # Resolved tickets with a good enrichment become "past case" knowledge entries.
    enriched_path = settings.gold_dir / "tickets_enriched.parquet"
    if enriched_path.exists():
        t = pd.read_parquet(enriched_path)
        cases = t[
            t["status"].isin(["resolved", "closed"])
            & (t["enrichment_status"] == "ok")
            & t["resolution_note_redacted"].notna()
            & t["summary"].notna()
        ]
        for row in cases.itertuples(index=False):
            chunks.append(case_chunk(row.ticket_id, row.subject_redacted, row.category,
                                     row.summary, row.resolution_note_redacted))

    df = pd.DataFrame([c.to_dict() for c in chunks])
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    out = settings.gold_dir / KB_CHUNKS_FILE
    df.to_parquet(out, index=False)
    log.info("gold/kb_chunks: %d doc chunks + %d case chunks", n_docs, len(chunks) - n_docs)
    return ChunkResult(n_docs, len(chunks) - n_docs, str(out))


def load_chunks(settings: Settings) -> list[dict]:
    path = settings.gold_dir / KB_CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run the pipeline first (ragp run-pipeline)")
    return pd.read_parquet(path).to_dict(orient="records")


def build_index(settings: Settings, embedder: Embedder | None = None,
                store: QdrantVectorStore | None = None, batch_size: int = 64) -> IndexResult:
    """Full rebuild of the vector collection (fine at this scale; see docs for blue/green)."""
    chunks = load_chunks(settings)
    embedder = embedder or get_embedder(settings)
    own_store = store is None
    store = store or QdrantVectorStore.from_settings(settings, embedder.dim)
    try:
        store.recreate()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = embedder.embed_documents([c["embed_text"] for c in batch])
            store.upsert(batch, vectors)
        count = store.count()
    finally:
        if own_store:
            store.close()
    log.info("vector index: %d vectors in '%s' (%s)", count, settings.qdrant_collection,
             embedder.name)
    return IndexResult(count, embedder.name, settings.qdrant_collection)

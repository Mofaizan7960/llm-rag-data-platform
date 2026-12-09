"""Qdrant vector store adapter.

Runs in two modes with the same code:
* **embedded/local** (``QDRANT_PATH`` or default ``data/qdrant``): no server, great for dev.
  Only one process can open a local store at a time.
* **server** (``QDRANT_URL=http://qdrant:6333``): the Docker Compose setup; supports
  concurrent readers (API) and writers (pipeline).

Point IDs are deterministic UUIDv5s derived from ``chunk_id`` so re-indexing is idempotent.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ragplatform.config import Settings

log = logging.getLogger(__name__)


@dataclass
class SearchHit:
    chunk_id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragplatform/{chunk_id}"))


class QdrantVectorStore:
    def __init__(self, collection: str, dim: int, url: str | None = None,
                 path: str | None = None):
        from qdrant_client import QdrantClient

        if url:
            self.client = QdrantClient(url=url)
        elif path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=path)
        self.collection = collection
        self.dim = dim

    @classmethod
    def from_settings(cls, settings: Settings, dim: int) -> QdrantVectorStore:
        return cls(settings.qdrant_collection, dim, url=settings.qdrant_url,
                   path=None if settings.qdrant_url else settings.resolved_qdrant_path)

    def recreate(self) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )

    def upsert(self, payloads: list[dict[str, Any]], vectors: np.ndarray,
               batch_size: int = 256) -> int:
        from qdrant_client import models

        if len(payloads) != len(vectors):
            raise ValueError("payloads and vectors must have the same length")
        for start in range(0, len(payloads), batch_size):
            points = [
                models.PointStruct(id=point_id(p["chunk_id"]), vector=v.tolist(), payload=p)
                for p, v in zip(payloads[start:start + batch_size],
                                vectors[start:start + batch_size], strict=True)
            ]
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(payloads)

    def search(self, vector: np.ndarray, limit: int = 10,
               source_type: str | None = None) -> list[SearchHit]:
        from qdrant_client import models

        query_filter = None
        if source_type:
            query_filter = models.Filter(must=[models.FieldCondition(
                key="source_type", match=models.MatchValue(value=source_type))])
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
        )
        return [SearchHit(chunk_id=p.payload["chunk_id"], score=float(p.score),
                          payload=dict(p.payload)) for p in response.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # pragma: no cover - best effort
            log.debug("error closing qdrant client", exc_info=True)

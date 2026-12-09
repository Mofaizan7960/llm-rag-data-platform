"""Embedding models.

* ``FastEmbedEmbedder`` - ``BAAI/bge-small-en-v1.5`` (384-d) running locally on CPU through
  ONNX Runtime (no GPU, no PyTorch, no API key). bge models use an instruction prefix for
  queries, which ``query_embed`` adds automatically - asymmetric query/passage encoding.
* ``HashingEmbedder`` - deterministic feature-hashing of unigrams + bigrams. No download,
  used for tests/CI and as an offline fallback. It captures lexical overlap only.

Both return L2-normalised float32 vectors, so cosine similarity == dot product.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Protocol

import numpy as np

from ragplatform.config import Settings
from ragplatform.retrieval.text import tokenize

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return np.sign(vec) * np.log1p(np.abs(vec))  # sublinear term frequency

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vector(text)[None, :])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        log.info("Loading embedding model %s (first run downloads it)...", model_name)
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.name = model_name
        self.dim = len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.array(list(self._model.passage_embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)
        return _normalise(vec[None, :])[0]


def get_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashingEmbedder(settings.embedding_dim)
    return FastEmbedEmbedder(settings.embedding_model, cache_dir=str(settings.models_dir))

"""Local embedding and reranking models (no API cost), plus deterministic test doubles."""
from __future__ import annotations

import hashlib
import re
import threading
from typing import Protocol

import numpy as np

from . import config


class Embedder(Protocol):
    def embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


RERANK_BATCH = 8


class FastEmbedEmbedder:
    def __init__(self, model: str = config.EMBED_MODEL):
        from fastembed import TextEmbedding  # heavy import, only when used

        self._model = TextEmbedding(model_name=model)
        # ONNX inference is CPU-bound: one call at a time keeps memory flat when evaluation threads share the model.
        self._lock = threading.Lock()

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return _unit(np.array(list(self._model.embed(texts, batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            return _unit(np.array(list(self._model.query_embed(text)))[0])


class FastEmbedReranker:
    def __init__(self, model: str = config.RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model)
        self._lock = threading.Lock()

    def score(self, query: str, texts: list[str]) -> list[float]:
        # Small batches bound the ONNX memory arena (40 long passages in one batch grew it by gigabytes).
        with self._lock:
            return [float(s) for s in self._model.rerank(query, texts, batch_size=RERANK_BATCH)]


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for tests (no model download)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return _unit(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return _unit(self._vec(text))


class OverlapReranker:
    """Test double: scores by query-token overlap."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [float(len(q & set(re.findall(r"[a-z0-9]+", t.lower())))) for t in texts]

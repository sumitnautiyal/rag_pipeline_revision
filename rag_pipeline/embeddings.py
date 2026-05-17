"""Embedding providers behind a single interface.

Three implementations:

- :class:`LocalEmbedder` -- sentence-transformers, the default. Downloads
  weights once to ``~/.cache`` and then runs fully offline.
- :class:`OpenAIEmbedder` -- optional; requires ``OPENAI_API_KEY``.
- :class:`HashingEmbedder` -- deterministic feature hashing with no downloads.
  Semantically meaningless, but stable: it lets the test suite and CI exercise
  the whole pipeline (stores, retrieval, API) without pulling any model
  weights. Cosine similarity over hashed bags of words behaves like a soft
  Jaccard overlap, which is enough to test ranking mechanics.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from .config import Settings

_TOKEN = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    """Anything that can turn text into fixed-size unit vectors."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of documents; shape ``(len(texts), dim)``, rows unit-length."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query; shape ``(dim,)``, unit-length."""
        ...


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows so dot product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class LocalEmbedder:
    """Sentence-transformers embedder (default, local, no API key)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import: lazy

        self._model = SentenceTransformer(model_name)

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        return self._model.get_sentence_embedding_dimension() or 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(
            self._model.encode([text], normalize_embeddings=True)[0], dtype=np.float32
        )


class OpenAIEmbedder:
    """OpenAI embeddings (optional). Batches to respect request size limits."""

    _BATCH = 128

    def __init__(self, model: str, api_key: str | None = None) -> None:
        from openai import OpenAI  # optional dependency: lazy import

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._dim = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}.get(
            model, 1536
        )

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self._BATCH):
            batch = texts[start : start + self._BATCH]
            response = self._client.embeddings.create(model=self._model, input=batch)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return _normalize_rows(np.asarray(rows, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """Deterministic feature-hashing embedder for tests and CI (no downloads)."""

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dim, dtype=np.float32)
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()  # noqa: S324
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize_rows(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize_rows(self._vector(text))


def get_embedder(settings: Settings) -> Embedder:
    """Build the configured embedder.

    Raises:
        ValueError: If the configured provider is unknown.
    """
    if settings.embedding_provider == "local":
        return LocalEmbedder(settings.local_embedding_model)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.openai_embedding_model)
    raise ValueError(f"unknown embedding provider: {settings.embedding_provider!r}")

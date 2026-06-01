"""Top-k retrieval: embed the question, search the store, keep the best chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder
from .stores import Chunk, VectorStore


@dataclass(frozen=True)
class ScoredChunk:
    """A retrieved chunk with its cosine similarity to the query."""

    chunk: Chunk
    score: float


class Retriever:
    """Retrieve the ``k`` most similar chunks for a question."""

    def __init__(self, store: VectorStore, embedder: Embedder, default_k: int = 4) -> None:
        self._store = store
        self._embedder = embedder
        self._default_k = default_k

    def retrieve(self, question: str, k: int | None = None) -> list[ScoredChunk]:
        """Return up to ``k`` chunks ranked by similarity (best first).

        Args:
            question: The user's question, embedded with the query embedder.
            k: Override for the default top-k; clipped to the index size.

        Returns:
            Scored chunks, descending by cosine similarity.
        """
        k = k or self._default_k
        query_vector: np.ndarray = self._embedder.embed_query(question)
        hits = self._store.search(query_vector, k)
        return [ScoredChunk(chunk=chunk, score=score) for chunk, score in hits]

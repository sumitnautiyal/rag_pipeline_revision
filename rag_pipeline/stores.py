"""Vector stores behind a single interface.

- :class:`FaissStore` -- the default. An ``IndexFlatIP`` over L2-normalised
  vectors (dot product == cosine similarity) persisted to two files:
  ``index.faiss`` plus ``chunks.json`` for the metadata sidecar. Flat (brute
  force) search is exact and, for corpora of tens of thousands of chunks,
  faster than an ANN index would be at recall 1.0 -- the classic "don't
  premature-optimise your vector search" tradeoff.
- :class:`PgVectorStore` -- optional Postgres backend using ``pgvector`` with
  an HNSW index, for the "LangChain + pgvector + OpenAI" production story.
  The database *is* the persistence layer, so :meth:`save`/:meth:`load` are
  no-ops by design.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of text with provenance for citations."""

    text: str
    source: str
    page: int
    chunk_index: int
    doc_name: str = ""

    def citation(self) -> str:
        """Human-readable citation label, e.g. ``report.pdf (p. 3)``."""
        return f"{self.doc_name or self.source} (p. {self.page})"


class VectorStore(Protocol):
    """What retrieval needs from a vector store."""

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...
    def clear(self) -> None: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...
    @property
    def count(self) -> int: ...


def _as_unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Return a float32, C-contiguous, L2-normalised copy of ``vectors``."""
    matrix = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class FaissStore:
    """Exact cosine-similarity store backed by a FAISS flat index + JSON sidecar."""

    INDEX_FILENAME = "index.faiss"
    CHUNKS_FILENAME = "chunks.json"

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError(f"embedding dimension must be positive, got {dim}")
        self._index = faiss.IndexFlatIP(dim)
        self._chunks: list[Chunk] = []

    @property
    def count(self) -> int:
        """Number of indexed chunks."""
        return self._index.ntotal

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        if chunks:
            self._index.add(_as_unit_rows(vectors))
            self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        k = min(k, self.count)
        if k == 0:
            return []
        scores, ids = self._index.search(_as_unit_rows(query_vector.reshape(1, -1)), k)
        return [
            (self._chunks[i], float(score))
            for score, i in zip(scores[0], ids[0], strict=False)
            if i != -1
        ]

    def clear(self) -> None:
        dim = self._index.d
        self._index = faiss.IndexFlatIP(dim)
        self._chunks = []

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / self.INDEX_FILENAME))
        (directory / self.CHUNKS_FILENAME).write_text(json.dumps([asdict(c) for c in self._chunks]))
        logger.info("saved faiss index (%d chunks) to %s", self.count, directory)

    def load(self, directory: Path) -> None:
        index_path = directory / self.INDEX_FILENAME
        chunks_path = directory / self.CHUNKS_FILENAME
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"no persisted index in {directory} -- run `python -m rag_pipeline ingest` first"
            )
        self._index = faiss.read_index(str(index_path))
        self._chunks = [Chunk(**row) for row in json.loads(chunks_path.read_text())]


class PgVectorStore:
    """Optional Postgres + pgvector backend. Selected with ``RAG_STORE=pgvector``.

    HNSW gives approximate-nearest-neighbour lookup whose recall/speed can be
    tuned (``m``, ``ef_construction``); the values below are sensible defaults
    for corpora up to low millions of rows.
    """

    def __init__(self, dsn: str, dim: int, table: str = "chunks") -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._conn = psycopg.connect(dsn, autocommit=True)
        self._dim = dim
        self._table = table
        # The extension must exist before the vector type adapter can register.
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self._table} (
                id bigserial PRIMARY KEY,
                source text NOT NULL,
                page int NOT NULL,
                chunk_index int NOT NULL,
                doc_name text NOT NULL DEFAULT '',
                text text NOT NULL,
                embedding vector({self._dim})
            )
            """
        )
        self._conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS {self._table}_hnsw
            ON {self._table} USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            """
        )

    @property
    def count(self) -> int:
        row = self._conn.execute(f"SELECT count(*) FROM {self._table}").fetchone()
        return int(row[0])

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        rows = [
            (
                c.source,
                c.page,
                c.chunk_index,
                c.doc_name,
                c.text,
                vec / (np.linalg.norm(vec) or 1.0),
            )
            for c, vec in zip(chunks, np.asarray(vectors, dtype=np.float32), strict=True)
        ]
        with self._conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self._table} (source, page, chunk_index, doc_name, text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                rows,
            )

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        query = np.asarray(query_vector, dtype=np.float32).ravel()
        query = query / (np.linalg.norm(query) or 1.0)
        rows = self._conn.execute(
            f"""
            SELECT source, page, chunk_index, doc_name, text,
                   1 - (embedding <=> %s::vector) AS score
            FROM {self._table}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query, query, k),
        ).fetchall()
        return [
            (
                Chunk(
                    text=text, source=source, page=page, chunk_index=chunk_index, doc_name=doc_name
                ),
                float(score),
            )
            for source, page, chunk_index, doc_name, text, score in rows
        ]

    def clear(self) -> None:
        self._conn.execute(f"TRUNCATE {self._table} RESTART IDENTITY")

    # The database is the persistence layer; save/load are intentional no-ops.
    def save(self, directory: Path) -> None:  # noqa: ARG002
        """No-op: data is already durable in Postgres."""

    def load(self, directory: Path) -> None:  # noqa: ARG002
        """No-op: connectivity is established in the constructor."""


def get_store(settings: Settings, dim: int) -> VectorStore:
    """Build the configured vector store.

    Raises:
        ValueError: If the configured backend is unknown.
    """
    if settings.store_backend == "faiss":
        return FaissStore(dim)
    if settings.store_backend == "pgvector":
        return PgVectorStore(settings.pg_dsn, dim)
    raise ValueError(f"unknown store backend: {settings.store_backend!r}")

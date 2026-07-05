"""Pipeline glue: wire providers together and expose ingest + query."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .config import Settings
from .embeddings import Embedder, get_embedder
from .generation import Generator, get_generator
from .ingestion.chunking import Chunker
from .ingestion.loaders import load_documents
from .retrieval import Retriever, ScoredChunk
from .stores import Chunk, VectorStore, get_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    """Summary of one ingestion run."""

    pages: int
    chunks: int
    elapsed_ms: int


@dataclass(frozen=True)
class SourceRef:
    """Citation returned to the user/API client."""

    source: str
    page: int
    score: float
    excerpt: str


@dataclass(frozen=True)
class QueryResult:
    """Full answer payload."""

    question: str
    answer: str
    sources: list[SourceRef]
    elapsed_ms: int


class RagPipeline:
    """End-to-end RAG: ingestion, retrieval, and grounded generation.

    Every collaborator is injectable so tests can run the whole flow with a
    hashing embedder and a stub generator -- no model downloads, no network.

    Args:
        settings: Runtime configuration; defaults come from the environment.
        embedder: Overrides the configured embedding provider when given.
        store: Overrides the configured vector store when given.
        generator: Overrides the configured LLM when given.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.embedder = embedder or get_embedder(self.settings)
        self.store = store or get_store(self.settings, self.embedder.dim)
        self.generator = generator or get_generator(self.settings)
        self.retriever = Retriever(self.store, self.embedder, self.settings.top_k)
        self.chunker = Chunker(self.settings.chunk_size, self.settings.chunk_overlap)

    @property
    def count(self) -> int:
        """Number of chunks currently indexed."""
        return self.store.count

    def ingest(self, data_dir=None) -> IngestResult:
        """Load, chunk, embed, and index the corpus; persists the FAISS index.

        Args:
            data_dir: Optional corpus directory override (defaults to settings).

        Returns:
            An :class:`IngestResult` with page/chunk counts and wall time.
        """
        started = time.perf_counter()
        data_dir = data_dir or self.settings.data_dir
        pages = load_documents(data_dir)

        chunks: list[Chunk] = []
        for doc in pages:
            for i, text in enumerate(self.chunker.split(doc.page_content)):
                chunks.append(
                    Chunk(
                        text=text,
                        source=str(doc.metadata["source"]),
                        page=int(doc.metadata.get("page", 1)),
                        chunk_index=i,
                        doc_name=str(doc.metadata.get("doc_name", "")),
                    )
                )
        if not chunks:
            raise ValueError(f"no ingestable text found under {data_dir}")

        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.clear()
        self.store.add(chunks, vectors)
        self.store.save(self.settings.index_dir)

        elapsed = int((time.perf_counter() - started) * 1000)
        logger.info("ingested %d pages -> %d chunks in %dms", len(pages), len(chunks), elapsed)
        return IngestResult(pages=len(pages), chunks=len(chunks), elapsed_ms=elapsed)

    def load_index(self) -> None:
        """Load a previously persisted index (FAISS backend)."""
        self.store.load(self.settings.index_dir)

    def query(self, question: str, k: int | None = None) -> QueryResult:
        """Answer a question with citations.

        Args:
            question: Free-text question.
            k: Optional top-k override for retrieval.

        Returns:
            A :class:`QueryResult` with the grounded answer and its sources.
        """
        started = time.perf_counter()
        scored: list[ScoredChunk] = self.retriever.retrieve(question, k)
        if not scored:
            return QueryResult(
                question=question,
                answer="Nothing is indexed yet -- run `python -m rag_pipeline ingest` first.",
                sources=[],
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )
        answer = self.generator.generate(question, [s.chunk for s in scored])
        return QueryResult(
            question=question,
            answer=answer,
            sources=[
                SourceRef(
                    source=s.chunk.citation(),
                    page=s.chunk.page,
                    score=round(s.score, 4),
                    excerpt=s.chunk.text[:200],
                )
                for s in scored
            ],
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

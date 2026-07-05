"""End-to-end pipeline over a tiny corpus with fakes (no model downloads)."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FakeGenerator

from rag_pipeline.config import Settings
from rag_pipeline.pipeline import RagPipeline
from rag_pipeline.stores import FaissStore


def _pipeline(tmp_path: Path, tmp_corpus: Path, embedder, store) -> RagPipeline:
    settings = Settings(
        data_dir=tmp_corpus,
        index_dir=tmp_path / "artifacts",
        chunk_size=80,
        chunk_overlap=16,
        top_k=2,
    )
    return RagPipeline(settings, embedder=embedder, store=store, generator=FakeGenerator())


def test_ingest_chunks_and_persists_index(
    tmp_path: Path, tmp_corpus: Path, embedder, store
) -> None:
    pipeline = _pipeline(tmp_path, tmp_corpus, embedder, store)
    result = pipeline.ingest()

    assert result.pages == 2
    assert result.chunks >= 2
    assert (tmp_path / "artifacts" / "index.faiss").exists()
    assert (tmp_path / "artifacts" / "chunks.json").exists()


def test_ingest_replaces_previous_index(tmp_path: Path, tmp_corpus: Path, embedder, store) -> None:
    pipeline = _pipeline(tmp_path, tmp_corpus, embedder, store)
    pipeline.ingest()
    first_count = pipeline.count
    pipeline.ingest()
    assert pipeline.count == first_count  # no duplication on re-ingest


def test_query_returns_cited_answer_and_sources(
    tmp_path: Path, tmp_corpus: Path, embedder, store
) -> None:
    pipeline = _pipeline(tmp_path, tmp_corpus, embedder, store)
    pipeline.ingest()

    result = pipeline.query("What converts zorbite into energy?")
    assert result.answer == "The answer is 42. [1]"
    assert result.sources, "expected at least one source"
    top = result.sources[0]
    assert "engines.txt" in top.source
    assert top.excerpt
    assert result.elapsed_ms >= 0


def test_query_before_ingest_returns_friendly_error(embedder, store, tmp_path: Path) -> None:
    settings = Settings(index_dir=tmp_path / "artifacts")
    pipeline = RagPipeline(settings, embedder=embedder, store=store, generator=FakeGenerator())
    result = pipeline.query("anything at all?")
    assert "ingest" in result.answer
    assert result.sources == []


def test_ingest_empty_corpus_raises(tmp_path: Path, embedder, store) -> None:
    empty = tmp_path / "data"
    empty.mkdir()
    settings = Settings(data_dir=empty, index_dir=tmp_path / "artifacts")
    pipeline = RagPipeline(settings, embedder=embedder, store=store, generator=FakeGenerator())
    with pytest.raises(ValueError, match="no ingestable text"):
        pipeline.ingest()


def test_loaded_index_answers_queries_in_a_new_process_simulation(
    tmp_path: Path, tmp_corpus: Path, embedder, store
) -> None:
    """Persist, then rebuild the pipeline from disk only and query."""
    settings = Settings(
        data_dir=tmp_corpus, index_dir=tmp_path / "artifacts", chunk_size=80, chunk_overlap=16
    )
    RagPipeline(settings, embedder=embedder, store=store, generator=FakeGenerator()).ingest()

    fresh_store = FaissStore(dim=64)
    pipeline2 = RagPipeline(
        settings, embedder=embedder, store=fresh_store, generator=FakeGenerator()
    )
    pipeline2.load_index()
    assert pipeline2.count > 0
    assert pipeline2.query("wombats?").sources

"""FAISS store: add/search semantics, persistence roundtrip, error cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag_pipeline.stores import Chunk, FaissStore


def test_add_and_search_returns_nearest_first(
    store: FaissStore, embedder, sample_chunks: list[Chunk]
) -> None:
    vectors = embedder.embed_documents([c.text for c in sample_chunks])
    store.add(sample_chunks, vectors)

    query = embedder.embed_query("What converts zorbite into energy?")
    hits = store.search(query, k=2)
    assert len(hits) == 2
    assert hits[0][0].source == "docs/engines.txt"
    assert hits[0][1] >= hits[1][1]  # descending similarity


def test_search_clips_k_to_index_size(store: FaissStore, embedder, sample_chunks) -> None:
    store.add(sample_chunks, embedder.embed_documents([c.text for c in sample_chunks]))
    assert len(store.search(embedder.embed_query("anything"), k=10)) == 3


def test_search_on_empty_store_returns_nothing(store: FaissStore, embedder) -> None:
    assert store.search(embedder.embed_query("anything"), k=3) == []


def test_add_rejects_length_mismatch(store: FaissStore, sample_chunks) -> None:
    with pytest.raises(ValueError, match="chunks but"):
        store.add(sample_chunks, np.zeros((1, 64), dtype=np.float32))


def test_save_load_roundtrip(store: FaissStore, embedder, sample_chunks, tmp_path: Path) -> None:
    vectors = embedder.embed_documents([c.text for c in sample_chunks])
    store.add(sample_chunks, vectors)
    query = embedder.embed_query("Where do wombats live?")
    before = store.search(query, k=1)

    store.save(tmp_path)
    reloaded = FaissStore(dim=64)
    reloaded.load(tmp_path)

    assert reloaded.count == store.count
    after = reloaded.search(query, k=1)
    assert after[0][0].source == before[0][0].source
    np.testing.assert_allclose(after[0][1], before[0][1], atol=1e-6)


def test_load_missing_index_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ingest"):
        FaissStore(dim=64).load(tmp_path / "absent")


def test_clear_empties_the_store(store: FaissStore, embedder, sample_chunks) -> None:
    store.add(sample_chunks, embedder.embed_documents([c.text for c in sample_chunks]))
    store.clear()
    assert store.count == 0
    assert store.search(embedder.embed_query("anything"), k=2) == []

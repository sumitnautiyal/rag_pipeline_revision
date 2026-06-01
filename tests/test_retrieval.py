"""Retriever ranking: token overlap should surface the right chunk first."""

from __future__ import annotations

from rag_pipeline.retrieval import Retriever


def test_ranks_matching_chunk_first(store, embedder, sample_chunks) -> None:
    store.add(sample_chunks, embedder.embed_documents([c.text for c in sample_chunks]))
    retriever = Retriever(store, embedder, default_k=3)

    scored = retriever.retrieve("What is the capital of France?")
    assert scored[0].chunk.source == "docs/geography.txt"
    assert all(scored[0].score >= s.score for s in scored)


def test_k_override_limits_results(store, embedder, sample_chunks) -> None:
    store.add(sample_chunks, embedder.embed_documents([c.text for c in sample_chunks]))
    retriever = Retriever(store, embedder, default_k=3)
    assert len(retriever.retrieve("wombats", k=1)) == 1


def test_empty_store_returns_no_results(store, embedder) -> None:
    retriever = Retriever(store, embedder)
    assert retriever.retrieve("anything") == []

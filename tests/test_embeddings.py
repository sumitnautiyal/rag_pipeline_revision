"""Hashing embedder contract: determinism, normalisation, discrimination."""

from __future__ import annotations

import numpy as np

from rag_pipeline.embeddings import HashingEmbedder


def test_deterministic_and_unit_norm() -> None:
    embedder = HashingEmbedder(dim=64)
    a = embedder.embed_query("zorbite engine maintenance")
    b = embedder.embed_query("zorbite engine maintenance")
    np.testing.assert_array_equal(a, b)
    assert abs(np.linalg.norm(a) - 1.0) < 1e-5


def test_batch_shape_matches_documents() -> None:
    embedder = HashingEmbedder(dim=64)
    vectors = embedder.embed_documents(["alpha", "beta", "gamma"])
    assert vectors.shape == (3, 64)


def test_different_texts_differ() -> None:
    embedder = HashingEmbedder(dim=64)
    a = embedder.embed_query("quantumpuff engine")
    b = embedder.embed_query("wombat burrow")
    assert not np.array_equal(a, b)


def test_shared_tokens_score_higher() -> None:
    embedder = HashingEmbedder(dim=256)
    query = embedder.embed_query("zorbite wrench")
    near = embedder.embed_query("certified zorbite wrench required")
    far = embedder.embed_query("paris seine geography")
    assert float(np.dot(query, near)) > float(np.dot(query, far))

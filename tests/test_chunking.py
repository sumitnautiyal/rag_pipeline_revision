"""Chunker invariants: size bound, overlap, coverage, edge cases."""

from __future__ import annotations

import pytest

from rag_pipeline.ingestion.chunking import Chunker, _split_sentences

LONG_TEXT = (
    "The first sentence introduces the topic calmly. "
    "The second sentence adds detail about methods and materials used. "
    "A third sentence reports the results of the experiment in full. "
    "The fourth sentence interprets those results for the reader. "
    "A fifth sentence concludes the section with a short summary. "
    "Finally a sixth sentence points at future work and open questions."
)


def test_chunks_never_exceed_size() -> None:
    chunker = Chunker(chunk_size=120, chunk_overlap=20)
    chunks = chunker.split(LONG_TEXT)
    assert chunks, "expected at least one chunk"
    assert all(len(c) <= 120 for c in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunker = Chunker(chunk_size=100, chunk_overlap=30)
    chunks = chunker.split(LONG_TEXT)
    assert len(chunks) >= 2
    for previous, current in zip(chunks, chunks[1:], strict=False):
        # Some word from the tail of the previous chunk seeds the next chunk.
        tail_words = set(previous.split())
        head_words = set(current.split())
        assert tail_words & head_words, "adjacent chunks should share overlap words"


def test_no_text_lost() -> None:
    chunker = Chunker(chunk_size=90, chunk_overlap=15)
    chunks = chunker.split(LONG_TEXT)
    for sentence in _split_sentences(LONG_TEXT):
        for piece in _split_sentences(sentence) or [sentence]:
            assert any(piece in chunk for chunk in chunks), f"lost: {piece[:40]}"


def test_empty_and_whitespace_input() -> None:
    chunker = Chunker()
    assert chunker.split("") == []
    assert chunker.split("   \n\t  ") == []


def test_single_sentence_longer_than_window_is_hard_split() -> None:
    sentence = "word " * 100  # 500 chars, no sentence punctuation
    chunker = Chunker(chunk_size=80, chunk_overlap=10)
    chunks = chunker.split(sentence)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)


def test_deterministic() -> None:
    chunker = Chunker(chunk_size=100, chunk_overlap=25)
    assert chunker.split(LONG_TEXT) == chunker.split(LONG_TEXT)


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError):
        Chunker(chunk_size=0)
    with pytest.raises(ValueError):
        Chunker(chunk_size=100, chunk_overlap=100)  # overlap must be < size
    with pytest.raises(ValueError):
        Chunker(chunk_size=100, chunk_overlap=-1)

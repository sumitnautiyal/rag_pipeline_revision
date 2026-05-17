"""Shared fixtures: hashing embedder, fake generator, tiny corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.generation import Generator
from rag_pipeline.stores import Chunk, FaissStore

DIM = 64


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=DIM)


@pytest.fixture
def store() -> FaissStore:
    return FaissStore(dim=DIM)


class FakeGenerator:
    """Deterministic stand-in for the LLM: cites chunk [1] always."""

    def __init__(self, answer: str = "The answer is 42. [1]") -> None:
        self.answer = answer
        self.last_prompt: str | None = None

    def complete(self, system: str, user: str) -> str:
        self.last_prompt = f"system={system[:20]}; user={user[:40]}"
        return self.answer

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        self.last_prompt = f"Q={question}; n_contexts={len(contexts)}"
        return self.answer


@pytest.fixture
def generator() -> Generator:
    return FakeGenerator()


SAMPLE_CHUNKS = [
    Chunk(
        text="The quantumpuff engine converts zorbite into pure energy. It was invented in 1994.",
        source="docs/engines.txt",
        page=1,
        chunk_index=0,
        doc_name="engines.txt",
    ),
    Chunk(
        text="Wombats are marsupials native to Australia. They dig burrows.",
        source="docs/animals.txt",
        page=1,
        chunk_index=0,
        doc_name="animals.txt",
    ),
    Chunk(
        text="The capital of France is Paris. The Seine runs through it.",
        source="docs/geography.txt",
        page=2,
        chunk_index=1,
        doc_name="geography.txt",
    ),
]


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return SAMPLE_CHUNKS


LONG_TEXT = (
    "The first sentence introduces the topic calmly. "
    "The second sentence adds detail about methods and materials used. "
    "A third sentence reports the results of the experiment in full. "
    "The fourth sentence interprets those results for the reader. "
    "A fifth sentence concludes the section with a short summary. "
    "Finally a sixth sentence points at future work and open questions."
)


@pytest.fixture
def tmp_corpus(tmp_path: Path) -> Path:
    """A tiny on-disk corpus: two text files with several sentences each."""
    data = tmp_path / "data"
    (data / "text_files").mkdir(parents=True)
    (data / "text_files" / "engines.txt").write_text(
        "The quantumpuff engine converts zorbite into pure energy. "
        "It was invented in 1994 in Oslo. Its efficiency is 94 percent. "
        "Maintenance requires a certified zorbite wrench."
    )
    (data / "text_files" / "animals.txt").write_text(
        "Wombats are marsupials native to Australia. They dig extensive burrows. "
        "A wombat's pouch faces backwards. They are mostly nocturnal."
    )
    return data

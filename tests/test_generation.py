"""Prompt assembly is a pure function; Ollama client parses responses correctly."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag_pipeline.generation import REFUSAL, OllamaGenerator, build_prompt
from rag_pipeline.stores import Chunk

CHUNKS = [
    Chunk(
        text="The quantumpuff engine runs on zorbite.",
        source="engines.txt",
        page=3,
        chunk_index=0,
        doc_name="engines.txt",
    ),
    Chunk(
        text="Wombats dig burrows in Australia.",
        source="animals.txt",
        page=7,
        chunk_index=2,
        doc_name="animals.txt",
    ),
]


def test_prompt_numbers_contexts_and_cites_sources() -> None:
    prompt = build_prompt("What runs on zorbite?", CHUNKS)
    assert "[1] (engines.txt (p. 3))" in prompt
    assert "[2] (animals.txt (p. 7))" in prompt
    assert "What runs on zorbite?" in prompt
    assert REFUSAL in prompt  # refusal instruction is always present


def test_prompt_orders_citations_by_retrieval_order() -> None:
    prompt = build_prompt("q", list(reversed(CHUNKS)))
    assert "[1] (animals.txt (p. 7))" in prompt
    assert "[2] (engines.txt (p. 3))" in prompt


def test_ollama_generator_posts_chat_request_and_parses_content(monkeypatch) -> None:
    response = MagicMock()
    response.json.return_value = {"message": {"content": "  Zorbite. [1]  "}}
    posted = {}
    monkeypatch.setattr(
        "rag_pipeline.generation.requests.post",
        lambda url, json=None, timeout=None: (posted.update(url=url, body=json), response)[1],
    )

    generator = OllamaGenerator("http://localhost:11434/", "llama3.2:3b", temperature=0.2)
    answer = generator.generate("What runs the engine?", CHUNKS)

    assert answer == "Zorbite. [1]"
    assert posted["url"] == "http://localhost:11434/api/chat"
    assert posted["body"]["model"] == "llama3.2:3b"
    assert posted["body"]["options"]["temperature"] == 0.2
    assert posted["body"]["messages"][0]["role"] == "system"
    assert "runs the engine" in posted["body"]["messages"][1]["content"]


def test_ollama_generator_raises_on_http_error(monkeypatch) -> None:
    import requests as requests_mod

    response = MagicMock()
    response.raise_for_status.side_effect = requests_mod.HTTPError("500")
    monkeypatch.setattr(
        "rag_pipeline.generation.requests.post",
        lambda url, json=None, timeout=None: response,
    )
    with pytest.raises(requests_mod.HTTPError):
        OllamaGenerator("http://x", "m").generate("q", CHUNKS)

"""API contract: health, happy-path query, validation, and empty-index 503.

The lifespan builds a real pipeline, which we replace with a fake via
monkeypatch so these tests need no models, no index, no network.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fastapi.testclient import TestClient

import rag_pipeline.api as api
from rag_pipeline.config import Settings
from rag_pipeline.pipeline import QueryResult, SourceRef


@dataclass
class FakePipeline:
    chunk_count: int = 3
    answer: str = "The answer is 42. [1]"
    settings: Settings = field(default_factory=Settings)
    loaded: bool = False

    @property
    def count(self) -> int:
        return self.chunk_count

    def load_index(self) -> None:
        self.loaded = True

    def query(self, question: str, k: int | None = None) -> QueryResult:
        return QueryResult(
            question=question,
            answer=self.answer,
            sources=[SourceRef(source="engines.txt (p. 1)", page=1, score=0.99, excerpt="...")],
            elapsed_ms=1,
        )


def _client(monkeypatch, pipeline: FakePipeline) -> TestClient:
    monkeypatch.setattr(api, "RagPipeline", lambda: pipeline)
    return TestClient(api.app)


def test_health_reports_configuration(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline()) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks_indexed"] == 3
    assert body["llm_provider"] in {"ollama", "openai"}


def test_query_happy_path(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline()) as client:
        response = client.post("/query", json={"question": "What converts zorbite?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The answer is 42. [1]"
    assert body["sources"][0]["source"] == "engines.txt (p. 1)"
    assert body["elapsed_ms"] >= 0


def test_query_accepts_k_override(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline()) as client:
        assert client.post("/query", json={"question": "why?", "k": 5}).status_code == 200


def test_query_rejects_short_question(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline()) as client:
        assert client.post("/query", json={"question": "hi"}).status_code == 422


def test_query_rejects_out_of_range_k(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline()) as client:
        assert client.post("/query", json={"question": "why?", "k": 0}).status_code == 422
        assert client.post("/query", json={"question": "why?", "k": 99}).status_code == 422


def test_query_returns_503_when_index_empty(monkeypatch) -> None:
    with _client(monkeypatch, FakePipeline(chunk_count=0)) as client:
        response = client.post("/query", json={"question": "anything?"})
    assert response.status_code == 503
    assert "ingest" in response.json()["detail"]

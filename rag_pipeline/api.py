"""FastAPI service: ``POST /query`` -> grounded answer + sources, ``GET /health``.

The pipeline (embedding model included) is built once at startup in the
lifespan handler and reused across requests; per-request work is one embedding
+ one ANN search + one LLM call.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .pipeline import QueryResult, RagPipeline

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    """Validated request body for ``POST /query``."""

    question: Annotated[str, Field(min_length=3, max_length=2000, description="The question")]
    k: Annotated[
        int | None, Field(default=None, ge=1, le=20, description="top-k retrieval override")
    ] = None


class SourceOut(BaseModel):
    source: str
    page: int
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceOut]
    elapsed_ms: int


class HealthResponse(BaseModel):
    status: str
    version: str
    chunks_indexed: int
    embedding_provider: str
    llm_provider: str
    store_backend: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the pipeline once; tolerate a missing index until `ingest` runs."""
    app.state.pipeline = RagPipeline()
    try:
        app.state.pipeline.load_index()
        logger.info("index loaded: %d chunks", app.state.pipeline.count)
    except FileNotFoundError:
        logger.warning("no persisted index yet -- POST /query will return 503 until ingest runs")
    yield
    app.state.pipeline = None


app = FastAPI(
    title="rag-pipeline",
    version=__version__,
    description="Retrieval-augmented generation over a local document corpus.",
    lifespan=lifespan,
)


def _pipeline() -> RagPipeline:
    return app.state.pipeline


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness + configuration snapshot."""
    pipeline = _pipeline()
    return HealthResponse(
        status="ok",
        version=__version__,
        chunks_indexed=pipeline.count,
        embedding_provider=pipeline.settings.embedding_provider,
        llm_provider=pipeline.settings.llm_provider,
        store_backend=pipeline.settings.store_backend,
    )


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Answer a question from the indexed corpus, with citations."""
    pipeline = _pipeline()
    if pipeline.count == 0:
        raise HTTPException(
            status_code=503,
            detail="index is empty -- run `python -m rag_pipeline ingest` first",
        )
    try:
        result: QueryResult = pipeline.query(request.question, k=request.k)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"generator unreachable: {exc}") from exc
    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=[
            SourceOut(source=s.source, page=s.page, score=s.score, excerpt=s.excerpt)
            for s in result.sources
        ],
        elapsed_ms=result.elapsed_ms,
    )

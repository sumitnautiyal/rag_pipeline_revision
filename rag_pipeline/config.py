"""Runtime configuration, loaded from the environment (12-factor style).

Every knob has a local-first default so the pipeline runs end-to-end with zero
paid API keys: local embeddings, a FAISS file index, and an Ollama generator.
Anything can be overridden with ``RAG_*`` variables in the environment or a
local ``.env`` file (see ``.env.example``); provider credentials are read by
their official client libraries (e.g. ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent

load_dotenv()  # reads .env when present; never shadows real environment variables

EMBEDDING_PROVIDERS = ("local", "openai")
LLM_PROVIDERS = ("ollama", "openai")
STORE_BACKENDS = ("faiss", "pgvector")


def _env(key: str, default: str) -> str:
    """Return an environment variable, falling back to ``default`` when unset/blank."""
    value = os.getenv(key)
    return default if value is None or value == "" else value


@dataclass(frozen=True)
class Settings:
    """All runtime knobs for the RAG pipeline.

    Attributes:
        embedding_provider: ``"local"`` (sentence-transformers) or ``"openai"``.
        llm_provider: ``"ollama"`` (local server) or ``"openai"``.
        store_backend: ``"faiss"`` (flat file index) or ``"pgvector"`` (Postgres).
        chunk_size: Target maximum chunk length in characters.
        chunk_overlap: Characters of trailing context carried into the next chunk.
        top_k: Number of chunks retrieved per query by default.
        data_dir: Corpus location; ``.txt`` and ``.pdf`` are ingested recursively.
        index_dir: Where the FAISS index and chunk metadata are persisted.
        pg_dsn: Connection string for the optional pgvector backend.
    """

    # providers
    embedding_provider: str = "local"
    llm_provider: str = "ollama"
    store_backend: str = "faiss"

    # embeddings
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    hashing_embedding_dim: int = 384  # used only by the test/CI hashing embedder

    # generator
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_chat_model: str = "gpt-4o-mini"
    temperature: float = 0.1

    # chunking / retrieval
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4

    # paths
    data_dir: Path = _REPO_ROOT / "data"
    index_dir: Path = _REPO_ROOT / "artifacts"

    # optional pgvector backend
    pg_dsn: str = "postgresql://rag:rag@localhost:5432/rag"

    def __post_init__(self) -> None:
        self._check("embedding_provider", self.embedding_provider, EMBEDDING_PROVIDERS)
        self._check("llm_provider", self.llm_provider, LLM_PROVIDERS)
        self._check("store_backend", self.store_backend, STORE_BACKENDS)
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                f"chunk_overlap must satisfy 0 <= overlap < chunk_size, "
                f"got overlap={self.chunk_overlap}, chunk_size={self.chunk_size}"
            )
        if not 1 <= self.top_k <= 50:
            raise ValueError(f"top_k must be in [1, 50], got {self.top_k}")

    @staticmethod
    def _check(name: str, value: str, allowed: tuple[str, ...]) -> None:
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}")

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from ``RAG_*`` and provider environment variables."""
        return cls(
            embedding_provider=_env("RAG_EMBEDDING_PROVIDER", "local"),
            llm_provider=_env("RAG_LLM_PROVIDER", "ollama"),
            store_backend=_env("RAG_STORE", "faiss"),
            local_embedding_model=_env(
                "RAG_LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            openai_embedding_model=_env("RAG_OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=_env("OLLAMA_MODEL", "llama3.2:3b"),
            openai_chat_model=_env("RAG_OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=float(_env("RAG_TEMPERATURE", "0.1")),
            chunk_size=int(_env("RAG_CHUNK_SIZE", "800")),
            chunk_overlap=int(_env("RAG_CHUNK_OVERLAP", "120")),
            top_k=int(_env("RAG_TOP_K", "4")),
            data_dir=Path(_env("RAG_DATA_DIR", str(_REPO_ROOT / "data"))),
            index_dir=Path(_env("RAG_INDEX_DIR", str(_REPO_ROOT / "artifacts"))),
            pg_dsn=_env("RAG_PG_DSN", "postgresql://rag:rag@localhost:5432/rag"),
        )

"""End-to-end retrieval-augmented generation pipeline.

Local-first by default: sentence-transformers embeddings, a FAISS index on
disk, and an Ollama generator -- no paid API keys required. OpenAI embeddings,
an OpenAI generator, and a pgvector store are available as optional backends
selected through environment flags (see `.env.example`).
"""

__version__ = "0.2.0"

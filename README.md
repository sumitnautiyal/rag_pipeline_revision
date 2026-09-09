# rag_pipeline_revision

An end-to-end retrieval-augmented generation (RAG) pipeline that ingests the
PDFs and text files in `data/`, chunks and embeds them, and answers questions
with cited sources through a CLI and a FastAPI service. It is deliberately
**local-first**: sentence-transformers embeddings, a FAISS index on disk, and an
Ollama generator mean the whole thing runs with zero paid API keys. The
production-flavoured stack — OpenAI embeddings, an OpenAI generator, and a
Postgres/pgvector store with an HNSW index — is one environment flag away each,
so the same codebase demonstrates both the "runs on a laptop for free" path and
the managed-service path. An evaluation harness measures retrieval
(hit-rate@k, MRR) and LLM-judged faithfulness across chunking/retrieval
configurations, because a RAG system without measurements is just a demo.

## Architecture

```
                    ┌──────────────────────────────────────────────────┐
                    │                     INGESTION                    │
                    │                                                  │
  data/*.txt,.pdf ─▶│ loaders ──▶ chunker ──▶ embedder ──▶ vector store │
  (LangChain        │ (PyMuPDF,  (sliding  (MiniLM or   (FAISS flat,    │
   community)       │  per page)  window,  OpenAI)      or pgvector     │
                    │             size/                 + HNSW)         │
                    │             overlap)                              │
                    └───────────────────────┬──────────────────────────┘
                                            │ index + chunk metadata
                                            ▼
   ┌────────────┐    question    ┌──────────────────────────┐
   │ CLI        │───────────────▶│        QUERY TIME        │
   │ FastAPI    │                │                          │
   │  /query    │◀───────────────│ top-k retrieval ──▶ cited│
   │  /health   │  answer +      │ (cosine sim)      prompt │
   └────────────┘  sources       │        │           assembly
                                 │        ▼                │
                                 │  Ollama / OpenAI ◀──────┘
                                 │  (grounded answer,
                                 │   refuses when not in docs)
                                 └──────────────────────────┘

  eval/run_eval.py ──▶ hit-rate@k, MRR sweep over (chunk_size, top_k)
                  ──▶ LLM-judged faithfulness + correct-refusal rate
```

## Quickstart (zero paid keys)

Prerequisites: Python 3.13+, [uv](https://docs.astral.sh/uv/), and
[Ollama](https://ollama.com) running locally with a small model pulled
(`ollama pull llama3.2:3b`).

```bash
git clone https://github.com/sumitnautiyal/rag_pipeline_revision.git
cd rag_pipeline_revision
uv sync --all-extras          # pinned by uv.lock

# 1. index the corpus in data/ (2 PDFs + 2 text files)
uv run python -m rag_pipeline ingest
# Ingested 59 pages -> 230 chunks in 5171 ms (store: faiss).

# 2. ask something
uv run python -m rag_pipeline query \
  "What architecture does the Attention Is All You Need paper propose and what was it designed for?"
# The Attention Is All You Need paper proposes the Transformer architecture [2].
# It was designed for machine translation tasks.
#
# Sources:
#   [1] Model_Card_Claude_3.pdf (p. 41)  (score 0.3613)
#   [2] attention_is_all_you_need.pdf (p. 1)  (score 0.3479)
#   ...

# 3. or serve it
uv run python -m rag_pipeline serve        # FastAPI on :8000
curl -s localhost:8000/health
# {"status":"ok","version":"0.2.0","chunks_indexed":230,
#  "embedding_provider":"local","llm_provider":"ollama","store_backend":"faiss"}

curl -s -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What context window size do Claude 3 models support in production?","k":5}'
# {"question":"...","answer":"Claude 3 models support 200K token contexts ... [2]",
#  "sources":[{"source":"Model_Card_Claude_3.pdf (p. 20)","page":20,"score":0.61,...}]}
```

A `Makefile` wraps all of this: `make setup ingest serve test lint eval`.

## Optional backends

Each layer swaps independently via environment variables (see
[.env.example](.env.example)):

| Layer    | Default (free/local)            | Optional (flag)                      |
|----------|---------------------------------|--------------------------------------|
| Embedder | sentence-transformers MiniLM    | `RAG_EMBEDDING_PROVIDER=openai`      |
| Store    | FAISS `IndexFlatIP` on disk     | `RAG_STORE=pgvector` + `make pgvector-up` |
| Generator| Ollama (`llama3.2:3b`)          | `RAG_LLM_PROVIDER=openai`            |

The pgvector backend ships a `docker-compose.yml` (Postgres 16 + pgvector,
HNSW index, port 5433). The OpenAI paths need `OPENAI_API_KEY` in a local
`.env` (gitignored).

## Evaluation

`uv run python eval/run_eval.py` sweeps (chunk_size, top_k) on ten Q/A pairs
grounded in the corpus, reporting document-level hit-rate, **page-level**
hit-rate (±1 page), and MRR; it then LLM-judges faithfulness and
correct-refusal behaviour on out-of-corpus distractors. Latest run
(MiniLM + `llama3.2:3b`, snapshots in `eval/results/`):

| chunk_size | top_k | chunks | doc hit@k | page hit@k | MRR |
|---|---|---|---|---|---|
| 400  | 3 | 479 | 1.00 | 0.90 | 1.00 |
| 400  | 5 | 479 | 1.00 | 1.00 | 1.00 |
| **800**  | **3** | **223** | **1.00** | **1.00** | **1.00** |
| 800  | 5 | 223 | 1.00 | 1.00 | 1.00 |
| 1200 | 3 | 158 | 1.00 | 0.80 | 1.00 |
| 1200 | 5 | 158 | 1.00 | 0.90 | 1.00 |

- faithfulness (LLM-judged SUPPORTED, chunk=800 k=4): **0.60**
- correct-refusal rate on distractors: **1.00** — it never hallucinated; the
  3B local model *over-refuses* on table-heavy facts (BLEU scores, model
  names) even when the right page is retrieved. That gap between perfect
  retrieval and imperfect generation is exactly why the eval exists, and why
  the OpenAI generator is a flag away.

## Design decisions

- **Custom chunker instead of LangChain's splitter.** A sliding window over
  sentence boundaries with character-based size/overlap is ~60 lines,
  deterministic, tokenizer-independent, and fully unit-tested (size, overlap,
  and coverage invariants). LangChain is used where it earns its keep:
  document loading.
- **FAISS `IndexFlatIP` + L2-normalised vectors**, i.e. exact cosine search.
  For corpora of thousands of chunks, exact search is faster than a degraded
  ANN index and can never lose a recall point. The pgvector backend is the
  scaling path (HNSW, tunable recall/latency).
- **Hashing embedder for tests/CI.** A deterministic feature-hashing embedder
  lets the test suite and GitHub Actions exercise stores, retrieval ranking,
  and the API with **zero model downloads** — tests run in ~4s.
- **Refusal as a feature.** The prompt forces "I don't know based on the
  provided documents" when context is insufficient, and the eval measures
  correct refusals on distractors (1.00). Grounded-not-helpful beats
  helpful-but-hallucinated for a citations-first system.
- **Why not Ragas:** it pulls a large dependency graph and assumes an
  LLM-judge wired to specific providers; at this corpus size, hit-rate@k +
  MRR + a one-word LLM verdict cover the same ground in ~200 dependency-free
  lines. Swapping in Ragas (or decomposition-style faithfulness scoring) is
  the natural next step if the QA set grows.
- **No ChromaDB:** FAISS covers the local path with less weight; pgvector
  covers the server path. A third vector DB would be resume-driven
  development, not engineering.

## Project structure

```
rag_pipeline/
├── config.py             # env-driven settings, validated at construction
├── ingestion/
│   ├── loaders.py        # txt/pdf → Documents with source/page metadata
│   └── chunking.py       # sliding-window, sentence-aligned chunker
├── embeddings.py         # local / OpenAI / hashing (test) embedders
├── stores.py             # FAISS (flat, exact) + pgvector (HNSW) stores
├── retrieval.py          # top-k retrieval
├── generation.py         # cited-answer prompt + Ollama/OpenAI generators
├── pipeline.py           # glue: ingest() / query()
├── cli.py                # python -m rag_pipeline {ingest,query,serve}
└── api.py                # FastAPI: POST /query, GET /health
eval/
├── qa_pairs.json         # 10 grounded Q/A pairs + 2 distractors
├── run_eval.py           # retrieval sweep + faithfulness harness
└── results/              # timestamped result snapshots
tests/                    # 41 tests, no model downloads required
notebook/document.ipynb   # exploratory companion: loaders → chunks → embeddings → retrieval
```

## Development

```bash
make test    # pytest — 41 tests, ~4s, no downloads
make lint    # ruff check + format check
make eval    # full eval sweep (~minutes: local LLM calls)
```

CI (`.github/workflows/ci.yml`) runs lint + tests on every push.

## License

[MIT](LICENSE)

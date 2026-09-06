.PHONY: setup ingest query serve test lint fmt eval pgvector-up pgvector-down

PY = uv run python

setup:            ## install dependencies (all optional extras included)
	uv sync --all-extras

ingest:           ## load, chunk, embed, and index the corpus in data/
	$(PY) -m rag_pipeline ingest

query:            ## ask a question, e.g. make query Q="What is FAISS?"
	$(PY) -m rag_pipeline query "$(Q)"

serve:            ## run the FastAPI service on :8000
	$(PY) -m rag_pipeline serve

test:             ## run the test suite (no model downloads needed)
	uv run pytest -q

lint:             ## ruff lint + format check
	uv run ruff check . && uv run ruff format --check .

fmt:              ## auto-format
	uv run ruff format . && uv run ruff check --fix .

eval:             ## retrieval sweep + faithfulness eval
	$(PY) eval/run_eval.py

pgvector-up:      ## start optional Postgres+pgvector container
	docker compose up -d pgvector

pgvector-down:    ## stop the pgvector container
	docker compose down

"""Command-line interface: ``python -m rag_pipeline {ingest,query,serve}``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .pipeline import RagPipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_pipeline",
        description="End-to-end RAG pipeline (local-first by default).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="load, chunk, embed, and index the corpus")
    ingest.add_argument("--data-dir", default=None, help="corpus directory (default: settings)")

    query = sub.add_parser("query", help="ask a question against the index")
    query.add_argument("question", help="the question to answer")
    query.add_argument("-k", type=int, default=None, help="top-k chunks to retrieve")
    query.add_argument(
        "--show-context", action="store_true", help="also print the retrieved chunks"
    )

    serve = sub.add_parser("serve", help="run the FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    return parser


def _run_ingest(args: argparse.Namespace) -> int:
    pipeline = RagPipeline()
    result = pipeline.ingest(data_dir=args.data_dir)
    print(
        f"Ingested {result.pages} pages -> {result.chunks} chunks "
        f"in {result.elapsed_ms} ms (store: {pipeline.settings.store_backend})."
    )
    return 0


def _run_query(args: argparse.Namespace) -> int:
    pipeline = RagPipeline()
    try:
        pipeline.load_index()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = pipeline.query(args.question, k=args.k)
    print(f"\nQuestion: {result.question}\n")
    print(result.answer)
    print("\nSources:")
    for i, source in enumerate(result.sources, start=1):
        print(f"  [{i}] {source.source}  (score {source.score})")
    if args.show_context:
        print("\nRetrieved context:")
        for i, source in enumerate(result.sources, start=1):
            print(f"  --- [{i}] {source.source} ---\n  {source.excerpt}...")
    print(f"\n({result.elapsed_ms} ms)")
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "rag_pipeline.api:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    handlers = {"ingest": _run_ingest, "query": _run_query, "serve": _run_serve}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

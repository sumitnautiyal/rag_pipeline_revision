"""Evaluation harness: retrieval quality across configurations + answer faithfulness.

Deliberately *not* Ragas: it drags in a large dependency graph and assumes an
LLM-judge wired to specific providers. At this corpus size the two numbers
that matter -- retrieval hit-rate@k / MRR and LLM-judged faithfulness -- fit in
one small script with zero extra dependencies.

Usage:
    uv run python eval/run_eval.py            # retrieval sweep + faithfulness
    uv run python eval/run_eval.py --retrieval-only

Outputs a markdown table to stdout and saves a timestamped copy under
``eval/results/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_pipeline.config import Settings
from rag_pipeline.embeddings import get_embedder
from rag_pipeline.generation import REFUSAL, Generator, get_generator
from rag_pipeline.ingestion.chunking import Chunker
from rag_pipeline.ingestion.loaders import load_documents
from rag_pipeline.retrieval import Retriever
from rag_pipeline.stores import Chunk, FaissStore

EVAL_DIR = Path(__file__).resolve().parent

# (chunk_size, top_k) combinations to sweep for retrieval metrics.
SWEEP = [(400, 3), (400, 5), (800, 3), (800, 5), (1200, 3), (1200, 5)]
# Configuration used for the (slower) generation-side faithfulness check.
FAITHFULNESS_CONFIG = (800, 4)

JUDGE_SYSTEM = (
    "You are a strict evaluator. Given a question, an answer, and context "
    "chunks, reply with exactly one word: SUPPORTED if the answer is fully "
    "backed by the context, UNSUPPORTED if it states anything the context does "
    "not support, or REFUSED if the answer declines to answer."
)


@dataclass(frozen=True)
class QAPair:
    question: str
    expected_source: str | None = None  # None => distractor, expect a refusal
    expected_page: int | None = None
    expected_answer: str = ""


def load_pairs() -> tuple[list[QAPair], list[QAPair]]:
    data = json.loads((EVAL_DIR / "qa_pairs.json").read_text())
    pairs = [QAPair(**p) for p in data["pairs"]]
    distractors = [QAPair(**d) for d in data["distractors"]]
    return pairs, distractors


def chunk_corpus(pages: list, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunker = Chunker(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    for doc in pages:
        for i, text in enumerate(chunker.split(doc.page_content)):
            chunks.append(
                Chunk(
                    text=text,
                    source=str(doc.metadata["source"]),
                    page=int(doc.metadata.get("page", 1)),
                    chunk_index=i,
                    doc_name=str(doc.metadata.get("doc_name", "")),
                )
            )
    return chunks


def retrieval_metrics(
    pages: list, pairs: list[QAPair], chunk_size: int, k: int, embedder
) -> dict[str, float]:
    chunks = chunk_corpus(pages, chunk_size, overlap_for(chunk_size))
    store = FaissStore(dim=embedder.dim)
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    retriever = Retriever(store, embedder, default_k=k)

    hits = 0
    page_hits = 0
    reciprocal_ranks: list[float] = []
    for pair in pairs:
        scored = retriever.retrieve(pair.question)
        sources = [s.chunk.source for s in scored]
        if pair.expected_source in sources:
            hits += 1
            rank = sources.index(pair.expected_source) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        # Page-level hit: the right page (±1 for layout drift) within top-k.
        if pair.expected_page is not None:
            near = any(
                s.chunk.source == pair.expected_source
                and abs(s.chunk.page - pair.expected_page) <= 1
                for s in scored
            )
            if near:
                page_hits += 1
    return {
        "hit_rate": hits / len(pairs),
        "page_hit_rate": page_hits / len(pairs),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "chunks": float(len(chunks)),
    }


def overlap_for(chunk_size: int) -> int:
    """Keep overlap at ~15% of chunk size, clamped to a sane minimum."""
    return max(40, chunk_size // 8)


def faithfulness_check(
    pages: list,
    pairs: list[QAPair],
    distractors: list[QAPair],
    embedder,
    generator: Generator,
    chunk_size: int,
    k: int,
) -> dict[str, float]:
    chunks = chunk_corpus(pages, chunk_size, overlap_for(chunk_size))
    store = FaissStore(dim=embedder.dim)
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    retriever = Retriever(store, embedder, default_k=k)

    supported = 0
    judged = 0
    for pair in pairs:
        scored = retriever.retrieve(pair.question)
        answer = generator.generate(pair.question, [s.chunk for s in scored])
        verdict = judge(pair.question, answer, [s.chunk for s in scored], generator)
        judged += 1
        if verdict == "SUPPORTED":
            supported += 1
        print(f"    [{verdict}] {pair.question[:60]} -> {answer[:60]!r}")

    correct_refusals = 0
    for distractor in distractors:
        scored = retriever.retrieve(distractor.question)
        answer = generator.generate(distractor.question, [s.chunk for s in scored])
        if REFUSAL.lower() in answer.lower():
            correct_refusals += 1
        refused = REFUSAL.lower() in answer.lower()
        print(f"    [refusal? {'yes' if refused else 'no'}] {distractor.question[:60]}")

    return {
        "faithfulness": supported / judged if judged else 0.0,
        "correct_refusal_rate": correct_refusals / len(distractors) if distractors else 0.0,
    }


def judge(question: str, answer: str, contexts: list[Chunk], generator: Generator) -> str:
    """LLM-as-judge: is the answer supported by exactly these contexts?"""
    blocks = "\n\n".join(f"[{i}] {c.text}" for i, c in enumerate(contexts, start=1))
    user = (
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        f"Context:\n{blocks}\n\n"
        "Verdict (exactly one word):"
    )
    verdict = generator.complete(JUDGE_SYSTEM, user)
    v = verdict.strip().upper()
    if "UNSUPPORTED" in v:
        return "UNSUPPORTED"
    if "REFUSED" in v:
        return "REFUSED"
    if "SUPPORTED" in v:
        return "SUPPORTED"
    return "UNSUPPORTED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    settings = Settings.from_env()
    gen_name = (
        settings.ollama_model if settings.llm_provider == "ollama" else settings.openai_chat_model
    )
    print(f"embedder: {settings.embedding_provider} ({settings.local_embedding_model})")
    print(f"generator: {settings.llm_provider} ({gen_name})")
    embedder = get_embedder(settings)

    print("loading corpus...")
    pages = load_documents(settings.data_dir)
    pairs, distractors = load_pairs()

    lines: list[str] = [
        "# Eval results",
        "",
        f"_generated {datetime.now().isoformat(timespec='seconds')} | "
        f"embedder={settings.local_embedding_model} | generator={gen_name}_",
        "",
        "## Retrieval sweep",
        "",
        "| chunk_size | top_k | chunks | doc hit@k | page hit@k | MRR |",
        "|---|---|---|---|---|---|",
    ]
    print("\nRetrieval sweep:")
    for chunk_size, k in SWEEP:
        started = time.perf_counter()
        metrics = retrieval_metrics(pages, pairs, chunk_size, k, embedder)
        row = (
            f"| {chunk_size} | {k} | {int(metrics['chunks'])} | "
            f"{metrics['hit_rate']:.2f} | {metrics['page_hit_rate']:.2f} | {metrics['mrr']:.2f} |"
        )
        lines.append(row)
        print(f"  {row}  ({time.perf_counter() - started:.1f}s)")

    if not args.retrieval_only:
        generator = get_generator(settings)
        print(
            "\nFaithfulness + refusal check "
            f"(chunk={FAITHFULNESS_CONFIG[0]}, k={FAITHFULNESS_CONFIG[1]}):"
        )
        gen_metrics = faithfulness_check(
            pages, pairs, distractors, embedder, generator, *FAITHFULNESS_CONFIG
        )
        lines += [
            "",
            f"## Faithfulness (chunk={FAITHFULNESS_CONFIG[0]}, k={FAITHFULNESS_CONFIG[1]})",
            "",
            f"- faithfulness (LLM-judged SUPPORTED): **{gen_metrics['faithfulness']:.2f}**",
            f"- correct-refusal rate on distractors: **{gen_metrics['correct_refusal_rate']:.2f}**",
        ]

    report = "\n".join(lines)
    print()
    print(report)

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    out_file.write_text(report + "\n")
    print(f"\nsaved: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

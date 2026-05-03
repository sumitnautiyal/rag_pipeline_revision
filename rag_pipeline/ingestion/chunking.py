"""Sliding-window chunker with configurable size and overlap.

Design notes (the parts an interviewer will probe):

- Sizes are measured in **characters**, not tokens. That keeps ingestion
  deterministic and independent of any tokenizer; for ``all-MiniLM-L6-v2``
  (~4 chars/token) an 800-char chunk is roughly 200 tokens, comfortably inside
  the model's 256-token window. The tradeoff is that token-boundary precision
  is lost -- acceptable for retrieval, and one flag away from changing.
- Chunks snap to **sentence boundaries**: sentences are packed into a window
  until it would overflow, then the window closes. Readable chunks matter
  because they are shown to the generator *and* to the user as citations.
- Overlap is implemented by starting each new chunk with the trailing
  ``chunk_overlap`` characters of the previous chunk, snapped forward to a word
  boundary. This keeps sentences that straddle a boundary retrievable from
  either side.
- A single sentence longer than ``chunk_size`` is hard-split with the same
  overlap step so the size invariant always holds.
"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Collapse runs of whitespace (keeping single newlines as separators)."""
    return _WHITESPACE.sub(lambda m: "\n" if "\n" in m.group() else " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    """Split normalised text into sentences, keeping terminal punctuation."""
    parts = _SENTENCE_SPLIT.split(text)
    return [p for p in parts if p.strip()]


class Chunker:
    """Split text into overlapping, sentence-aligned chunks.

    Args:
        chunk_size: Maximum chunk length in characters (inclusive).
        chunk_overlap: How many trailing characters of one chunk seed the next.

    Raises:
        ValueError: If ``chunk_size <= 0`` or the overlap is not in
            ``0 <= overlap < chunk_size``.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                f"need 0 <= chunk_overlap < chunk_size, got "
                f"overlap={chunk_overlap}, size={chunk_size}"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        """Split ``text`` into chunks respecting the size invariant.

        Empty or whitespace-only input yields no chunks.
        """
        normalized = _normalize(text)
        if not normalized:
            return []

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for sentence in _split_sentences(normalized):
            if len(sentence) > self.chunk_size:
                # Oversized sentences are hard-split with their own built-in
                # overlap, so flush what we have and emit the fragments as-is.
                if current:
                    chunks.append("".join(current))
                    current, current_len = [], 0
                chunks.extend(self._hard_split(sentence))
                continue
            if current and current_len + len(sentence) > self.chunk_size:
                closed = "".join(current)
                chunks.append(closed)
                tail = self._overlap_tail(closed)
                # Shrink the tail so tail + sentence still fits the window.
                room = self.chunk_size - len(sentence)
                if len(tail) > room:
                    tail = tail[len(tail) - room :] if room > 0 else ""
                    space = tail.find(" ")
                    if 0 <= space < len(tail) - 1:
                        tail = tail[space + 1 :]
                current, current_len = ([tail] if tail else []), len(tail)
            current.append(sentence)
            current_len += len(sentence)
        if current:
            chunks.append("".join(current))
        return chunks

    def _overlap_tail(self, previous: str) -> str:
        """Trailing ``chunk_overlap`` chars of ``previous``, word-aligned."""
        if self.chunk_overlap == 0:
            return ""
        tail = previous[-self.chunk_overlap :]
        # Snap forward to a word boundary so we never start mid-word.
        space = tail.find(" ")
        if 0 <= space < len(tail) - 1:
            tail = tail[space + 1 :]
        return tail

    def _hard_split(self, sentence: str) -> list[str]:
        """Split an over-long sentence into ``chunk_size`` pieces with overlap."""
        step = self.chunk_size - self.chunk_overlap
        return [sentence[i : i + self.chunk_size] for i in range(0, len(sentence), step)]

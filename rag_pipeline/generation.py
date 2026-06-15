"""Answer generation with numbered citations.

The Q&A prompt is a pure function of (question, retrieved chunks) so it can be
unit-tested without any LLM. Both generators expose a low-level
``complete(system, user)`` primitive -- the eval harness reuses it as its
LLM-as-judge. Two implementations:

- :class:`OllamaGenerator` -- default, talks to a local Ollama server over its
  REST API with ``requests`` (no SDK needed; the protocol is three fields).
- :class:`OpenAIGenerator` -- optional, uses the official ``openai`` SDK.

Low temperature (0.1) on purpose: grounded Q&A should not be creative.
"""

from __future__ import annotations

from typing import Protocol

import requests

from .config import Settings
from .stores import Chunk

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. You answer strictly and "
    "only from the numbered context chunks provided by the user, citing the "
    "chunk numbers you relied on. You never invent facts."
)

REFUSAL = "I don't know based on the provided documents."


def build_prompt(question: str, contexts: list[Chunk]) -> str:
    """Assemble the grounded Q&A prompt with numbered context blocks.

    Args:
        question: The user's question.
        contexts: Retrieved chunks, in retrieval order (order == citation number).

    Returns:
        The full user-message prompt text.
    """
    blocks = "\n\n".join(
        f"[{i}] ({chunk.citation()})\n{chunk.text}" for i, chunk in enumerate(contexts, start=1)
    )
    return (
        "Answer the question using only the numbered context chunks below.\n"
        "\n"
        "Rules:\n"
        "- Cite the chunk(s) supporting each statement, e.g. [1] or [2][3].\n"
        f'- If the context does not contain the answer, reply exactly: "{REFUSAL}"\n'
        "- Do not use outside knowledge.\n"
        "\n"
        "Context:\n"
        f"{blocks}\n"
        "\n"
        "Question: "
        f"{question}\n"
        "Answer:"
    )


class Generator(Protocol):
    """Anything that can hold a grounded dialogue completion."""

    def complete(self, system: str, user: str) -> str: ...

    def generate(self, question: str, contexts: list[Chunk]) -> str: ...


class OllamaGenerator:
    """Generator backed by a local Ollama server (default, no API key)."""

    TIMEOUT_SECONDS = 300

    def __init__(self, base_url: str, model: str, temperature: float = 0.1) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature

    def complete(self, system: str, user: str) -> str:
        """One non-streamed chat completion against the local Ollama server."""
        response = requests.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {"temperature": self._temperature},
            },
            timeout=self.TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        """Answer a question from retrieved chunks, citing them as [n]."""
        return self.complete(SYSTEM_PROMPT, build_prompt(question, contexts))


class OpenAIGenerator:
    """Generator backed by the OpenAI chat API (optional)."""

    def __init__(self, model: str, temperature: float = 0.1, api_key: str | None = None) -> None:
        from openai import OpenAI  # optional dependency: lazy import

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._temperature = temperature

    def complete(self, system: str, user: str) -> str:
        """One chat completion against the OpenAI API."""
        completion = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (completion.choices[0].message.content or "").strip()

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        """Answer a question from retrieved chunks, citing them as [n]."""
        return self.complete(SYSTEM_PROMPT, build_prompt(question, contexts))


def get_generator(settings: Settings) -> Generator:
    """Build the configured generator.

    Raises:
        ValueError: If the configured provider is unknown.
    """
    if settings.llm_provider == "ollama":
        return OllamaGenerator(
            settings.ollama_base_url, settings.ollama_model, settings.temperature
        )
    if settings.llm_provider == "openai":
        return OpenAIGenerator(settings.openai_chat_model, settings.temperature)
    raise ValueError(f"unknown llm provider: {settings.llm_provider!r}")

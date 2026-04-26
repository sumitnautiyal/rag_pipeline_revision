"""Load raw documents from ``data/`` into a common shape.

Uses LangChain's community loaders (PyMuPDF for PDFs, plain UTF-8 for text)
and normalises their metadata so every document carries:

- ``source``: path relative to the data directory (stable across machines),
- ``page``: 1-based page number for PDFs, ``1`` for whole-file text,
- ``doc_name``: file name, used for compact citations in the UI/CLI.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".pdf"}


def load_documents(data_dir: Path) -> list[Document]:
    """Load every supported file under ``data_dir`` (recursive).

    PDFs are split page-by-page so citations can point at a specific page.
    Unreadable files are logged and skipped rather than failing the run --
    ingestion of a corpus should degrade per-file, not crash.

    Args:
        data_dir: Directory containing ``.txt``/``.pdf`` files.

    Returns:
        Documents with normalised ``source``/``page``/``doc_name`` metadata.
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data directory not found: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        try:
            if path.suffix.lower() == ".pdf":
                loaded = PyMuPDFLoader(str(path)).load()
            else:
                loaded = TextLoader(str(path), encoding="utf-8").load()
        except Exception as exc:  # noqa: BLE001 - per-file degradation is intended
            logger.warning("skipping unreadable file %s: %s", path, exc)
            continue

        for doc in loaded:
            doc.metadata["source"] = str(path.relative_to(data_dir))
            doc.metadata["doc_name"] = path.name
            # PDF loaders report 0-based pages; text loaders omit the key entirely.
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
        documents.extend(loaded)

    logger.info("loaded %d document pages from %s", len(documents), data_dir)
    return documents

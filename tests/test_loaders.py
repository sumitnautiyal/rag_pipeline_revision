"""Loader behaviour: metadata normalisation, PDF support, per-file degradation."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_pipeline.ingestion.loaders import load_documents


def test_loads_txt_with_normalised_metadata(tmp_corpus: Path) -> None:
    docs = load_documents(tmp_corpus)
    assert len(docs) == 2
    engines = next(d for d in docs if d.metadata["doc_name"] == "engines.txt")
    assert engines.metadata["source"] == "text_files/engines.txt"
    assert engines.metadata["page"] == 1
    assert "quantumpuff" in engines.page_content


def test_loads_pdf_page_by_page(tmp_path: Path) -> None:
    fitz = pytest.importorskip("pymupdf")
    data = tmp_path / "data"
    data.mkdir()
    pdf = fitz.open()
    for i in range(3):
        page = pdf.new_page()
        page.insert_text((72, 72), f"PDF sentence number {i + 1} about zorbite.")
    pdf.save(data / "sample.pdf")
    pdf.close()

    docs = load_documents(data)
    assert len(docs) == 3  # one Document per page
    assert [d.metadata["page"] for d in docs] == [1, 2, 3]  # 1-based, not 0-based
    assert docs[0].metadata["doc_name"] == "sample.pdf"
    assert "zorbite" in docs[0].page_content


def test_unreadable_file_is_skipped_not_fatal(tmp_path: Path, caplog) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "broken.pdf").write_bytes(b"not actually a pdf")
    (data / "good.txt").write_text("A perfectly readable sentence.")

    docs = load_documents(data)
    assert len(docs) == 1
    assert "good.txt" in docs[0].metadata["source"]


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")

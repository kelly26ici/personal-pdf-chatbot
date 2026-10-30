"""Tests for PDF extraction and chunking."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

from personal_pdf_chatbot.config.settings import Settings
from personal_pdf_chatbot.loader import load_and_split

from pdfgen import write_pdf


async def test_load_and_split_returns_citation_metadata(
    one_page_pdf: Path, settings: Settings
) -> None:
    chunks = await load_and_split(one_page_pdf, settings=settings)

    assert chunks
    for chunk in chunks:
        assert chunk.page_content.strip()
        assert chunk.metadata["source"] == "first-page.pdf"
        assert chunk.metadata["page"] == 0
    assert [chunk.metadata["chunk"] for chunk in chunks] == list(range(len(chunks)))


async def test_all_pages_are_chunked_with_their_page_numbers(
    two_page_pdf: Path, settings: Settings
) -> None:
    chunks = await load_and_split(two_page_pdf, settings=settings)

    pages = sorted({chunk.metadata["page"] for chunk in chunks})
    assert pages == [0, 1]
    first_page = [c for c in chunks if c.metadata["page"] == 1]
    assert all("Constitution" in c.page_content for c in first_page)


async def test_display_name_overrides_the_file_name(
    one_page_pdf: Path, settings: Settings
) -> None:
    chunks = await load_and_split(one_page_pdf, display_name="Constitution.pdf", settings=settings)
    assert {chunk.metadata["source"] for chunk in chunks} == {"Constitution.pdf"}


async def test_missing_file_raises(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        await load_and_split(tmp_path / "missing.pdf", settings=settings)


async def test_pdf_without_text_raises(settings: Settings, tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "blank.pdf", [""])
    with pytest.raises(ValueError, match="No extractable text"):
        await load_and_split(path, settings=settings)


async def test_pdf_with_only_blank_pages_raises(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(ValueError, match="No extractable text"):
        await load_and_split(path, settings=settings)


async def test_password_protected_pdf_raises(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "encrypted.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.encrypt("secret")
    with path.open("wb") as handle:
        writer.write(handle)

    with pytest.raises(ValueError, match="password-protected"):
        await load_and_split(path, settings=settings)

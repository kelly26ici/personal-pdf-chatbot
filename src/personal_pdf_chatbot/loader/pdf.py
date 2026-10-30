"""Load a PDF and split it into citation-friendly chunks."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pymupdf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger
from pypdf import PdfReader

from personal_pdf_chatbot.config.settings import Settings, get_settings

# PyMuPDF writes its own progress chatter straight to stdout, bypassing Python
# logging; a text-only PDF still reports "Using Tesseract for OCR processing."
# Send it to /dev/null: our own logs go through loguru on stderr instead.
pymupdf.set_messages(path=os.devnull)


def _is_password_protected(path: Path) -> bool:
    """Cheaply detect an encrypted PDF before handing it to the loader."""
    try:
        return bool(PdfReader(str(path)).is_encrypted)
    except Exception:
        return False


async def load_and_split(
    pdf_path: str | Path,
    *,
    display_name: str | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Read ``pdf_path`` and return overlapping text chunks.

    Each chunk keeps the original filename in ``metadata["source"]`` and the
    zero-based page number in ``metadata["page"]`` so the agent can cite it.
    The blocking extraction runs in a worker thread so the event loop stays
    responsive during large uploads.
    """
    return await asyncio.to_thread(_load_and_split_sync, pdf_path, display_name, settings)


def _load_and_split_sync(
    pdf_path: str | Path,
    display_name: str | None,
    settings: Settings | None,
) -> list[Document]:
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    settings = settings or get_settings()
    source = display_name or path.name

    if _is_password_protected(path):
        raise ValueError(f"{source} is password-protected and cannot be read.")

    try:
        pages = PyMuPDFLoader(
            file_path=str(path),
            mode="page",
            extract_images=False,
        ).load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read {source}: {exc}") from exc

    for page_number, page in enumerate(pages):
        page.page_content = (page.page_content or "").replace("\x00", " ")
        page.metadata["source"] = source
        page.metadata["page"] = page_number

    if not any(page.page_content.strip() for page in pages):
        raise ValueError(
            f"No extractable text found in {source}. "
            "It may be a scanned PDF; OCR is not enabled."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for index, chunk in enumerate(chunks):
        chunk.metadata["source"] = source
        chunk.metadata["chunk"] = index

    logger.info(f"Loaded {source}: {len(pages)} page(s), {len(chunks)} chunk(s)")
    return chunks

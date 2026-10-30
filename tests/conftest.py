"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# `uv run pytest` runs the console script, which does not put the project root
# (where app.py lives) on sys.path. Importing app registers Chainlit handlers.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from personal_pdf_chatbot.config.settings import Settings
from personal_pdf_chatbot.vectors.store import close_qdrant_clients

from pdfgen import write_pdf


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings isolated from the real .env and the repository's Qdrant data."""
    return Settings(
        _env_file=None,
        nvidia_api_key="nvapi-test-key",
        nvidia_chat_model="test/chat-model",
        qdrant_path=tmp_path / "qdrant",
        collection_prefix="test",
        chunk_size=200,
        chunk_overlap=20,
        summarization_trigger_tokens=1000,
        summarization_keep_messages=2,
    )


@pytest.fixture
def one_page_pdf(tmp_path: Path) -> Path:
    """A single-page PDF with enough text to produce several chunks."""
    return write_pdf(
        tmp_path / "first-page.pdf",
        ["Nairobi is the capital of Kenya. " * 40],
    )


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    """A two-page PDF used to check per-page metadata."""
    return write_pdf(
        tmp_path / "two-pages.pdf",
        [
            "Nairobi is the capital of Kenya. " * 40,
            "The Constitution was promulgated in 2010.",
        ],
    )


@pytest.fixture(autouse=True)
async def _close_shared_qdrant_clients():
    """Close cached clients before pytest removes the temporary directories."""
    yield
    await close_qdrant_clients()

"""Tests for small helpers in the Chainlit entrypoint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import _display_name, _uploaded_pdfs, _validate_upload
from personal_pdf_chatbot.config.settings import Settings


def test_uploaded_pdfs_filters_by_extension_and_mime() -> None:
    elements = [
        SimpleNamespace(name="one.pdf", mime="application/pdf"),
        SimpleNamespace(name="two.PDF", mime="application/octet-stream"),
        SimpleNamespace(name="three.txt", mime="text/plain"),
        SimpleNamespace(name="", mime="application/pdf"),
    ]
    message = SimpleNamespace(elements=elements)

    assert [element.name for element in _uploaded_pdfs(message)] == [
        "one.pdf",
        "two.PDF",
        "",
    ]


def test_display_name_falls_back_to_the_path() -> None:
    assert _display_name(SimpleNamespace(name="real.pdf", path="/tmp/other.pdf")) == "real.pdf"
    assert _display_name(SimpleNamespace(name="", path="/tmp/fallback.pdf")) == "fallback.pdf"
    assert _display_name(SimpleNamespace(name="", path="")) == "uploaded.pdf"


def test_validate_upload_accepts_a_real_file(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "valid.pdf"
    path.write_bytes(b"%PDF-1.4")
    element = SimpleNamespace(name="valid.pdf", path=str(path))

    assert _validate_upload(element, settings) == path


def test_validate_upload_rejects_missing_paths_and_files(
    settings: Settings, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="has no local path"):
        _validate_upload(SimpleNamespace(name="missing.pdf", path=""), settings)

    with pytest.raises(ValueError, match="is missing"):
        _validate_upload(
            SimpleNamespace(name="missing.pdf", path=str(tmp_path / "missing.pdf")),
            settings,
        )


def test_validate_upload_rejects_oversized_files(tmp_path: Path) -> None:
    path = tmp_path / "large.pdf"
    path.write_bytes(b"x" * (2 * 1024 * 1024))
    settings = Settings(
        _env_file=None,
        nvidia_api_key="nvapi-test-key",
        qdrant_path=tmp_path / "qdrant",
        max_upload_mb=1,
    )
    element = SimpleNamespace(name="large.pdf", path=str(path))

    with pytest.raises(ValueError, match="limit is 1 MB"):
        _validate_upload(element, settings)

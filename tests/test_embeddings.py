"""Tests for the NVIDIA embeddings builder."""

from __future__ import annotations

import pytest

from personal_pdf_chatbot.embeddings import nim as embeddings_module
from personal_pdf_chatbot.config.settings import Settings


def test_default_is_a_verified_nvidia_embedding_model() -> None:
    assert (
        embeddings_module.DEFAULT_NVIDIA_EMBEDDING_MODEL
        == Settings.model_fields["nvidia_embedding_model"].default
    )


def test_build_embeddings_wires_the_model_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class StubNVIDIAEmbeddings:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(embeddings_module, "NVIDIAEmbeddings", StubNVIDIAEmbeddings)
    settings = Settings(_env_file=None, nvidia_api_key="nvapi-test-key")

    embeddings_module.build_embeddings(settings)

    assert captured["model"] == "nvidia/nemotron-3.5-embed-1b"
    assert captured["api_key"] == "nvapi-test-key"


def test_build_embeddings_rejects_a_placeholder_key() -> None:
    settings = Settings(_env_file=None, nvidia_api_key="nvapi-your_api_key_here")
    with pytest.raises(ValueError, match="NVIDIA_API_KEY is not set"):
        embeddings_module.build_embeddings(settings)

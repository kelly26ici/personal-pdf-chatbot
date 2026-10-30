"""Tests for typed settings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from personal_pdf_chatbot.config.settings import PROJECT_ROOT, Settings, get_settings


def test_model_defaults_are_current() -> None:
    assert Settings.model_fields["nvidia_chat_model"].default == "stepfun-ai/step-5-preview"
    assert Settings.model_fields["nvidia_embedding_model"].default == (
        "nvidia/nemotron-3.5-embed-1b"
    )


def test_reasoning_models_keep_token_headroom() -> None:
    # A small budget is consumed entirely by reasoning, leaving no answer text.
    assert Settings.model_fields["max_completion_tokens"].default >= 4096


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_CHAT_MODEL", "custom/chat-model")
    settings = Settings(_env_file=None)
    assert settings.nvidia_chat_model == "custom/chat-model"


def test_relative_qdrant_path_is_resolved() -> None:
    settings = Settings(_env_file=None, qdrant_path=Path(".qdrant-test"))
    assert settings.qdrant_path.is_absolute()
    assert settings.qdrant_path == PROJECT_ROOT / ".qdrant-test"


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_require_api_key_rejects_empty_and_placeholder_values() -> None:
    with pytest.raises(ValueError, match="NVIDIA_API_KEY is not set"):
        Settings(_env_file=None, nvidia_api_key="").require_api_key()

    with pytest.raises(ValueError, match="NVIDIA_API_KEY is not set"):
        Settings(
            _env_file=None,
            nvidia_api_key="nvapi-your_api_key_here",
        ).require_api_key()


def test_require_api_key_returns_a_real_key() -> None:
    settings = Settings(_env_file=None, nvidia_api_key="nvapi-real-key")
    assert settings.require_api_key() == "nvapi-real-key"


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    try:
        first = get_settings()
        second = get_settings()
        assert first is second
    finally:
        get_settings.cache_clear()

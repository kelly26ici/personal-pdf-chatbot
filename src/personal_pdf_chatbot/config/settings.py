"""Typed application settings loaded from environment variables and ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Configuration for the PDF chatbot.

    Values are read from environment variables first and then from the project
    ``.env`` file. Environment variable names are case-insensitive, so
    ``nvidia_api_key`` can be set as ``NVIDIA_API_KEY``.
    """

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # NVIDIA NIM
    nvidia_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="NVIDIA API key from https://build.nvidia.com/.",
    )
    nvidia_chat_model: str = Field(
        default="stepfun-ai/step-5-preview",
        description=(
            "NVIDIA NIM chat model used by the agent. Must support tool calling "
            "and streaming. Verified working model IDs can be listed with "
            "ChatNVIDIA.get_available_models(); the catalog also returns "
            "end-of-life entries, so test a model before switching."
        ),
    )
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # The chat models used here are reasoning models: they spend part of the
    # budget thinking before answering, so keep enough headroom for both.
    max_completion_tokens: int = Field(default=4096, ge=1)

    # NVIDIA embeddings
    nvidia_embedding_model: str = Field(
        default="nvidia/nemotron-3.5-embed-1b",
        description=(
            "NVIDIA NIM embedding model used to embed PDF chunks and queries. "
            "Note: NVIDIA's model catalog also lists end-of-life entries, so "
            "verify a model before switching (the default returns 2048-dim "
            "vectors on the live embeddings endpoint)."
        ),
    )

    # PDF loading and retrieval
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_k: int = Field(default=4, ge=1, le=20)
    max_upload_mb: int = Field(default=50, ge=1)

    # Local Qdrant storage
    qdrant_path: Path = Field(default=PROJECT_ROOT / ".qdrant")
    collection_prefix: str = Field(default="pdf", min_length=1)

    # Conversation summarization
    summarization_trigger_tokens: int = Field(default=6000, ge=1000)
    summarization_keep_messages: int = Field(default=20, ge=2)

    @field_validator("qdrant_path", mode="after")
    @classmethod
    def _resolve_qdrant_path(cls, value: Path) -> Path:
        """Resolve relative Qdrant paths against the repository root."""
        if not value.is_absolute():
            value = PROJECT_ROOT / value
        return value

    @model_validator(mode="after")
    def _validate_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    def require_api_key(self) -> str:
        """Return the NVIDIA API key or raise a helpful configuration error."""
        key = self.nvidia_api_key.get_secret_value().strip()
        placeholders = {
            "",
            "nvapi-your_api_key_here",
            "nvapi-your-key-here",
            "changeme",
            "your_api_key_here",
        }
        if key in placeholders or key.startswith("nvapi-your"):
            raise ValueError(
                "NVIDIA_API_KEY is not set. Get a key from https://build.nvidia.com/ "
                "and add it to .env as NVIDIA_API_KEY=nvapi-..."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()

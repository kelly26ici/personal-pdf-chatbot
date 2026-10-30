"""Embeddings backed by NVIDIA NIM.

NVIDIA hosts embedding models on the same API key as the chat model, so PDF
chunks never leave NVIDIA's infrastructure and no ONNX model has to be
downloaded. Call endpoints return `410 Gone` once a model reaches its end of
life, so the default below is a model verified against the live embeddings
endpoint.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from personal_pdf_chatbot.config.settings import Settings, get_settings

DEFAULT_NVIDIA_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """Build the NVIDIA embedding model used to index and query documents."""
    settings = settings or get_settings()
    return NVIDIAEmbeddings(
        model=settings.nvidia_embedding_model,
        api_key=settings.require_api_key(),
    )

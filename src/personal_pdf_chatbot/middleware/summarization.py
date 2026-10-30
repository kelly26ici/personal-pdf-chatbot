"""Summarization middleware for long conversations."""

from __future__ import annotations

from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel

from personal_pdf_chatbot.config.settings import Settings


def build_summarization_middleware(
    model: BaseChatModel,
    settings: Settings,
) -> SummarizationMiddleware:
    """Summarize old messages once the conversation grows past a token budget."""
    return SummarizationMiddleware(
        model=model,
        trigger=("tokens", settings.summarization_trigger_tokens),
        keep=("messages", settings.summarization_keep_messages),
    )

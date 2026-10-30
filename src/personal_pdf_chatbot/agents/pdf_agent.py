"""Create the LangChain agent that answers questions about uploaded PDFs."""

from __future__ import annotations

import asyncio

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from personal_pdf_chatbot.checkpointers import get_checkpointer
from personal_pdf_chatbot.config.prompt import SYSTEM_MESSAGE
from personal_pdf_chatbot.config.settings import Settings, get_settings
from personal_pdf_chatbot.middleware import build_summarization_middleware
from personal_pdf_chatbot.tools import create_search_documents_tool


def build_chat_model(settings: Settings | None = None) -> ChatNVIDIA:
    """Build the NVIDIA chat model used by the agent."""
    settings = settings or get_settings()
    return ChatNVIDIA(
        model=settings.nvidia_chat_model,
        api_key=settings.require_api_key(),
        temperature=settings.temperature,
        max_completion_tokens=settings.max_completion_tokens,
    )


async def build_pdf_agent(
    vector_store: VectorStore,
    *,
    settings: Settings | None = None,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build an agent whose search tool is bound to ``vector_store``.

    Construction can touch the network (model validation), so it runs in a
    worker thread.
    """
    return await asyncio.to_thread(
        _build_pdf_agent_sync, vector_store, settings, model, checkpointer
    )


def _build_pdf_agent_sync(
    vector_store: VectorStore,
    settings: Settings | None,
    model: BaseChatModel | None,
    checkpointer: BaseCheckpointSaver | None,
) -> CompiledStateGraph:
    settings = settings or get_settings()
    model = model or build_chat_model(settings)

    tools = [create_search_documents_tool(vector_store, k=settings.retrieval_k)]
    middleware = [build_summarization_middleware(model, settings)]

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_MESSAGE,
        middleware=middleware,
        checkpointer=checkpointer or get_checkpointer(),
    )

"""Chainlit entrypoint for the personal PDF chatbot.

Run with either::

    uv run chainlit run app.py -w
    uv run personal-pdf-chatbot
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import chainlit as cl
import hmac
import os
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from loguru import logger

from personal_pdf_chatbot.agents import build_pdf_agent
from personal_pdf_chatbot.checkpointers import delete_thread
from personal_pdf_chatbot.config.prompt import WELCOME_MESSAGE
from personal_pdf_chatbot.config.settings import Settings, get_settings
from personal_pdf_chatbot.loader import load_and_split
from personal_pdf_chatbot.streaming import TokenTrimmer
from personal_pdf_chatbot.vectors import (
    add_documents,
    build_store,
    close_qdrant_clients,
    delete_store,
)

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} {level: <8} {name}: {message}",
    backtrace=False,
    diagnose=False,
)

SESSION_STORE = "store"
SESSION_AGENT = "agent"
SESSION_THREAD_ID = "thread_id"
SESSION_PDF_NAMES = "pdf_names"


def _reset_session() -> None:
    """Give a Chainlit session a clean document set and conversation thread."""
    cl.user_session.set(SESSION_STORE, None)
    cl.user_session.set(SESSION_AGENT, None)
    cl.user_session.set(SESSION_THREAD_ID, str(uuid4()))
    cl.user_session.set(SESSION_PDF_NAMES, [])


def _display_name(element: cl.File) -> str:
    name = getattr(element, "name", "") or ""
    if name:
        return name
    path = getattr(element, "path", "") or ""
    return Path(path).name or "uploaded.pdf"


def _uploaded_pdfs(message: cl.Message) -> list[cl.File]:
    """Return the PDF files attached to a message."""
    pdfs: list[cl.File] = []
    for element in message.elements or []:
        name = (getattr(element, "name", "") or "").lower()
        mime = (getattr(element, "mime", "") or "").lower()
        if name.endswith(".pdf") or mime == "application/pdf":
            pdfs.append(element)
    return pdfs


def _validate_upload(element: cl.File, settings: Settings) -> Path:
    raw_path = getattr(element, "path", None)
    if not raw_path:
        raise ValueError(f"Uploaded file {_display_name(element)!r} has no local path.")

    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"Uploaded file {_display_name(element)!r} is missing.")

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise ValueError(
            f"{_display_name(element)} is {size_mb:.1f} MB; "
            f"the limit is {settings.max_upload_mb} MB."
        )
    return path


async def _index_pdfs(pdfs: list[cl.File], settings: Settings) -> None:
    """Load, chunk, and index uploaded PDFs for the current session."""
    all_chunks = []
    names: list[str] = []

    async with cl.Step(name="Reading PDFs", type="tool") as step:
        for element in pdfs:
            path = _validate_upload(element, settings)
            name = _display_name(element)
            chunks = await load_and_split(
                path,
                display_name=name,
                settings=settings,
            )
            all_chunks.extend(chunks)
            names.append(name)
            await step.stream_token(f"{name}: {len(chunks)} chunk(s)\n")

    store = cl.user_session.get(SESSION_STORE)
    if store is None:
        async with cl.Step(name="Indexing PDFs", type="embedding") as step:
            try:
                store = await build_store(all_chunks, settings=settings)
                agent = await build_pdf_agent(store, settings=settings)
            except Exception:
                if store is not None:
                    await delete_store(store)
                raise

            cl.user_session.set(SESSION_STORE, store)
            cl.user_session.set(SESSION_AGENT, agent)
            await step.stream_token(f"Indexed {len(all_chunks)} chunk(s).\n")
    else:
        async with cl.Step(name="Adding to index", type="embedding") as step:
            await add_documents(store, all_chunks)
            await step.stream_token(f"Added {len(all_chunks)} chunk(s).\n")

    indexed = list(cl.user_session.get(SESSION_PDF_NAMES) or [])
    indexed.extend(names)
    cl.user_session.set(SESSION_PDF_NAMES, indexed)

    await cl.Message(
        content=f"Indexed **{', '.join(names)}**. Ask me anything about it."
    ).send()


async def _stream_answer(agent: Any, question: str, thread_id: str) -> None:
    """Stream one agent turn to Chainlit using the v3 message projections."""
    message = cl.Message(content="")
    await message.send()

    stream = agent.astream_events(
        {"messages": [HumanMessage(content=question)]},
        config={
            "configurable": {"thread_id": thread_id},
            # Agent steps are: model turn, optional tool calls, and a final
            # answer. Repeated searches need more than a couple of steps, but
            # the limit must stay finite so a stuck agent fails instead of
            # burning credits forever.
            "recursion_limit": 25,
        },
        version="v3",
    )
    # Version 3 returns a coroutine that resolves to the async run stream.
    if inspect.isawaitable(stream):
        stream = await stream

    streamed = False
    fallback = ""
    trimmer = TokenTrimmer()
    async for model_message in stream.messages:
        if model_message.node != "model":
            continue  # summarization middleware output is not the answer
        shown_any = False
        async for delta in model_message.text:
            shown = trimmer.feed(delta)
            if shown is None:
                continue
            shown_any = streamed = True
            await message.stream_token(shown)
        if not shown_any:
            # No deltas arrived for this call: keep its final text as a
            # fallback in case the turn ends without anything streamed.
            fallback = (await model_message.text).strip() or fallback

    if not streamed and fallback:
        await message.stream_token(fallback)

    if (message.content or "").strip():
        await message.update()
        return

    # Reasoning models can spend the whole completion budget thinking and end a
    # turn without any visible text. Say so instead of blaming the documents.
    logger.warning(f"Agent turn for thread {thread_id} produced no answer text")
    message.content = (
        "The assistant could not produce an answer for that question. "
        "Try asking it more specifically, or start a new chat for a fresh "
        "document set."
    )
    await message.update()


async def _require_api_key() -> bool:
    """Validate configuration, showing the problem in chat when it is broken."""
    try:
        get_settings().require_api_key()
    except Exception as exc:
        await cl.Message(content=f"**Configuration error**\n\n{exc}").send()
        return False
    return True


@cl.on_chat_start
async def on_chat_start() -> None:
    _reset_session()
    if await _require_api_key():
        await cl.Message(content=WELCOME_MESSAGE).send()


@cl.on_chat_resume
async def on_chat_resume(_thread: dict) -> None:
    # The vector index is intentionally per-chat; do not restore it blindly.
    _reset_session()
    if await _require_api_key():
        await cl.Message(
            content=(
                "Welcome back. The document index is per-chat, so please re-upload "
                "the PDFs you want to use in this session."
            )
        ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    try:
        settings = get_settings()
        settings.require_api_key()

        pdfs = _uploaded_pdfs(message)
        if pdfs:
            await _index_pdfs(pdfs, settings)

        question = (message.content or "").strip()
        if not question:
            if pdfs:
                return
            await cl.Message(
                content="Upload a PDF and ask a question about it."
            ).send()
            return

        agent = cl.user_session.get(SESSION_AGENT)
        if agent is None:
            await cl.Message(
                content="Please upload a PDF first, then ask a question about it."
            ).send()
            return

        thread_id = cl.user_session.get(SESSION_THREAD_ID)
        if not thread_id:
            thread_id = str(uuid4())
            cl.user_session.set(SESSION_THREAD_ID, thread_id)

        await _stream_answer(agent, question, thread_id)
    except ValueError as exc:
        await cl.Message(content=f"**Error**\n\n{exc}").send()
    except GraphRecursionError:
        logger.warning("Agent hit the step limit while answering a question")
        await cl.Message(
            content=(
                "The assistant ran out of steps trying to answer that. Try a "
                "more specific question, or start a new chat."
            )
        ).send()
    except Exception:
        logger.exception("Unhandled error while processing a chat message")
        await cl.Message(
            content=(
                "Sorry, something went wrong while processing that request. "
                "Please try again, or start a new chat if the problem persists."
            )
        ).send()


@cl.on_chat_end
async def on_chat_end() -> None:
    thread_id = cl.user_session.get(SESSION_THREAD_ID)
    if thread_id:
        try:
            await delete_thread(thread_id)
        except Exception:
            logger.warning("Failed to delete conversation checkpoints")

    store = cl.user_session.get(SESSION_STORE)
    if store is not None:
        await delete_store(store)


@cl.on_app_shutdown
async def on_app_shutdown() -> None:
    await close_qdrant_clients()



@cl.password_auth_callback
def auth_callback(username: str, password: str):
    """Restrict the hosted demo to credentials configured in the deployment."""
    expected_username = os.getenv("CHAINLIT_DEMO_USERNAME", "")
    expected_password = os.getenv("CHAINLIT_DEMO_PASSWORD", "")
    if not expected_username or not expected_password:
        return None
    if hmac.compare_digest(username, expected_username) and hmac.compare_digest(
        password, expected_password
    ):
        return cl.User(identifier=username, metadata={"role": "demo"})
    return None

"""Tests for the checkpointer factory."""

from __future__ import annotations

from personal_pdf_chatbot.checkpointers import (
    delete_thread,
    get_checkpointer,
    reset_checkpointer,
)


async def test_checkpointer_is_cached_and_threads_can_be_deleted() -> None:
    reset_checkpointer()
    try:
        first = get_checkpointer()
        assert first is get_checkpointer()
        await delete_thread("does-not-exist")
    finally:
        reset_checkpointer()

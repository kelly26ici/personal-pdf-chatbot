"""In-memory conversation checkpointing.

The checkpointer is shared by all Chainlit sessions. LangGraph isolates
conversations by ``thread_id``, which the app generates per chat session.
Swap this module for a persistent saver (for example SQLite or Postgres) when
conversations need to survive a server restart.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver


@lru_cache(maxsize=1)
def get_checkpointer() -> BaseCheckpointSaver:
    """Return the process-wide in-memory checkpointer."""
    return InMemorySaver()


def reset_checkpointer() -> None:
    """Clear the cached checkpointer (primarily useful in tests)."""
    get_checkpointer.cache_clear()


async def delete_thread(thread_id: str) -> None:
    """Remove a conversation's checkpoints after its chat session ends."""
    await get_checkpointer().adelete_thread(thread_id)


"""Per-session Qdrant vector stores backed by an embedded local database.

The public API is async so callers can ``await`` it directly; the blocking
qdrant-client work runs in worker threads, which keeps the Chainlit event
loop responsive. Each chat session gets its own collection so documents are
discarded with the session. A single Qdrant client is shared per process:
opening the same local path twice fails, so concurrent uploads and searches
reuse one cached client.
"""

from __future__ import annotations

import asyncio
from os import getpid
from threading import Lock
from typing import Iterable
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from personal_pdf_chatbot.config.settings import Settings
from personal_pdf_chatbot.embeddings import build_embeddings

_clients: dict[str, QdrantClient] = {}
_clients_lock = Lock()


async def build_store(
    chunks: Iterable[Document],
    *,
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """Index chunks into a new collection and return its vector store."""
    return await asyncio.to_thread(_build_store_sync, chunks, embeddings, settings, collection_name)


def _build_store_sync(
    chunks: Iterable[Document],
    embeddings: Embeddings | None,
    settings: Settings | None,
    collection_name: str | None,
) -> QdrantVectorStore:
    settings = settings or Settings()
    collection_name = collection_name or new_collection_name(settings)
    documents = list(chunks)
    if not documents:
        raise ValueError("No document chunks to index.")

    embeddings = embeddings or build_embeddings(settings=settings)
    probe = embeddings.embed_query("probe")
    if not probe:
        raise ValueError("The embedding model returned an empty vector.")

    client = get_qdrant_client(settings)
    vector_size = len(probe)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    logger.info(f"Created collection '{collection_name}' (dim={vector_size}).")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    try:
        vector_store.add_documents(documents)
    except BaseException:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        raise
    logger.info(f"Indexed {len(documents)} chunks into '{collection_name}'.")
    return vector_store


async def add_documents(
    vector_store: QdrantVectorStore,
    documents: list[Document],
) -> list[str]:
    """Add new chunks to an existing store."""
    return await asyncio.to_thread(vector_store.add_documents, documents)


async def delete_store(vector_store: QdrantVectorStore) -> None:
    """Drop the collection behind a store."""
    client = vector_store.client
    await asyncio.to_thread(client.delete_collection, vector_store.collection_name)


def new_collection_name(settings: Settings) -> str:
    """Derive a collection name unique to this process and chat session."""
    return f"{settings.collection_prefix}_{getpid()}_{uuid4().hex[:12]}"


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Return the one shared client for a storage path, creating it on first use."""
    path = str(settings.qdrant_path)
    with _clients_lock:
        if path not in _clients:
            _clients[path] = QdrantClient(path=path)
        return _clients[path]


async def close_qdrant_clients() -> None:
    """Close every cached client (called when the app shuts down)."""
    for client in _clients.values():
        client.close()
    _clients.clear()

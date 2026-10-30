"""Tests for the per-session Qdrant store."""

from __future__ import annotations

from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_qdrant import QdrantVectorStore

from personal_pdf_chatbot.config.settings import Settings
from personal_pdf_chatbot.vectors.store import (
    add_documents,
    build_store,
    delete_store,
    get_qdrant_client,
    new_collection_name,
)


def _docs() -> list[Document]:
    return [
        Document(
            page_content="Nairobi is the capital of Kenya.",
            metadata={"source": "kenya.pdf", "page": 0},
        ),
        Document(
            page_content="The Constitution was promulgated in 2010.",
            metadata={"source": "kenya.pdf", "page": 1},
        ),
    ]


async def test_build_store_indexes_and_searches(settings: Settings) -> None:
    embeddings = DeterministicFakeEmbedding(size=32)
    collection = f"test_{uuid4().hex}"
    store = await build_store(
        _docs(),
        embeddings=embeddings,
        settings=settings,
        collection_name=collection,
    )

    results = store.similarity_search("capital", k=2)
    assert len(results) == 2
    assert all(result.page_content for result in results)
    assert get_qdrant_client(settings).collection_exists(collection)


async def test_add_documents_and_delete_store(settings: Settings) -> None:
    embeddings = DeterministicFakeEmbedding(size=32)
    collection = f"test_{uuid4().hex}"
    store = await build_store(
        _docs()[:1],
        embeddings=embeddings,
        settings=settings,
        collection_name=collection,
    )

    ids = await add_documents(store, _docs()[1:])
    assert len(ids) == 1
    assert len(store.similarity_search("Constitution", k=10)) == 2

    await delete_store(store)
    assert not get_qdrant_client(settings).collection_exists(collection)


async def test_empty_chunks_are_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError, match="No document chunks"):
        await build_store([], embeddings=DeterministicFakeEmbedding(size=32), settings=settings)


async def test_empty_embedding_probe_is_rejected(settings: Settings) -> None:
    class EmptyEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return []

    collection = f"test_{uuid4().hex}"
    with pytest.raises(ValueError, match="empty vector"):
        await build_store(
            _docs(),
            embeddings=EmptyEmbeddings(),
            settings=settings,
            collection_name=collection,
        )
    assert not get_qdrant_client(settings).collection_exists(collection)


async def test_failed_indexing_cleans_up_the_collection(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(self, documents, **kwargs):
        raise RuntimeError("indexing failed")

    monkeypatch.setattr(QdrantVectorStore, "add_documents", fail)
    collection = f"test_{uuid4().hex}"

    with pytest.raises(RuntimeError, match="indexing failed"):
        await build_store(
            _docs(),
            embeddings=DeterministicFakeEmbedding(size=32),
            settings=settings,
            collection_name=collection,
        )
    assert not get_qdrant_client(settings).collection_exists(collection)


def test_qdrant_client_is_cached_per_path(settings: Settings) -> None:
    assert get_qdrant_client(settings) is get_qdrant_client(settings)


def test_collection_names_are_unique_per_session(settings: Settings) -> None:
    first, second = new_collection_name(settings), new_collection_name(settings)
    assert first.startswith(settings.collection_prefix)
    assert first != second

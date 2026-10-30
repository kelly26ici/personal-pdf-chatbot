"""Tests for the search tool and its formatting."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from personal_pdf_chatbot.tools import (
    SearchDocumentsInput,
    create_search_documents_tool,
    format_search_results,
)


class StubVectorStore:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.calls: list[tuple[str, int]] = []

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        self.calls.append((query, k))
        return self.documents[:k]


async def test_tool_formats_results_and_uses_one_based_pages() -> None:
    store = StubVectorStore(
        [
            Document(
                page_content="Nairobi is the capital of Kenya.",
                metadata={"source": "kenya.pdf", "page": 0},
            )
        ]
    )
    tool = create_search_documents_tool(store, k=2)

    result = await tool.ainvoke({"query": "capital"})

    assert tool.name == "search_documents"
    assert tool.args_schema is SearchDocumentsInput
    assert store.calls == [("capital", 2)]
    assert "[1] kenya.pdf, page 1" in result
    assert "Nairobi is the capital" in result


async def test_tool_rejects_an_empty_query() -> None:
    tool = create_search_documents_tool(StubVectorStore([]))
    with pytest.raises(ValidationError):
        await tool.ainvoke({"query": ""})


def test_tool_rejects_an_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        create_search_documents_tool(StubVectorStore([]), k=0)


def test_empty_results_have_a_clear_message() -> None:
    assert "No relevant passages" in format_search_results([])


def test_numbering_stays_contiguous_when_empty_chunks_are_skipped() -> None:
    documents = [
        Document(page_content="   ", metadata={"source": "empty.pdf"}),
        Document(page_content="Useful text.", metadata={"source": "useful.pdf", "page": 2}),
    ]

    result = format_search_results(documents)

    assert "[1] useful.pdf, page 3" in result
    assert "[2]" not in result


def test_source_labels_fall_back_gracefully() -> None:
    assert "uploaded PDF" in format_search_results([Document(page_content="text")])
    assert "fallback.pdf" in format_search_results(
        [
            Document(
                page_content="text",
                metadata={"filename": "fallback.pdf", "page": 1},
            )
        ]
    )
    assert "page" not in format_search_results(
        [Document(page_content="text", metadata={"source": "nodata.pdf", "page": "1"})]
    )

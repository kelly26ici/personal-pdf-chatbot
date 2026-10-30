"""The document-search tool used by the PDF agent."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, Field

DEFAULT_K = 4


class SearchDocumentsInput(BaseModel):
    """Input schema for the ``search_documents`` tool."""

    query: str = Field(
        ...,
        min_length=1,
        description=(
            "A natural-language search query describing the information to find "
            "in the uploaded PDFs."
        ),
    )


def _source_label(document: Document) -> str:
    """Build a human-readable source label for a retrieved chunk."""
    metadata = document.metadata or {}
    source = metadata.get("source") or metadata.get("filename") or "uploaded PDF"
    page = metadata.get("page")
    if isinstance(page, int):
        return f"{source}, page {page + 1}"
    return str(source)


def format_search_results(documents: Sequence[Document]) -> str:
    """Format retrieved chunks as text the chat model can cite."""
    blocks: list[str] = []
    for document in documents:
        text = document.page_content.strip()
        if not text:
            continue
        blocks.append(f"[{len(blocks) + 1}] {_source_label(document)}\n{text}")

    if not blocks:
        return "No relevant passages were found in the uploaded PDFs."
    return "\n\n".join(blocks)


def create_search_documents_tool(
    vector_store: VectorStore,
    *,
    k: int = DEFAULT_K,
) -> BaseTool:
    """Create a ``search_documents`` tool bound to ``vector_store``.

    The store is captured in the closure so each Chainlit session can search
    only the documents that user uploaded.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    @tool("search_documents", args_schema=SearchDocumentsInput)
    async def search_documents(query: str) -> str:
        """Search the PDFs uploaded in this chat for passages relevant to the query."""
        documents = await asyncio.to_thread(vector_store.similarity_search, query, k=k)
        return format_search_results(documents)

    return search_documents

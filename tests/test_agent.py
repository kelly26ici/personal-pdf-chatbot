"""Tests for agent wiring and the tool-call loop."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from personal_pdf_chatbot.agents import build_chat_model, build_pdf_agent
from personal_pdf_chatbot.agents import pdf_agent as pdf_agent_module
from personal_pdf_chatbot.config.settings import Settings


class ScriptedChatModel(BaseChatModel):
    """Return canned AI messages in order, without calling a real model."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-chat-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self


class StubVectorStore:
    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        return [
            Document(
                page_content="Nairobi is the capital of Kenya.",
                metadata={"source": "kenya.pdf", "page": 0},
            )
        ]


def test_build_chat_model_wires_settings(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class StubChatNVIDIA:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(pdf_agent_module, "ChatNVIDIA", StubChatNVIDIA)

    model = build_chat_model(settings)

    assert isinstance(model, StubChatNVIDIA)
    assert captured["model"] == "test/chat-model"
    assert captured["api_key"] == "nvapi-test-key"
    assert captured["temperature"] == settings.temperature
    assert captured["max_completion_tokens"] == settings.max_completion_tokens


async def test_agent_executes_the_search_tool_and_returns_an_answer(
    settings: Settings,
) -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_documents",
                        "args": {"query": "capital of Kenya"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Nairobi is the capital [kenya.pdf, page 1]."),
        ]
    )
    agent = await build_pdf_agent(
        StubVectorStore(),
        settings=settings,
        model=model,
        checkpointer=InMemorySaver(),
    )

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="What is the capital of Kenya?")]},
        config={"configurable": {"thread_id": "agent-test"}},
    )

    messages = result["messages"]
    tool_messages = [message for message in messages if message.type == "tool"]
    assert len(tool_messages) == 1
    assert "Nairobi is the capital of Kenya." in tool_messages[0].content
    assert messages[-1].content == "Nairobi is the capital [kenya.pdf, page 1]."
    assert model.calls == 2

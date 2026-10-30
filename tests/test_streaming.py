"""Tests for the v3 projection loop in ``app._stream_answer``."""

from __future__ import annotations

from typing import Any

import chainlit as cl
import pytest

import app as app_module
from personal_pdf_chatbot.streaming import TokenTrimmer


class _FakeText:
    """Mimics a message text projection: async-iterable, awaitable for final text."""

    def __init__(self, deltas: list[str], final: str | None = None) -> None:
        self._deltas = deltas
        self._final = "".join(deltas) if final is None else final

    def __aiter__(self):
        async def _gen():
            for delta in self._deltas:
                yield delta

        return _gen()

    def __await__(self):
        async def _final_text():
            return self._final

        return _final_text().__await__()


class _FakeModelMessage:
    def __init__(self, node: str, text: _FakeText) -> None:
        self.node = node
        self.text = text


class _FakeRunStream:
    def __init__(self, messages: list[_FakeModelMessage]) -> None:
        self._messages = messages

    @property
    def messages(self):
        async def _gen():
            for message in self._messages:
                yield message

        return _gen()


class _FakeAgent:
    def __init__(self, result: Exception | _FakeRunStream) -> None:
        self._result = result

    def astream_events(self, *_args: Any, **_kwargs: Any):
        async def _run():
            if isinstance(self._result, Exception):
                raise self._result
            return self._result

        return _run()


class _FakeChainlitMessage:
    """Stands in for ``cl.Message``; records tokens and keeps created instances."""

    created: list[_FakeChainlitMessage] = []

    def __init__(self, content: str = "") -> None:
        self.content = content
        self.tokens: list[str] = []
        type(self).created.append(self)

    async def send(self) -> None:
        pass

    async def stream_token(self, token: str) -> None:
        self.tokens.append(token)
        self.content += token

    async def update(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _fake_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeChainlitMessage.created = []
    monkeypatch.setattr(cl, "Message", _FakeChainlitMessage)


async def _run(agent: _FakeAgent) -> _FakeChainlitMessage:
    await app_module._stream_answer(agent, "question", "thread-1")
    return _FakeChainlitMessage.created[-1]


async def test_model_node_text_streams_and_leading_whitespace_is_trimmed() -> None:
    stream = _FakeRunStream(
        [
            _FakeModelMessage("model", _FakeText(["\n\n", "Hel", "lo ", "world"])),
        ]
    )

    message = await _run(_FakeAgent(stream))

    # The whitespace-only opening delta is dropped; later deltas pass through
    # untouched (the trimmer never merges them).
    assert message.tokens == ["Hel", "lo ", "world"]
    assert message.content == "Hello world"


async def test_summarization_middleware_output_is_not_shown() -> None:
    stream = _FakeRunStream(
        [
            _FakeModelMessage(
                "SummarizationMiddleware.before_model", _FakeText(["summary text"])
            ),
            _FakeModelMessage("model", _FakeText(["answer"])),
        ]
    )

    message = await _run(_FakeAgent(stream))

    assert message.tokens == ["answer"]


async def test_final_text_is_used_when_no_deltas_arrive() -> None:
    stream = _FakeRunStream(
        [_FakeModelMessage("model", _FakeText([], final="  full answer  "))]
    )

    message = await _run(_FakeAgent(stream))

    assert message.tokens == ["full answer"]


async def test_no_output_at_all_explains_itself() -> None:
    stream = _FakeRunStream([_FakeModelMessage("model", _FakeText([], final="   "))])

    message = await _run(_FakeAgent(stream))

    assert message.tokens == []
    assert "could not produce an answer" in message.content


async def test_agent_error_propagates() -> None:
    with pytest.raises(RuntimeError, match="boom"):
        await _run(_FakeAgent(RuntimeError("boom")))


def test_token_trimmer_only_drops_leading_whitespace() -> None:
    trimmer = TokenTrimmer()

    assert trimmer.feed("\n\n") is None
    assert trimmer.feed("Hello") == "Hello"
    assert trimmer.feed(" world") == " world"

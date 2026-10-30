"""Tests for the agent prompt and the streaming token filter."""

from __future__ import annotations

from personal_pdf_chatbot.config.prompt import SYSTEM_MESSAGE, SYSTEM_PROMPT
from personal_pdf_chatbot.streaming import TokenTrimmer


def test_system_message_uses_the_system_role() -> None:
    assert SYSTEM_MESSAGE.type == "system"
    assert SYSTEM_MESSAGE.content == SYSTEM_PROMPT


def test_prompt_forbids_fabricated_citations() -> None:
    # The model happily invents article numbers and pages when it is not told
    # to stop, so the rules must be explicit.
    assert "Never invent a provision number" in SYSTEM_PROMPT
    assert "Never write a citation that was not" in SYSTEM_PROMPT


def test_prompt_forbids_action_narration() -> None:
    assert "never narrate" in SYSTEM_PROMPT.lower() or "Never narrate" in SYSTEM_PROMPT


def test_prompt_caps_repeated_searches() -> None:
    assert "search at most three times" in SYSTEM_PROMPT


def test_trimmer_drops_leading_whitespace() -> None:
    # A model that opens its answer with newlines should not print blank lines.
    trimmer = TokenTrimmer()
    assert [trimmer.feed(t) for t in ("\n\n", "\n\nHello", " there\n\n")] == [
        None,
        "Hello",
        " there\n\n",
    ]


def test_trimmer_keeps_inter_word_spaces_across_events() -> None:
    # Providers put the space at the start of a later delta, so the filter must
    # keep its state across events instead of resetting and eating real spaces.
    trimmer = TokenTrimmer()
    assert trimmer.feed("\n\n") is None
    first = [trimmer.feed(t) for t in ("The", " capital")]
    second = [trimmer.feed(t) for t in (" of", " Kenya")]
    assert "".join(x for x in first + second if x) == "The capital of Kenya"


def test_trimmer_keeps_internal_blank_lines() -> None:
    trimmer = TokenTrimmer()
    assert trimmer.feed("First") == "First"
    assert trimmer.feed("\n\nSecond") == "\n\nSecond"


def test_trimmer_handles_all_whitespace() -> None:
    trimmer = TokenTrimmer()
    assert [trimmer.feed(t) for t in ("\n", "  ")] == [None, None]


def test_trimmer_passes_everything_through_once_started() -> None:
    trimmer = TokenTrimmer()
    assert trimmer.feed("Hello") == "Hello"
    assert trimmer.feed("\n\n") == "\n\n"
    assert trimmer.feed(" world") == " world"

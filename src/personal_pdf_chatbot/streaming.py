"""Helpers for streaming the agent's answer to Chainlit.

The agent runs with ``astream_events(..., version="v3")``, whose typed
projections replace the raw ``event``/``data`` dictionaries of v1 and v2:

* ``stream.messages`` yields one ``ChatModelStream`` per model call.
* ``message.node`` names the graph node that made the call, so the app can
  show only ``"model"`` output — the summarization middleware calls the model
  from its own node and must not leak into the visible answer.
* ``async for delta in message.text`` yields live text deltas, while
  ``await message.text`` returns that message's finished text (a fallback for
  providers that stream no deltas).
"""


class TokenTrimmer:
    """Drops the whitespace that precedes the first real text of a turn.

    Some models open an answer with a run of newlines, which renders as a stack
    of blank lines. The state has to live across deltas: providers split one
    word into many pieces and often put the inter-word space at the start of a
    later piece, so re-creating this filter per delta would eat real spaces.
    """

    def __init__(self) -> None:
        self._started = False

    def feed(self, token: str) -> str | None:
        """Return ``token`` to show, or ``None`` if it should be skipped."""
        if self._started:
            return token
        if not token.strip():
            return None
        trimmed = token.lstrip()
        if not trimmed:
            return None
        self._started = True
        return trimmed

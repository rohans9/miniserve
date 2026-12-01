"""Incremental detokenization with stop-string handling for streamed responses."""

from __future__ import annotations

from collections.abc import Callable, Sequence

REPLACEMENT = "\ufffd"


class TextStreamer:
    """Turns a growing token list into text deltas.

    Output is cut at the first stop string (the stop string itself is not returned). While
    generation continues, a trailing incomplete character and any suffix that could still grow
    into a stop string are held back.
    """

    def __init__(
        self, detokenize: Callable[[Sequence[int]], str], stop_strings: Sequence[str] = ()
    ) -> None:
        self._detokenize = detokenize
        self._stops = tuple(s for s in stop_strings if s)
        self._tokens: list[int] = []
        self._emitted = 0
        self._parts: list[str] = []
        self.stopped = False

    @property
    def tokens(self) -> list[int]:
        return list(self._tokens)

    @property
    def text(self) -> str:
        """Everything released so far."""
        return "".join(self._parts)

    def push(self, token: int) -> str:
        self._tokens.append(token)
        return self._advance(final=False)

    def flush(self) -> str:
        """Release held-back text once generation has ended."""
        return self._advance(final=True)

    def _advance(self, final: bool) -> str:
        if self.stopped:
            return ""
        text = self._detokenize(self._tokens)
        cuts = [i for s in self._stops if (i := text.find(s)) >= 0]
        if cuts:
            text = text[: min(cuts)]
            self.stopped = True
            end = len(text)
        elif final:
            end = len(text)
        else:
            end = len(text.rstrip(REPLACEMENT)) - self._partial_stop_suffix(text)
        end = max(end, self._emitted)
        delta = text[self._emitted : end]
        self._emitted = end
        self._parts.append(delta)
        return delta

    def _partial_stop_suffix(self, text: str) -> int:
        longest = 0
        for stop in self._stops:
            for k in range(min(len(stop) - 1, len(text)), 0, -1):
                if text.endswith(stop[:k]):
                    longest = max(longest, k)
                    break
        return longest

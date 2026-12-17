"""The ModelBackend contract shared by the MLX and simulated backends.

Tokenization, stop handling, per-sequence sampling and cache add/remove are part
of the contract, so the engine never touches model internals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None


@dataclass(frozen=True)
class StopConfig:
    max_tokens: int
    stop_token_ids: frozenset[int] = frozenset()
    stop_strings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PrefillOutput:
    seq_id: int
    tokens_processed: int
    done: bool


@dataclass(frozen=True)
class DecodeOutput:
    seq_id: int
    token: int
    finished: bool
    finish_reason: str | None = None  # "stop" | "length"


def empty_prefix_cache_stats() -> dict[str, int]:
    """The cumulative prefix-reuse counters every backend reports."""
    return {"hits": 0, "tokens_reused": 0, "inserts": 0}


class ModelBackend(ABC):
    @property
    def eos_token_ids(self) -> frozenset[int]:
        """Token ids that end generation by default (empty when the backend has none)."""
        return frozenset()

    @abstractmethod
    def tokenize(self, text: str) -> list[int]: ...

    @abstractmethod
    def detokenize(self, tokens: Sequence[int]) -> str: ...

    @abstractmethod
    def add_sequence(
        self,
        seq_id: int,
        prompt_tokens: Sequence[int],
        sampling: SamplingParams,
        stop: StopConfig,
    ) -> None:
        """Register a sequence and allocate its cache. Raises if seq_id exists."""

    @abstractmethod
    def prefill(self, seq_id: int, max_tokens: int) -> PrefillOutput:
        """Process up to `max_tokens` further prompt tokens (a chunk)."""

    @abstractmethod
    def decode(self, seq_ids: Sequence[int]) -> list[DecodeOutput]:
        """One decode step for every listed, fully prefilled sequence."""

    @abstractmethod
    def remove_sequence(self, seq_id: int) -> None:
        """Drop a sequence and free its cache (finished, cancelled or failed)."""

    @abstractmethod
    def cache_bytes(self) -> int:
        """Bytes currently held by KV caches."""

    def prefix_cache_stats(self) -> dict[str, int]:
        """Cumulative prefix-reuse counters (zeros when the backend has no prefix cache)."""
        return empty_prefix_cache_stats()

    def prefix_cache_bytes(self) -> int:
        """Real bytes held by stored prefix-cache entries (0 without a prefix cache).

        These bytes are invisible to the block budget, which counts only per-request
        reservations; expose them so the real-vs-accounted gap stays observable and
        the cache can be byte-capped.
        """
        return 0

"""Step-time cost model for simulation: a + b * decode_batch + c * prefill_tokens."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Seconds per engine step. The defaults are placeholders until fitted to real MLX runs."""

    fixed: float = 0.004
    per_decode_seq: float = 0.0004
    per_prefill_token: float = 0.00005

    def __post_init__(self) -> None:
        if min(self.fixed, self.per_decode_seq, self.per_prefill_token) < 0:
            raise ValueError("cost coefficients must not be negative")

    def step_time(self, decode_batch: int, prefill_tokens: int) -> float:
        return (
            self.fixed
            + self.per_decode_seq * decode_batch
            + self.per_prefill_token * prefill_tokens
        )

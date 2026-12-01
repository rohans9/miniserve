"""Deterministic, GPU-free backend used by tests and CI."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from miniserve.backends.base import (
    DecodeOutput,
    ModelBackend,
    PrefillOutput,
    SamplingParams,
    StopConfig,
)


@dataclass
class _Seq:
    prompt_len: int
    sampling: SamplingParams
    stop: StopConfig
    rng: random.Random
    prefilled: int = 0
    generated: int = 0
    text: str = ""


class SimulatedBackend(ModelBackend):
    """Emits seeded pseudo-random tokens and honours the full stop contract.

    Not thread-safe: the engine loop must be the only caller.
    """

    def __init__(self, kv_bytes_per_token: int = 32768, vocab_size: int = 1000) -> None:
        self._kv_bytes_per_token = kv_bytes_per_token
        self._vocab_size = vocab_size
        self._seqs: dict[int, _Seq] = {}

    def tokenize(self, text: str) -> list[int]:
        return [1 + (ord(c) % (self._vocab_size - 1)) for c in text]

    def detokenize(self, tokens: Sequence[int]) -> str:
        return "".join(chr(97 + t % 26) for t in tokens)

    def add_sequence(
        self,
        seq_id: int,
        prompt_tokens: Sequence[int],
        sampling: SamplingParams,
        stop: StopConfig,
    ) -> None:
        if seq_id in self._seqs:
            raise ValueError(f"sequence {seq_id} already exists")
        seed = sampling.seed if sampling.seed is not None else seq_id
        self._seqs[seq_id] = _Seq(len(prompt_tokens), sampling, stop, random.Random(seed))

    def prefill(self, seq_id: int, max_tokens: int) -> PrefillOutput:
        s = self._seqs[seq_id]
        n = min(max_tokens, s.prompt_len - s.prefilled)
        s.prefilled += n
        return PrefillOutput(seq_id, n, s.prefilled == s.prompt_len)

    def decode(self, seq_ids: Sequence[int]) -> list[DecodeOutput]:
        outs: list[DecodeOutput] = []
        for seq_id in seq_ids:
            s = self._seqs[seq_id]
            if s.prefilled < s.prompt_len:
                raise ValueError(f"sequence {seq_id} is not fully prefilled")
            token = s.rng.randrange(1, self._vocab_size)
            s.generated += 1
            s.text += self.detokenize([token])
            outs.append(DecodeOutput(seq_id, token, *self._finish_state(s, token)))
        return outs

    @staticmethod
    def _finish_state(s: _Seq, token: int) -> tuple[bool, str | None]:
        if token in s.stop.stop_token_ids or any(x in s.text for x in s.stop.stop_strings):
            return True, "stop"
        if s.generated >= s.stop.max_tokens:
            return True, "length"
        return False, None

    def remove_sequence(self, seq_id: int) -> None:
        del self._seqs[seq_id]

    def cache_bytes(self) -> int:
        return sum(
            (s.prefilled + s.generated) * self._kv_bytes_per_token for s in self._seqs.values()
        )

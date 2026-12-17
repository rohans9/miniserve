"""Single-sequence MLX reference backend.

Every sequence has its own KV cache and is decoded alone. This is deliberately not batched: it is
the ground truth that continuous batching must match token for token. Not exported from
`miniserve.backends` so that importing the package does not require MLX.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from miniserve.backends.base import (
    DecodeOutput,
    ModelBackend,
    PrefillOutput,
    SamplingParams,
    StopConfig,
    empty_prefix_cache_stats,
)
from miniserve.backends.prefix_cache import PrefixCache


@dataclass
class _SeqState:
    prompt: list[int]
    sampling: SamplingParams
    stop: StopConfig
    cache: list[Any]
    key: Any
    prefilled: int = 0
    pending_logits: Any = None  # logits for the next token, set when prefill finishes
    last_token: int | None = None
    output: list[int] = field(default_factory=list)
    cache_hit_tokens: int = 0  # prefix tokens adopted from the prefix cache at admission
    cache_inserted: bool = False  # prompt KV already stored in the prefix cache


def _as_int(x: Any) -> int:
    return int(x.item())


def sample_token(logits: Any, params: SamplingParams, key: Any) -> tuple[int, Any]:
    """Pick one token from 1-D logits; returns the token and the next PRNG key."""
    if params.temperature <= 0:
        return _as_int(mx.argmax(logits)), key
    key, subkey = mx.random.split(key)
    scaled = logits / params.temperature
    if params.top_p < 1.0:
        order = mx.argsort(-scaled)
        probs = mx.softmax(scaled[order])
        # Drop a token when the mass before it already reaches top_p; the best token always stays.
        drop = (mx.cumsum(probs) - probs) >= params.top_p
        filtered = mx.where(drop, -mx.inf, scaled[order])
        return _as_int(order[mx.random.categorical(filtered, key=subkey)]), key
    return _as_int(mx.random.categorical(scaled, key=subkey)), key


def _materialize(model: Any) -> None:
    """Evaluate lazily built arrays (e.g. RoPE frequencies) so no thread owns a pending graph."""
    arrays = [v for _, m in model.named_modules() for v in m.values() if isinstance(v, mx.array)]
    mx.eval(arrays, model.parameters())


class MLXBackend(ModelBackend):
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        prefix_cache_entries: int = 8,
        prefix_cache_max_bytes: int | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._seqs: dict[int, _SeqState] = {}
        self._prefix = (
            PrefixCache(
                f"miniserve:{id(model)}", prefix_cache_entries, max_bytes=prefix_cache_max_bytes
            )
            if prefix_cache_entries > 0
            else None
        )

    @classmethod
    def from_pretrained(
        cls, repo: str, *, prefix_cache_entries: int = 8, prefix_cache_max_bytes: int | None = None
    ) -> Self:
        model, tokenizer, *_ = load(repo)
        _materialize(model)
        return cls(
            model,
            tokenizer,
            prefix_cache_entries=prefix_cache_entries,
            prefix_cache_max_bytes=prefix_cache_max_bytes,
        )

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return frozenset(self._tokenizer.eos_token_ids)

    def tokenize(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text))

    def detokenize(self, tokens: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(tokens)))

    def add_sequence(
        self,
        seq_id: int,
        prompt_tokens: Sequence[int],
        sampling: SamplingParams,
        stop: StopConfig,
    ) -> None:
        if seq_id in self._seqs:
            raise ValueError(f"sequence {seq_id} already exists")
        if not prompt_tokens:
            raise ValueError("prompt must not be empty")
        seed = sampling.seed if sampling.seed is not None else seq_id
        state = _SeqState(
            prompt=list(prompt_tokens),
            sampling=sampling,
            stop=stop,
            cache=make_prompt_cache(self._model),
            key=mx.random.key(seed),
        )
        if self._prefix is not None:
            cached, hit = self._prefix.lookup(state.prompt)
            if cached is not None:
                # The hit carries positions in each layer's offset, so prefill simply
                # continues from the matched prefix and produces identical KV.
                state.cache = cached
                state.prefilled = hit
                state.cache_hit_tokens = hit
        self._seqs[seq_id] = state

    def prefill(self, seq_id: int, max_tokens: int) -> PrefillOutput:
        s = self._seqs[seq_id]
        n = min(max_tokens, len(s.prompt) - s.prefilled)
        if n > 0:
            chunk = mx.array([s.prompt[s.prefilled : s.prefilled + n]])
            logits = self._model(chunk, cache=s.cache)[:, -1, :]
            mx.eval(logits, [c.state for c in s.cache])
            s.prefilled += n
            if s.prefilled == len(s.prompt):
                s.pending_logits = logits[0]
        if s.prefilled == len(s.prompt):
            self._maybe_cache_prompt(s)
        return PrefillOutput(seq_id, n, s.prefilled == len(s.prompt))

    def _maybe_cache_prompt(self, s: _SeqState) -> None:
        """Store the fully prefilled prompt's KV for reuse by later sequences."""
        if self._prefix is None or s.cache_inserted or not s.cache:
            return
        self._prefix.insert(s.prompt, s.cache)
        s.cache_inserted = True

    def decode(self, seq_ids: Sequence[int]) -> list[DecodeOutput]:
        return [self._decode_one(seq_id) for seq_id in seq_ids]

    def remove_sequence(self, seq_id: int) -> None:
        del self._seqs[seq_id]
        mx.clear_cache()

    def cache_bytes(self) -> int:
        return sum(int(c.nbytes) for s in self._seqs.values() for c in s.cache)

    def prefix_cache_stats(self) -> dict[str, int]:
        return self._prefix.stats() if self._prefix is not None else empty_prefix_cache_stats()

    def prefix_cache_bytes(self) -> int:
        return self._prefix.nbytes if self._prefix is not None else 0

    def _decode_one(self, seq_id: int) -> DecodeOutput:
        s = self._seqs[seq_id]
        if s.prefilled < len(s.prompt):
            raise ValueError(f"sequence {seq_id} is not fully prefilled")
        if s.pending_logits is not None:
            logits, s.pending_logits = s.pending_logits, None
        else:
            assert s.last_token is not None
            out = self._model(mx.array([[s.last_token]]), cache=s.cache)
            logits = out[0, -1, :]
        return self._emit(seq_id, s, logits)

    def _emit(self, seq_id: int, s: _SeqState, logits: Any) -> DecodeOutput:
        token, s.key = sample_token(logits, s.sampling, s.key)
        s.last_token = token
        s.output.append(token)
        finished, reason = self._finish_state(s, token)
        return DecodeOutput(seq_id, token, finished, reason)

    def _finish_state(self, s: _SeqState, token: int) -> tuple[bool, str | None]:
        if token in s.stop.stop_token_ids:
            return True, "stop"
        if s.stop.stop_strings:
            text = self.detokenize(s.output)
            if any(x in text for x in s.stop.stop_strings):
                return True, "stop"
        if len(s.output) >= s.stop.max_tokens:
            return True, "length"
        return False, None

"""Continuous-batching MLX backend built on mlx-lm's `BatchKVCache`.

Prefill runs per sequence in chunks, exactly like the reference backend. Once a sequence has
sampled its first token it joins the shared batch cache (left-padded to the batch's current
length), and from then on every decode step is a single forward pass over all joined rows.
Sequences join and leave only between steps, so batch membership changes at iteration
boundaries. Not exported from `miniserve.backends` so that importing the package does not
require MLX.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from miniserve.backends.base import DecodeOutput
from miniserve.backends.kv_accounting import allocated_tokens
from miniserve.backends.mlx_backend import MLXBackend


class BatchedMLXBackend(MLXBackend):
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        prefix_cache_entries: int = 8,
        prefix_cache_max_bytes: int | None = None,
    ) -> None:
        super().__init__(
            model,
            tokenizer,
            prefix_cache_entries=prefix_cache_entries,
            prefix_cache_max_bytes=prefix_cache_max_bytes,
        )
        self._batch: list[Any] | None = None  # one BatchKVCache per layer
        self._rows: list[int] = []  # sequence id of each batch row

    @property
    def batch_size(self) -> int:
        return len(self._rows)

    def decode(self, seq_ids: Sequence[int]) -> list[DecodeOutput]:
        ids = list(seq_ids)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate sequence id in decode")
        fresh = [sid for sid in ids if self._seqs[sid].pending_logits is not None]
        missing = set(self._rows) - set(ids)
        unknown = set(ids) - set(self._rows) - set(fresh)
        if missing or unknown:
            raise ValueError(
                f"decode must cover exactly the running sequences "
                f"(missing {sorted(missing)}, not prefilled {sorted(unknown)})"
            )

        outs: dict[int, DecodeOutput] = {}
        if self._rows:
            assert self._batch is not None
            tokens = mx.array([[self._last_token(sid)] for sid in self._rows])
            logits = self._model(tokens, cache=self._batch)[:, -1, :]
            for i, sid in enumerate(self._rows):
                outs[sid] = self._emit(sid, self._seqs[sid], logits[i])
        for sid in fresh:
            s = self._seqs[sid]
            logits, s.pending_logits = s.pending_logits, None
            outs[sid] = self._emit(sid, s, logits)
        for sid in fresh:
            if not outs[sid].finished:
                self._join(sid)
        return [outs[sid] for sid in ids]

    def remove_sequence(self, seq_id: int) -> None:
        if seq_id in self._rows:
            keep = [i for i, sid in enumerate(self._rows) if sid != seq_id]
            self._rows = [self._rows[i] for i in keep]
            if keep:
                assert self._batch is not None
                indices = mx.array(keep)
                for layer in self._batch:
                    layer.filter(indices)
            else:
                self._batch = None
        super().remove_sequence(seq_id)

    def cache_bytes(self) -> int:
        batch = sum(int(layer.nbytes) for layer in self._batch or [])
        return super().cache_bytes() + batch

    def _last_token(self, seq_id: int) -> int:
        token = self._seqs[seq_id].last_token
        assert token is not None
        return token

    def _join(self, seq_id: int) -> None:
        s = self._seqs[seq_id]
        merged = [BatchKVCache.merge([layer]) for layer in s.cache]  # type: ignore[no-untyped-call]
        for layer in merged:
            _round_capacity_up(layer)
        s.cache = []
        if self._batch is None:
            self._batch = merged
        else:
            for layer, new in zip(self._batch, merged, strict=True):
                layer.extend(new)
        self._rows.append(seq_id)


def _round_capacity_up(layer: Any) -> None:
    """Pad a freshly merged cache buffer to a whole number of cache steps.

    `merge` allocates exactly the sequence length, so the first decode would add a full step on
    top. Rounding up here keeps allocation at `ceil(tokens / step) * step`, matching the
    accounting in `kv_accounting`.
    """
    capacity = allocated_tokens(int(layer.size()))
    extra = capacity - layer.keys.shape[2]
    if extra > 0:
        pad = [(0, 0), (0, 0), (0, extra), (0, 0)]
        layer.keys = mx.pad(layer.keys, pad)
        layer.values = mx.pad(layer.values, pad)

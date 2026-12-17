"""KV prefix cache: reuse the KV of previously prefilled prompt prefixes.

A thin adapter over `mlx_lm.models.cache.LRUPromptCache`, which stores per-layer KV
cache lists in a token trie with LRU eviction and hands out deep copies on lookup.
The backend inserts a finished sequence's prompt KV after prefill and consults the
cache when a new sequence arrives; only the unmatched suffix is then prefilled.

Seeding is position-correct without any extra bookkeeping: RoPE positions derive
from each layer's `offset`, which equals the matched prefix length. Inserted
entries are private copies (see `_copy_caches`), so the live sequence can keep
mutating its own cache afterwards without ever aliasing a stored entry.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from miniserve.backends.base import empty_prefix_cache_stats


class PrefixCache:
    """Reusable prompt-prefix KV store backed by `mlx_lm.models.cache.LRUPromptCache`."""

    def __init__(self, model_key: str, max_entries: int, max_bytes: int | None = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        from mlx_lm.models.cache import LRUPromptCache

        self._model_key = model_key
        # Byte-capped entries keep the cache's real footprint explicit: the block
        # budget does not see stored entries, so an unbounded cache would widen the
        # real-vs-accounted gap by their full size. A cap of 0 keeps no entries; the
        # default is mlx_lm's own "unbounded" sentinel.
        self._lru = LRUPromptCache(
            max_size=max_entries, max_bytes=max_bytes if max_bytes is not None else (1 << 63)
        )
        self._stats = empty_prefix_cache_stats()

    @property
    def enabled(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        """Real bytes held by stored entries (the block budget does not count these)."""
        return int(self._lru.nbytes)

    def lookup(self, prompt: Sequence[int]) -> tuple[list[Any] | None, int]:
        """Longest cached prefix of `prompt`; returns `(caches, hit_len)` or `(None, 0)`.

        Queries all but the last token; mlx_lm additionally caps the match at
        `len(query) - 1`, so at least the final two tokens are always prefilled and
        logits for the last position come from a real step (a KV hit has no logits).
        """
        query = list(prompt[:-1])
        cached, remaining = self._lru.fetch_nearest_cache(self._model_key, query)
        if cached is None:
            return None, 0
        hit_len = len(query) - len(remaining)
        if hit_len <= 0:
            return None, 0
        self._stats["hits"] += 1
        self._stats["tokens_reused"] += hit_len
        return cached, hit_len

    def insert(self, prompt: Sequence[int], caches: list[Any]) -> None:
        """Store a private copy of `caches` under the full `prompt` token ids."""
        self._lru.insert_cache(self._model_key, list(prompt), _copy_caches(caches))
        self._stats["inserts"] += 1

    def stats(self) -> dict[str, int]:
        return dict(self._stats)


def _copy_caches(caches: list[Any]) -> list[Any]:
    """Per-layer caches holding exactly `offset` tokens of KV, in fresh buffers.

    `mx.concatenate` always allocates, so stored entries never alias a live
    sequence's cache even though mlx_lm grows caches by in-place slice writes.
    """
    import mlx.core as mx  # lazy so importing this module needs no MLX (CI has none)
    from mlx_lm.models.cache import KVCache

    out = []
    for c in caches:
        layer = KVCache()  # type: ignore[no-untyped-call]
        layer.keys = mx.concatenate([c.keys[..., : c.offset, :]], axis=2)
        layer.values = mx.concatenate([c.values[..., : c.offset, :]], axis=2)
        layer.offset = int(c.offset)
        out.append(layer)
    return out

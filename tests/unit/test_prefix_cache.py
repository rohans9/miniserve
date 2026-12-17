"""Model-free tests for the `PrefixCache` wrapper logic.

`PrefixCache` delegates storage to `mlx_lm.models.cache.LRUPromptCache`, which needs the
`mlx` extra that CI deliberately does not install. These tests stub that boundary: a fake
LRU store with prefix-match and eviction semantics stands in for the trie, and
`_copy_caches` (the mx.concatenate copy machinery) is patched to a shallow copy. The
mlx-side behaviour — trie matching, the match cap at `len(query) - 1`, RoPE-offset
seeding, deep-copy isolation — is covered by the real-model tests in
`tests/real_model/test_prefix_cache.py`.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from miniserve.backends.prefix_cache import PrefixCache


class _FakeLRU:
    """Minimal stand-in for `LRUPromptCache`: longest-prefix match with LRU eviction.

    Entry size is the number of layers, so the byte cap is exercised without real arrays.
    """

    def __init__(self, max_size: int, max_bytes: int = 1 << 63) -> None:
        self._max_size = max_size
        self.max_bytes = max_bytes
        self._entries: dict[tuple[str, tuple[int, ...]], Any] = {}
        self._order: list[tuple[str, tuple[int, ...]]] = []

    @property
    def nbytes(self) -> int:
        return sum(len(cache) for cache in self._entries.values())

    def _evict_lru(self) -> None:
        del self._entries[self._order.pop(0)]

    def fetch_nearest_cache(
        self, model_key: str, tokens: list[int]
    ) -> tuple[Any | None, list[int]]:
        best: tuple[str, tuple[int, ...]] | None = None
        best_len = 0
        for key in self._entries:
            if key[0] != model_key:
                continue
            n = 0
            for a, b in zip(key[1], tokens, strict=False):
                if a != b:
                    break
                n += 1
            if n > best_len:
                best, best_len = key, n
        if best is None or best_len == 0:
            return None, list(tokens)
        self._order.remove(best)
        self._order.append(best)  # fetched entry counts as recently used
        return self._entries[best], list(tokens[best_len:])

    def insert_cache(self, model_key: str, tokens: list[int], cache: Any) -> None:
        key = (model_key, tuple(tokens))
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)
        self._entries[key] = cache
        while len(self._order) > self._max_size or self.nbytes > self.max_bytes:
            self._evict_lru()


@pytest.fixture
def fake_lru(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route PrefixCache's lazy imports to the fakes (no MLX installed in CI)."""
    monkeypatch.setitem(
        sys.modules, "mlx_lm.models.cache", SimpleNamespace(LRUPromptCache=_FakeLRU)
    )
    import miniserve.backends.prefix_cache as pc

    def copy(caches: list[Any]) -> list[Any]:
        return list(caches)

    monkeypatch.setattr(pc, "_copy_caches", copy)


def test_rejects_non_positive_entries() -> None:
    # Raised before any mlx import, so this runs even without the stub.
    with pytest.raises(ValueError):
        PrefixCache("k", 0)
    with pytest.raises(ValueError):
        PrefixCache("k", -1)


def test_lookup_miss_on_empty_cache(fake_lru: None) -> None:
    c = PrefixCache("k", 4)
    assert c.lookup([1, 2, 3]) == (None, 0)
    assert c.stats() == {"hits": 0, "tokens_reused": 0, "inserts": 0}


def test_insert_then_lookup_hits_full_query(fake_lru: None) -> None:
    c = PrefixCache("k", 4)
    c.insert([1, 2, 3, 4], ["layer-kv"])
    caches, hit_len = c.lookup([1, 2, 3, 4, 9])
    assert caches == ["layer-kv"]
    assert hit_len == 4  # the whole query (= prompt[:-1]) matched
    assert c.stats() == {"hits": 1, "tokens_reused": 4, "inserts": 1}


def test_partial_prefix_match(fake_lru: None) -> None:
    c = PrefixCache("k", 4)
    c.insert([1, 2, 3, 4, 5], ["kv"])
    caches, hit_len = c.lookup([1, 2, 3, 99, 100])
    assert caches == ["kv"]
    assert hit_len == 3
    assert c.stats()["tokens_reused"] == 3


def test_disjoint_prompt_misses(fake_lru: None) -> None:
    c = PrefixCache("k", 4)
    c.insert([1, 2, 3], ["kv"])
    assert c.lookup([7, 8, 9]) == (None, 0)
    assert c.stats()["hits"] == 0


def test_model_key_isolation(fake_lru: None) -> None:
    a = PrefixCache("model-a", 4)
    b = PrefixCache("model-b", 4)
    a.insert([1, 2, 3], ["kv"])
    assert b.lookup([1, 2, 3, 4]) == (None, 0)
    assert b.stats()["hits"] == 0


def test_lru_eviction_at_capacity(fake_lru: None) -> None:
    c = PrefixCache("k", 1)
    c.insert([1, 2, 3], ["kv1"])
    c.insert([9, 9, 9], ["kv2"])  # evicts the first entry
    assert c.lookup([1, 2, 3, 4]) == (None, 0)
    caches, hit_len = c.lookup([9, 9, 9, 1])
    assert hit_len == 3
    assert caches == ["kv2"]


def test_stats_returns_a_copy(fake_lru: None) -> None:
    c = PrefixCache("k", 2)
    leaked = c.stats()
    leaked["hits"] = 999
    assert c.stats()["hits"] == 0


def test_enabled(fake_lru: None) -> None:
    assert PrefixCache("k", 1).enabled is True


def test_rejects_negative_max_bytes() -> None:
    # Raised before any mlx import, so this runs even without the stub.
    with pytest.raises(ValueError):
        PrefixCache("k", 4, max_bytes=-1)


def test_nbytes_is_zero_when_empty(fake_lru: None) -> None:
    assert PrefixCache("k", 4).nbytes == 0


def test_nbytes_tracks_stored_entries(fake_lru: None) -> None:
    c = PrefixCache("k", 4)
    c.insert([1, 2, 3], ["k", "v", "k", "v"])  # one "byte" per layer in the fake
    c.insert([9, 9], ["k", "v"])
    assert c.nbytes == 6
    c.insert([1, 2, 3], ["k", "v"])  # replacing an entry re-counts it
    assert c.nbytes == 4


def test_max_bytes_reaches_the_store(fake_lru: None) -> None:
    c = PrefixCache("k", 4, max_bytes=7)
    assert c._lru.max_bytes == 7
    assert PrefixCache("k", 4)._lru.max_bytes == 1 << 63  # mlx_lm's "unbounded" sentinel


def test_byte_cap_evicts_least_recently_used(fake_lru: None) -> None:
    c = PrefixCache("k", 8, max_bytes=3)
    c.insert([1, 2, 3], ["a", "b"])
    c.insert([9, 9, 9], ["c", "d"])  # 4 "bytes" held, cap is 3: the oldest entry goes
    assert c.nbytes == 2
    assert c.lookup([1, 2, 3, 4]) == (None, 0)
    caches, hit_len = c.lookup([9, 9, 9, 1])
    assert (hit_len, caches) == (3, ["c", "d"])


def test_zero_byte_cap_keeps_no_entries(fake_lru: None) -> None:
    # 0 must mean "cap at nothing", not fall through to the unbounded default.
    c = PrefixCache("k", 8, max_bytes=0)
    c.insert([1, 2, 3], ["a"])
    assert c.nbytes == 0
    assert c.lookup([1, 2, 3, 4]) == (None, 0)


def test_entry_cap_still_applies_without_byte_cap(fake_lru: None) -> None:
    c = PrefixCache("k", 2)
    c.insert([1], ["a"])
    c.insert([2], ["a"])
    c.insert([3], ["a"])
    assert c.nbytes == 2
    assert c.lookup([1, 2]) == (None, 0)


def test_backend_without_prefix_cache_reports_zero_bytes() -> None:
    from miniserve.backends.simulated_backend import SimulatedBackend

    assert SimulatedBackend().prefix_cache_bytes() == 0

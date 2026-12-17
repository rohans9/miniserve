"""Prefix-cache KV reuse must not change greedy output. Run with `pytest -m mlx`.

Two layers of verification:
- adapter-level tests with fabricated KV arrays: deterministic hit lengths, LRU eviction
  and no-match behaviour, without loading the model;
- model-level tests: greedy output with prefix reuse equals the same requests on a
  backend with the prefix cache disabled, for both backends.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models.cache import KVCache

from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.backends.mlx_backend import MLXBackend
from miniserve.backends.mlx_batched_backend import BatchedMLXBackend
from miniserve.backends.prefix_cache import PrefixCache
from tests.real_model.test_batched_backend import Job, alone, run_schedule

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
KV_BYTES_PER_TOKEN = 32_768  # 2 x 16 layers x 8 KV heads x 64 head_dim x 2 B
GREEDY = SamplingParams()
SHARED_TEXT = "The quick brown fox jumps over the lazy dog near the river bank. " * 30
SUFFIXES = [
    "What animal is mentioned?",
    "Name the color of the fox:",
    "Where does the dog rest?",
]

pytestmark = pytest.mark.mlx


@pytest.fixture(scope="module")
def hot() -> Iterator[BatchedMLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield BatchedMLXBackend.from_pretrained(MODEL)  # prefix cache on (default 8 entries)


@pytest.fixture(scope="module")
def cold() -> Iterator[BatchedMLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield BatchedMLXBackend.from_pretrained(MODEL, prefix_cache_entries=0)


@pytest.fixture(scope="module")
def hot_single() -> Iterator[MLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield MLXBackend.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def cache_capped() -> Iterator[BatchedMLXBackend]:
    """Byte cap of 1: below one entry, so the LRU keeps nothing after each insert."""
    mx.set_memory_limit(6 * 1024**3)
    yield BatchedMLXBackend.from_pretrained(MODEL, prefix_cache_max_bytes=1)


@pytest.fixture(scope="module")
def cache_zero() -> Iterator[BatchedMLXBackend]:
    """Byte cap of 0 must mean 'keep no entries', not fall through to unbounded."""
    mx.set_memory_limit(6 * 1024**3)
    yield BatchedMLXBackend.from_pretrained(MODEL, prefix_cache_max_bytes=0)


@pytest.fixture(scope="module")
def cold_single() -> Iterator[MLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield MLXBackend.from_pretrained(MODEL, prefix_cache_entries=0)


def fake_caches(n_tokens: int, n_layers: int) -> list[Any]:
    out = []
    for _ in range(n_layers):
        c = KVCache()  # type: ignore[no-untyped-call]
        c.keys = mx.zeros((1, 2, n_tokens, 8))
        c.values = mx.zeros((1, 2, n_tokens, 8))
        c.offset = n_tokens
        out.append(c)
    return out


def run_one(b: MLXBackend, prompt: list[int], n: int) -> list[int]:
    b.add_sequence(0, prompt, GREEDY, StopConfig(max_tokens=n))
    while not b.prefill(0, 1000).done:
        pass
    out: list[int] = []
    while True:
        d = b.decode([0])[0]
        out.append(d.token)
        if d.finished:
            break
    b.remove_sequence(0)
    return out


def common_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


class TestPrefixCacheAdapter:
    def test_exact_hit_returns_all_but_last_token(self) -> None:
        cache = PrefixCache("k", 4)
        cache.insert([1, 2, 3, 4], fake_caches(4, 2))
        got, hit = cache.lookup([1, 2, 3, 4])
        # mlx_lm caps the match at len(query) - 1, so combined with the prompt[:-1]
        # query at least the final two tokens are always prefilled for real logits.
        assert hit == 2
        assert got is not None and int(got[0].offset) == 2
        stats = cache.stats()
        assert stats["hits"] == 1 and stats["tokens_reused"] == 2 and stats["inserts"] == 1

    def test_sibling_prompt_hits_shared_prefix(self) -> None:
        cache = PrefixCache("k", 4)
        cache.insert([1, 2, 3, 4], fake_caches(4, 1))
        got, hit = cache.lookup([1, 2, 3, 9])  # diverges at the last position
        assert hit == 2 and got is not None and int(got[0].offset) == 2
        _, hit = cache.lookup([1, 2, 8])  # diverges earlier
        assert hit == 1

    def test_no_match_returns_none(self) -> None:
        cache = PrefixCache("k", 4)
        cache.insert([1, 2, 3, 4], fake_caches(4, 1))
        assert cache.lookup([5, 6, 7]) == (None, 0)
        assert cache.lookup([1, 2, 3, 4]) != (None, 0)

    def test_lru_eviction_drops_oldest(self) -> None:
        cache = PrefixCache("k", 1)
        cache.insert([1, 2, 3, 4], fake_caches(4, 1))
        cache.insert([5, 6, 7, 8], fake_caches(4, 1))
        assert cache.lookup([1, 2, 3, 4]) == (None, 0)  # evicted
        assert cache.lookup([5, 6, 7, 8]) != (None, 0)
        assert cache.stats()["hits"] == 1

    def test_rejects_non_positive_entries(self) -> None:
        with pytest.raises(ValueError, match="max_entries"):
            PrefixCache("k", 0)


class TestSharedPrefixEquivalence:
    def test_batched_shared_prefix_matches_cold(
        self, hot: BatchedMLXBackend, cold: BatchedMLXBackend
    ) -> None:
        shared = hot.tokenize(SHARED_TEXT)
        ids = [shared + hot.tokenize(s) for s in SUFFIXES]
        expected = [alone(cold, p, 16, GREEDY) for p in ids]
        before = hot.prefix_cache_stats()
        got = [alone(hot, p, 16, GREEDY) for p in ids]
        after = hot.prefix_cache_stats()
        assert got == expected
        assert after["hits"] - before["hits"] == len(SUFFIXES) - 1
        # Each later prompt reuses its true longest common token prefix with the
        # first one (which is len(shared) plus any shared suffix-initial tokens).
        assert after["tokens_reused"] - before["tokens_reused"] == common_len(
            ids[0], ids[1]
        ) + common_len(ids[0], ids[2])
        assert hot.cache_bytes() == 0

    def test_batched_mid_flight_join_with_reuse_matches_cold(
        self, hot: BatchedMLXBackend, cold: BatchedMLXBackend
    ) -> None:
        shared = hot.tokenize(SHARED_TEXT)
        p_a = shared + hot.tokenize(SUFFIXES[0])
        p_b = shared + hot.tokenize(SUFFIXES[1])
        p_c = shared + hot.tokenize(SUFFIXES[2])
        # Phase 1 warms the cache with A; phase 2 joins B, then C mid-flight. B's
        # suffix is short, so it finishes prefilling and inserts before C arrives.
        phase1 = run_schedule(hot, [(0, p_a, 12, GREEDY)], chunk=64)[0]
        assert phase1 == alone(cold, p_a, 12, GREEDY)
        before = hot.prefix_cache_stats()
        jobs: list[Job] = [(0, p_b, 12, GREEDY), (2, p_c, 12, GREEDY)]
        got = run_schedule(hot, jobs, chunk=1000)
        after = hot.prefix_cache_stats()
        assert got == [alone(cold, p, 12, GREEDY) for p in (p_b, p_c)]
        assert after["hits"] - before["hits"] == 2

    def test_full_prompt_resubmission_is_identical(self, hot: BatchedMLXBackend) -> None:
        p = hot.tokenize("Zebra quintessential wandering miscellaneous horizon:")
        first = alone(hot, p, 16, GREEDY)
        before = hot.prefix_cache_stats()
        second = alone(hot, p, 16, GREEDY)
        after = hot.prefix_cache_stats()
        assert second == first
        assert after["hits"] - before["hits"] >= 1

    def test_single_sequence_shared_prefix_matches_cold(
        self, hot_single: MLXBackend, cold_single: MLXBackend
    ) -> None:
        shared = hot_single.tokenize(SHARED_TEXT)
        ids = [shared + hot_single.tokenize(s) for s in SUFFIXES[:2]]
        expected = [run_one(cold_single, p, 16) for p in ids]
        got = [run_one(hot_single, p, 16) for p in ids]
        assert got == expected
        assert hot_single.prefix_cache_stats()["hits"] >= 1
        assert hot_single.cache_bytes() == 0


class TestPrefixCacheByteAccounting:
    """Stored entries are real bytes the block budget never counts; pin their size and caps.

    `LRUPromptCache.fetch_nearest_cache` deep-copies on every hit, so a cache-hit request's
    own KV equals a miss's — the only *extra* real memory is the stored entries themselves.
    """

    def test_stored_entry_bytes_equal_tokens_times_kv_bytes_per_token(
        self, hot: BatchedMLXBackend
    ) -> None:
        prompt = hot.tokenize("Quiet zephyrus migration tensor, 31 steps onward.")
        before = hot.prefix_cache_bytes()
        alone(hot, prompt, 4, GREEDY)
        # A stored copy is sliced to exactly the prefill offset — no 256-token rounding.
        assert hot.prefix_cache_bytes() - before == len(prompt) * KV_BYTES_PER_TOKEN
        assert hot.cache_bytes() == 0  # per-sequence KV released; only the entry remains

    def test_byte_cap_below_one_entry_stores_nothing(self, cache_capped: BatchedMLXBackend) -> None:
        prompt = cache_capped.tokenize("Odd penguin bureaucracy, revisited at dawn.")
        alone(cache_capped, prompt, 4, GREEDY)
        assert cache_capped.prefix_cache_bytes() == 0
        before = cache_capped.prefix_cache_stats()
        alone(cache_capped, prompt, 4, GREEDY)  # identical prompt must miss: nothing kept
        assert cache_capped.prefix_cache_stats()["hits"] - before["hits"] == 0

    def test_zero_byte_cap_means_cap_at_nothing_not_unbounded(
        self, cache_zero: BatchedMLXBackend
    ) -> None:
        prompt = cache_zero.tokenize("Seven lanky octopuses juggling notebooks.")
        alone(cache_zero, prompt, 4, GREEDY)
        assert cache_zero.prefix_cache_bytes() == 0
        assert cache_zero.prefix_cache_stats()["inserts"] >= 1  # insert happened, then evicted

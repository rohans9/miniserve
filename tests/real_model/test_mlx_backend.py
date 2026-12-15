"""Real-model tests for the single-sequence MLX backend. Run with `pytest -m mlx`."""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx
import pytest
from mlx_lm import stream_generate

from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.backends.mlx_backend import MLXBackend

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
KV_BYTES_PER_TOKEN = 32_768
CACHE_STEP = 256
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time"]

pytestmark = pytest.mark.mlx


@pytest.fixture(scope="module")
def backend() -> Iterator[MLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield MLXBackend.from_pretrained(MODEL)


def run(
    b: MLXBackend,
    seq_id: int,
    prompt: list[int],
    *,
    max_tokens: int = 24,
    chunk: int = 1000,
    sampling: SamplingParams | None = None,
    stop: StopConfig | None = None,
) -> list[int]:
    b.add_sequence(
        seq_id, prompt, sampling or SamplingParams(), stop or StopConfig(max_tokens=max_tokens)
    )
    while not b.prefill(seq_id, chunk).done:
        pass
    out: list[int] = []
    while True:
        (d,) = b.decode([seq_id])
        out.append(d.token)
        if d.finished:
            break
    b.remove_sequence(seq_id)
    return out


@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_matches_mlx_lm(backend: MLXBackend, prompt: str) -> None:
    ids = backend.tokenize(prompt)
    expected = [
        r.token for r in stream_generate(backend._model, backend._tokenizer, ids, max_tokens=24)
    ]
    assert run(backend, 1, ids) == expected


def test_chunked_prefill_matches_unchunked(backend: MLXBackend) -> None:
    ids = backend.tokenize("The quick brown fox jumps over the lazy dog and")
    assert run(backend, 1, ids, chunk=3) == run(backend, 2, ids)


def test_seeded_sampling_is_reproducible(backend: MLXBackend) -> None:
    ids = backend.tokenize("Once upon a time")
    hot = SamplingParams(temperature=1.0, top_p=0.9, seed=7)
    a = run(backend, 1, ids, sampling=hot)
    assert a == run(backend, 2, ids, sampling=hot)
    other = run(backend, 3, ids, sampling=SamplingParams(temperature=1.0, top_p=0.9, seed=8))
    assert a != other


def test_stop_token_and_length(backend: MLXBackend) -> None:
    ids = backend.tokenize("Once upon a time")
    free = run(backend, 1, ids, max_tokens=8)
    assert len(free) == 8
    stopped = run(
        backend, 2, ids, stop=StopConfig(max_tokens=8, stop_token_ids=frozenset({free[2]}))
    )
    assert stopped == free[:3]


def test_stop_string(backend: MLXBackend) -> None:
    ids = backend.tokenize("Once upon a time")
    free = run(backend, 1, ids, max_tokens=8)
    needle = backend.detokenize(free[:2]).strip()
    stopped = run(backend, 2, ids, stop=StopConfig(max_tokens=8, stop_strings=(needle,)))
    assert len(stopped) <= 2


def test_cache_bytes_match_model_config() -> None:
    # A dedicated backend with the prefix cache off: a prefix hit legitimately holds
    # an exactly-sized (unrounded) copy, which would change the bytes asserted here.
    mx.set_memory_limit(6 * 1024**3)
    b = MLXBackend.from_pretrained(MODEL, prefix_cache_entries=0)
    ids = b.tokenize("The capital of France is")
    b.add_sequence(1, ids, SamplingParams(), StopConfig(max_tokens=4))
    b.prefill(1, 1000)
    # mlx-lm grows the cache in 256-token steps, so allocated bytes are rounded up.
    allocated_tokens = -(-len(ids) // CACHE_STEP) * CACHE_STEP
    assert b.cache_bytes() == allocated_tokens * KV_BYTES_PER_TOKEN
    b.remove_sequence(1)
    assert b.cache_bytes() == 0

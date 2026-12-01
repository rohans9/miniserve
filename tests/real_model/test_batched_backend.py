"""Batched backend must reproduce the single-sequence reference. Run with `pytest -m mlx`."""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx
import pytest

from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.backends.mlx_batched_backend import BatchedMLXBackend

MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village near the sea, there lived",
    "1 + 1 =",
    "Write a haiku about autumn leaves falling softly on the quiet river:",
]
GREEDY = SamplingParams()

pytestmark = pytest.mark.mlx

Job = tuple[int, list[int], int, SamplingParams]  # (join_step, prompt, max_tokens, sampling)


@pytest.fixture(scope="module")
def backend() -> Iterator[BatchedMLXBackend]:
    mx.set_memory_limit(6 * 1024**3)
    yield BatchedMLXBackend.from_pretrained(MODEL)


def run_schedule(b: BatchedMLXBackend, jobs: list[Job], chunk: int = 1000) -> list[list[int]]:
    """Drive the backend the way the engine does: decode everything running, prefill the rest.

    A job is added at its join step, prefills `chunk` tokens per step, and starts decoding on
    the step after its prefill completes.
    """
    outputs: list[list[int]] = [[] for _ in jobs]
    prefilling: list[int] = []
    running: list[int] = []
    finished = 0
    step = 0
    while finished < len(jobs):
        for i, (join, prompt, n, sampling) in enumerate(jobs):
            if join == step:
                b.add_sequence(i, prompt, sampling, StopConfig(max_tokens=n))
                prefilling.append(i)
        decoding = list(running)
        for i in list(prefilling):
            if b.prefill(i, chunk).done:
                prefilling.remove(i)
                running.append(i)
        if decoding:
            for d in b.decode(decoding):
                outputs[d.seq_id].append(d.token)
                if d.finished:
                    running.remove(d.seq_id)
                    b.remove_sequence(d.seq_id)
                    finished += 1
        step += 1
        assert step < 10_000
    return outputs


def alone(b: BatchedMLXBackend, prompt: list[int], n: int, sampling: SamplingParams) -> list[int]:
    return run_schedule(b, [(0, prompt, n, sampling)])[0]


def test_batch_of_all_prompts_matches_alone(backend: BatchedMLXBackend) -> None:
    ids = [backend.tokenize(p) for p in PROMPTS]
    expected = [alone(backend, p, 20, GREEDY) for p in ids]
    got = run_schedule(backend, [(0, p, 20, GREEDY) for p in ids], chunk=4)
    assert got == expected
    assert backend.cache_bytes() == 0


def test_mid_flight_joins_and_different_lengths(backend: BatchedMLXBackend) -> None:
    ids = [backend.tokenize(p) for p in PROMPTS]
    lengths = [30, 12, 24, 6, 18]
    joins = [0, 0, 7, 12, 20]
    expected = [alone(backend, p, n, GREEDY) for p, n in zip(ids, lengths, strict=True)]
    jobs: list[Job] = [(j, p, n, GREEDY) for j, p, n in zip(joins, ids, lengths, strict=True)]
    assert run_schedule(backend, jobs, chunk=3) == expected
    assert backend.batch_size == 0
    assert backend.cache_bytes() == 0


def test_same_seed_same_output_alone_or_batched(backend: BatchedMLXBackend) -> None:
    ids = [backend.tokenize(p) for p in PROMPTS[:3]]
    hot = [SamplingParams(temperature=0.8, top_p=0.9, seed=100 + i) for i in range(3)]
    expected = [alone(backend, p, 20, s) for p, s in zip(ids, hot, strict=True)]
    jobs: list[Job] = [(i * 3, p, 20, s) for i, (p, s) in enumerate(zip(ids, hot, strict=True))]
    assert run_schedule(backend, jobs, chunk=4) == expected


def test_different_seeds_differ_and_temperature_zero_ignores_seed(
    backend: BatchedMLXBackend,
) -> None:
    p = backend.tokenize("Once upon a time")
    a = alone(backend, p, 20, SamplingParams(temperature=1.0, seed=1))
    b = alone(backend, p, 20, SamplingParams(temperature=1.0, seed=2))
    assert a != b
    assert alone(backend, p, 20, SamplingParams(seed=1)) == alone(
        backend, p, 20, SamplingParams(seed=2)
    )


def test_top_p_restricts_to_nucleus(backend: BatchedMLXBackend) -> None:
    p = backend.tokenize("The capital of France is")
    greedy = alone(backend, p, 10, GREEDY)
    tiny_top_p = alone(backend, p, 10, SamplingParams(temperature=1.0, top_p=1e-6, seed=5))
    assert tiny_top_p == greedy  # a vanishing nucleus keeps only the best token


def test_removing_a_running_sequence_keeps_the_others_correct(
    backend: BatchedMLXBackend,
) -> None:
    ids = [backend.tokenize(p) for p in PROMPTS[:3]]
    expected = [alone(backend, p, 12, GREEDY) for p in ids]
    for i, p in enumerate(ids):
        backend.add_sequence(i, p, GREEDY, StopConfig(max_tokens=12))
        while not backend.prefill(i, 1000).done:
            pass
    outs: list[list[int]] = [[], [], []]
    for d in backend.decode([0, 1, 2]):
        outs[d.seq_id].append(d.token)
    for d in backend.decode([0, 1, 2]):
        outs[d.seq_id].append(d.token)
    backend.remove_sequence(1)  # cancelled mid-flight
    for _ in range(10):
        for d in backend.decode([0, 2]):
            outs[d.seq_id].append(d.token)
    assert outs[0] == expected[0]
    assert outs[2] == expected[2]
    backend.remove_sequence(0)
    backend.remove_sequence(2)
    assert backend.cache_bytes() == 0


def test_decode_rejects_partial_batch(backend: BatchedMLXBackend) -> None:
    p = backend.tokenize("Once upon a time")
    for i in (0, 1):
        backend.add_sequence(i, p, GREEDY, StopConfig(max_tokens=5))
        backend.prefill(i, 1000)
    backend.decode([0, 1])
    with pytest.raises(ValueError, match="exactly the running"):
        backend.decode([0])
    backend.remove_sequence(0)
    backend.remove_sequence(1)


def test_saved_greedy_reference_matches_single_and_batched(backend: BatchedMLXBackend) -> None:
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "data/greedy_reference.json").read_text())
    cases = data["cases"]
    n = data["max_tokens"]
    expected = [c["tokens"] for c in cases]
    singles = [alone(backend, c["prompt_ids"], n, GREEDY) for c in cases]
    assert singles == expected
    batched = run_schedule(backend, [(i, c["prompt_ids"], n, GREEDY) for i, c in enumerate(cases)])
    assert batched == expected

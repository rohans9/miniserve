import random
from pathlib import Path

import pytest

from miniserve.loadgen import (
    Fixed,
    Mixed,
    Uniform,
    WorkloadSpec,
    bursty_arrivals,
    generate_trace,
    parse_length_dist,
    poisson_arrivals,
    prompt_tokens_for,
    read_trace,
    run_closed_loop,
    run_open_loop,
    sustained_arrivals,
    write_trace,
)
from miniserve.loadgen.trace import TraceEntry
from miniserve.metrics.records import RequestResult


def test_poisson_rate_and_order() -> None:
    times = poisson_arrivals(random.Random(1), rate=10.0, n=5000)
    assert times == sorted(times)
    assert 5000 / times[-1] == pytest.approx(10.0, rel=0.05)


def test_sustained_is_evenly_spaced() -> None:
    assert sustained_arrivals(4.0, 3) == [0.25, 0.5, 0.75]


def test_bursty_only_arrives_in_on_windows_and_matches_mean_rate() -> None:
    times = bursty_arrivals(random.Random(2), rate=5.0, n=3000, on_s=2.0, off_s=6.0)
    assert all((t % 8.0) < 2.0 for t in times)
    assert 3000 / times[-1] == pytest.approx(5.0, rel=0.15)


def test_length_distributions() -> None:
    rng = random.Random(0)
    assert Fixed(7).sample(rng) == 7
    assert all(10 <= Uniform(10, 20).sample(rng) <= 20 for _ in range(200))
    mixed = Mixed(((0.9, Fixed(8)), (0.1, Fixed(512))))
    samples = [mixed.sample(rng) for _ in range(2000)]
    assert set(samples) == {8, 512}
    assert 0.05 < samples.count(512) / 2000 < 0.15


@pytest.mark.parametrize(
    "spec", ["fixed:64", "uniform:16:128", "lognormal:64:0.6", "mixed:0.8=fixed:32+0.2=fixed:256"]
)
def test_parse_length_dist(spec: str) -> None:
    assert parse_length_dist(spec).sample(random.Random(0)) >= 1


@pytest.mark.parametrize("spec", ["", "fixed", "fixed:0", "uniform:5:2", "zipf:1"])
def test_parse_rejects_bad_specs(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_length_dist(spec)


def test_same_seed_same_trace_and_replay_is_identical(tmp_path: Path) -> None:
    spec = WorkloadSpec(n=50, rate=5.0, prompt=Uniform(8, 64), output=Uniform(4, 32), seed=11)
    trace = generate_trace(spec)
    assert trace == generate_trace(spec)
    assert trace != generate_trace(WorkloadSpec(n=50, rate=5.0, seed=12))
    path = tmp_path / "t.jsonl"
    write_trace(path, trace)
    assert read_trace(path) == trace


def test_prompt_tokens_are_deterministic_and_sized() -> None:
    entry = TraceEntry(1, 0.0, 20, 5, seed=3)
    assert prompt_tokens_for(entry) == prompt_tokens_for(entry)
    assert len(prompt_tokens_for(entry)) == 20


async def fake_send(entry: TraceEntry, t0: float) -> RequestResult:
    return RequestResult(entry.request_id, "completed", entry.prompt_len, 1, entry.arrival_time)


async def test_open_loop_keeps_scheduled_arrival_times() -> None:
    trace = generate_trace(WorkloadSpec(n=5, rate=100.0))
    results = await run_open_loop(trace, fake_send)
    assert [r.arrival_time for r in results] == [e.arrival_time for e in trace]


async def test_closed_loop_bounds_concurrency() -> None:
    import asyncio

    active = peak = 0

    async def send(entry: TraceEntry, t0: float) -> RequestResult:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return await fake_send(entry, t0)

    results = await run_closed_loop(generate_trace(WorkloadSpec(n=12, rate=1.0)), send, 3)
    assert peak == 3
    assert len(results) == 12

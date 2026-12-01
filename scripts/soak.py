"""Soak test: a few minutes of moderate Poisson load with mid-stream cancellations.

Checks that memory is flat in the last quarter of the run, that nothing leaks (blocks, KV bytes,
invariants) and that every request is accounted for. Exits non-zero if any check fails.
"""

import argparse
import asyncio
import contextlib
import csv
import json
import random
import time
from pathlib import Path

import mlx.core as mx

from _bench import SLO_TTFT_S, load_backend, machine_info, pressure_rose, thermal_state
from _common import DEFAULT_MODEL
from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.engine.service import EngineService
from miniserve.loadgen import (
    Uniform,
    WorkloadSpec,
    generate_trace,
    prompt_tokens_for,
    run_open_loop,
)
from miniserve.loadgen.trace import TraceEntry
from miniserve.metrics import RequestResult, summarize
from miniserve.metrics.process import current_rss_bytes
from miniserve.metrics.records import CANCELLED, COMPLETED, FAILED, REJECTED
from miniserve.sched_ref import SchedulerConfig

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks/results"
FLAT_TOLERANCE_BYTES = 32 * 2**20
SAMPLE_INTERVAL_S = 5.0
RSS_ABORT_BYTES = 8 * 1024**3


async def send(
    service: EngineService, entry: TraceEntry, t0: float, cancel_after: int | None
) -> RequestResult:
    sub = await service.submit(
        prompt_tokens_for(entry), StopConfig(entry.max_tokens), SamplingParams(seed=entry.seed)
    )
    if not sub.accepted:
        return RequestResult(
            entry.request_id, REJECTED, entry.prompt_len, 0, entry.arrival_time,
            finish_time=time.monotonic() - t0,
        )  # fmt: skip
    times: list[float] = []
    status = FAILED
    events = service.events(sub)
    try:
        async for event in events:
            if event.token is not None:
                times.append(time.monotonic() - t0)
                if cancel_after is not None and len(times) >= cancel_after:
                    status = CANCELLED
                    break
            if event.final is not None:
                status = event.final
    finally:
        await events.aclose()  # cancels the request when we stop early
    return RequestResult(
        entry.request_id,
        status if status in (COMPLETED, CANCELLED, FAILED) else FAILED,
        entry.prompt_len,
        len(times),
        entry.arrival_time,
        first_token_time=times[0] if times else None,
        finish_time=time.monotonic() - t0,
        token_times=tuple(times),
    )


async def sample_memory(
    samples: list[tuple[float, int, int]], stop: asyncio.Event, abort: asyncio.Event
) -> None:
    t0 = time.monotonic()
    while not stop.is_set():
        rss = current_rss_bytes()
        samples.append((time.monotonic() - t0, mx.get_active_memory(), rss))
        if rss > RSS_ABORT_BYTES or pressure_rose():
            print("memory watchdog tripped; aborting soak", flush=True)
            abort.set()
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), SAMPLE_INTERVAL_S)


def is_flat(samples: list[tuple[float, int, int]]) -> tuple[bool, int]:
    """Compare the last quarter's maximum active memory with the second quarter's maximum."""
    n = len(samples)
    if n < 8:
        return False, 0
    second = max(m for _, m, _ in samples[n // 4 : n // 2])
    last = max(m for _, m, _ in samples[3 * n // 4 :])
    return last - second <= FLAT_TOLERANCE_BYTES, last - second


async def main_async(args: argparse.Namespace) -> int:
    backend = load_backend(args.model)
    config = SchedulerConfig(
        total_blocks=4096, block_size=16, max_active_seqs=4, max_batch_tokens=512
    )
    n = int(args.duration * args.rate)
    trace = generate_trace(
        WorkloadSpec(n=n, rate=args.rate, prompt=Uniform(32, 128), output=Uniform(24, 64), seed=7)
    )
    rng = random.Random(11)
    cancel_after = {
        e.request_id: rng.randint(1, 8) if rng.random() < args.cancel_fraction else None
        for e in trace
    }

    service = EngineService(backend, config)
    await service.start()
    samples: list[tuple[float, int, int]] = []
    stop, abort = asyncio.Event(), asyncio.Event()
    sampler = asyncio.create_task(sample_memory(samples, stop, abort))

    async def one(entry: TraceEntry, t0: float) -> RequestResult:
        return await send(service, entry, t0, cancel_after[entry.request_id])

    runner = asyncio.create_task(run_open_loop(trace, one))
    aborter = asyncio.create_task(abort.wait())
    await asyncio.wait({runner, aborter}, return_when=asyncio.FIRST_COMPLETED)
    aborted = abort.is_set()
    if aborted:
        runner.cancel()
    aborter.cancel()
    results = [] if aborted else runner.result()

    for _ in range(300):  # let the engine drain
        s = service.status()
        if s["queued"] == 0 and s["active"] == 0:
            break
        await asyncio.sleep(0.1)
    status = service.status()
    stop.set()
    await sampler
    await service.stop()

    counts = {
        k: sum(r.status == k for r in results) for k in (COMPLETED, CANCELLED, REJECTED, FAILED)
    }
    flat, growth = is_flat(samples)
    checks = {
        "not_aborted": not aborted,
        "all_requests_accounted": sum(counts.values()) == n,
        "scheduler_counts_match": (
            status["completed"] + status["cancelled"] + status["rejected"] + status["failed"] == n
        ),
        "no_failures": counts[FAILED] == 0,
        "blocks_released": status["blocks_used"] == 0,
        "kv_bytes_released": backend.cache_bytes() == 0,
        "memory_flat": flat,
    }
    try:
        service.check_invariants()
        checks["invariants_hold"] = True
    except (AssertionError, ValueError):
        checks["invariants_hold"] = False

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "soak_memory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "mlx_active_bytes", "rss_bytes"])
        writer.writerows(samples)
    summary = summarize(results, SLO_TTFT_S)
    report = {
        "machine": machine_info(),
        "duration_s": args.duration,
        "rate": args.rate,
        "cancel_fraction": args.cancel_fraction,
        "requests": n,
        "counts": counts,
        "last_quarter_growth_bytes": growth,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "summary": summary.as_dict(),
        "checks": checks,
        "thermal_after": thermal_state(),
    }
    (RESULTS / "soak_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--duration", type=float, default=180.0, help="seconds of offered load")
    parser.add_argument("--rate", type=float, default=2.0, help="requests per second")
    parser.add_argument("--cancel-fraction", type=float, default=0.1)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()

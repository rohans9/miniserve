"""Scheduler overhead per iteration, Python reference vs Rust core (no model involved).

Each iteration is `plan` + `update` for a steady batch: `active` sequences decoding, finished
sequences replaced from a deep queue so admission runs every iteration. Outputs for `update`
are prebuilt, so the timing is the scheduler call itself, including the Python wrapper cost.

Usage: python scripts/scheduler_overhead.py [--iterations 3000] [--repeats 5]
Writes benchmarks/results/scheduler_overhead.csv.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from collections.abc import Callable
from pathlib import Path

from miniserve.backends.base import DecodeOutput, PrefillOutput, StopConfig
from miniserve.engine.request import Request
from miniserve.sched_ref import Scheduler, SchedulerConfig
from miniserve.sched_ref.protocol import SchedulerLike
from miniserve.sched_ref.rust_scheduler import RustScheduler, rust_available

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
PROMPT, MAX_TOKENS = 16, 48


def request(rid: int) -> Request:
    return Request(rid, tuple(range(1, PROMPT + 1)), 0.0, StopConfig(max_tokens=MAX_TOKENS))


def measure(
    factory: Callable[[SchedulerConfig], SchedulerLike], active: int, iterations: int
) -> float:
    """Median-able sample: mean microseconds per iteration for one run."""
    config = SchedulerConfig(
        total_blocks=64 * active,
        block_size=16,
        max_active_seqs=active,
        max_batch_tokens=active * (PROMPT + 1) + 1,
        max_queue=4 * active,
        max_bypass=8,
    )
    sched = factory(config)
    next_id = 0
    for _ in range(config.max_queue):
        sched.submit(request(next_id), 0.0)
        next_id += 1
    elapsed = 0.0
    now = 0.0
    for _ in range(iterations):
        t0 = time.perf_counter()
        plan = sched.plan(now)
        t1 = time.perf_counter()
        prefill = [PrefillOutput(w.seq_id, w.tokens, True) for w in plan.prefill]
        decode = []
        for sid in plan.decode:
            seq = sched.get(sid)
            done = len(seq.output_tokens) + 1 >= MAX_TOKENS
            decode.append(DecodeOutput(sid, 7, done, "length" if done else None))
        now += 0.008
        t2 = time.perf_counter()
        sched.update(prefill, decode, now)
        sched.take_released()
        sched.drain_finished()
        t3 = time.perf_counter()
        elapsed += (t1 - t0) + (t3 - t2)
        while sched.stats().queued < config.max_queue:
            sched.submit(request(next_id), now)
            next_id += 1
    return 1e6 * elapsed / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--actives", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    args = parser.parse_args()
    if not rust_available():
        raise SystemExit("build the extension first: maturin develop --release (rust/miniserve-py)")

    impls: dict[str, Callable[[SchedulerConfig], SchedulerLike]] = {
        "python": Scheduler,
        "rust": RustScheduler,
    }
    rows = []
    for active in args.actives:
        for name, factory in impls.items():
            measure(factory, active, 200)  # warm-up
            samples = [measure(factory, active, args.iterations) for _ in range(args.repeats)]
            rows.append(
                {
                    "impl": name,
                    "active_seqs": active,
                    "iterations": args.iterations,
                    "repeats": args.repeats,
                    "us_per_iteration_median": statistics.median(samples),
                    "us_per_iteration_min": min(samples),
                    "us_per_iteration_max": max(samples),
                }
            )
            print(f"active={active:4d} {name:6s} median {statistics.median(samples):9.2f} us/iter")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "scheduler_overhead.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

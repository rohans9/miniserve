"""Real-model chunked-prefill benchmark vs simulator.

Sweeps `max_batch_tokens` (64, 128, 256, 512, 2048) on the real MLX backend and replays the
identical saved trace through the fitted simulator (`cost_model.json`). Uses a mixed workload
with 20% long (1024-token) prompts at 4 req/s so decode stalls show up directly in ITL p99.

Usage: .venv/bin/python scripts/bench_chunked_prefill.py [--repeats 2] [--cooldown 5]
Writes benchmarks/results/real_chunked_prefill.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from _bench import (
    SLO_TTFT_S,
    WatchdogTripped,
    load_backend,
    machine_info,
    run_real,
    thermal_state,
    wait_for_calm,
)
from _common import DEFAULT_MODEL
from miniserve.backends.base import DecodeOutput, StopConfig
from miniserve.backends.cost_model import CostModel
from miniserve.engine.request import Request
from miniserve.engine.simulator import Simulator
from miniserve.loadgen import Fixed, Mixed, Uniform, WorkloadSpec, generate_trace, prompt_tokens_for
from miniserve.loadgen.trace import TraceEntry, write_trace
from miniserve.metrics import RequestResult, summarize, write_results_csv
from miniserve.metrics.summary import percentile
from miniserve.sched_ref import SchedulerConfig

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
BUDGETS = (64, 128, 256, 512, 2048)
SEED = 20260201
SPEC = WorkloadSpec(
    n=24,
    rate=4.0,
    prompt=Mixed(((0.8, Uniform(16, 64)), (0.2, Fixed(1024)))),
    output=Uniform(32, 64),
    seed=SEED + 50,
)
WARMUP = WorkloadSpec(n=4, rate=8.0, seed=1)
MAX_ATTEMPTS = 3


def row_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return (str(row["kind"]), int(row["max_batch_tokens"]), str(row["repeat"]))


def write_merged(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    merged: dict[tuple[str, int, str], dict[str, Any]] = {}
    if path.exists():
        with path.open(newline="") as f:
            for existing in csv.DictReader(f):
                merged[row_key(existing)] = existing
    for row in rows:
        merged[row_key(row)] = row
    ordered = sorted(merged.values(), key=row_key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(ordered)


def summarize_with_tails(
    results: Sequence[RequestResult],
    budget: int,
    kind: str,
    repeat: int | str,
    *,
    peak_cache_bytes: int = 0,
    scheduler_ms_per_iteration: float = 0.0,
) -> dict[str, Any]:
    s = summarize(results, SLO_TTFT_S)
    done = [r for r in results if r.status == "completed"]
    itls_ms = [x * 1000.0 for r in done for x in r.inter_token_latencies]
    return {
        "kind": kind,
        "max_batch_tokens": budget,
        "repeat": repeat,
        "requests": s.requests,
        "completed": s.completed,
        "rejected": s.rejected,
        "ttft_p50": s.ttft_p50,
        "ttft_p95": s.ttft_p95,
        "ttft_p99": s.ttft_p99,
        "itl_mean_ms": s.itl_mean * 1000.0,
        "itl_p50_ms": percentile(itls_ms, 50),
        "itl_p95_ms": percentile(itls_ms, 95),
        "itl_p99_ms": percentile(itls_ms, 99),
        "itl_max_ms": max(itls_ms) if itls_ms else float("nan"),
        "e2e_p95": s.e2e_p95,
        "output_tokens_per_s": s.output_tokens_per_s,
        "goodput_per_s": s.goodput_per_s,
        "duration_s": s.duration_s,
        "peak_cache_bytes": peak_cache_bytes,
        "scheduler_ms_per_iteration": scheduler_ms_per_iteration,
    }


def simulate_budget(
    budget: int, trace: Sequence[TraceEntry], cost: CostModel
) -> list[RequestResult]:
    last_emit: dict[int, float] = {}
    token_times: dict[int, list[float]] = {}

    def on_tokens(now: float, decode: Sequence[DecodeOutput]) -> None:
        for d in decode:
            token_times.setdefault(d.seq_id, []).append(now)
            last_emit[d.seq_id] = now

    reqs = [
        Request(e.request_id, tuple(prompt_tokens_for(e)), e.arrival_time, StopConfig(e.max_tokens))
        for e in trace
    ]
    cfg = SchedulerConfig(
        total_blocks=4096,
        block_size=16,
        max_active_seqs=4,
        max_batch_tokens=budget,
        max_queue=32,
    )
    sim = Simulator(cfg, cost, on_tokens=on_tokens).run(reqs)
    return [
        RequestResult(
            r.request_id,
            r.state.name.lower(),
            r.prompt_tokens,
            r.output_tokens,
            r.arrival_time,
            r.first_token_time,
            r.finish_time,
            token_times=tuple(token_times.get(r.request_id, ())),
        )
        for r in sim.records
    ]


async def main_async(args: argparse.Namespace) -> None:
    cost_data = json.loads((RESULTS / "cost_model.json").read_text())
    cost = CostModel(
        cost_data["fixed"], cost_data["per_decode_seq"], cost_data["per_prefill_token"]
    )

    trace = generate_trace(SPEC)
    (RESULTS / "traces").mkdir(parents=True, exist_ok=True)
    (RESULTS / "requests").mkdir(parents=True, exist_ok=True)
    write_trace(RESULTS / "traces" / "chunked_prefill_rate4.jsonl", trace)
    (RESULTS / "machine.json").write_text(json.dumps(machine_info(), indent=2) + "\n")

    long_count = sum(1 for e in trace if e.prompt_len > 128)
    print(f"trace ready: {len(trace)} requests ({long_count} long 1024-tok prompts)", flush=True)

    backend = load_backend(args.model)
    base_cfg = SchedulerConfig(
        total_blocks=4096, block_size=16, max_active_seqs=4, max_batch_tokens=512, max_queue=32
    )
    await wait_for_calm()
    await run_real(backend, base_cfg, generate_trace(WARMUP))  # discarded warm-up

    schedule = [(b, r) for r in range(1, args.repeats + 1) for b in BUDGETS]
    random.Random(SEED).shuffle(schedule)

    real_rows: list[dict[str, Any]] = []
    sim_rows: list[dict[str, Any]] = []
    for i, (budget, repeat) in enumerate(schedule, 1):
        cfg = SchedulerConfig(
            total_blocks=4096,
            block_size=16,
            max_active_seqs=4,
            max_batch_tokens=budget,
            max_queue=32,
        )
        outcome = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if not await wait_for_calm():
                raise SystemExit("memory pressure stayed high; stopping")
            try:
                outcome = await run_real(backend, cfg, trace)
                break
            except WatchdogTripped as exc:
                print(f"  watchdog tripped ({exc}); attempt {attempt}/{MAX_ATTEMPTS}", flush=True)
        if outcome is None:
            raise SystemExit(f"watchdog tripped {MAX_ATTEMPTS} times; stopping")
        if outcome.blocks_used_at_end or outcome.cache_bytes_at_end:
            raise SystemExit(f"leak after budget={budget}: {outcome.blocks_used_at_end} blocks")
        out_path = RESULTS / "requests" / f"chunked_b{budget}_r{repeat}.csv"
        write_results_csv(out_path, outcome.results)
        row = summarize_with_tails(
            outcome.results,
            budget,
            "measured",
            repeat,
            peak_cache_bytes=outcome.peak_cache_bytes,
            scheduler_ms_per_iteration=outcome.scheduler_overhead_per_iteration_ms,
        )
        real_rows.append(row)
        print(
            f"[{i}/{len(schedule)}] budget={budget:4d} r{repeat}: "
            f"tok/s={row['output_tokens_per_s']:6.1f}  ttft95={row['ttft_p95']:5.2f}s  "
            f"itl_p99={row['itl_p99_ms']:5.1f}ms  itl_max={row['itl_max_ms']:5.1f}ms",
            flush=True,
        )
        write_merged(RESULTS / "real_chunked_prefill.csv", real_rows)
        await asyncio.sleep(args.cooldown)

    for budget in BUDGETS:
        sim_res = simulate_budget(budget, trace, cost)
        sim_rows.append(summarize_with_tails(sim_res, budget, "simulated", "simulated"))

    write_merged(RESULTS / "real_chunked_prefill.csv", sim_rows)
    print(f"wrote {RESULTS / 'real_chunked_prefill.csv'}")
    print(f"thermal after run: {thermal_state()}")
    print(f"finished at {time.strftime('%H:%M:%S')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=5.0)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()

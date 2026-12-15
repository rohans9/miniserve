"""Real-model benchmark: sequential vs static vs continuous batching, load sweep, length mix and
admission ablations. Also replays each trace through the simulator with the fitted cost model.

Two admission experiments:
- ablation: the original 48-block budget with max_active_seqs=4. Measured null: the active limit
  binds before memory, so no policy differs (kept for the record).
- ablation_binding: the fix — heavier 60/40 short/512-tok mix at 6 req/s with max_active_seqs=8,
  so the same 48-block budget binds. Long requests reserve 36 of 48 blocks.

Runs are short and randomized, with a discarded warm-up and a cooldown between runs.
"""

import argparse
import asyncio
import csv
import json
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from _bench import (
    SLO_TTFT_S,
    RunOutcome,
    WatchdogTripped,
    load_backend,
    machine_info,
    run_real,
    thermal_state,
    wait_for_calm,
)
from _common import DEFAULT_MODEL
from miniserve.backends.base import StopConfig
from miniserve.backends.cost_model import CostModel
from miniserve.backends.kv_accounting import KVShape
from miniserve.engine.request import Request
from miniserve.engine.simulator import SimulationResult, Simulator
from miniserve.loadgen import Fixed, Mixed, Uniform, WorkloadSpec, generate_trace, prompt_tokens_for
from miniserve.loadgen.trace import TraceEntry, write_trace
from miniserve.metrics import RequestResult, summarize, write_results_csv
from miniserve.sched_ref import SchedulerConfig

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks/results"
KV_BYTES_PER_TOKEN = KVShape(layers=16, kv_heads=8, head_dim=64).bytes_per_token
MAX_ATTEMPTS = 3
SEED = 20260201

BASE = SchedulerConfig(total_blocks=4096, block_size=16, max_active_seqs=4, max_batch_tokens=512)
MODES = {
    "sequential": replace(BASE, max_active_seqs=1),
    "static": replace(BASE, static_batching=True),
    "continuous": BASE,
}
RATES = (1.0, 2.0, 4.0, 8.0)
UNIFORM = WorkloadSpec(n=16, rate=1.0, prompt=Uniform(32, 128), output=Uniform(24, 64), seed=SEED)
SHORT_LONG = WorkloadSpec(
    n=16,
    rate=3.0,
    prompt=Mixed(((0.8, Uniform(16, 64)), (0.2, Fixed(512)))),
    output=Mixed(((0.8, Uniform(16, 32)), (0.2, Fixed(96)))),
    seed=SEED + 1,
)
CONSTRAINED = WorkloadSpec(
    n=16,
    rate=4.0,
    prompt=Mixed(((0.7, Fixed(64)), (0.3, Fixed(320)))),
    output=Mixed(((0.7, Fixed(32)), (0.3, Fixed(64)))),
    seed=SEED + 2,
)
CONSTRAINED_BLOCKS = 48  # 768 tokens, about 24 MiB of KV
ABLATIONS = {
    "memory_aware": replace(BASE, total_blocks=CONSTRAINED_BLOCKS, max_bypass=8),
    "strict_fifo": replace(BASE, total_blocks=CONSTRAINED_BLOCKS, max_bypass=0),
    "no_admission_control": replace(BASE, total_blocks=4096),
}
# A binding variant of the ablation: with 512+64-token long requests (36 blocks each) arriving
# at 40% of 6 req/s and max_active_seqs=8, the 48-block budget binds and the policies diverge.
BINDING_BLOCKS = 48
BINDING = WorkloadSpec(
    n=24,
    rate=6.0,
    prompt=Mixed(((0.6, Fixed(64)), (0.4, Fixed(512)))),
    output=Mixed(((0.6, Fixed(32)), (0.4, Fixed(64)))),
    seed=SEED + 3,
)
ABLATION_BINDING = {
    "memory_aware": replace(BASE, total_blocks=BINDING_BLOCKS, max_active_seqs=8, max_bypass=8),
    "strict_fifo": replace(BASE, total_blocks=BINDING_BLOCKS, max_active_seqs=8, max_bypass=0),
    "no_admission_control": replace(BASE, total_blocks=4096, max_active_seqs=8),
}


@dataclass(frozen=True)
class Cell:
    experiment: str
    variant: str
    rate: float
    config: SchedulerConfig
    spec: WorkloadSpec
    budget_blocks: int | None = None  # the budget the variant is judged against


def build_cells(only: set[str]) -> list[Cell]:
    cells: list[Cell] = []
    if "sweep" in only:
        for rate in RATES:
            for mode, cfg in MODES.items():
                cells.append(Cell("sweep", mode, rate, cfg, replace(UNIFORM, rate=rate)))
    if "mix" in only:
        for mode, cfg in MODES.items():
            cells.append(Cell("mix", mode, SHORT_LONG.rate, cfg, SHORT_LONG))
    if "ablation" in only:
        for name, cfg in ABLATIONS.items():
            cells.append(
                Cell("ablation", name, CONSTRAINED.rate, cfg, CONSTRAINED, CONSTRAINED_BLOCKS)
            )
    if "ablation_binding" in only:
        for name, cfg in ABLATION_BINDING.items():
            cells.append(Cell("ablation_binding", name, BINDING.rate, cfg, BINDING, BINDING_BLOCKS))
    return cells


def scaled(spec: WorkloadSpec, n: int | None) -> WorkloadSpec:
    return replace(spec, n=n) if n else spec


def simulate(cell: Cell, trace: list[TraceEntry], cost: CostModel) -> list[RequestResult]:
    requests = [
        Request(e.request_id, tuple(prompt_tokens_for(e)), e.arrival_time, StopConfig(e.max_tokens))
        for e in trace
    ]
    sim: SimulationResult = Simulator(cell.config, cost).run(requests)
    return [
        RequestResult(
            r.request_id,
            r.state.name.lower(),
            r.prompt_tokens,
            r.output_tokens,
            r.arrival_time,
            r.first_token_time,
            r.finish_time,
        )
        for r in sim.records
    ]


def row_for(cell: Cell, repeat: int | str, outcome: RunOutcome) -> dict[str, Any]:
    s = outcome.summary
    budget_bytes = (
        cell.budget_blocks * cell.config.block_size * KV_BYTES_PER_TOKEN
        if cell.budget_blocks
        else 0
    )
    return {
        "experiment": cell.experiment,
        "variant": cell.variant,
        "rate": cell.rate,
        "repeat": repeat,
        **s.as_dict(),
        "peak_mlx_bytes": outcome.peak_mlx_bytes,
        "peak_rss_bytes": outcome.peak_rss_bytes,
        "peak_cache_bytes": outcome.peak_cache_bytes,
        "peak_blocks_used": outcome.peak_blocks_used,
        "kv_budget_bytes": budget_bytes,
        "mean_block_utilization": outcome.mean_block_utilization,
        "mean_internal_fragmentation": outcome.mean_internal_fragmentation,
        "scheduler_ms_per_iteration": outcome.scheduler_overhead_per_iteration_ms,
        "iterations": outcome.iterations,
        "blocks_used_at_end": outcome.blocks_used_at_end,
        "cache_bytes_at_end": outcome.cache_bytes_at_end,
    }


def row_key(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (str(row["experiment"]), str(row["variant"]), str(row["rate"]), str(row["repeat"]))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Merge rows into `path` keyed by (experiment, variant, rate, repeat).

    Sessions split with --only each write their own rows; merging keeps earlier sessions
    intact and lets a rerun replace exactly the rows it redid.
    """
    if not rows:
        return
    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}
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


async def main_async(args: argparse.Namespace) -> None:
    cells = build_cells(set(args.only))
    cost_data = json.loads((RESULTS / "cost_model.json").read_text())
    cost = CostModel(
        cost_data["fixed"], cost_data["per_decode_seq"], cost_data["per_prefill_token"]
    )

    backend = load_backend(args.model)
    (RESULTS / "requests").mkdir(parents=True, exist_ok=True)
    (RESULTS / "traces").mkdir(parents=True, exist_ok=True)
    (RESULTS / "machine.json").write_text(json.dumps(machine_info(), indent=2) + "\n")

    traces: dict[tuple[str, float], list[TraceEntry]] = {}
    for c in cells:
        key = (c.experiment, c.rate)
        if key not in traces:
            traces[key] = generate_trace(scaled(c.spec, args.requests))
            write_trace(RESULTS / "traces" / f"{c.experiment}_rate{c.rate:g}.jsonl", traces[key])

    warm = generate_trace(WorkloadSpec(n=4, rate=8.0, seed=1))
    await wait_for_calm()
    await run_real(backend, BASE, warm)  # discarded warm-up

    schedule = [(c, r) for c in cells for r in range(1, args.repeats + 1)]
    random.Random(SEED).shuffle(schedule)
    rows: list[dict[str, Any]] = []
    sim_rows: list[dict[str, Any]] = []
    for i, (cell, repeat) in enumerate(schedule, 1):
        trace = traces[(cell.experiment, cell.rate)]
        outcome = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if not await wait_for_calm():
                raise SystemExit("memory pressure stayed high; stopping")
            try:
                outcome = await run_real(backend, cell.config, trace)
                break
            except WatchdogTripped as exc:
                print(f"  watchdog tripped ({exc}); attempt {attempt}/{MAX_ATTEMPTS}", flush=True)
        if outcome is None:
            raise SystemExit(f"watchdog tripped {MAX_ATTEMPTS} times; stopping")
        if outcome.blocks_used_at_end or outcome.cache_bytes_at_end:
            raise SystemExit(f"leak after {cell}: {outcome.blocks_used_at_end} blocks")
        run_id = f"{cell.experiment}_{cell.variant}_rate{cell.rate:g}_r{repeat}"
        write_results_csv(RESULTS / "requests" / f"{run_id}.csv", outcome.results)
        rows.append(row_for(cell, repeat, outcome))
        print(
            f"[{i}/{len(schedule)}] {run_id}: {outcome.summary.output_tokens_per_s:6.1f} tok/s  "
            f"ttft p95 {outcome.summary.ttft_p95:6.2f}s  e2e p95 {outcome.summary.e2e_p95:6.2f}s  "
            f"peak kv {outcome.peak_cache_bytes / 2**20:5.1f} MiB",
            flush=True,
        )
        write_rows(RESULTS / "runs.csv", rows)
        await asyncio.sleep(args.cooldown)

    for cell in cells:
        sim = simulate(cell, traces[(cell.experiment, cell.rate)], cost)
        outcome = RunOutcome(sim, summarize(sim, SLO_TTFT_S))
        sim_rows.append(row_for(cell, "simulated", outcome))
    write_rows(RESULTS / "sim_runs.csv", sim_rows)
    print(f"thermal after run: {thermal_state()}")
    print(f"finished at {time.strftime('%H:%M:%S')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--only", nargs="+", default=["sweep", "mix", "ablation", "ablation_binding"]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--requests", type=int, default=0, help="override requests per trace")
    parser.add_argument("--cooldown", type=float, default=3.0)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()

"""Simulated Tier 2 ablations: chunked-prefill budget and KV block size.

Everything here is SIMULATED: requests are replayed on a virtual clock using the cost model
fitted to real MLX step times (`benchmarks/results/cost_model.json`). Label results accordingly.

- chunked-prefill: sweep `max_batch_tokens` (the per-iteration prefill budget) on a workload
  with 20% long (1024-token) prompts at 4 requests/s. Small budgets chunk the long prompts so
  decode steps are not stalled.
- block-size: sweep `block_size` at a fixed KV budget in tokens, reporting rejections,
  throughput, tail latency and internal fragmentation from rounding reservations up.

Usage: python scripts/sim_ablations.py [--repeats 5]
Writes benchmarks/results/sim_chunked_prefill.csv and sim_block_size.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from miniserve.backends.base import DecodeOutput
from miniserve.backends.cost_model import CostModel
from miniserve.engine.request import Request
from miniserve.engine.simulator import RequestRecord, Simulator
from miniserve.engine.states import RequestState
from miniserve.loadgen.lengths import Fixed, Mixed, Uniform
from miniserve.loadgen.trace import TraceEntry, WorkloadSpec, generate_trace
from miniserve.metrics.summary import percentile
from miniserve.sched_ref import SchedulerConfig

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
CHUNK_BUDGETS = (16, 32, 64, 128, 256, 512, 2048)
BLOCK_SIZES = (1, 4, 8, 16, 32, 64, 128)
KV_BUDGET_TOKENS = 2048


def load_cost() -> CostModel:
    data = json.loads((RESULTS / "cost_model.json").read_text())
    return CostModel(data["fixed"], data["per_decode_seq"], data["per_prefill_token"])


def to_requests(trace: Sequence[TraceEntry]) -> list[Request]:
    from miniserve.backends.base import StopConfig

    return [
        Request(
            e.request_id,
            tuple(range(1, e.prompt_len + 1)),
            e.arrival_time,
            StopConfig(max_tokens=e.max_tokens),
        )
        for e in trace
    ]


def run(
    config: SchedulerConfig, trace: Sequence[TraceEntry], cost: CostModel
) -> tuple[list[RequestRecord], list[float], float]:
    """Returns request records, inter-token gaps, and the end time of the simulation."""
    last_emit: dict[int, float] = {}
    gaps: list[float] = []

    def on_tokens(now: float, decode: Sequence[DecodeOutput]) -> None:
        for d in decode:
            if d.seq_id in last_emit:
                gaps.append(now - last_emit[d.seq_id])
            last_emit[d.seq_id] = now

    result = Simulator(config, cost, on_tokens=on_tokens).run(to_requests(trace))
    return list(result.records), gaps, result.end_time


def metrics(
    records: list[RequestRecord], gaps: list[float], end_time: float, first_arrival: float
) -> dict[str, float]:
    done = [r for r in records if r.state is RequestState.COMPLETED]
    ttft = [r.first_token_time - r.arrival_time for r in done if r.first_token_time is not None]
    e2e = [r.finish_time - r.arrival_time for r in done if r.finish_time is not None]
    tokens = sum(r.output_tokens for r in done)
    span = max(end_time - first_arrival, 1e-9)
    return {
        "completed": len(done),
        "rejected": sum(r.state is RequestState.REJECTED for r in records),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "itl_p50": percentile(gaps, 50),
        "itl_p95": percentile(gaps, 95),
        "itl_p99": percentile(gaps, 99),
        "itl_p999": percentile(gaps, 99.9),
        "e2e_p95": percentile(e2e, 95),
        "tokens_per_s": tokens / span,
    }


def median_rows(samples: list[dict[str, float]]) -> dict[str, float]:
    return {k: statistics.median(s[k] for s in samples) for k in samples[0]}


def chunked_prefill(cost: CostModel, repeats: int) -> list[dict[str, Any]]:
    rows = []
    for budget in CHUNK_BUDGETS:
        samples = []
        for seed in range(repeats):
            spec = WorkloadSpec(
                n=300,
                rate=4.0,
                prompt=Mixed(((0.8, Uniform(16, 64)), (0.2, Fixed(1024)))),
                output=Uniform(32, 64),
                seed=seed,
            )
            trace = generate_trace(spec)
            config = SchedulerConfig(
                total_blocks=4096,
                block_size=16,
                max_active_seqs=4,
                max_batch_tokens=budget,
                max_queue=256,
            )
            records, gaps, end = run(config, trace, cost)
            samples.append(metrics(records, gaps, end, trace[0].arrival_time))
        rows.append({"max_batch_tokens": budget, "repeats": repeats, **median_rows(samples)})
        print(
            f"budget={budget:5d} itl_p95={rows[-1]['itl_p95'] * 1000:7.1f} ms "
            f"ttft_p95={rows[-1]['ttft_p95']:.3f} s tok/s={rows[-1]['tokens_per_s']:.1f}"
        )
    return rows


def block_size(cost: CostModel, repeats: int) -> list[dict[str, Any]]:
    rows = []
    for bs in BLOCK_SIZES:
        samples = []
        for seed in range(repeats):
            spec = WorkloadSpec(
                n=200,
                rate=6.0,
                prompt=Uniform(8, 200),
                output=Uniform(8, 120),
                seed=seed,
            )
            trace = generate_trace(spec)
            config = SchedulerConfig(
                total_blocks=KV_BUDGET_TOKENS // bs,
                block_size=bs,
                max_active_seqs=8,
                max_batch_tokens=512,
                max_queue=16,
            )
            records, gaps, end = run(config, trace, cost)
            m = metrics(records, gaps, end, trace[0].arrival_time)
            admitted = [t for t in trace if _was_served(records, t.request_id)]
            reserved = sum(t.prompt_len + t.max_tokens for t in admitted)
            held = sum(math.ceil((t.prompt_len + t.max_tokens) / bs) * bs for t in admitted)
            m["internal_fragmentation"] = 1 - reserved / held if held else 0.0
            m["rejection_rate"] = m["rejected"] / len(trace)
            samples.append(m)
        rows.append(
            {
                "block_size": bs,
                "total_blocks": KV_BUDGET_TOKENS // bs,
                "repeats": repeats,
                **median_rows(samples),
            }
        )
        r = rows[-1]
        print(
            f"block_size={bs:4d} rejection={r['rejection_rate']:.3f} "
            f"frag={r['internal_fragmentation']:.3f} tok/s={r['tokens_per_s']:.1f}"
        )
    return rows


def _was_served(records: list[RequestRecord], request_id: int) -> bool:
    return any(r.request_id == request_id and r.state is not RequestState.REJECTED for r in records)


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    cost = load_cost()
    write(RESULTS / "sim_chunked_prefill.csv", chunked_prefill(cost, args.repeats))
    write(RESULTS / "sim_block_size.csv", block_size(cost, args.repeats))


if __name__ == "__main__":
    main()

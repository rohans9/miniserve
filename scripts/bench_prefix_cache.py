"""Real-model prefix-cache benchmark: shared 512-token system prefix vs no caching.

Variants (all on the same trace, mean-of-repeats per cell):
- control_distinct_on: prefix cache on, but prompts share nothing (overhead check).
- prefix_cache_on:      prefix cache on, every prompt = shared ~512-token prefix + unique
                        56-128-token suffix. Later requests reuse the prefix KV.
- prefix_cache_off:     prefix cache disabled, same shared-prefix prompts.

The `on` and control variants share one backend instance (cache entries=8, control runs
first so its distinct entries do not evict the shared-prefix entries used later); the `off`
variant gets its own backend with entries=0. Each variant rebuild starts cold.

Usage: .venv/bin/python scripts/bench_prefix_cache.py [--repeats 2] [--cooldown 5]
Writes benchmarks/results/prefix_cache.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx

from _bench import (
    RunOutcome,
    WatchdogTripped,
    load_backend,
    machine_info,
    run_real,
    thermal_state,
    wait_for_calm,
)
from _common import DEFAULT_MODEL
from miniserve.loadgen import Uniform, WorkloadSpec, generate_trace
from miniserve.loadgen.trace import TraceEntry, write_trace
from miniserve.sched_ref import SchedulerConfig

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
SEED = 20260201
SPEC = WorkloadSpec(
    n=24,
    rate=4.0,
    prompt=Uniform(576, 640),  # ~512-token shared prefix + 56-128-token unique suffix
    output=Uniform(32, 64),
    seed=SEED + 60,
)
WARMUP = WorkloadSpec(n=4, rate=8.0, seed=1)
SHARED_TEXT = "You are a careful assistant. Answer concisely and correctly. " * 30
CONFIG = SchedulerConfig(
    total_blocks=4096, block_size=16, max_active_seqs=4, max_batch_tokens=512, max_queue=32
)
MAX_ATTEMPTS = 3


def row_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return (str(row["variant"]), str(row["repeat"]))


def write_merged(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    merged: dict[tuple[str, str], dict[str, Any]] = {}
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


def shared_prefix_ids(b: Any) -> list[int]:
    """Exactly 512 tokens: whole repetitions of the shared text, truncated to the target."""
    ids: list[int] = []
    while len(ids) < 512:
        ids.extend(b.tokenize(SHARED_TEXT))
    return ids[:512]


def shared_prompt_builder(
    shared: Sequence[int],
) -> Callable[[TraceEntry], list[int]]:
    """Shared prefix + a deterministic unique suffix sized to the entry's prompt length."""

    def build(entry: TraceEntry) -> list[int]:
        rng = random.Random(entry.seed)
        suffix_len = max(entry.prompt_len - len(shared), 1)
        return list(shared) + [rng.randrange(1000, 30000) for _ in range(suffix_len)]

    return build


def row_for(
    variant: str,
    repeat: int,
    outcome: RunOutcome,
    stats_before: dict[str, int],
    stats_after: dict[str, int],
    prefix_cache_bytes: int = 0,
) -> dict[str, Any]:
    s = outcome.summary
    done = [r for r in outcome.results if r.status == "completed"]
    prompt_tokens = sum(r.prompt_tokens for r in done)
    reused = stats_after["tokens_reused"] - stats_before["tokens_reused"]
    return {
        "variant": variant,
        "repeat": repeat,
        "requests": s.requests,
        "completed": s.completed,
        "output_tokens_per_s": s.output_tokens_per_s,
        "goodput_per_s": s.goodput_per_s,
        "ttft_p50": s.ttft_p50,
        "ttft_p95": s.ttft_p95,
        "ttft_p99": s.ttft_p99,
        "e2e_p95": s.e2e_p95,
        "itl_p95": s.itl_p95,
        "duration_s": s.duration_s,
        "prefix_hits": stats_after["hits"] - stats_before["hits"],
        "prefix_tokens_reused": reused,
        "prefix_hit_fraction": reused / prompt_tokens if prompt_tokens else 0.0,
        "peak_cache_bytes": outcome.peak_cache_bytes,
        "blocks_used_at_end": outcome.blocks_used_at_end,
        "cache_bytes_at_end": outcome.cache_bytes_at_end,
        # Stored prefix-cache entries are real bytes outside both `peak_cache_bytes`
        # (per-sequence KV only) and the block budget; measured once all sequences
        # have been released, so this is exactly the cache's resident footprint.
        "prefix_cache_bytes_at_end": prefix_cache_bytes,
    }


async def run_variant(
    backend: Any,
    variant: str,
    trace: Sequence[TraceEntry],
    prompt_fn: Callable[[TraceEntry], list[int]] | None,
    repeats: int,
    cooldown: float,
    rows: list[dict[str, Any]],
) -> None:
    for repeat in range(1, repeats + 1):
        outcome = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if not await wait_for_calm():
                raise SystemExit("memory pressure stayed high; stopping")
            try:
                before = backend.prefix_cache_stats()
                outcome = await run_real(backend, CONFIG, trace, prompt_fn=prompt_fn)
                after = backend.prefix_cache_stats()
                prefix_bytes = backend.prefix_cache_bytes()
                break
            except WatchdogTripped as exc:
                print(f"  watchdog tripped ({exc}); attempt {attempt}/{MAX_ATTEMPTS}", flush=True)
        if outcome is None:
            raise SystemExit(f"watchdog tripped {MAX_ATTEMPTS} times; stopping")
        if outcome.blocks_used_at_end or outcome.cache_bytes_at_end:
            raise SystemExit(f"leak after {variant} r{repeat}: {outcome.blocks_used_at_end} blocks")
        rows.append(row_for(variant, repeat, outcome, before, after, prefix_bytes))
        r = rows[-1]
        print(
            f"[{variant}] r{repeat}: tok/s={r['output_tokens_per_s']:6.1f}  "
            f"ttft p50/p95={r['ttft_p50']:.3f}/{r['ttft_p95']:.3f}s  "
            f"hits={r['prefix_hits']} reused={r['prefix_tokens_reused']} "
            f"({r['prefix_hit_fraction'] * 100:.0f}% of prompt tokens)  "
            f"prefix cache={r['prefix_cache_bytes_at_end'] / 2**20:.1f} MiB",
            flush=True,
        )
        write_merged(RESULTS / "prefix_cache.csv", rows)
        await asyncio.sleep(cooldown)


async def main_async(args: argparse.Namespace) -> None:
    trace = generate_trace(SPEC)
    (RESULTS / "traces").mkdir(parents=True, exist_ok=True)
    write_trace(RESULTS / "traces" / "prefix_cache_rate4.jsonl", trace)
    (RESULTS / "machine.json").write_text(json.dumps(machine_info(), indent=2) + "\n")
    print(f"trace ready: {len(trace)} requests", flush=True)

    rows: list[dict[str, Any]] = []

    if args.phases in ("all", "cacheon"):
        # Backend A (cache on): discarded warm-up, then the distinct-prompt control, then the
        # shared-prefix variant. Control runs first so its entries never evict shared ones.
        backend_a = load_backend(args.model, prefix_cache_entries=8)
        await wait_for_calm()
        await run_real(backend_a, CONFIG, generate_trace(WARMUP))
        await run_variant(
            backend_a, "control_distinct_on", trace, None, args.repeats, args.cooldown, rows
        )
        shared = shared_prefix_ids(backend_a)
        print(f"shared prefix: {len(shared)} tokens", flush=True)
        shared_fn = shared_prompt_builder(shared)
        await run_variant(
            backend_a, "prefix_cache_on", trace, shared_fn, args.repeats, args.cooldown, rows
        )
        del backend_a
        mx.clear_cache()

    if args.phases in ("all", "cacheoff"):
        if args.phases == "cacheoff":
            # Tokenizer-only load (no weights) so the shared prefix matches exactly.
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(args.model)
            tok_shim = type("_Tok", (), {"tokenize": lambda self, t: hf_tok.encode(t)})()
            shared = shared_prefix_ids(tok_shim)
            print(f"shared prefix: {len(shared)} tokens", flush=True)
            shared_fn = shared_prompt_builder(shared)
        # Metal returns wired memory lazily; give the OS time to reclaim backend A
        # before loading a second full model, or the load spikes memory pressure.
        await asyncio.sleep(args.cooldown)
        if not await wait_for_calm():
            raise SystemExit("memory pressure stayed high before loading backend B; stopping")
        backend_b = load_backend(args.model, prefix_cache_entries=0)
        await run_variant(
            backend_b, "prefix_cache_off", trace, shared_fn, args.repeats, args.cooldown, rows
        )

    print(f"wrote {RESULTS / 'prefix_cache.csv'}")
    print(f"thermal after run: {thermal_state()}")
    print(f"finished at {time.strftime('%H:%M:%S')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=5.0)
    parser.add_argument(
        "--phases",
        choices=("all", "cacheon", "cacheoff"),
        default="all",
        help="cacheon = control + prefix_cache_on only; cacheoff = prefix_cache_off only "
        "(rows merge into the existing CSV, so run phases in separate invocations "
        "if loading both backends in one process trips the memory watchdog)",
    )
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()

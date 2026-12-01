"""Validate KV byte predictions against measured MLX memory across sequence lengths."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import mlx.core as mx

from _bench import load_backend, thermal_state
from _common import DEFAULT_MODEL
from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.backends.kv_accounting import KVShape

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks/results"
DEFAULT_LENGTHS = (16, 64, 200, 256, 300, 512, 1000, 1024, 2048)
BATCH_SIZES = (1, 2, 4)
BATCH_LENGTHS = (64, 256, 512)
MIXED_CASES = [[32, 512], [64, 64, 64, 1000], [16, 300, 600, 1000]]


def measure(backend: Any, shape: KVShape, lengths: list[int]) -> dict[str, Any]:
    """Prefill one sequence per entry of `lengths`, join them into one batch, then measure."""
    mx.clear_cache()
    before = mx.get_active_memory()
    ids = list(range(len(lengths)))
    for i, length in enumerate(lengths):
        prompt = [1000 + (j * 7 + i) % 500 for j in range(length)]
        backend.add_sequence(i, prompt, SamplingParams(), StopConfig(max_tokens=4))
        while not backend.prefill(i, 256).done:
            pass
    backend.decode(ids)  # first tokens: sequences move into the batch cache
    backend.decode(ids)  # one more token is written to every row
    tokens = [n + 1 for n in lengths]
    grown = mx.get_active_memory() - before
    row = {
        "lengths": "+".join(map(str, lengths)),
        "sequences": len(lengths),
        "predicted_logical_bytes": sum(shape.logical_bytes(t) for t in tokens),
        "predicted_allocated_bytes": sum(shape.allocated_bytes(t) for t in tokens),
        "predicted_padded_batch_bytes": len(tokens) * shape.allocated_bytes(max(tokens)),
        "cache_nbytes": backend.cache_bytes(),
        "active_growth_bytes": grown,
    }
    for i in ids:
        backend.remove_sequence(i)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    backend = load_backend(args.model)
    shape = KVShape.from_model_args(backend._model.args)
    cases = [[n] for n in DEFAULT_LENGTHS]
    cases += [[n] * b for b in BATCH_SIZES[1:] for n in BATCH_LENGTHS]
    cases += MIXED_CASES
    rows = [measure(backend, shape, case) for case in cases]
    for row in rows:
        alloc = row["predicted_allocated_bytes"]
        padded = row["predicted_padded_batch_bytes"]
        row["cache_vs_allocated_pct"] = 100 * (row["cache_nbytes"] - alloc) / alloc
        row["cache_vs_padded_pct"] = 100 * (row["cache_nbytes"] - padded) / padded
        row["growth_over_cache_bytes"] = row["active_growth_bytes"] - row["cache_nbytes"]
        row["padding_waste_pct"] = 100 * (padded - alloc) / padded

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "kv_accounting.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "model": args.model,
        "bytes_per_token": shape.bytes_per_token,
        "uniform_max_cache_error_pct": max(
            abs(r["cache_vs_allocated_pct"])
            for r in rows
            if "+" not in r["lengths"] or len(set(r["lengths"].split("+"))) == 1
        ),
        "max_cache_vs_padded_error_pct": max(abs(r["cache_vs_padded_pct"]) for r in rows),
        "max_growth_over_cache_bytes": max(r["growth_over_cache_bytes"] for r in rows),
        "max_padding_waste_pct": max(r["padding_waste_pct"] for r in rows),
        "peak_mlx_bytes": mx.get_peak_memory(),
        "thermal": thermal_state(),
    }
    (RESULTS / "kv_accounting_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for r in rows:
        print(
            f"{r['lengths']:>12} tok  alloc {r['predicted_allocated_bytes'] / 2**20:7.1f} MiB"
            f"  padded {r['predicted_padded_batch_bytes'] / 2**20:7.1f}"
            f"  nbytes {r['cache_nbytes'] / 2**20:7.1f}"
            f"  growth {r['active_growth_bytes'] / 2**20:7.1f}"
            f"  vs alloc {r['cache_vs_allocated_pct']:+6.1f}%"
            f"  vs padded {r['cache_vs_padded_pct']:+6.1f}%"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

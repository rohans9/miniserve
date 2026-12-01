"""Fit the simulator cost model `a + b*decode_batch + c*prefill_tokens` to real MLX step times."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from _bench import load_backend, thermal_state
from _common import DEFAULT_MODEL
from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.backends.mlx_batched_backend import BatchedMLXBackend

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks/results"
DECODE_BATCHES = (0, 1, 2, 4)
PREFILL_TOKENS = (0, 32, 128, 256)
CONTEXT = 96  # tokens already cached for each decoding sequence
REPEATS = 7


def time_step(backend: BatchedMLXBackend, batch: int, prefill_tokens: int) -> float:
    """Wall time of one engine-style step: decode `batch` sequences plus a prefill chunk."""
    running = list(range(batch))
    for i in running:
        backend.add_sequence(
            i, [2000 + (j + i) % 900 for j in range(CONTEXT)], SamplingParams(), StopConfig(10_000)
        )
        backend.prefill(i, CONTEXT)
    if running:
        backend.decode(running)  # first tokens: join the batch
    new_id = 99
    if prefill_tokens:
        backend.add_sequence(
            new_id, [3000 + j % 900 for j in range(prefill_tokens)], SamplingParams(), StopConfig(4)
        )
    start = time.perf_counter()
    if prefill_tokens:
        backend.prefill(new_id, prefill_tokens)
    if running:
        backend.decode(running)
    elapsed = time.perf_counter() - start
    for i in running:
        backend.remove_sequence(i)
    if prefill_tokens:
        backend.remove_sequence(new_id)
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    backend = load_backend(args.model)
    time_step(backend, 1, 32)  # warm-up, discarded

    rows = []
    for b in DECODE_BATCHES:
        for p in PREFILL_TOKENS:
            if b == 0 and p == 0:
                continue
            samples = [time_step(backend, b, p) for _ in range(REPEATS)]
            rows.append(
                {"decode_batch": b, "prefill_tokens": p, "median_s": statistics.median(samples)}
            )

    x = np.array([[1.0, r["decode_batch"], r["prefill_tokens"]] for r in rows])
    y = np.array([r["median_s"] for r in rows])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    coef = np.maximum(coef, 0.0)
    pred = x @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    for r, p_ in zip(rows, pred, strict=True):
        r["predicted_s"] = float(p_)
        r["error_pct"] = 100 * (float(p_) - r["median_s"]) / r["median_s"]

    out = {
        "model": args.model,
        "fixed": float(coef[0]),
        "per_decode_seq": float(coef[1]),
        "per_prefill_token": float(coef[2]),
        "r_squared": 1 - ss_res / ss_tot,
        "max_abs_error_pct": max(abs(r["error_pct"]) for r in rows),
        "context_tokens": CONTEXT,
        "repeats": REPEATS,
        "thermal": thermal_state(),
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cost_model.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in rows:
        print(
            f"B={r['decode_batch']} P={r['prefill_tokens']:>3}  real {1000 * r['median_s']:7.2f} ms"
            f"  fit {1000 * r['predicted_s']:7.2f} ms  err {r['error_pct']:+6.1f}%"
        )
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()

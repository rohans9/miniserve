"""Plot benchmark results from benchmarks/results/runs.csv (and sim_runs.csv if present)."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
IMAGES = ROOT / "docs" / "images"
MODES = ("sequential", "static", "continuous")
ABLATIONS = ("no_admission_control", "strict_fifo", "memory_aware")

Row = dict[str, str]


def read_rows(path: Path) -> list[Row]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def mean_std(rows: list[Row], metric: str) -> tuple[float, float]:
    values = [float(r[metric]) for r in rows]
    return fmean(values), pstdev(values) if len(values) > 1 else 0.0


def select(rows: list[Row], experiment: str, variant: str) -> list[Row]:
    return sorted(
        (r for r in rows if r["experiment"] == experiment and r["variant"] == variant),
        key=lambda r: float(r["rate"]),
    )


def by_rate(rows: list[Row]) -> dict[float, list[Row]]:
    grouped: dict[float, list[Row]] = defaultdict(list)
    for r in rows:
        grouped[float(r["rate"])].append(r)
    return dict(sorted(grouped.items()))


def plot_sweep(real: list[Row], sim: list[Row] | None) -> None:
    metrics = [
        ("output_tokens_per_s", "Output throughput (tokens/s)"),
        ("ttft_p95", "p95 time to first token (s)"),
        ("e2e_p95", "p95 end-to-end latency (s)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for mode in MODES:
            groups = by_rate(select(real, "sweep", mode))
            if not groups:
                continue
            stats = [mean_std(g, metric) for g in groups.values()]
            ax.errorbar(
                list(groups), [m for m, _ in stats], [s for _, s in stats], marker="o", label=mode
            )
            if sim:
                sim_groups = by_rate(select(sim, "sweep", mode))
                ax.plot(
                    list(sim_groups),
                    [float(g[0][metric]) for g in sim_groups.values()],
                    linestyle="--",
                    alpha=0.5,
                    color=ax.lines[-1].get_color(),
                )
        ax.set_xlabel("Offered load (requests/s)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(title="solid: measured, dashed: simulated" if sim else None)
    fig.suptitle("Rate sweep, uniform lengths (mean ± std over repeats)")
    fig.tight_layout()
    fig.savefig(IMAGES / "rate_sweep.png", dpi=150)
    plt.close(fig)


def plot_mix(real: list[Row]) -> None:
    metrics = [
        ("output_tokens_per_s", "Throughput (tokens/s)"),
        ("ttft_p95", "p95 TTFT (s)"),
        ("e2e_p95", "p95 E2E (s)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        stats = [mean_std(select(real, "mix", m), metric) for m in MODES]
        ax.bar(MODES, [m for m, _ in stats], yerr=[s for _, s in stats], capsize=4)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Short/long mix at 3 requests/s")
    fig.tight_layout()
    fig.savefig(IMAGES / "length_mix.png", dpi=150)
    plt.close(fig)


def plot_ablation(real: list[Row]) -> None:
    mib = 2**20
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    peak = [mean_std(select(real, "ablation", v), "peak_cache_bytes") for v in ABLATIONS]
    axes[0].bar(ABLATIONS, [m / mib for m, _ in peak], yerr=[s / mib for _, s in peak], capsize=4)
    budget = float(select(real, "ablation", "memory_aware")[0]["kv_budget_bytes"]) / mib
    axes[0].axhline(budget, color="red", linestyle="--", label=f"KV budget {budget:.0f} MiB")
    axes[0].set_ylabel("Peak KV cache (MiB)")
    axes[0].legend()
    rej = [mean_std(select(real, "ablation", v), "rejection_rate") for v in ABLATIONS]
    axes[1].bar(ABLATIONS, [m for m, _ in rej], yerr=[s for _, s in rej], capsize=4)
    axes[1].set_ylabel("Rejection rate")
    ttft = [mean_std(select(real, "ablation", v), "ttft_p95") for v in ABLATIONS]
    axes[2].bar(ABLATIONS, [m for m, _ in ttft], yerr=[s for _, s in ttft], capsize=4)
    axes[2].set_ylabel("p95 TTFT (s)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Admission control ablation under a constrained KV budget")
    fig.tight_layout()
    fig.savefig(IMAGES / "admission_ablation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    real = read_rows(args.results / "runs.csv")
    sim_path = args.results / "sim_runs.csv"
    sim = read_rows(sim_path) if sim_path.exists() else None
    IMAGES.mkdir(parents=True, exist_ok=True)
    if any(r["experiment"] == "sweep" for r in real):
        plot_sweep(real, sim)
    if any(r["experiment"] == "mix" for r in real):
        plot_mix(real)
    if any(r["experiment"] == "ablation" for r in real):
        plot_ablation(real)
    print(f"plots written to {IMAGES}")


if __name__ == "__main__":
    main()

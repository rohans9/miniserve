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


def plot_ablation(
    real: list[Row],
    experiment: str = "ablation",
    filename: str = "admission_ablation.png",
    title: str = "Admission control ablation under a constrained KV budget",
) -> None:
    mib = 2**20
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    peak = [mean_std(select(real, experiment, v), "peak_cache_bytes") for v in ABLATIONS]
    axes[0].bar(ABLATIONS, [m / mib for m, _ in peak], yerr=[s / mib for _, s in peak], capsize=4)
    budget = float(select(real, experiment, "memory_aware")[0]["kv_budget_bytes"]) / mib
    axes[0].axhline(budget, color="red", linestyle="--", label=f"KV budget {budget:.0f} MiB")
    axes[0].set_ylabel("Peak KV cache (MiB)")
    axes[0].legend()
    rej = [mean_std(select(real, experiment, v), "rejection_rate") for v in ABLATIONS]
    axes[1].bar(ABLATIONS, [m for m, _ in rej], yerr=[s for _, s in rej], capsize=4)
    axes[1].set_ylabel("Rejection rate")
    tok = [mean_std(select(real, experiment, v), "output_tokens_per_s") for v in ABLATIONS]
    axes[2].bar(ABLATIONS, [m for m, _ in tok], yerr=[s for _, s in tok], capsize=4)
    axes[2].set_ylabel("Output tok/s")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(IMAGES / filename, dpi=150)
    plt.close(fig)


def plot_chunked_prefill() -> None:
    path = RESULTS / "real_chunked_prefill.csv"
    if not path.exists():
        return
    rows = read_rows(path)
    measured: dict[int, list[Row]] = defaultdict(list)
    simulated: dict[int, Row] = {}
    for r in rows:
        budget = int(r["max_batch_tokens"])
        if r["kind"] == "measured":
            measured[budget].append(r)
        else:
            simulated[budget] = r
    budgets = sorted(set(measured) | set(simulated))
    metrics = [
        ("itl_p99_ms", "ITL p99 (ms)"),
        ("ttft_p95", "TTFT p95 (s)"),
        ("output_tokens_per_s", "Output tok/s"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        b_m = [b for b in budgets if b in measured]
        b_s = [b for b in budgets if b in simulated]
        m = [fmean(float(r[metric]) for r in measured[b]) for b in b_m]
        sd = [
            pstdev([float(r[metric]) for r in measured[b]]) if len(measured[b]) > 1 else 0.0
            for b in b_m
        ]
        s = [float(simulated[b][metric]) for b in b_s]
        ax.errorbar(b_m, m, sd, marker="o", label="measured")
        ax.plot(b_s, s, linestyle="--", marker="s", alpha=0.6, label="simulated")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("max_batch_tokens (per-iteration prefill budget)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Chunked prefill on the real model vs simulator (20% 1024-token prompts, 4 req/s)")
    fig.tight_layout()
    fig.savefig(IMAGES / "chunked_prefill.png", dpi=150)
    plt.close(fig)


def plot_stock_comparison() -> None:
    path = RESULTS / "stock_vs_miniserve.csv"
    if not path.exists():
        return
    rows = read_rows(path)
    scenarios = sorted({r["scenario"] for r in rows})
    servers = ("stock_mlx_lm", "miniserve")
    metrics = [
        ("output_tokens_per_s", "Output tok/s"),
        ("ttft_p95", "p95 TTFT (s)"),
        ("goodput_per_s", "Goodput (req/s, TTFT < 2 s SLO)"),
        ("rejection_rate", "Rejection rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    width = 0.35
    x = list(range(len(scenarios)))
    for ax, (metric, label) in zip(axes.flat, metrics, strict=True):
        for i, server in enumerate(servers):
            vals = []
            for sc in scenarios:
                group = [r for r in rows if r["scenario"] == sc and r["server"] == server]
                vals.append(fmean([float(r[metric]) for r in group]) if group else 0.0)
            positions = [xi + i * width - width / 2 for xi in x]
            ax.bar(positions, vals, width, label=server)
        ax.set_xticks(x, scenarios, rotation=15, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle("MiniServe vs stock mlx_lm.server over HTTP (same traces, same prompts)")
    fig.tight_layout()
    fig.savefig(IMAGES / "stock_vs_miniserve.png", dpi=150)
    plt.close(fig)


def plot_http_benchmark(filename: str, title: str, servers: tuple[str, ...]) -> None:
    path = RESULTS / filename.replace(".png", ".csv")
    if not path.exists():
        return
    rows = read_rows(path)
    scenarios = sorted({r["scenario"] for r in rows})
    metrics = [
        ("output_tokens_per_s", "Output tok/s"),
        ("ttft_p95", "p95 TTFT (s)"),
        ("goodput_per_s", "Goodput (req/s, TTFT < 2 s SLO)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    width = 0.8 / len(servers)
    x = list(range(len(scenarios)))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        for i, server in enumerate(servers):
            vals = []
            for sc in scenarios:
                group = [r for r in rows if r["scenario"] == sc and r["server"] == server]
                vals.append(fmean([float(r[metric]) for r in group]) if group else 0.0)
            positions = [xi + i * width - 0.4 + width / 2 for xi in x]
            ax.bar(positions, vals, width * 0.9, label=server)
        ax.set_xticks(x, scenarios, rotation=15, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(IMAGES / filename, dpi=150)
    plt.close(fig)


def plot_prefix_cache() -> None:
    path = RESULTS / "prefix_cache.csv"
    if not path.exists():
        return
    rows = read_rows(path)
    variants = ("prefix_cache_off", "control_distinct_on", "prefix_cache_on")
    labels = ("cache off", "control (distinct prompts)", "cache on (shared prefix)")
    metrics = [
        ("ttft_p50", "p50 TTFT (s)"),
        ("ttft_p95", "p95 TTFT (s)"),
        ("output_tokens_per_s", "Output tok/s"),
        ("prefix_hit_fraction", "Prefix tokens reused / prompt tokens"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        vals = []
        for v in variants:
            group = [r for r in rows if r["variant"] == v]
            vals.append(fmean([float(r[metric]) for r in group]) if group else 0.0)
        ax.bar(labels, vals, capsize=4)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[:3]:
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Prefix caching: shared ~512-token system prompt at 4 requests/s")
    fig.tight_layout()
    fig.savefig(IMAGES / "prefix_cache.png", dpi=150)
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
    if any(r["experiment"] == "ablation_binding" for r in real):
        plot_ablation(
            real,
            "ablation_binding",
            "admission_ablation_binding.png",
            "Admission ablation, binding 48-block budget (60/40 short/512-tok mix, "
            "max_active_seqs=8)",
        )
    plot_chunked_prefill()
    plot_stock_comparison()
    plot_http_benchmark(
        "llamacpp_vs_miniserve.png",
        "llama.cpp (Q4_K_M GGUF, Metal) vs MiniServe (MLX 4-bit) over HTTP — "
        "different quantizations: cross-framework reference, not apples-to-apples",
        ("llama_cpp", "miniserve"),
    )
    plot_prefix_cache()
    print(f"plots written to {IMAGES}")


if __name__ == "__main__":
    main()

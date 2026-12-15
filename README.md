# MiniServe

MiniServe is the **scheduling, admission and measurement layer** on top of [MLX](https://github.com/ml-explore/mlx),
for serving small 4-bit LLMs on Apple Silicon. It reuses the batched KV cache and batch generator that `mlx-lm`
already provides. The contribution is the scheduler, admission control, KV block accounting, a simulated backend,
a load generator and benchmarks, not batching itself. See
[ADR 0001](docs/adr/0001-contribution-framing.md) and [what we reuse from `mlx-lm`](docs/mlx_lm_reuse.md).

**Status:** Tier 1 code is complete: request lifecycle, KV block manager, reference scheduler, simulator, MLX
single-sequence and continuous-batching backends, HTTP API (OpenAI-style `/v1/completions`, SSE streaming,
backpressure), Prometheus metrics, load generator, and benchmark/soak scripts. Greedy batched output matches a
single-sequence reference. Benchmark and soak results are recorded; see
[the benchmark report](docs/benchmark_report.md). Baseline measurements are in
[docs/baseline_report.md](docs/baseline_report.md) and KV accounting in [docs/kv_accounting.md](docs/kv_accounting.md).

## Architecture

```
Clients (HTTP / load generator)
        |
FastAPI layer ──► RequestManager (lifecycle, queue, streams)
                        |
                 Scheduler core (Python reference, Rust port later)
                 admission, batching, cancel, fairness
                   |                         |
          KV BlockManager            Metrics / logging
          (accounting, tables)
                   |
           ModelBackend (interface)
             |                  |
        MLXBackend        SimulatedBackend
        (real model)      (cost model, no GPU)
```

- The engine loop runs in a dedicated thread, so MLX calls never block the asyncio event loop.
- `ModelBackend` covers tokenization, prefill chunks, decode steps, per-sequence sampling, stop handling and cache
  add/remove.
- Requests follow an explicit state machine: `QUEUED → ADMITTED → PREFILLING → RUNNING → COMPLETED`, plus
  `REJECTED`, `CANCELLED` and `FAILED`.
- Admission reserves `prompt + max_tokens` tokens of KV blocks per request, so no preemption is needed.
- Scheduling is FIFO with a bounded-bypass aging rule: a request that does not fit in memory can be overtaken by at
  most `max_bypass` later arrivals, then it blocks the queue until it fits (`max_bypass=0` is strict FIFO). Each
  iteration spends at most `max_batch_tokens`: one token per running sequence, then prompt chunks.
- KV management is level 1: accounting over contiguous caches. It is **not** PagedAttention.

## Roadmap

| Tier | Scope | Status |
|---|---|---|
| 0 | Model check, baseline, `mlx-lm` reuse analysis, scaffold, state machine | Done |
| 1 | Block manager, FIFO scheduler with memory-aware admission, simulator, MLX continuous batching, API, load generator, metrics, benchmark report | Done |
| 2 | Rust scheduler and block manager (PyO3), differential and property tests, chunked-prefill and block-size ablations | Done (Rust core, simulated ablations, stock `mlx_lm.server` baseline, binding admission ablation, real-model chunked prefill), see [Tier 2 report](docs/tier2_report.md) and [benchmark report](docs/benchmark_report.md) |
| 3 | Stretch: `llama.cpp` baseline, extra scheduling policies, prefix caching | Not started |

Each tier starts only after the previous one is tested and benchmarked.

## Constraints

- 4-bit MLX models only, weights under 1 GB. Primary: `mlx-community/Llama-3.2-1B-Instruct-4bit`. Fallback:
  Qwen3-0.6B 4-bit. The KV cache is not quantized.
- Weights plus KV cache stay at about 40–50% of RAM. Runs are short, with low default concurrency.
- Greedy output from batched generation must match a single-request reference token for token before any
  optimization is accepted.
- Results come from pinned `mlx` / `mlx-lm` versions with fixed seeds. Simulated results are always labelled.

## Layout

| Path | Contents |
|---|---|
| `src/miniserve/` | Package: `backends/` (`ModelBackend`, simulated, MLX and batched MLX backends, KV accounting, cost model), `engine/` (request state machine, engine loop, threaded service, simulator), `sched_ref/` (block manager, scheduler, `SchedulerLike` protocol, Rust-backed `RustScheduler`), `api/` (FastAPI app), `metrics/`, `loadgen/` |
| `rust/` | Cargo workspace: `miniserve-core` (scheduler, block manager) and `miniserve-py` (PyO3/maturin bindings, module `miniserve_core_py`) |
| `tests/` | Unit and property tests (hypothesis); real-model tests are marked `mlx` and excluded by default |
| `scripts/` | Measurement scripts that need MLX: `benchmark.py`, `soak.py`, `plot_benchmarks.py`, `kv_accounting.py`, `fit_cost_model.py`. Model-free: `scheduler_overhead.py`, `sim_ablations.py` |
| `benchmarks/results/` | Raw benchmark outputs (CSV/JSON) |
| `docs/` | Baseline, KV accounting and benchmark reports, `mlx-lm` reuse analysis, ADRs |

## Setup

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,mlx,api,bench]"   # drop ",mlx" on non-Apple machines
```

## Checks

```sh
ruff check . && ruff format --check . && mypy && pytest
(cd rust && cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test)
```

The Rust scheduler is optional. Build it with `.venv/bin/pip install ./rust/miniserve-py` (needs a Rust toolchain);
without it the differential tests in `tests/unit/test_rust_scheduler.py` are skipped. Select it with
`scheduler_factory=RustScheduler` on `EngineService` or `Simulator`.

CI runs these against the simulated backend only, including the API tests. Real-model tests need Apple Silicon:

```sh
pytest -m mlx
```

## Running

```sh
.venv/bin/python scripts/benchmark.py --cooldown 10   # real-model benchmark (sustained GPU load)
.venv/bin/python scripts/plot_benchmarks.py
.venv/bin/python scripts/soak.py                      # ~3 minute leak/flatness check
```

## Limitations

- KV management is accounting over contiguous caches, not PagedAttention. In mixed-length batches `mlx-lm` pads
  every row to the longest, so real KV memory can exceed the block accounting; keep a safety margin
  ([details](docs/kv_accounting.md)).
- Prefill runs per sequence, then the sequence joins the shared batch.
- Single model, single machine, synthetic prompts in benchmarks.

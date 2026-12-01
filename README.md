# MiniServe

MiniServe is the **scheduling, admission and measurement layer** on top of [MLX](https://github.com/ml-explore/mlx),
for serving small 4-bit LLMs on Apple Silicon. It reuses the batched KV cache and batch generator that `mlx-lm`
already provides. The contribution is the scheduler, admission control, KV block accounting, a simulated backend,
a load generator and benchmarks, not batching itself. See
[ADR 0001](docs/adr/0001-contribution-framing.md) and [what we reuse from `mlx-lm`](docs/mlx_lm_reuse.md).

**Status:** the GPU-free core of Tier 1 is built: request lifecycle, KV block manager, reference scheduler and a
discrete-event simulator. MLX continuous batching, the HTTP API, the load generator and benchmarks are not built yet,
so there are no benchmark results. Baseline measurements are in [docs/baseline_report.md](docs/baseline_report.md).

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
| 1 | Block manager, FIFO scheduler with memory-aware admission, simulator, MLX continuous batching, API, load generator, metrics, benchmark report | In progress: block manager, scheduler and simulator done |
| 2 | Optional Rust core (PyO3), differential tests, chunked-prefill scheduling. Only if Tier 1 measurements justify it | Not started |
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
| `src/miniserve/` | Package: `backends/` (`ModelBackend`, simulated backend, cost model), `engine/` (request types, state machine, engine loop, simulator), `sched_ref/` (block manager, scheduler), and placeholders for `api/`, `metrics/`, `loadgen/` |
| `tests/` | Unit and property tests (hypothesis); real-model tests are marked `mlx` and excluded by default |
| `scripts/` | Measurement scripts that need MLX |
| `docs/` | Baseline report, `mlx-lm` reuse analysis, ADRs |

## Setup

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev,mlx]"   # drop ",mlx" on non-Apple machines
```

## Checks

```sh
ruff check . && ruff format --check . && mypy && pytest
```

CI runs these against the simulated backend only.

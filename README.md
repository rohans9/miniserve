# MiniServe

MiniServe is the **scheduling, admission and measurement layer** on top of [MLX](https://github.com/ml-explore/mlx),
for serving small 4-bit LLMs on Apple Silicon. It reuses the batched KV cache and batch generator that `mlx-lm`
already provides. The contribution is the scheduler, admission control, KV block accounting, a simulated backend,
a load generator and benchmarks, not batching itself. See
[ADR 0001](docs/adr/0001-contribution-framing.md) and [what we reuse from `mlx-lm`](docs/mlx_lm_reuse.md).

**Status:** Tier 1 and Tier 2 are complete and measured: request lifecycle, KV block manager, reference and
Rust schedulers, simulator, MLX single-sequence and continuous-batching backends, HTTP API
(OpenAI-style `/v1/completions`, SSE streaming, backpressure, Prometheus metrics), load generator, and
benchmark/soak scripts. Greedy batched output matches a single-sequence reference. Recorded results:
54-run benchmark + soak, head-to-head vs stock `mlx_lm.server` and vs `llama.cpp` (Metal), real-model
chunked-prefill sweep, binding admission ablation, shared-prefix caching benchmark — see
[the benchmark report](docs/benchmark_report.md), the
[writeup](docs/writeup.md) and [operations evidence](docs/operations.md).

## Results at a glance

| Question | Measured answer |
|---|---|
| Cost of the scheduling layer vs stock `mlx_lm.server` over HTTP | None: +1.6–1.9% tok/s, TTFT p95 3.2–3.6× lower |
| Overload (16 req/s, 2× capacity) | Stock queues unboundedly, TTFT p95 2.05 s (past the 2 s SLO); MiniServe sheds with `429 + Retry-After`, holds 0.64 s, goodput +16% |
| Continuous batching vs sequential | 2.1× tok/s at 8 req/s (290 vs 139); TTFT SLO held where sequential fails |
| Long-prompt stalls (chunked prefill, budget 128) | Worst-case decode stall 252.1 → 43.8 ms (~6×) for −3% throughput |
| Admission control, binding 24 MiB budget | Bounded bypass beats strict FIFO (+4.3% tok/s, −8% TTFT p95); no admission control exceeds the budget 8× |
| Shared system prefix (512 tok) | TTFT p50 9.8× lower (56 vs 551 ms), p95 7.6× lower, +11% tok/s; ~0 cost on distinct prompts; the 8-entry cache itself holds 152 MiB — visible and cappable |
| Cross-framework (`llama.cpp` Q4_K_M/Metal vs MLX 4-bit) | Throughput parity (+0.8–1.6%); MiniServe tail wins: TTFT p95 up to 2.8× lower, ITL p99 4.4× lower on mixed lengths |
| KV memory prediction | 0% error vs `cache.nbytes`; +56% mixed-batch padding overhead found and bounded |

![Rate sweep](docs/images/rate_sweep.png)
![MiniServe vs stock mlx_lm.server](docs/images/stock_vs_miniserve.png)
![Chunked prefill](docs/images/chunked_prefill.png)

Full protocol, tables and caveats: [benchmark report](docs/benchmark_report.md) · narrative:
[writeup](docs/writeup.md) · live metrics and disconnect handling: [operations](docs/operations.md).

## Architecture

```
Clients (HTTP / load generator)
        |
FastAPI layer ──► EngineService (lifecycle, queue, streams)
                        |
                 Scheduler core (Python reference, optional Rust port)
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
| 3 | Stretch: `llama.cpp` baseline, extra scheduling policies, prefix caching | Done: prefix caching (implemented, benchmarked, verified — [ADR 0003](docs/adr/0003-prefix-caching.md)) and the `llama.cpp` (Metal) baseline ([benchmark report](docs/benchmark_report.md)); extra scheduling policies not pursued |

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
| `scripts/` | Measurement scripts that need MLX: `benchmark.py`, `bench_chunked_prefill.py`, `bench_stock_mlx.py`, `soak.py`, `plot_benchmarks.py`, `kv_accounting.py`, `fit_cost_model.py`; `serve.py` launches the HTTP server. Model-free: `demo_disconnect.py`, `scheduler_overhead.py`, `sim_ablations.py` |
| `benchmarks/results/` | Raw benchmark outputs (CSV/JSON) |
| `docs/` | Baseline, KV accounting, benchmark and operations reports, `mlx-lm` reuse analysis, writeup, ADRs |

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
.venv/bin/python scripts/bench_stock_mlx.py           # head-to-head vs stock mlx_lm.server
.venv/bin/python scripts/bench_chunked_prefill.py     # real-model chunked-prefill sweep
.venv/bin/python scripts/bench_prefix_cache.py        # shared-prefix benchmark (cache on/off)
.venv/bin/python scripts/bench_llamacpp.py            # llama.cpp baseline (needs brew install llama.cpp)
.venv/bin/python scripts/serve.py --port 8000         # run the HTTP server
.venv/bin/python scripts/demo_disconnect.py           # live /metrics + disconnect demo (no GPU)
```

## Limitations

- KV management is accounting over contiguous caches, not PagedAttention. In mixed-length batches `mlx-lm` pads
  every row to the longest, so real KV memory can exceed the block accounting; keep a safety margin
  ([details](docs/kv_accounting.md)). Stored prefix-cache entries add the same kind of unaccounted real memory
  (8 × 512-token entries ≈ 128 MiB); they are exported as `miniserve_prefix_cache_bytes` and capped by
  `serve.py --prefix-cache-max-bytes`.
- Prefill runs per sequence, then the sequence joins the shared batch.
- Single model, single machine, synthetic prompts in benchmarks.

## License

[MIT](LICENSE)

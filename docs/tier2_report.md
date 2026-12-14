# Tier 2 report: Rust scheduler core

## Go/no-go: Python scheduler overhead

Measured on the real model in Tier 1 (`benchmarks/results/runs.csv`, column `scheduler_ms_per_iteration`):
about 0.008 ms per iteration against 4.6 ms or more per step (fitted cost model, `cost_model.json`). The
Python scheduler is about 0.1% of an iteration, so a port cannot improve serving performance measurably.
The port was done for safety and testability (see [ADR 0002](adr/0002-rust-scheduler-core.md)), not speed.

## What was built

- `rust/miniserve-core`: block manager and scheduler (FIFO, memory-aware admission, bounded bypass,
  static batching, per-iteration token budget with chunked prefill). Metadata only.
- `rust/miniserve-py`: PyO3 module `miniserve_core_py` (`CoreScheduler`), built with maturin. API:
  `submit`, `cancel`, `fail`, `plan`, `update`, `take_released`, `stats`, plus block queries. Two crossings
  per iteration (`plan`, `update`); the GIL is released in both.
- `sched_ref/rust_scheduler.py`: `RustScheduler`, a drop-in for the Python `Scheduler` that keeps
  `Sequence` objects, state machines, tokens and timestamps in Python.
- `sched_ref/protocol.py`: `SchedulerLike`. `Engine`, `Simulator` and `EngineService` accept a
  `scheduler_factory` (default: Python reference).

Chunked prefill already existed in the Python scheduler as a per-iteration token budget and is ported
unchanged. The mechanism is `prefill_step_size`-style chunking in the backend; the scheduler chooses chunk
sizes ([mlx_lm_reuse.md](mlx_lm_reuse.md)).

## Correctness

| Check | Where |
|---|---|
| Differential: random operation sequences, Rust vs Python (plans, stats, block tables, released ids, finished sequences, error types), 1000 examples | `tests/unit/test_rust_scheduler.py` |
| Differential: whole simulations with cancellations produce identical records | same file |
| `EngineService` end to end on the Rust scheduler, no leaked blocks | same file |
| Property tests (`proptest`): budget, active limit, progress, no leaks, drains to zero under random submit/cancel/step/early-stop | `rust/miniserve-core/tests/properties.rs` |
| Unit tests for FIFO block reuse and error atomicity | `rust/miniserve-core/src/block_manager.rs` |

The differential test was checked by mutation: weakening the bypass bound (`>=` to `>`) in Rust makes it fail.
CI runs `cargo fmt`, `clippy -D warnings`, `cargo test`, and builds the extension so the Python
differential tests run.

## Benchmarks

### Scheduler overhead per iteration (measured, no model)

`scripts/scheduler_overhead.py`: `plan` + `update` for a steady batch with churn and a deep queue; Rust
numbers include the Python wrapper. Median of 5 runs of 3000 iterations, Apple M5.
Data: `benchmarks/results/scheduler_overhead.csv`.

| Active sequences | Python (µs/iter) | Rust (µs/iter) | Speedup |
|---:|---:|---:|---:|
| 1 | 1.10 | 0.87 | 1.3x |
| 4 | 1.72 | 1.17 | 1.5x |
| 16 | 3.98 | 2.62 | 1.5x |
| 64 | 13.4 | 8.0 | 1.7x |
| 256 | 51.7 | 30.5 | 1.7x |

The speedup is modest because per-sequence Python work (state machines, token appends) remains in the
wrapper. Even at 256 sequences both are far below one model step (4.6 ms fixed cost alone in the fitted
model), so neither affects throughput.

### Chunked-prefill budget (simulated)

`scripts/sim_ablations.py`, cost model fitted to real MLX step times. **Simulated results.** Workload: 300
requests at 4/s, 20% with 1024-token prompts, 4 active sequences, median of 10 seeds. The per-iteration
budget `max_batch_tokens` bounds prefill work next to decode. Data: `benchmarks/results/sim_chunked_prefill.csv`.

| `max_batch_tokens` | ITL p95 (ms) | ITL p99 (ms) | TTFT p95 (s) | Output tok/s |
|---:|---:|---:|---:|---:|
| 16 | 15.6 | 15.6 | 11.55 | 163.2 |
| 32 | 19.3 | 19.3 | 5.26 | 179.9 |
| 64 | 26.9 | 26.9 | 3.49 | 182.6 |
| 128 | 42.0 | 42.0 | 3.06 | 183.2 |
| 256 | 26.2 | 72.2 | 2.92 | 183.4 |
| 512 | 19.9 | 132.6 | 2.87 | 183.5 |
| 2048 (no chunking) | 16.7 | 251.5 | 2.85 | 183.6 |

Small budgets remove the decode stalls caused by long prompts (p99 ITL 252 ms to 16 ms) but delay
first tokens (TTFT p95 up to 11.6 s, because the load is above what a tiny budget can serve) and cut
throughput. The best trade-off here is a budget of 64 to 128 tokens: p99 ITL drops about 6x relative to no
chunking with no throughput loss. The p95 column is non-monotonic because mid-size budgets spread stalls
over more steps; use p99 for stall tails. This is a simulation, so real MLX step times for mixed
prefill and decode batches may differ (the fit has up to 34% error on small decode batches).

### Block-size sweep (simulated)

Fixed KV budget of 2048 tokens, 8 active sequences, prompts 8-200 tokens, outputs 8-120 tokens, 6
requests/s, queue of 16. Data: `benchmarks/results/sim_block_size.csv`.

| Block size | Blocks | Internal fragmentation | Rejection rate | Output tok/s |
|---:|---:|---:|---:|---:|
| 1 | 2048 | 0.0% | 18.3% | 273.8 |
| 4 | 512 | 0.9% | 18.3% | 273.8 |
| 8 | 256 | 2.1% | 18.3% | 273.8 |
| 16 | 128 | 4.4% | 18.3% | 273.8 |
| 32 | 64 | 8.5% | 18.3% | 274.0 |
| 64 | 32 | 15.8% | 18.3% | 274.0 |
| 128 | 16 | 27.2% | 18.8% | 273.5 |

Rounding waste grows linearly with block size, but up to 64 tokens it does not change rejections or
throughput here: the queue limit and `max_active_seqs` bind before memory does. Only 128-token blocks
cost anything (slightly more rejections and TTFT). Block size 16 is a reasonable default.

## Not done

- **`mlx-lm` baseline and a real-model chunked-prefill run.** These are sustained GPU loads, and the
  first Tier 1 benchmark attempt overheated the machine ([benchmark_report.md](benchmark_report.md)).
  The harness accepts `scheduler_factory`, so real runs need only the cooldown protocol.
- **Lazy reservation with preemption/recompute** (optional ablation).
- **Chunk/padding/mask design for a single batched prefill step.** Prefill still runs per sequence in
  chunks and decode is batched, so no combined step exists to define; the scheduler budget bounds prefill
  tokens per iteration.
- Tier 1 benchmark and soak results are now recorded ([benchmark_report.md](benchmark_report.md)), so
  Tier 2's gate is satisfied; the real-model Tier 2 runs above remain pending.

## Reproduce

```sh
cd rust && cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test
.venv/bin/pip install ./rust/miniserve-py        # or: maturin develop --release in rust/miniserve-py
.venv/bin/pytest tests/unit/test_rust_scheduler.py
.venv/bin/python scripts/scheduler_overhead.py
.venv/bin/python scripts/sim_ablations.py
```

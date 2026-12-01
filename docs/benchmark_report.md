# Benchmark report

> **Status: results pending.** The harness is complete and was smoke-tested (6 requests, 1 repeat), but
> the full runs have not been recorded yet. Fill in the tables below from `benchmarks/results/` after
> running the commands in "Reproduce". Do not quote numbers that are not in those files.

## Method

- Model: `mlx-community/Llama-3.2-1B-Instruct-4bit`, pinned `mlx` 0.32.5 and `mlx-lm` 0.32.2, Apple M5, 16 GiB.
- Backend: `BatchedMLXBackend`: per-sequence chunked prefill, then a shared `BatchKVCache`. Greedy
  output matches the single-sequence reference token for token (`tests/real_model/`).
- Load: open-loop Poisson arrivals replayed from saved traces (`benchmarks/results/traces/`). Prompts are
  synthetic token ids and requests run to `max_tokens`.
- Baselines are scheduler configurations of the same engine:
  - **sequential**: `max_active_seqs=1`.
  - **static**: a new batch is admitted only when the engine is idle.
  - **continuous**: new requests join the running batch at iteration boundaries.
- Protocol: discarded warm-up, 3 repeats per cell in randomized order, cooldown between runs, leak
  check after each run (blocks and KV bytes back to zero), memory watchdog (RSS above 8 GiB or
  rising system memory pressure aborts and retries the run).
- Experiments:
  1. **Rate sweep**: 1, 2, 4 and 8 requests/s, 16 requests, uniform lengths.
  2. **Length mix**: 80% short, 20% long requests at 3 requests/s.
  3. **Admission ablation**: a 48-block (768-token) KV budget with `memory_aware`
     (bounded bypass), `strict_fifo`, and `no_admission_control` (unconstrained).
- Metrics: TTFT, inter-token latency, E2E (p50/p95/p99), throughput, goodput (TTFT SLO 2 s), rejection
  rate, peak MLX and RSS memory, peak KV bytes, block utilization and fragmentation, scheduler
  overhead per iteration.

## Reproduce

```sh
.venv/bin/python scripts/benchmark.py --cooldown 10   # writes benchmarks/results/runs.csv, sim_runs.csv
.venv/bin/python scripts/plot_benchmarks.py           # writes docs/images/*.png
.venv/bin/python scripts/soak.py                      # ~3 minutes, writes soak_summary.json
```

Run on an otherwise idle machine. The benchmark is a sustained GPU load, so use a longer
`--cooldown` or run one experiment at a time with `--only sweep|mix|ablation`.

## Results

To fill in: rate-sweep table and `docs/images/rate_sweep.png`; length-mix table and `length_mix.png`;
ablation table and `admission_ablation.png`; simulated vs measured comparison; soak summary.

## Known limitations

- Block accounting is logical; real memory is higher for mixed-length batches (see
  [KV accounting](kv_accounting.md)).
- The static baseline drops finished sequences immediately, so it is slightly favourable to itself.
- The simulator uses a linear cost model that is inaccurate for small decode batches.
- Small request counts per run (16) give wide variance; use the repeat standard deviations.
- Single machine, single model, synthetic prompts.

## What did not work

- MLX evaluation on the engine thread failed with "no Stream(gpu, 1) in current thread" because
  `Llama3RoPE` stores lazily computed frequencies that stay bound to the thread that built them. The
  model is now materialized once at load time (`_materialize` in `mlx_backend.py`).
- The first full benchmark attempt overheated the machine and was stopped. The watchdog now retries
  a tripped run after memory pressure settles.

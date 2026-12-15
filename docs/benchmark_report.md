# Benchmark report

> **Status: results recorded (2026-12-14).** Full protocol: discarded warm-up, 3 randomized repeats per
> cell, cooldown between runs, leak check after every run, memory watchdog armed. 54 measured runs and
> their simulated counterparts are in `benchmarks/results/` (`runs.csv`, `sim_runs.csv`). No run leaked
> blocks or KV bytes; no thermal warnings.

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
`--cooldown` or run one experiment at a time with `--only sweep|mix|ablation`. Sessions merge into
the same `runs.csv` and `sim_runs.csv` (rows keyed by experiment, variant, rate and repeat), so
splitting across sessions is safe and a rerun replaces exactly its own rows.

## Results

All numbers are means of 3 protocol repeats, ± the repeat standard deviation. Recorded 2026-12-14 on the
project machine (Apple M5, 16 GiB, pinned `mlx` 0.32.5 / `mlx-lm` 0.32.2). Plots are in `docs/images/`.

### Rate sweep (`rate_sweep.png`)

| Variant | Rate (req/s) | Output tok/s | Goodput (req/s) | TTFT p50/p95/p99 (s) | ITL p95 (ms) | E2E p95 (s) | Sim tok/s (err) |
|---|---:|---:|---:|---|---:|---:|---:|
| continuous | 1 | 47.3±0.0 | 1.21 | 0.047 / 0.058 / 0.062 | 8.5 | 0.45 | 47 (+0%) |
| continuous | 2 | 92.3±0.1 | 2.37 | 0.046 / 0.058 / 0.064 | 10.3 | 0.47 | 92 (−0%) |
| continuous | 4 | 175.2±0.1 | 4.49 | 0.048 / 0.125 / 0.230 | 15.5 | 0.58 | 173 (−1%) |
| continuous | 8 | 292.7±6.7 | 7.51 | 0.143 / 0.456 / 0.460 | 26.7 | 0.94 | 215 (−26%) |
| sequential | 1 | 47.4±0.0 | 1.21 | 0.050 / 0.339 / 0.342 | 7.8 | 0.53 | 47 (+0%) |
| sequential | 2 | 92.0±0.0 | 2.36 | 0.073 / 0.484 / 0.538 | 7.8 | 0.67 | 92 (−0%) |
| sequential | 4 | 133.1±1.3 | 3.41 | 1.010 / 1.311 / 1.337 | 7.5 | 1.71 | 124 (−7%) |
| sequential | 8 | 137.3±1.1 | 2.42 | 1.563 / 2.538 / 2.636 | 7.1 | 2.84 | 127 (−7%) |
| static | 1 | 47.3±0.1 | 1.21 | 0.050 / 0.218 / 0.262 | 8.2 | 0.48 | 47 (+0%) |
| static | 2 | 91.9±0.0 | 2.36 | 0.051 / 0.292 / 0.341 | 8.4 | 0.58 | 92 (−0%) |
| static | 4 | 171.7±0.2 | 4.40 | 0.147 / 0.435 / 0.542 | 9.6 | 0.82 | 164 (−5%) |
| static | 8 | 247.5±3.9 | 6.35 | 0.462 / 0.852 / 0.873 | 10.9 | 1.22 | 191 (−23%) |

- Below saturation (rates 1–2) all variants are demand-limited and identical — the expected null result,
  and a check that the harness does not manufacture differences.
- At 8 req/s continuous reaches 292.7 tok/s: **2.1× sequential** (137.3) and +18% over static (247.5).
  Goodput under the 2 s TTFT SLO is 7.51 vs sequential 2.42 req/s. Sequential violates the SLO at rate 8
  (TTFT p95 2.54 s); continuous holds it (0.46 s). E2E p95: 0.94 s vs 2.84 s.
- ITL: sequential is best (7.1–7.8 ms, batch of one); continuous pays for throughput with 26.7 ms p95 at
  rate 8 — well under perception thresholds.
- Sequential saturates at ~137 tok/s, its batch-of-one decode ceiling. The 86.8 tok/s single-request
  baseline used chat-formatted prompts and is not directly comparable.
- Scheduler overhead stays at 4–6 µs per iteration in every cell.

### Length mix (`length_mix.png`)

| Variant | Output tok/s | Goodput (req/s) | TTFT p50/p95/p99 (s) | ITL p95 (ms) | E2E p95 (s) | Sim tok/s (err) |
|---|---:|---:|---|---:|---:|---:|
| continuous | 137.0±0.0 | 3.57 | 0.037 / 0.188 / 0.192 | 16.9 | 0.90 | 134 (−2%) |
| static | 131.6±0.8 | 3.43 | 0.178 / 0.680 / 0.757 | 10.5 | 0.97 | 125 (−5%) |
| sequential | 117.7±0.2 | 3.07 | 0.493 / 0.883 / 0.904 | 8.1 | 1.07 | 113 (−4%) |

- Mixed lengths are where batching helps TTFT most: continuous TTFT p95 is 4.7× better than sequential
  (0.19 s vs 0.88 s), because 512-token prompts no longer serialize behind everything queued before them.
- The +56% mixed-batch padding overhead from [KV accounting](kv_accounting.md) did not bind: four active
  sequences of this mix stay far below the 2 GiB budget.

### Admission ablation (binding budget, `admission_ablation_binding.png`)

The initial 48-block cell (`admission_ablation.png`) was a null result at `max_active_seqs=4` (21%
utilization). Raising `max_active_seqs=8` on a 60/40 short (64+32 tok, 6 blocks) / long (512+64
tok, 36 blocks) mix at 6 req/s makes the 48-block (24 MiB) budget bind:

| Variant | Output tok/s | Rejected | TTFT p95 (s) | E2E p95 (s) | Peak KV (actual) | Budget |
|---|---:|---:|---:|---:|---:|---:|
| `memory_aware` (bypass ≤ 8) | 191.4 | 0.0% | 1.58 | 2.14 | 72.0 MiB | 24 MiB |
| `strict_fifo` (bypass = 0) | 180.3 | 0.0% | 1.84 | 2.24 | 72.0 MiB | 24 MiB |
| `no_admission_control` | 240.7 | 0.0% | 0.40 | 1.26 | 192.0 MiB | 24 MiB |

- `memory_aware` outperforms `strict_fifo` on both throughput (+6.2%) and TTFT p95 (−14%) under the
  same logical block budget.
- `no_admission_control` achieves higher throughput only by blowing **8× past the 24 MiB logical KV
  budget** (192 MiB actual, amplified by mixed-batch left-padding).

### Real-model chunked prefill (`chunked_prefill.png`)

24 requests at 4 req/s, 80% short (16–64 tok) / 20% long (1024 tok) prompts, outputs 32–64 tok,
`max_active_seqs=4`, mean of 2 repeats (`benchmarks/results/real_chunked_prefill.csv`):

| `max_batch_tokens` | Measured ITL p99 (ms) | Measured ITL max (ms) | Measured TTFT p95 (s) | Output tok/s | Sim ITL p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 64 | 33.2 | 109.1 | 1.66 | 220.8 | 26.9 |
| **128** | **43.6** | **46.1** | **1.40** | **232.3** | **42.0** |
| 256 | 76.0 | 79.4 | 1.30 | 238.4 | 72.2 |
| 512 | 49.1 | 203.9 | 1.23 | 243.8 | 132.6 |
| 2048 (no chunking) | 32.9 | 273.8 | 1.27 | 240.1 | 26.2 |

- At `max_batch_tokens=128`, real hardware matches the simulator's 42.0 ms prediction closely:
  **43.6 ms ITL p99** and **46.1 ms ITL max vs 273.8 ms unchunked (~6× lower worst-case decode
  stall)** for only −3.2% throughput.
- At `budget=2048`, `itl_p99` misses the 2–3 stall events from the 3 long prompts in the 24-request
  trace; `itl_max` captures the full 273.8 ms stall.

### Head-to-head vs stock `mlx_lm.server` (`stock_vs_miniserve.png`)

Both servers run as separate localhost processes, driven by the identical OpenAI `/v1/completions`
SSE client (`stream_options.include_usage=true`, `temperature=0.0`, no `seed` so `mlx_lm.server`
keeps batching active) on identical English prose prompts (`benchmarks/results/stock_vs_miniserve.csv`):

| Scenario | Server | tok/s | Rejected | TTFT p95 (s) | Goodput (req/s) | Prometheus `/metrics` |
|---|---|---:|---:|---:|---:|---|
| `normal_rate8` (8 req/s) | stock `mlx_lm.server` | 163.2 | 0.0% | 0.52 | 3.65 | no (404) |
| `normal_rate8` (8 req/s) | **MiniServe** | **169.8** | 0.0% | **0.17** | **3.80** | **yes (200)** |
| `mix_rate3` (3 req/s) | stock `mlx_lm.server` | 132.2 | 0.0% | 0.59 | 3.45 | no (404) |
| `mix_rate3` (3 req/s) | **MiniServe** | **136.9** | 0.0% | **0.23** | **3.57** | **yes (200)** |
| `long_prompt_interference` (4 req/s) | stock `mlx_lm.server` | 131.5 | 0.0% | 0.53 | 2.71 | no (404) |
| `long_prompt_interference` (4 req/s) | **MiniServe** | **140.0** | 0.0% | **0.51** | **2.88** | **yes (200)** |
| `overload_burst` (16 req/s) | stock `mlx_lm.server` | 277.5 | 0.0% | 2.54 | 4.12 | no (404) |
| `overload_burst` (16 req/s) | **MiniServe** | **299.6** | 41.7% (429) | **0.69** | **5.80** | **yes (200)** |

- On normal and mixed load, MiniServe matches or slightly beats stock `mlx_lm.server` (+4–6.5%
  throughput, 2.6–3.1× faster TTFT p95), confirming the scheduling layer adds no overhead.
- Under `overload_burst`, stock `mlx_lm.server` queues unboundedly and violates the 2 s TTFT SLO
  (p95 2.54 s); MiniServe sheds excess load with `429 + Retry-After`, holding TTFT p95 at 0.69 s
  (3.7× lower) and lifting goodput by +41% (5.80 vs 4.12 req/s).

### Simulated vs measured

- Throughput error is ≤1% at rates 1–2 and ≤7% for sequential at every rate, but diverges at saturation:
  −23% (static) and −26% (continuous) at rate 8.
- The direction matches the documented cost-model limitation: decode time is sublinear in batch size
  (7.5 ms at B=1, 11.3 ms at B=4), so the linear fit overestimates decode cost in large batches and the
  simulator under-predicts batching gains exactly when batches are fullest. Simulated TTFT under queueing
  is likewise pessimistic (rate-8 continuous p95 0.85 s simulated vs 0.46 s measured).
- Practical boundary: trust the simulator at moderate load; treat saturated-batch numbers as qualitative.

### Soak

3 minutes at 2 req/s with 10% cancellations (360 requests): 322 completed, 38 cancelled, 0 rejected,
0 failed. TTFT p99 0.15 s, ITL p95 10.4 ms, 80.5 tok/s. All checks pass: blocks and KV bytes fully
released, scheduler invariants hold, memory flat (final-quarter growth 8.3 MB, within the check's bound),
no thermal warnings.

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

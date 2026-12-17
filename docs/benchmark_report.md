# Benchmark report

> **Status: results recorded (2026-12-15).** Full protocol: discarded warm-up, 3 randomized repeats per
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

All numbers are means of 3 protocol repeats, ± the repeat standard deviation. Recorded 2026-12-15 on the
project machine (Apple M5, 16 GiB, pinned `mlx` 0.32.5 / `mlx-lm` 0.32.2). Plots are in `docs/images/`.

### Rate sweep (`rate_sweep.png`)

| Variant | Rate (req/s) | Output tok/s | Goodput (req/s) | TTFT p50/p95/p99 (s) | ITL p95 (ms) | E2E p95 (s) | Sim tok/s (err) |
|---|---:|---:|---:|---|---:|---:|---:|
| continuous | 1 | 47.4±0.0 | 1.21 | 0.045 / 0.057 / 0.060 | 8.4 | 0.44 | 47 (+0%) |
| continuous | 2 | 92.3±0.1 | 2.37 | 0.046 / 0.059 / 0.061 | 9.9 | 0.47 | 92 (−0%) |
| continuous | 4 | 175.3±0.3 | 4.49 | 0.049 / 0.126 / 0.231 | 14.8 | 0.58 | 173 (−1%) |
| continuous | 8 | 290.1±3.9 | 7.44 | 0.156 / 0.463 / 0.474 | 27.1 | 0.96 | 215 (−26%) |
| sequential | 1 | 47.4±0.0 | 1.21 | 0.047 / 0.333 / 0.337 | 7.8 | 0.52 | 47 (+0%) |
| sequential | 2 | 92.0±0.1 | 2.36 | 0.071 / 0.477 / 0.531 | 7.6 | 0.66 | 92 (−0%) |
| sequential | 4 | 134.2±0.5 | 3.44 | 0.988 / 1.285 / 1.316 | 7.3 | 1.68 | 124 (−7%) |
| sequential | 8 | 138.5±0.9 | 2.44 | 1.549 / 2.504 / 2.600 | 7.0 | 2.80 | 127 (−8%) |
| static | 1 | 47.4±0.0 | 1.21 | 0.047 / 0.217 / 0.265 | 7.5 | 0.47 | 47 (+0%) |
| static | 2 | 92.0±0.2 | 2.36 | 0.050 / 0.271 / 0.320 | 8.3 | 0.57 | 92 (−0%) |
| static | 4 | 170.8±0.6 | 4.38 | 0.161 / 0.448 / 0.552 | 9.6 | 0.83 | 164 (−4%) |
| static | 8 | 245.0±2.8 | 6.28 | 0.454 / 0.858 / 0.871 | 11.1 | 1.24 | 191 (−22%) |

- Below saturation (rates 1–2) all variants are demand-limited and identical — the expected null result,
  and a check that the harness does not manufacture differences.
- At 8 req/s continuous reaches 290.1 tok/s: **2.1× sequential** (138.5) and +18% over static (245.0).
  Goodput under the 2 s TTFT SLO is 7.44 vs sequential 2.44 req/s. Sequential violates the SLO at rate 8
  (TTFT p95 2.50 s); continuous holds it (0.46 s). E2E p95: 0.96 s vs 2.80 s.
- ITL: sequential is best (7.0–7.8 ms, batch of one); continuous pays for throughput with 27.1 ms p95 at
  rate 8 — well under perception thresholds.
- Sequential saturates at ~138 tok/s, its batch-of-one decode ceiling. The 86.8 tok/s single-request
  baseline used chat-formatted prompts and is not directly comparable.
- Scheduler overhead stays at 4–6 µs per iteration in every cell.

### Length mix (`length_mix.png`)

| Variant | Output tok/s | Goodput (req/s) | TTFT p50/p95/p99 (s) | ITL p95 (ms) | E2E p95 (s) | Sim tok/s (err) |
|---|---:|---:|---|---:|---:|---:|
| continuous | 137.2±0.2 | 3.58 | 0.037 / 0.176 / 0.179 | 17.0 | 0.87 | 134 (−2%) |
| static | 133.4±0.1 | 3.48 | 0.147 / 0.670 / 0.748 | 10.1 | 0.94 | 125 (−6%) |
| sequential | 119.3±0.5 | 3.11 | 0.458 / 0.859 / 0.877 | 7.1 | 1.03 | 113 (−5%) |

- Mixed lengths are where batching helps TTFT most: continuous TTFT p95 is 4.9× better than sequential
  (0.18 s vs 0.86 s), because 512-token prompts no longer serialize behind everything queued before them.
- The +56% mixed-batch padding overhead from [KV accounting](kv_accounting.md) did not bind: four active
  sequences of this mix stay far below the 2 GiB budget.

### Admission ablation (binding budget, `admission_ablation_binding.png`)

The initial 48-block cell (`admission_ablation.png`) was a null result at `max_active_seqs=4` (21%
utilization). Raising `max_active_seqs=8` on a 60/40 short (64+32 tok, 6 blocks) / long (512+64
tok, 36 blocks) mix at 6 req/s makes the 48-block (24 MiB) budget bind:

| Variant | Output tok/s | Rejected | TTFT p95 (s) | E2E p95 (s) | Peak KV (actual) | Budget |
|---|---:|---:|---:|---:|---:|---:|
| `memory_aware` (bypass ≤ 8) | 208.0 | 0.0% | 1.27 | 1.59 | 72.0 MiB | 24 MiB |
| `strict_fifo` (bypass = 0) | 199.5 | 0.0% | 1.38 | 1.73 | 72.0 MiB | 24 MiB |
| `no_admission_control` | 243.4 | 0.0% | 0.33 | 1.16 | 192.0 MiB | 24 MiB |

- `memory_aware` outperforms `strict_fifo` on both throughput (+4.3%) and TTFT p95 (−8%) under the
  same logical block budget.
- `no_admission_control` achieves higher throughput only by blowing **8× past the 24 MiB logical KV
  budget** (192 MiB actual, amplified by mixed-batch left-padding).

### Real-model chunked prefill (`chunked_prefill.png`)

24 requests at 4 req/s, 80% short (16–64 tok) / 20% long (1024 tok) prompts, outputs 32–64 tok,
`max_active_seqs=4`, mean of 2 repeats (`benchmarks/results/real_chunked_prefill.csv`):

| `max_batch_tokens` | Measured ITL p99 (ms) | Measured ITL max (ms) | Measured TTFT p95 (s) | Output tok/s | Sim ITL p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 64 | 30.5 | 41.9 | 1.26 | 244.0 | 26.9 |
| **128** | **39.8** | **43.8** | **1.05** | **255.4** | **42.0** |
| 256 | 68.2 | 69.8 | 0.98 | 259.4 | 72.2 |
| 512 | 41.9 | 130.9 | 0.98 | 259.6 | 132.6 |
| 2048 (no chunking) | 28.6 | 252.1 | 0.91 | 263.7 | 26.2 |

- At `max_batch_tokens=128`, real hardware matches the simulator's 42.0 ms prediction closely:
  **39.8 ms ITL p99** and **43.8 ms ITL max vs 252.1 ms unchunked (~6× lower worst-case decode
  stall)** for only −3.1% throughput.
- At `budget=2048`, `itl_p99` misses the 2–3 stall events from the 3 long prompts in the 24-request
  trace; `itl_max` captures the full 252.1 ms stall.

### Prefix caching (shared-prefix workload, `prefix_cache.png`)

24 requests at 4 req/s, every prompt = an identical 512-token shared prefix + a unique 56–128-token
suffix, outputs 32–64 tok, mean of 2 repeats (`benchmarks/results/prefix_cache.csv`). The control runs
the same trace with all-distinct prompts and the cache on (overhead check); the `off` variant runs the
shared-prefix prompts with the cache disabled (`entries=0`):

| Variant | Output tok/s | Goodput (req/s) | TTFT p50/p95 (s) | Hits | Tokens reused | Hit fraction |
|---|---:|---:|---|---:|---:|---:|
| control (distinct prompts, cache on) | 161.2±0.7 | 3.50 | 0.515 / 1.292 | 0 | 0 | 0% |
| prefix cache off | 162.9±0.0 | 3.54 | 0.482 / 1.223 | 0 | 0 | 0% |
| **prefix cache on** | **177.2±0.1** | **3.85** | **0.055 / 0.150** | 23–24 / 24 | 11776–12288 | 81–85% |

- Identical prompts, cache on vs off: **TTFT p50 8.8× lower** (0.055 vs 0.482 s), p95 8.2× lower
  (0.150 vs 1.223 s), **+9% throughput** (177.2 vs 162.9 tok/s) and +9% goodput.
- Repeat 2 reuses the full prefix in every request (12288 = 24 × 512 tokens); repeat 1 misses only
  the cold first request (11776 = 23 × 512). ~83% of prompt tokens are served from cache (the
  512-token prefix over 576–640-token prompts).
- Overhead check: the control (cache on, nothing shared) matches cache-off within 1% — the cache
  costs nothing when it does not hit.
- Stored cache entries are real bytes outside the per-sequence `cache_bytes` total (hence outside
  the `peak_cache_bytes` column above) and outside the block budget. They are measured separately
  as `prefix_cache_bytes_at_end` (added 2026-12-17; rerun the script to populate this table's
  rows). By arithmetic from the verified 32,768 B/token: one stored 512-token entry ≈ 16 MiB, so
  the default 8-entry cache is ≈ 128 MiB real memory unless `--prefix-cache-max-bytes` caps it
  ([ADR 0003](adr/0003-prefix-caching.md)). An earlier version of this section inferred "~3 MiB for
  8 entries" from the `peak_cache_bytes` delta — that metric cannot see stored entries and the
  inference was wrong.
- Design: [ADR 0003](adr/0003-prefix-caching.md).

### Head-to-head vs stock `mlx_lm.server` (`stock_vs_miniserve.png`)

Both servers run as separate localhost processes, driven by the identical OpenAI `/v1/completions`
SSE client (`stream_options.include_usage=true`, `temperature=0.0`, no `seed` so `mlx_lm.server`
keeps batching active) on identical English prose prompts (`benchmarks/results/stock_vs_miniserve.csv`):

| Scenario | Server | tok/s | Rejected | TTFT p95 (s) | Goodput (req/s) | Prometheus `/metrics` |
|---|---|---:|---:|---:|---:|---|
| `normal_rate8` (8 req/s) | stock `mlx_lm.server` | 168.9 | 0.0% | 0.39 | 3.78 | no (404) |
| `normal_rate8` (8 req/s) | **MiniServe** | **171.5** | 0.0% | **0.12** | **3.84** | **yes (200)** |
| `mix_rate3` (3 req/s) | stock `mlx_lm.server` | 134.3 | 0.0% | 0.58 | 3.51 | no (404) |
| `mix_rate3` (3 req/s) | **MiniServe** | **136.9** | 0.0% | **0.16** | **3.57** | **yes (200)** |
| `long_prompt_interference` (4 req/s) | stock `mlx_lm.server` | 135.3 | 0.0% | 0.50 | 2.78 | no (404) |
| `long_prompt_interference` (4 req/s) | **MiniServe** | **141.2** | 0.0% | 0.55 | **2.91** | **yes (200)** |
| `overload_burst` (16 req/s) | stock `mlx_lm.server` | 316.4 | 0.0% | 2.05 | 5.48 | no (404) |
| `overload_burst` (16 req/s) | **MiniServe** | **335.5** | 41.7% (429) | **0.64** | **6.36** | **yes (200)** |

- On normal and mixed load, MiniServe matches or slightly beats stock `mlx_lm.server` (+1.6–1.9%
  throughput, 3.2–3.6× faster TTFT p95), confirming the scheduling layer adds no overhead.
- Under `long_prompt_interference`, MiniServe keeps the throughput edge (+4.4% tok/s, goodput 2.91 vs
  2.78 req/s); TTFT p95 is parity this run (0.55 vs 0.50 s).
- Under `overload_burst`, stock `mlx_lm.server` queues unboundedly and lands just past the 2 s TTFT
  SLO (p95 2.05 s, p99 2.06 s); MiniServe sheds excess load with `429 + Retry-After`, holding TTFT
  p95 at 0.64 s (3.2× lower) and lifting goodput by +16% (6.36 vs 5.48 req/s).

### Cross-framework baseline: `llama.cpp` `llama-server` (Metal)

Same protocol as the stock comparison — identical OpenAI `/v1/completions` SSE client on the same
traces and prose prompts — but a different engine and quantization: `llama-server` running
`bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M` with Metal kernels vs MiniServe's MLX 4-bit
(`benchmarks/results/llamacpp_vs_miniserve.csv`, single run per cell, recorded 2026-12-17). A
reference point, not an apples-to-apples shootout; no overload scenario (llama.cpp's slot
queueing model differs).

| Scenario | Server | tok/s | TTFT p50/p95/p99 (s) | ITL p99 (ms) | E2E p95 (s) | Goodput (req/s) | Prometheus `/metrics` |
|---|---|---:|---|---:|---:|---:|---|
| `normal_rate8` (8 req/s) | llama.cpp (Q4_K_M, Metal) | 169.4 | 0.051 / 0.386 / 0.522 | 47.1 | 0.97 | 3.79 | no (404) |
| `normal_rate8` (8 req/s) | **MiniServe** | **170.8** | 0.053 / **0.138** / **0.265** | **36.6** | **0.65** | **3.82** | **yes (200)** |
| `mix_rate3` (3 req/s) | llama.cpp (Q4_K_M, Metal) | 135.3 | 0.037 / 0.200 / 0.239 | 131.9 | 1.23 | 3.53 | no (404) |
| `mix_rate3` (3 req/s) | **MiniServe** | **137.5** | 0.040 / **0.185** / **0.213** | **30.2** | **0.85** | **3.59** | **yes (200)** |

- Throughput is parity across frameworks (+0.8–1.6% for MiniServe): a Rust/Metal GGUF engine and
  the MLX engine land within 2% of each other on this 1B model.
- TTFT p50 is parity (llama.cpp is marginally ahead on the mix); the difference is the tail —
  TTFT p95 2.8× lower on MiniServe under uniform load, and **ITL p99 4.4× lower on the
  mixed-length workload** (30.2 vs 131.9 ms): llama.cpp's slot handling stalls decodes longer
  when 512-token prompts land mid-stream.
- E2E p95 is 1.4–1.5× lower on MiniServe in both scenarios.
- Operational surface: MiniServe exposes Prometheus `/metrics` and rejection/backpressure
  semantics; `llama-server` returns 404 on `/metrics`.

### Simulated vs measured

- Throughput error is ≤1% at rates 1–2 and ≤8% for sequential at every rate, but diverges at saturation:
  −22% (static) and −26% (continuous) at rate 8.
- The direction matches the documented cost-model limitation: decode time is sublinear in batch size
  (7.5 ms at B=1, 11.3 ms at B=4), so the linear fit overestimates decode cost in large batches and the
  simulator under-predicts batching gains exactly when batches are fullest. Simulated TTFT under queueing
  is likewise pessimistic (rate-8 continuous p95 0.85 s simulated vs 0.46 s measured).
- Practical boundary: trust the simulator at moderate load; treat saturated-batch numbers as qualitative.

### Soak

3 minutes at 2 req/s with 10% cancellations (360 requests): 322 completed, 38 cancelled, 0 rejected,
0 failed. TTFT p99 0.15 s, ITL p95 10.3 ms, 80.5 tok/s. All checks pass: blocks and KV bytes fully
released, scheduler invariants hold, memory flat (final-quarter growth −30.9 MB, i.e. flat to slightly
shrinking), no thermal warnings.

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

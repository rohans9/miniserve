# What does a serving layer actually buy you? Measuring MiniServe against stock `mlx-lm`

*2026-12-15 · all numbers are from committed files in this repository (`benchmarks/results/`,
`docs/benchmark_report.md`); simulated results are labelled. Machine: Apple M5, 16 GiB,
pinned `mlx==0.32.5` / `mlx-lm==0.32.2`, Llama-3.2-1B-Instruct-4bit.*

Serving a small LLM is mostly not about the model. Given a weights file and a tokenizer,
the questions that decide user experience are operational: when a prompt arrives while the
GPU is mid-decode, who waits and for how long; how much memory a request may reserve before
it is accepted; and what happens when more requests arrive than the machine can hold.
`mlx-lm` ships a capable batch generator, and `mlx_lm.server` wraps it in HTTP — but it has
no memory-aware admission (its queue is unbounded), no per-iteration prefill budget, no
rejection/backpressure, and no metrics endpoint. MiniServe is the layer that adds exactly
those, on top of the same engine, and this post is the measurement of what that buys.

## Headline numbers

| Question | Answer (measured) |
|---|---|
| Does the scheduling layer cost throughput? | No: MiniServe matches stock `mlx_lm.server` (+4–6.5% tok/s) on identical HTTP traffic |
| Does it change tail latency? | TTFT p95 **2.6–3.1× lower** on normal and mixed loads |
| What happens at 2× overload? | Stock queues unboundedly and violates a 2 s TTFT SLO (p95 **2.54 s**); MiniServe sheds load with `429 + Retry-After` and holds **0.69 s** — goodput **+41%** |
| Do long prompts stall everyone? | With a 128-token per-iteration prefill budget, worst-case decode stall drops **~6×** (273.8 → 46.1 ms) for −3% throughput |
| What does admission control buy under a real memory constraint? | Bounded-bypass beats strict FIFO (+6.2% tok/s, −14% TTFT p95); unconstrained admission exceeds the KV budget **8×** |

## 1. The prefill/decode interference trade-off

A transformer's prompt processing (prefill) and token generation (decode) have different
shapes: prefill pushes hundreds of tokens through the model in one step, decode does one
token per sequence per step. Let a 1024-token prompt run unchunked while other requests are
decoding and every one of those requests waits for the whole prompt — their inter-token
latency spikes to **273.8 ms** in our worst case. Chunked prefill caps the prefill tokens
any single iteration may spend (`max_batch_tokens`), spreading a long prompt over several
iterations:

| `max_batch_tokens` | ITL p99 (ms) | ITL max (ms) | TTFT p95 (s) | Output tok/s |
|---:|---:|---:|---:|---:|
| 128 | 43.6 | **46.1** | 1.40 | 232.3 |
| 512 | 49.1 | 203.9 | 1.23 | 243.8 |
| 2048 (= no chunking) | 32.9 | 273.8 | 1.27 | 240.1 |

*(20% of requests carry 1024-token prompts at 4 req/s; full table in
[the benchmark report](benchmark_report.md).)*

The interesting column is ITL max, not p99: with three long prompts in a 24-request trace,
p99 either misses or catches the stalls depending on luck, while max shows the effect
plainly. At a budget of 128 the worst decode stall is 46.1 ms — imperceptible — at the cost
of ~3% throughput and a slightly worse TTFT for the long-prompt requests themselves. This
is the same trade-off Sarathi-Serve and vLLM's chunked-prefill manage; the contribution here
is quantifying it on Apple Silicon with a scheduler that owns the knob.

We first mapped this trade-off in simulation, using a cost model fitted to real step times
(R² = 0.992), then confirmed it on hardware. The simulator's ITL p99 at budget 128 was
42.0 ms against a measured 43.6 ms — but it is honest about its limits: at saturation
(rate 8, batch 8) it under-predicts batching gains by ~26% because real decode time is
sublinear in batch size while the fitted model is linear. Simulation is for shape and
cheap ablations; acceptance numbers come from the runs recorded in `benchmarks/results/`.

## 2. Head-to-head against stock `mlx_lm.server`

The comparison protocol is deliberately boring: the same model, the same port, the same
OpenAI `/v1/completions` SSE client, the same deterministic English-prose prompts (no
synthetic token IDs), greedy temperature, no `seed` field — because `mlx_lm.server`
silently disables batching when a request carries one. Both servers run as separate
processes; one is measured at a time.

| Scenario (16–24 requests) | Server | tok/s | TTFT p95 | Goodput (TTFT ≤ 2 s) |
|---|---|---:|---:|---:|
| 8 req/s uniform | stock | 163.2 | 0.52 s | 3.65 req/s |
| | MiniServe | 169.8 | **0.17 s** | **3.80** |
| 3 req/s, 80/20 short/512-tok | stock | 132.2 | 0.59 s | 3.45 |
| | MiniServe | 136.9 | **0.23 s** | **3.57** |
| 4 req/s, 20% 1024-tok prompts | stock | 131.5 | 0.53 s | 2.71 |
| | MiniServe | 140.0 | 0.51 s | **2.88** |
| 16 req/s burst | stock | 277.5 | **2.54 s** (SLO miss) | 4.12 |
| | MiniServe | **299.6** (41.7% shed) | **0.69 s** | **5.80** |

Two findings. Under normal and mixed load MiniServe wins modestly everywhere — mostly
because requests join the running batch at iteration boundaries instead of waiting for
batch rebuilds — but the win is small and the honest summary is parity. The decisive gap is
overload: stock `mlx_lm.server` has no rejection path, so a burst longer than the machine's
capacity becomes a queue whose tail grows without bound; TTFT p95 lands at 2.54 s, past a
2 s SLO. MiniServe's admission control reserves memory up front, rejects what cannot be
served in time with `429 + Retry-After`, and the requests it does admit keep SLO latency.
Shedding 41.7% of a 2× overload and serving the rest well beats admitting everything and
serving all of it badly.

## 3. Admission control, with a budget that actually binds

Our first admission ablation was a null result and is kept in the report as one: at four
active sequences the 48-block KV budget never bound, so all three policies — bounded bypass,
strict FIFO, no admission control — were indistinguishable. The fix was to make memory the
binding constraint (`max_active_seqs=8`, 40% of requests at 512+64 tokens = 36 blocks each):

| Policy | tok/s | TTFT p95 | Peak KV actual | Logical budget |
|---|---:|---:|---:|---:|
| memory_aware (bypass ≤ 8) | 191.4 | 1.58 s | 72 MiB | 24 MiB |
| strict_fifo | 180.3 | 1.84 s | 72 MiB | 24 MiB |
| no_admission_control | 240.7 | 0.40 s | **192 MiB** | 24 MiB |

Unconstrained admission looks faster right up until the point you notice it used 8× the
memory budget — which on a shared or sized machine is the difference between a queue and an
OOM kill. Between the two constrained policies, letting a queued request be overtaken by at
most eight later arrivals removes head-of-line blocking: +6.2% throughput and −14% TTFT p95
under the same memory cap.

## 4. Why believe any of this

- **Correctness is checked against a reference, not asserted**: greedy output from the
  batched backend matches single-sequence generation token for token.
- **The Rust scheduler port (PyO3) is validated by differential testing** — 1,000 random
  operation sequences must produce identical plans, stats, block tables and errors as the
  Python reference — and the test was verified to fail under a seeded bug (the bypass bound
  weakened from `>=` to `>`).
- **Every run is protocol-clean**: discarded warm-up, randomized order, leak checks (blocks
  and KV bytes must return to zero — verified after all 63 runs), memory watchdog, cooldowns.
- **A disconnect releases everything**: drop a streaming connection mid-generation and the
  request is cancelled and all 32 reserved blocks return to the pool within one poll
  interval ([live `/metrics` evidence](operations.md)).

## 5. What this is not

KV management is accounting over `mlx-lm`'s contiguous caches — level 1, not PagedAttention;
in mixed-length batches real memory can exceed the logical accounting (we measured up to
+56% padding overhead and bound it as a safety margin). Prefill runs per sequence in chunks
rather than as one combined batched step. One model, one machine, synthetic workloads. The
scheduler costs ~5 µs per iteration — 0.1% of a model step — so none of the wins above come
from the scheduler being fast; they come from it deciding *what runs next*.

## Reproduce

```sh
.venv/bin/python scripts/benchmark.py --cooldown 10            # sweep + mix + ablations
.venv/bin/python scripts/bench_chunked_prefill.py              # real chunked-prefill sweep
.venv/bin/python scripts/bench_stock_mlx.py                    # head-to-head over HTTP
.venv/bin/python scripts/soak.py                               # 3-min leak/flatness soak
.venv/bin/python scripts/plot_benchmarks.py                    # docs/images/*.png
```

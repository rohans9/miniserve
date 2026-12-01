# What MiniServe can reuse from `mlx-lm`

Pinned: `mlx==0.32.5`, `mlx-lm==0.32.2` (read in `mlx_lm/generate.py` and `mlx_lm/models/cache.py`).
Smoke test: `scripts/batch_generator_smoke.py` ran 3 sequences on Llama-3.2-1B-4bit, with the third inserted
mid-flight at step 5. All three produced 24 tokens and the outputs were sensible.

**Headline finding:** the pinned `mlx-lm` already implements continuous batching, including mid-flight joins
and chunked prompt processing. Building those is not MiniServe's contribution. See
[ADR 0001](adr/0001-contribution-framing.md).

## Reusable

| Piece | Where | What it gives us |
|---|---|---|
| `BatchKVCache` | `models/cache.py` | Left-padded batched K/V; `merge`, `extend` (join), `filter` (leave), `extract` (one sequence), `trim`, `nbytes`, mask creation |
| `BatchRotatingKVCache` | `models/cache.py` | Same for sliding-window models (not needed for Llama-3.2-1B) |
| `BatchGenerator` | `generate.py` | `insert` / `insert_segments`, `remove(uids)`, `next()` returning `(prompt_responses, generation_responses)`, `prompt_cache_nbytes`, stats counters |
| `PromptProcessingBatch` / `GenerationBatch` | `generate.py` | Two-stage pipeline. Finished prefill is split off and `extend`ed into the running batch, so sequences join mid-flight |
| Per-sequence sampler, logits processors, `max_tokens`, `StopSequences` (token-level) | `generate.py` | Maps onto `SamplingParams` and `StopConfig` |
| `prefill_step_size` | `BatchGenerator` | Prompts are fed in chunks of at most N tokens per `next()` call |
| `batch_generate` | `generate.py` | Offline convenience wrapper, which is useful as the "static batching" baseline |

## Missing (MiniServe's scope)

| Gap | Detail in the pinned code |
|---|---|
| **Memory-aware admission** | Only counts exist: `completion_batch_size` and `prefill_batch_size`. No byte or block budget, no reservation of `max_tokens`, no rejection or backpressure. `insert` always accepts |
| **Token budget per iteration** | No `max_batch_tokens`. Every sequence in the prompt batch takes up to `prefill_step_size` (default 2048) tokens per call |
| **Prefill/decode interleaving control** | `_next` always runs a decode step and then a prefill step in the same call. The prefill chunk size is the only knob, and the scheduler cannot choose how much prefill happens in an iteration. Large prefills stall decode (ITL tail) |
| **Fairness / aging / priorities** | The waiting queue is a plain FIFO deque. No starvation bound |
| **Plan/update separation** | `next()` plans and executes in one monolithic call, so a scheduler cannot be tested or ported to Rust as pure logic. A `ModelBackend` wrapper is needed |
| **Block accounting** | Caches are contiguous per layer, left-padded (Level 1 in the plan). `filter` and `extend` re-pad and copy. There is no block table, no free list and no fragmentation metric. Predicted KV bytes must be computed by MiniServe |
| **Request lifecycle** | No explicit states, cancel semantics (other than `remove`), failure isolation or TTFT/ITL timestamps |
| **Preemption / recompute** | Not present (optional ablation in the plan) |
| **Metrics, load generator, HTTP API** | Only coarse `BatchStats` counters |
| **Deterministic simulation** | None; no GPU-free path |

## Caveats to test in Tier 1
- Greedy batched output must be compared token-for-token with single-request output. Padding and masks can change
  numerics slightly, so a greedy-equivalence test must be run, not assumed.
- `filter` and `extend` copy or pad caches, so mid-flight joins cost memory traffic that the simulator cost model
  must capture when fitting the simulator.
- `mx.clear_cache()` is called every 512 generation steps inside `_next`. Account for it when measuring memory.
- Chunked prefill exists only through `prefill_step_size`. Tier 2's "chunked prefill" item is therefore about the
  scheduler *choosing* chunk budgets per iteration, not about the mechanism.

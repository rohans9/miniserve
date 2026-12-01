# ADR 0001: Contribution framing: scheduling, admission and measurement on top of `mlx-lm`

- Status: accepted (Phase 0)
- Date: 2026-12-01

## Context
The initial design assumed continuous batching in MLX might need to be built from scratch. Reading
`mlx-lm==0.32.2` (see [mlx_lm_reuse.md](../mlx_lm_reuse.md)) shows it already provides `BatchKVCache`,
`BatchGenerator` with `insert`/`remove`, mid-flight joins via batch `extend`, per-sequence samplers and stop
sequences, and chunked prompt processing. A mid-flight-join smoke test ran successfully.

It does not provide memory-aware admission, token budgets, aging/fairness, block accounting, a testable
plan/update scheduler split, metrics, a load generator, or an HTTP layer.

## Decision
1. MiniServe **reuses** `mlx-lm`'s batched cache and generator primitives behind `ModelBackend`. It does not
   re-implement them.
2. The contribution is the **scheduler, admission control, KV block accounting, simulator, load generator and
   benchmarks**, together with a correctness harness (greedy equivalence versus a single-request reference).
3. The README states this plainly and does not present batching itself as novel.
4. The KV level reached is L1 (accounting over contiguous caches), not PagedAttention.
5. Chunked prefill in the roadmap (Tier 2) means the scheduler *chooses* per-iteration prefill budgets. The mechanism is
   `prefill_step_size`.

## Consequences
- Tier 1 effort moves from "make batching work" to "make it controllable and measurable". Continuous batching on MLX is mostly
  integration and verification.
- Pinned versions matter: if `mlx-lm` changes `BatchGenerator` internals, the `MLXBackend` adapter is the only
  thing that should break.
- If a plan/update split cannot be achieved by wrapping `BatchGenerator.next`, `MLXBackend` may drive
  `PromptProcessingBatch` and `GenerationBatch` directly. Decide this when building the MLX backend.
- Risk: the work could look like a wrapper around `mlx-lm`. The mitigation is rigorous measurement, with
  admission and fairness ablations against stock `BatchGenerator` as a baseline.

## Repository layout note
The original design placed the package at `python/miniserve/`, a convention for mixed Rust/Python (maturin)
projects. Until Tier 2 exists, the package lives in `src/miniserve/`, the standard layout for pure-Python
projects. If Tier 2 is approved, moving back is a directory move plus the `python-source` maturin setting.

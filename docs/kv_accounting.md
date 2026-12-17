# KV accounting and cost model

## Bytes per token

For Llama-3.2-1B-Instruct 4-bit: `2 × 16 layers × 8 KV heads × 64 head_dim × 2 B = 32,768 B/token`.
`KVShape` in `src/miniserve/backends/kv_accounting.py` computes this from the model config.
The KV cache is not quantized.

## What `mlx-lm` actually allocates

`mlx-lm` grows each cache buffer in steps of 256 tokens, so allocation is `ceil(tokens / 256) × 256`
tokens, not the logical length. `BatchedMLXBackend` pads buffers to the same multiple so that the
prediction is exact.

`scripts/kv_accounting.py` compares predicted bytes, `cache.nbytes` and the growth of
`mx.get_active_memory()` over uniform and mixed batches
(`benchmarks/results/kv_accounting.csv`, `kv_accounting_summary.json`):

| Check | Result |
|---|---|
| Uniform batches: predicted vs `cache.nbytes` | 0% error |
| Padded-batch model vs `cache.nbytes` | 0% error |
| `cache.nbytes` vs active-memory growth | within 0.6 MiB |
| Largest padding waste in a mixed batch | +56% over the per-sequence sum |

## Batch padding

A batch of B sequences costs `B × capacity of its longest member`. A mixed batch therefore uses more
memory than the sum of its per-sequence sizes (for example 64+64+64+1000 tokens: 128 MiB instead of
56 MiB).

The scheduler's block manager counts logical per-request tokens (`prompt + max_tokens`), so it
**underestimates** real memory for mixed batches. The error is bounded by
`max_active_seqs × longest request`. Treat that bound as a safety margin when choosing the KV budget:
with 4 active sequences and requests up to 2,304 tokens it is about 288 MiB.

## Prefix-cache entries

An enabled prefix cache holds stored entries that appear in **neither** the block accounting nor the
per-sequence `cache_bytes()` total: one 512-token entry is `512 × 32,768 B = 16 MiB`, so the default
8-entry cache is up to 128 MiB on top of the reservations. This is pure overhead, not capacity:
`LRUPromptCache.fetch_nearest_cache` deep-copies the entry on every hit, so a cache-hit request's own
KV is that of an identical miss ([ADR 0003](adr/0003-prefix-caching.md)). The footprint is exported
as `miniserve_prefix_cache_bytes` and bound by `prefix_cache_max_bytes` (LRU eviction past the cap,
`0` keeps no entries); pick the cap together with the batch-padding margin above.

## Cost model

`scripts/fit_cost_model.py` fits `step_time = fixed + per_decode_seq × B + per_prefill_token × P`
to measured iteration times (`benchmarks/results/cost_model.json`):

| Term | Value |
|---|---|
| fixed | 4.59 ms |
| per decode sequence | 2.64 ms |
| per prefill token | 0.236 ms |
| R² | 0.992 |
| worst cell error | 33.7% |

**Limitation:** decode step time is sublinear in batch size (7.5 ms at B=1, 11.3 ms at B=4), so the
linear model overestimates at B=4 and underestimates small batches. The fit is dominated by prefill
cells. Simulated results are always labelled as such and are compared with measured runs in
`benchmarks/results/sim_runs.csv`.

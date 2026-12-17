# ADR 0003: Prefix caching at the backend, reservations unchanged

- Status: accepted
- Date: 2026-12-15
- Amended: 2026-12-17 — stored-entry byte accounting added; the per-request "slack"
  consequence was wrong and is corrected below (see Consequences).

## Context

Tier 3 asks for prefix caching: requests that share a prompt prefix (a system prompt, a
repeated instruction template) should not pay to prefill the shared part twice. On Apple
Silicon a 512-token prefill costs roughly 60× more decode steps' worth of time than a
single decode step, so a shared system prompt dominates TTFT for short requests.

Two designs were considered:

1. **Backend-level KV reuse** — when a new sequence's tokens extend a cached prefix, seed
   its per-layer KV cache with the matched prefix and prefill only the suffix.
2. **vLLM-APC-style shared accounting** — additionally make the block manager count only
   suffix + `max_tokens` blocks for cache-hit requests, with refcounted shared blocks.

## Decision

1. Implement design 1 only. Admission, reservations and the scheduler are untouched: every
   request still reserves `prompt + max_tokens` blocks up front, so the no-preemption
   guarantee and all differential-tested scheduler/block-manager logic are unchanged.
2. Reuse `mlx_lm.models.cache.LRUPromptCache` (token trie + LRU eviction + deep-copy on
   fetch) behind a thin adapter, `backends/prefix_cache.py`. This follows ADR 0001: do not
   re-implement what the pinned mlx-lm provides.
3. Lookups query `prompt[:-1]`, and mlx_lm itself caps a match at `len(query) - 1`, so the
   last two tokens are always prefilled. A KV hit carries no logits; a real forward step
   must produce them for the final position.
4. Insertion happens when a sequence's prefill completes, storing a **private copy**
   (`mx.concatenate` always allocates) so the live sequence can keep mutating its own
   cache without aliasing a stored entry. The single-sequence backend keeps decoding into
   its per-sequence cache after prefill, which makes by-reference storage unsafe there.
5. Positions need no bookkeeping: RoPE offsets derive from each layer's `offset`, which
   equals the matched prefix length, so a seeded cache produces bit-identical KV to a full
   prefill of the same tokens. Verified by greedy-equivalence tests.
6. Expose counters, not configuration surface, in the metrics: `hits`,
   `tokens_reused`, `inserts` (backend `prefix_cache_stats()`), surfaced as
   `miniserve_prefix_cache_hits_total` and `miniserve_prefix_cache_tokens_reused_total`.
   `prefix_cache_entries` (default 8, `0` disables) bounds the entry count. Amended: stored
   entries are also byte-visible and byte-capped — `prefix_cache_bytes()` feeds
   `miniserve_prefix_cache_bytes` and the `/scheduler/status` snapshot, and
   `prefix_cache_max_bytes` (default unbounded, `0` keeps no entries) makes `LRUPromptCache`
   evict least-recently-used entries past the cap. One entry holds the full-prompt KV, so
   8 × 512-token prompts ≈ 128 MiB (measured 152 MiB for the benchmark's 576–640-token
   prompts).

## Consequences

- TTFT for cache-hit requests drops by the prefill time of the matched prefix. KV memory per
  hit request does **not** shrink: `LRUPromptCache.fetch_nearest_cache` deep-copies the
  stored entry on every fetch (`cache.py:1656/1666/1672`), so a hit request owns a private
  full-prefix copy and its real KV is that of an identical miss. The cache saves prefill
  compute, not KV bytes; the unchanged reservation stays a sound upper bound, and there is
  no per-request slack to reclaim. (An earlier version of this ADR called the gap "slack";
  that was wrong.)
- The cache's own footprint is real memory *outside* the block budget — the same direction
  as the padding issue in [KV accounting](../kv_accounting.md): real memory exceeds what the
  accounting counts. It is now observable (`prefix_cache_bytes()` →
  `miniserve_prefix_cache_bytes`) and bounded (`prefix_cache_max_bytes`); size the cap
  together with the KV-budget safety margin.
- Concurrent same-prefix requests can miss: a lookup happens at admission, before an
  earlier identical prompt has finished prefilling and inserted. Mitigation (batching
  lookups at iteration boundaries) is deferred.
- Design 2 (vLLM-APC-style shared accounting) was re-examined and rejected on contiguous
  per-layer caches. Because fetches deep-copy, reducing a hit request's reservation to
  suffix + `max_tokens` would silently under-count real memory by the whole prefix per hit
  request — over-admitting exactly on shared-prefix load, the workload where it matters
  most. A shared-head + private-tail layout would make reservations honest again but is
  inexpressible without paged KV or copy-on-write, i.e. outside this project's level-1
  accounting scope (ADR 0001).
- The `test_cache_bytes_match_model_config` contract applies to full prefills; it runs on
  a prefix-cache-disabled backend.

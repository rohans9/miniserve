# Baseline report (Phase 0)

## 1. Machine and toolchain
| Item | Value |
|---|---|
| Chip | Apple M5 (arm64) |
| RAM | 16 GiB (17,179,869,184 bytes) |
| macOS | 26.6.2 (25G83) |
| Python | 3.12.10 (venv `.venv`) |
| `mlx` / `mlx-metal` | 0.32.5 / 0.32.5 (pinned) |
| `mlx-lm` | 0.32.2 (pinned) |
| transformers | 5.24.1 |
| ruff / mypy / pytest / hypothesis | 0.17.6 / 2.4.1 / 9.2.0 / 6.170.27 |
| git | 2.50.1 |
| **cargo / rustc / maturin** | **not installed.** Needed only for Tier 2; reported, not installed |
| Thermal state (`pmset -g therm`) | no warnings recorded |

## 2. Model
`mlx-community/Llama-3.2-1B-Instruct-4bit` (primary). Fallback (Qwen3-0.6B 4-bit) not needed.

Real sizes from the Hub file listing: `model.safetensors` is **695,283,921 B (0.695 GB)**, below the 1 GB limit.
The whole repo is about 713 MB. It loaded in `mlx-lm` 0.32.2 (first load of 81 s was dominated by the download).
Active memory after load is 695,243,528 B. Config: 16 layers, 32 attention heads, **8 KV heads**, head_dim 64,
bf16/fp16 activations. This is grouped-query attention. KV cache is not quantized.

## 3. Single-request baseline
Command: `scripts/single_request_baseline.py` (chat prompt of 45 tokens, greedy, `max_tokens=128`, memory limit set to 6 GiB).

| Metric | Value |
|---|---|
| Generation | 128 tokens at **86.8 tokens/s** |
| Prompt | 45 tokens at 38.9 tokens/s (cold, includes kernel warm-up; not representative) |
| `mx.get_active_memory` after load | 695,243,528 B (663 MiB) |
| Active after generation | 695,506,952 B |
| `mx.get_peak_memory` | 759,112,572 B (724 MiB) |

This is a single run without repeats. Tier 1 requires 3 or more repeats with a discarded warm-up.

## 4. KV bytes per token
Formula: `2 × layers × kv_heads × head_dim × dtype_bytes = 2 × 16 × 8 × 64 × 2 = 32,768 B/token (32 KiB)`.

Measured with `scripts/kv_cache_calibration.py` (chunked prefill of synthetic tokens into a fresh `KVCache`, 256-token chunks):

| Tokens | Predicted | `cache.nbytes` | Active-memory growth | Growth per token |
|---|---|---|---|---|
| 256 | 8.0 MiB | 8.0 MiB | 19.3 MiB | 77 KiB |
| 512 | 16.0 MiB | 16.0 MiB | 19.8 MiB | 40 KiB |
| 1024 | 32.0 MiB | 32.0 MiB | 35.8 MiB | 36 KiB |
| 2048 | 64.0 MiB | 64.0 MiB | 84.0 MiB | 42 KiB |

- `cache.nbytes` matches the prediction exactly, so the formula is correct for the bytes in use.
- Active-memory growth runs higher: **+11 MiB at 256 tokens, +4 MiB at 512 and 1024, +20 MiB at 2048**. This is the
  extra from step-sized (256-token) cache allocation slack plus transient activations. It looks like a non-monotonic
  overhead of 4–20 MiB and not a per-token cost, but with four points that is a hypothesis to verify during KV accounting validation.
- Peak memory during the 2048-token prefill was 1.08 GB in total (weights 0.70 GB plus KV 0.07 GB plus activations).

## 5. Provisional cache budget (16 GiB machine)
Cap: weights plus KV at most 40–50 % of RAM, i.e. 6.4–8.0 GiB. The conservative end is used.

| Item | Size |
|---|---|
| Total cap (40 %) | 6.4 GiB |
| Weights | 0.65 GiB |
| Activation/prefill headroom (measured ~0.4 GB at 2048 tokens; doubled) | 0.8 GiB |
| Slack for allocator and padding (about 15 % of KV) | 0.5 GiB |
| **Theoretical KV ceiling** | about 4.4 GiB, or about 144k tokens |
| **Provisional Tier 1 KV budget** | **2 GiB = 65,536 tokens** |

Provisional numbers:
- Block size 16 tokens = 512 KiB per block, so **4,096 blocks** in the budget.
- Admission with full `max_tokens` reservation: `ceil((prompt + max_tokens) / 16)` blocks per sequence.
  Example: 4 sequences of 2k+512 tokens each use about 0.31 GiB, far below the budget. The budget is therefore
  not the binding constraint at `max_active_seqs` 4–8. Raise the load or lengths (and watch pressure) to
  make admission matter.
- Set `mx.set_memory_limit` to 6 GiB, as in the baseline script, and `mx.set_cache_limit` small.
- Left-padding in `BatchKVCache` wastes memory proportional to length spread, so the accounting must charge
  padded length. This belongs to KV accounting validation.
- KV accounting validation must replace the margin with a measured one.

## 6. Resource notes
Memory free was 50 % before and 33 % after all runs (the model and other apps are resident). No memory-pressure or
thermal warnings appeared. Runs lasted seconds.

## 7. Decisions for you
1. **Reframing (needs your OK):** `mlx-lm` already has continuous batching (ADR 0001). I propose Tier 1 focuses on
   scheduling, admission, accounting and benchmarks. Confirm.
2. **Model:** keep Llama-3.2-1B 4-bit. No change needed.
3. **Memory cap:** the 2 GiB KV budget is conservative. Keep it, or allow up to about 4 GiB?
4. **Rust:** `cargo` and `maturin` are missing. Install only when Tier 2 is approved.

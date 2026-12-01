"""KV cache size prediction, kept free of MLX so it can be tested and used by the scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MLX_CACHE_STEP = 256  # mlx-lm grows (Batch)KVCache buffers in steps of this many tokens


@dataclass(frozen=True)
class KVShape:
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # bf16/fp16; the KV cache is never quantized

    def __post_init__(self) -> None:
        if min(self.layers, self.kv_heads, self.head_dim, self.dtype_bytes) < 1:
            raise ValueError("all KV shape fields must be at least 1")

    @classmethod
    def from_model_args(cls, args: Any, dtype_bytes: int = 2) -> KVShape:
        """Build from an mlx-lm `ModelArgs`-like object (attribute access)."""
        head_dim = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
        return cls(args.num_hidden_layers, args.num_key_value_heads, head_dim, dtype_bytes)

    @property
    def bytes_per_token(self) -> int:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes

    def logical_bytes(self, tokens: int) -> int:
        """Bytes for exactly `tokens` cached tokens."""
        return tokens * self.bytes_per_token

    def allocated_bytes(self, tokens: int, step: int = MLX_CACHE_STEP) -> int:
        """Bytes mlx-lm actually allocates for one sequence: rounded up to whole `step`s."""
        return allocated_tokens(tokens, step) * self.bytes_per_token


def allocated_tokens(tokens: int, step: int = MLX_CACHE_STEP) -> int:
    if tokens < 0 or step < 1:
        raise ValueError("tokens must be non-negative and step positive")
    return -(-tokens // step) * step

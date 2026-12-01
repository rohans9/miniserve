"""Compare predicted KV cache bytes with measured memory growth (short, bounded run)."""

import argparse
import json

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from _common import DEFAULT_MODEL, MEMORY_LIMIT_BYTES

CHUNK_TOKENS = 256
DEFAULT_LENGTHS = (256, 512, 1024, 2048)
KV_DTYPE_BYTES = 2  # fp16/bf16 activations; the KV cache is not quantized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    args = parser.parse_args()

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    model, *_ = load(args.model)

    cfg = model.args
    head_dim = cfg.head_dim or cfg.hidden_size // cfg.num_attention_heads
    bytes_per_token = (
        2 * cfg.num_hidden_layers * cfg.num_key_value_heads * head_dim * KV_DTYPE_BYTES
    )

    baseline = mx.get_active_memory()
    rows = []
    for length in args.lengths:
        cache = make_prompt_cache(model)
        tokens = mx.array([[1000 + i % 500 for i in range(length)]])
        for start in range(0, length, CHUNK_TOKENS):
            model(tokens[:, start : start + CHUNK_TOKENS], cache=cache)
            mx.eval([c.state for c in cache])
        rows.append(
            {
                "tokens": length,
                "predicted_bytes": bytes_per_token * length,
                "cache_nbytes": sum(c.nbytes for c in cache),
                "active_growth_bytes": mx.get_active_memory() - baseline,
            }
        )
        del cache
        mx.clear_cache()

    print(
        json.dumps(
            {
                "model": args.model,
                "bytes_per_token": bytes_per_token,
                "rows": rows,
                "peak_bytes": mx.get_peak_memory(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

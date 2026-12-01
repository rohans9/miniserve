"""Single-request baseline: load the model, generate ~128 tokens, record speed and memory."""

import argparse
import json
import time

import mlx.core as mx
from mlx_lm import load, stream_generate

from _common import DEFAULT_MODEL, MEMORY_LIMIT_BYTES

PROMPT = "Write a short story about a lighthouse keeper."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)

    start = time.perf_counter()
    model, tokenizer, *_ = load(args.model)
    mx.eval(model.parameters())
    load_seconds = time.perf_counter() - start
    weights_bytes = mx.get_active_memory()
    mx.reset_peak_memory()

    prompt = tokenizer.apply_chat_template(  # type: ignore[no-untyped-call]
        [{"role": "user", "content": PROMPT}], add_generation_prompt=True
    )
    responses = list(stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens))
    if not responses:
        raise RuntimeError("generation produced no output")
    last = responses[-1]

    print(
        json.dumps(
            {
                "model": args.model,
                "load_seconds": round(load_seconds, 2),
                "weights_active_bytes": weights_bytes,
                "prompt_tokens": last.prompt_tokens,
                "prompt_tokens_per_second": last.prompt_tps,
                "generated_tokens": last.generation_tokens,
                "generated_tokens_per_second": last.generation_tps,
                "active_bytes_after": mx.get_active_memory(),
                "peak_bytes": mx.get_peak_memory(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

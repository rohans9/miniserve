"""Save greedy reference outputs from plain mlx-lm, used as ground truth by the backend tests."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate

from _common import DEFAULT_MODEL, MEMORY_LIMIT_BYTES

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village near the sea, there lived",
    "1 + 1 =",
    "Write a haiku about autumn leaves falling softly on the quiet river:",
]
OUTPUT = Path(__file__).resolve().parent.parent / "tests/real_model/data/greedy_reference.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    model, tokenizer, *_ = load(args.model)
    entries = []
    for prompt in PROMPTS:
        ids = list(tokenizer.encode(prompt))
        tokens = [
            r.token for r in stream_generate(model, tokenizer, ids, max_tokens=args.max_tokens)
        ]
        entries.append(
            {
                "prompt": prompt,
                "prompt_ids": ids,
                "tokens": tokens,
                "text": tokenizer.decode(tokens),
            }
        )
    OUTPUT.write_text(
        json.dumps(
            {
                "model": args.model,
                "mlx_lm": "0.32.2",
                "max_tokens": args.max_tokens,
                "cases": entries,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {len(entries)} cases to {OUTPUT}")


if __name__ == "__main__":
    main()

"""Tiny BatchGenerator smoke test: two sequences, one joining mid-flight."""

import argparse

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator

from _common import DEFAULT_MODEL, MEMORY_LIMIT_BYTES

MAX_TOKENS = 24
JOIN_STEP = 5
MAX_STEPS = 200
INITIAL_PROMPTS = ("The capital of France is", "Count: 1, 2, 3,")
LATE_PROMPT = "Once upon a time"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    model, tokenizer, *_ = load(args.model)
    mx.reset_peak_memory()

    generator = BatchGenerator(
        model, max_tokens=MAX_TOKENS, completion_batch_size=4, prefill_batch_size=2
    )
    generator.insert([tokenizer.encode(p) for p in INITIAL_PROMPTS])

    outputs: dict[int, list[int]] = {}
    expected_sequences = len(INITIAL_PROMPTS) + 1
    for step in range(1, MAX_STEPS + 1):
        _, responses = generator.next()  # type: ignore[no-untyped-call]
        for r in responses:
            outputs.setdefault(r.uid, []).append(r.token)
        if step == JOIN_STEP:
            generator.insert([tokenizer.encode(LATE_PROMPT)])
        if len(outputs) == expected_sequences and all(
            len(v) >= MAX_TOKENS for v in outputs.values()
        ):
            break
    else:
        raise RuntimeError(f"sequences did not finish within {MAX_STEPS} steps")

    print(f"steps={step} tokens={ {k: len(v) for k, v in outputs.items()} }")
    print(f"peak_bytes={mx.get_peak_memory()}")
    for uid, tokens in outputs.items():
        print(uid, repr(tokenizer.decode(tokens)))


if __name__ == "__main__":
    main()

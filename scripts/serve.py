"""Launch the MiniServe OpenAI-compatible HTTP server from the command line."""

from __future__ import annotations

import argparse

import uvicorn

from _common import DEFAULT_MODEL
from miniserve.api.app import create_app
from miniserve.backends.mlx_batched_backend import BatchedMLXBackend
from miniserve.engine.service import EngineService
from miniserve.sched_ref import SchedulerConfig
from miniserve.sched_ref.rust_scheduler import RustScheduler
from miniserve.sched_ref.scheduler import Scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--total-blocks", type=int, default=4096)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-active-seqs", type=int, default=4)
    parser.add_argument("--max-batch-tokens", type=int, default=512)
    parser.add_argument("--max-queue", type=int, default=8)
    parser.add_argument("--max-bypass", type=int, default=8)
    parser.add_argument(
        "--prefix-cache-entries",
        type=int,
        default=8,
        help="prompt-prefix KV entries kept for reuse (0 disables prefix caching)",
    )
    parser.add_argument(
        "--prefix-cache-max-bytes",
        type=int,
        default=None,
        help="byte cap on stored prefix-cache entries; the least recently used entries are "
        "evicted past it (default: no byte cap, only the entry count)",
    )
    parser.add_argument("--rust", action="store_true", help="use the Rust scheduler core")
    args = parser.parse_args()

    backend = BatchedMLXBackend.from_pretrained(
        args.model,
        prefix_cache_entries=args.prefix_cache_entries,
        prefix_cache_max_bytes=args.prefix_cache_max_bytes,
    )
    config = SchedulerConfig(
        total_blocks=args.total_blocks,
        block_size=args.block_size,
        max_active_seqs=args.max_active_seqs,
        max_batch_tokens=args.max_batch_tokens,
        max_queue=args.max_queue,
        max_bypass=args.max_bypass,
    )
    factory = RustScheduler if args.rust else Scheduler
    service = EngineService(backend, config, scheduler_factory=factory)
    app = create_app(service, model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

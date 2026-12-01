"""Open-loop and closed-loop execution of a trace against any sender."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine, Sequence
from typing import Any

from miniserve.loadgen.trace import TraceEntry
from miniserve.metrics.records import RequestResult

# A sender performs one request. `t0` is the run start on `time.monotonic()`; it must report
# every time relative to t0 and use `entry.arrival_time` as the arrival time.
Sender = Callable[[TraceEntry, float], Coroutine[Any, Any, RequestResult]]


async def run_open_loop(trace: Sequence[TraceEntry], send: Sender) -> list[RequestResult]:
    """Fire each request at its scheduled time regardless of completions (no hidden queueing)."""
    t0 = time.monotonic()
    tasks: list[asyncio.Task[RequestResult]] = []
    for entry in sorted(trace, key=lambda e: e.arrival_time):
        delay = t0 + entry.arrival_time - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(send(entry, t0)))
    return list(await asyncio.gather(*tasks))


async def run_closed_loop(
    trace: Sequence[TraceEntry], send: Sender, concurrency: int
) -> list[RequestResult]:
    """Keep `concurrency` requests in flight; arrival time is when each request is issued."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    t0 = time.monotonic()
    pending = asyncio.Queue[TraceEntry]()
    for entry in trace:
        pending.put_nowait(entry)
    results: list[RequestResult] = []

    async def worker() -> None:
        while not pending.empty():
            entry = pending.get_nowait()
            issued = time.monotonic() - t0
            results.append(await send(_at(entry, issued), t0))

    await asyncio.gather(*[worker() for _ in range(concurrency)])
    return sorted(results, key=lambda r: r.request_id)


def _at(entry: TraceEntry, arrival: float) -> TraceEntry:
    return TraceEntry(entry.request_id, arrival, entry.prompt_len, entry.max_tokens, entry.seed)

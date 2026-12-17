"""Runs the engine loop on its own thread and bridges it to asyncio.

All scheduler and backend access happens on the engine thread. The event loop never blocks on
a model step: it hands commands over through a queue and receives results with
`call_soon_threadsafe`. Commands take effect at iteration boundaries.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import queue
import threading
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import Any

from miniserve.backends.base import ModelBackend, SamplingParams, StopConfig
from miniserve.engine.loop import Engine
from miniserve.engine.request import Request
from miniserve.engine.states import RequestState
from miniserve.metrics.prometheus import MetricsRegistry
from miniserve.sched_ref.protocol import SchedulerLike
from miniserve.sched_ref.scheduler import IterationPlan, Scheduler, SchedulerConfig

log = logging.getLogger(__name__)

TTFT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)
E2E_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120)


class ServiceUnavailableError(RuntimeError):
    """The engine thread has stopped (shut down or hit a fatal backend error)."""


@dataclass(frozen=True)
class StreamEvent:
    token: int | None = None
    final: str | None = None  # terminal state name when the stream ends
    finish_reason: str | None = None


class Submission:
    """Handle for one submitted request."""

    def __init__(self, request_id: int, state: RequestState) -> None:
        self.request_id = request_id
        self.state = state
        self.events: asyncio.Queue[StreamEvent] = asyncio.Queue()
        self.ended = False

    @property
    def accepted(self) -> bool:
        return self.state is not RequestState.REJECTED


class EngineService:
    def __init__(
        self,
        backend: ModelBackend,
        config: SchedulerConfig,
        *,
        step_pause_s: float = 0.0,
        registry: MetricsRegistry | None = None,
        scheduler_factory: Callable[[SchedulerConfig], SchedulerLike] = Scheduler,
    ) -> None:
        self._backend = backend
        self._config = config
        self._step_pause_s = step_pause_s
        self._scheduler = scheduler_factory(config)
        self._engine = Engine(self._scheduler, backend, self._step_duration)
        self._commands: queue.SimpleQueue[Callable[[float], None]] = queue.SimpleQueue()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ids = itertools.count(1)
        self._submissions: dict[int, Submission] = {}
        self._t0 = time.monotonic()
        self._step_start = 0.0
        self._error: str | None = None
        self._snapshot: dict[str, Any] = {}
        self.registry = registry or MetricsRegistry()
        r = self.registry
        self._m_requests = {
            name: r.counter(f"miniserve_requests_{name}_total", f"Requests {name}")
            for name in ("completed", "rejected", "cancelled", "failed")
        }
        self._m_tokens = r.counter("miniserve_output_tokens_total", "Generated tokens")
        self._m_overhead = r.counter(
            "miniserve_scheduler_seconds_total", "Time spent in scheduler plan()/update()"
        )
        self._m_ttft = r.histogram("miniserve_ttft_seconds", "Time to first token", TTFT_BUCKETS)
        self._m_e2e = r.histogram("miniserve_e2e_seconds", "End-to-end latency", E2E_BUCKETS)
        self._g_queued = r.gauge("miniserve_queued_requests", "Requests waiting for admission")
        self._g_active = r.gauge("miniserve_active_requests", "Requests admitted and running")
        self._g_used = r.gauge("miniserve_kv_blocks_used", "KV blocks reserved")
        self._g_tokens = r.gauge("miniserve_kv_tokens_in_use", "Cached tokens in active sequences")
        self._g_total = r.gauge("miniserve_kv_blocks_total", "KV blocks in the pool")
        self._g_cache = r.gauge("miniserve_kv_cache_bytes", "Bytes held by backend KV caches")
        self._g_prefix_bytes = r.gauge(
            "miniserve_prefix_cache_bytes",
            "Bytes held by stored prefix-cache entries (not counted by the block budget)",
        )
        self._m_prefix_hits = r.counter(
            "miniserve_prefix_cache_hits_total", "Requests that reused a cached prompt prefix"
        )
        self._m_prefix_tokens = r.counter(
            "miniserve_prefix_cache_tokens_reused_total",
            "Prompt tokens adopted from the prefix cache",
        )
        self._prefix_last: dict[str, int] = {}
        self._g_total.set(config.total_blocks)

    @property
    def backend(self) -> ModelBackend:
        return self._backend

    @property
    def max_request_tokens(self) -> int:
        """Largest `prompt + max_tokens` the KV pool can ever hold."""
        return self._config.total_blocks * self._config.block_size

    @property
    def healthy(self) -> bool:
        return self._error is None and self._thread is not None and self._thread.is_alive()

    @property
    def error(self) -> str | None:
        return self._error

    def status(self) -> dict[str, Any]:
        """Latest scheduler snapshot, refreshed by the engine thread after each iteration."""
        return dict(self._snapshot)

    def check_invariants(self) -> None:
        """Verify block accounting. Only call while the engine thread is stopped."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("stop the service before checking invariants")
        self._scheduler.blocks.check_invariants()

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="miniserve-engine", daemon=True)
        self._thread.start()

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None:
            await asyncio.to_thread(thread.join, 10)

    async def submit(
        self, prompt_tokens: list[int], stop: StopConfig, sampling: SamplingParams
    ) -> Submission:
        """Queue a request. Returns a rejected submission when the queue is full or it can't fit."""
        if not self.healthy:
            raise ServiceUnavailableError(self._error or "engine is not running")
        assert self._loop is not None
        request_id = next(self._ids)
        sub = Submission(request_id, RequestState.QUEUED)
        decided: asyncio.Future[RequestState] = self._loop.create_future()

        def command(now: float) -> None:
            request = Request(request_id, tuple(prompt_tokens), now, stop, sampling)
            self._submissions[request_id] = sub
            state = self._scheduler.submit(request, now)
            if state is RequestState.REJECTED:
                del self._submissions[request_id]
            self._resolve(decided, state)

        self._post(command)
        sub.state = await decided
        return sub

    def cancel(self, request_id: int) -> None:
        """Ask the engine to cancel a request; safe to call from any thread, idempotent."""

        def command(now: float) -> None:
            self._scheduler.cancel(request_id, now)

        self._post(command)

    async def events(self, sub: Submission) -> AsyncGenerator[StreamEvent]:
        """Yield stream events; cancels the request if the consumer stops early."""
        try:
            while True:
                event = await sub.events.get()
                yield event
                if event.final is not None:
                    return
        finally:
            if not sub.ended:
                self.cancel(sub.request_id)

    def _post(self, command: Callable[[float], None]) -> None:
        self._commands.put(command)
        self._wake.set()

    def _resolve(self, future: asyncio.Future[RequestState], value: RequestState) -> None:
        assert self._loop is not None

        def set_once() -> None:
            if not future.done():
                future.set_result(value)

        self._loop.call_soon_threadsafe(set_once)

    def _push(self, sub: Submission, event: StreamEvent) -> None:
        assert self._loop is not None
        if event.final is not None:
            sub.ended = True
        self._loop.call_soon_threadsafe(sub.events.put_nowait, event)

    def _now(self) -> float:
        return time.monotonic() - self._t0

    def _step_duration(self, plan: IterationPlan) -> float:
        return self._now() - self._step_start

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self._drain_commands()
                if self._scheduler.has_work:
                    self._iterate()
                    if self._step_pause_s:
                        time.sleep(self._step_pause_s)
                else:
                    self._publish()
                    self._wake.wait(timeout=0.2)
                    self._wake.clear()
        except Exception as exc:
            log.exception("engine thread failed")
            self._error = repr(exc)
            self._fail_everything()

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            command(self._now())

    def _iterate(self) -> None:
        self._step_start = self._now()
        overhead_before = self._engine.scheduler_seconds
        result = self._engine.step(self._step_start)
        self._m_overhead.inc(self._engine.scheduler_seconds - overhead_before)
        for d in result.decode:
            self._m_tokens.inc()
            sub = self._submissions.get(d.seq_id)
            if sub is not None:
                self._push(sub, StreamEvent(token=d.token))
        self._finish_ended()
        self._publish()

    def _finish_ended(self) -> None:
        for seq in self._scheduler.drain_finished():
            self._m_requests[seq.state.name.lower()].inc()
            if seq.state is RequestState.COMPLETED:
                if seq.first_token_time is not None:
                    self._m_ttft.observe(seq.first_token_time - seq.request.arrival_time)
                if seq.finish_time is not None:
                    self._m_e2e.observe(seq.finish_time - seq.request.arrival_time)
            sub = self._submissions.pop(seq.seq_id, None)
            if sub is not None:
                self._push(
                    sub, StreamEvent(final=seq.state.name.lower(), finish_reason=seq.finish_reason)
                )

    def _publish(self) -> None:
        self._engine.release_finished()
        self._finish_ended()
        st = self._scheduler.stats()
        self._g_queued.set(st.queued)
        self._g_active.set(st.active)
        self._g_used.set(st.used_blocks)
        self._g_tokens.set(st.tokens_in_use)
        self._g_cache.set(self._backend.cache_bytes())
        prefix_bytes = self._backend.prefix_cache_bytes()
        self._g_prefix_bytes.set(prefix_bytes)
        prefix_stats = self._backend.prefix_cache_stats()
        for key, metric in (
            ("hits", self._m_prefix_hits),
            ("tokens_reused", self._m_prefix_tokens),
        ):
            delta = prefix_stats[key] - self._prefix_last.get(key, 0)
            if delta > 0:
                metric.inc(delta)
        self._prefix_last = prefix_stats
        self._snapshot = {
            "queued": st.queued,
            "active": st.active,
            "prefilling": st.prefilling,
            "running": st.running,
            "blocks_total": self._config.total_blocks,
            "blocks_used": st.used_blocks,
            "blocks_free": st.free_blocks,
            "tokens_in_use": st.tokens_in_use,
            "prefix_cache_bytes": prefix_bytes,
            "scheduler_seconds": self._engine.scheduler_seconds,
            "iterations": self._engine.iterations,
            "completed": st.completed,
            "rejected": st.rejected,
            "cancelled": st.cancelled,
            "failed": st.failed,
            "max_active_seqs": self._config.max_active_seqs,
            "max_batch_tokens": self._config.max_batch_tokens,
            "healthy": self._error is None,
        }

    def _fail_everything(self) -> None:
        now = self._now()
        for seq_id in list(self._submissions):
            seq = self._scheduler.get(seq_id)
            if seq.state is RequestState.QUEUED:
                self._scheduler.cancel(seq_id, now)
            else:
                self._scheduler.fail(seq_id, now)
        self._finish_ended()

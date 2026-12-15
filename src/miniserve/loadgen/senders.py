"""Senders that execute one trace entry: in-process against the engine, or over HTTP."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import httpx

from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.engine.service import EngineService
from miniserve.loadgen.trace import TraceEntry, prompt_tokens_for
from miniserve.metrics.records import CANCELLED, COMPLETED, FAILED, REJECTED, RequestResult


class EngineSender:
    """Calls an `EngineService` directly. Requests run to `max_tokens` (no EOS stop).

    `prompt_fn` maps a trace entry to prompt token ids; the default builds the
    deterministic synthetic prompt for the entry's seed.
    """

    def __init__(
        self,
        service: EngineService,
        prompt_fn: Callable[[TraceEntry], list[int]] = prompt_tokens_for,
    ) -> None:
        self._service = service
        self._prompt_fn = prompt_fn

    async def __call__(self, entry: TraceEntry, t0: float) -> RequestResult:
        sub = await self._service.submit(
            self._prompt_fn(entry),
            StopConfig(max_tokens=entry.max_tokens),
            SamplingParams(seed=entry.seed),
        )
        if not sub.accepted:
            return RequestResult(
                entry.request_id, REJECTED, entry.prompt_len, 0, entry.arrival_time,
                finish_time=time.monotonic() - t0,
            )  # fmt: skip
        times: list[float] = []
        status = FAILED
        async for event in self._service.events(sub):
            if event.token is not None:
                times.append(time.monotonic() - t0)
            if event.final is not None:
                status = event.final
        return _result(entry, status, times, time.monotonic() - t0)


class HttpSender:
    """Streams `/generate/stream` from a MiniServe-compatible server."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def __call__(self, entry: TraceEntry, t0: float) -> RequestResult:
        body = {
            "prompt_token_ids": prompt_tokens_for(entry),
            "max_tokens": entry.max_tokens,
            "seed": entry.seed,
        }
        times: list[float] = []
        status = FAILED
        async with self._client.stream("POST", "/generate/stream", json=body) as response:
            if response.status_code == 429:
                return RequestResult(
                    entry.request_id, REJECTED, entry.prompt_len, 0, entry.arrival_time,
                    finish_time=time.monotonic() - t0,
                )  # fmt: skip
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data: ") or line.endswith("[DONE]"):
                    continue
                payload = json.loads(line[6:])
                if payload.get("token_id") is not None:
                    times.append(time.monotonic() - t0)
                if payload.get("finish_reason") is not None:
                    status = COMPLETED
        return _result(entry, status, times, time.monotonic() - t0)


def _result(entry: TraceEntry, status: str, times: list[float], finish: float) -> RequestResult:
    status = status if status in (COMPLETED, CANCELLED, FAILED) else FAILED
    return RequestResult(
        entry.request_id,
        status,
        entry.prompt_len,
        len(times),
        entry.arrival_time,
        first_token_time=times[0] if times else None,
        finish_time=finish,
        token_times=tuple(times),
    )

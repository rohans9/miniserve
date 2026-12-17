from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
import pytest
import uvicorn

from miniserve.api.app import create_app
from miniserve.backends.base import DecodeOutput, SamplingParams, StopConfig
from miniserve.backends.simulated_backend import SimulatedBackend
from miniserve.engine.service import EngineService
from miniserve.sched_ref import SchedulerConfig


class SlowBackend(SimulatedBackend):
    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self._delay_s = delay_s

    def decode(self, seq_ids: Sequence[int]) -> list[DecodeOutput]:
        time.sleep(self._delay_s)  # stands in for a model step that holds the engine thread
        return super().decode(seq_ids)


def make_service(delay_s: float = 0.0, **config: Any) -> EngineService:
    cfg = SchedulerConfig(**{"max_active_seqs": 4, "max_queue": 8, **config})
    return EngineService(SlowBackend(delay_s), cfg)


@pytest.fixture
async def started() -> AsyncIterator[EngineService]:
    service = make_service()
    await service.start()
    yield service
    await service.stop()


def client_for(service: EngineService) -> httpx.AsyncClient:
    app = create_app(service, manage_service=False)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def sse_events(response: httpx.Response) -> list[str]:
    return [line[6:] async for line in response.aiter_lines() if line.startswith("data: ")]


async def wait_for(predicate: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


async def test_generate_returns_requested_tokens(started: EngineService) -> None:
    async with client_for(started) as client:
        r = await client.post("/generate", json={"prompt": "hello", "max_tokens": 6, "seed": 1})
    body = r.json()
    assert r.status_code == 200
    assert len(body["token_ids"]) == 6
    assert body["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}


async def test_completions_shape_and_stream_matches_non_stream(started: EngineService) -> None:
    payload = {"prompt": "hello", "max_tokens": 8, "seed": 3}
    async with client_for(started) as client:
        full = (await client.post("/v1/completions", json=payload)).json()
        async with client.stream("POST", "/v1/completions", json={**payload, "stream": True}) as r:
            events = await sse_events(r)
    assert full["object"] == "text_completion"
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["text"] for c in chunks) == full["choices"][0]["text"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


async def test_completions_stream_include_usage(started: EngineService) -> None:
    """With stream_options.include_usage, a usage chunk precedes [DONE] (OpenAI-style)."""
    payload = {
        "prompt": "hello",
        "max_tokens": 6,
        "seed": 2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with (
        client_for(started) as client,
        client.stream("POST", "/v1/completions", json=payload) as r,
    ):
        events = await sse_events(r)
    assert events[-1] == "[DONE]"
    usage = json.loads(events[-2])
    assert usage["choices"] == []
    assert usage["usage"]["prompt_tokens"] == 5
    assert usage["usage"]["completion_tokens"] >= 1
    final = json.loads(events[-3])
    assert final["choices"][0]["finish_reason"] == "length"


async def test_generate_stream_sends_deltas(started: EngineService) -> None:
    async with (
        client_for(started) as client,
        client.stream("POST", "/generate/stream", json={"prompt": "hi", "max_tokens": 5}) as r,
    ):
        events = await sse_events(r)
    assert events[-1] == "[DONE]"
    assert json.loads(events[-2])["finish_reason"] == "length"


async def test_validation_errors(started: EngineService) -> None:
    async with client_for(started) as client:
        both = await client.post("/generate", json={"prompt": "a", "prompt_token_ids": [1]})
        neither = await client.post("/generate", json={})
        huge = await client.post("/generate", json={"prompt": "a", "max_tokens": 10**6})
        bad_top_p = await client.post("/generate", json={"prompt": "a", "top_p": 0})
    assert [both.status_code, neither.status_code, huge.status_code, bad_top_p.status_code] == [
        422,
        422,
        422,
        422,
    ]


async def test_backpressure_returns_429() -> None:
    service = make_service(delay_s=0.05, max_active_seqs=1, max_queue=1)
    await service.start()
    try:
        async with client_for(service) as client:
            # Fill the single active slot first so the queue state is settled before the
            # burst. Firing all six at once races on whether the engine has already pulled
            # the first request out of the queue when later handlers check capacity.
            first = asyncio.create_task(
                client.post("/generate", json={"prompt": "hello", "max_tokens": 20})
            )
            await wait_for(lambda: service.status()["active"] == 1)
            replies = await asyncio.gather(
                *[
                    client.post("/generate", json={"prompt": "hello", "max_tokens": 20})
                    for _ in range(5)
                ]
            )
            # The engine cannot drain the queue while the active slot is busy decoding
            # (~1 s of steps), so exactly one burst member queues and the rest bounce.
            codes = sorted(r.status_code for r in replies)
            assert codes == [200, 429, 429, 429, 429]
            assert all(r.headers.get("retry-after") == "1" for r in replies if r.status_code == 429)
            assert service.status()["rejected"] == codes.count(429)
            assert (await first).status_code == 200
    finally:
        await service.stop()


async def test_many_concurrent_streams_complete() -> None:
    service = make_service(max_active_seqs=4, max_queue=32)
    await service.start()
    try:
        async with client_for(service) as client:

            async def one(i: int) -> int:
                body = {"prompt": "hello", "max_tokens": 10 + i, "seed": i}
                async with client.stream("POST", "/generate/stream", json=body) as r:
                    events = await sse_events(r)
                return len(events)

            counts = await asyncio.gather(*[one(i) for i in range(16)])
        assert all(c >= 2 for c in counts)
        await wait_for(lambda: service.status()["completed"] == 16)
        status = service.status()
        assert status["blocks_used"] == 0
        assert service.backend.cache_bytes() == 0
    finally:
        await service.stop()


async def test_event_loop_is_not_blocked_by_model_steps() -> None:
    service = make_service(delay_s=0.1)
    await service.start()
    gaps: list[float] = []
    stop = asyncio.Event()

    async def ticker() -> None:
        last = time.monotonic()
        while not stop.is_set():
            await asyncio.sleep(0.005)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    task = asyncio.create_task(ticker())
    try:
        async with client_for(service) as client:
            await asyncio.gather(
                *[
                    client.post("/generate", json={"prompt": "hi", "max_tokens": 5})
                    for _ in range(3)
                ]
            )
    finally:
        stop.set()
        await task
        await service.stop()
    assert len(gaps) > 20
    assert max(gaps) < 0.06  # a blocking step would show up as a gap of 0.1 s or more


async def test_closing_the_event_stream_cancels_and_frees_blocks() -> None:
    service = make_service(delay_s=0.02)
    await service.start()
    try:
        sub = await service.submit([1, 2, 3], StopConfig(max_tokens=200), SamplingParams())
        events = service.events(sub)
        first = await anext(events)
        assert first.token is not None
        await events.aclose()
        await wait_for(lambda: service.status()["cancelled"] == 1)
        await wait_for(lambda: service.status()["blocks_used"] == 0)
        assert service.backend.cache_bytes() == 0
    finally:
        await service.stop()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def test_client_disconnect_over_http_cancels_request() -> None:
    service = make_service(delay_s=0.02)
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        await wait_for(lambda: server.started)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            async with client.stream(
                "POST", "/generate/stream", json={"prompt": "hello", "max_tokens": 500}
            ) as r:
                async for line in r.aiter_lines():
                    if line.startswith("data: "):
                        break  # first token received, now drop the connection
            await wait_for(lambda: service.status().get("cancelled") == 1, timeout=10)
            await wait_for(lambda: service.status()["blocks_used"] == 0)
            assert (await client.get("/health")).json() == {"status": "ok"}
            metrics = (await client.get("/metrics")).text
            assert "miniserve_requests_cancelled_total 1" in metrics
            assert (await client.get("/scheduler/status")).json()["cancelled"] == 1
    finally:
        server.should_exit = True
        await asyncio.to_thread(thread.join, 10)


async def test_prefix_cache_bytes_is_exported(started: EngineService) -> None:
    # The simulated backend has no prefix cache, so the value is zero; what matters is that
    # stored-entry bytes, which the block budget never counts, have an exported home.
    async with client_for(started) as client:
        await wait_for(lambda: "prefix_cache_bytes" in started.status())
        assert started.status()["prefix_cache_bytes"] == 0
        assert (await client.get("/scheduler/status")).json()["prefix_cache_bytes"] == 0
        metrics = (await client.get("/metrics")).text
        assert "miniserve_prefix_cache_bytes 0" in metrics


async def test_health_reports_unavailable_when_not_running() -> None:
    service = make_service()
    async with client_for(service) as client:
        r = await client.get("/health")
    assert r.status_code == 503

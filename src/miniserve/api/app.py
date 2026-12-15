"""HTTP API: OpenAI-style completions plus plain generate endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from miniserve.api.text import TextStreamer
from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.engine.service import EngineService, ServiceUnavailableError, Submission


class GenerateRequest(BaseModel):
    prompt: str | None = Field(default=None, min_length=1)
    prompt_token_ids: list[int] | None = Field(default=None, min_length=1)
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stop: str | list[str] | None = None


class CompletionRequest(GenerateRequest):
    model: str | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None


def create_app(
    service: EngineService, model_name: str = "miniserve", manage_service: bool = True
) -> FastAPI:
    """Build the app. With `manage_service` the service starts and stops with the app."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if manage_service:
            await service.start()
        try:
            yield
        finally:
            if manage_service:
                await service.stop()

    app = FastAPI(title="MiniServe", lifespan=lifespan)

    async def submit(body: GenerateRequest) -> tuple[Submission, list[int], list[str]]:
        backend = service.backend
        if (body.prompt is None) == (body.prompt_token_ids is None):
            raise HTTPException(422, "provide exactly one of prompt or prompt_token_ids")
        prompt = body.prompt_token_ids or backend.tokenize(body.prompt or "")
        if not prompt:
            raise HTTPException(422, "prompt tokenized to zero tokens")
        if len(prompt) + body.max_tokens > service.max_request_tokens:
            raise HTTPException(
                422,
                f"prompt + max_tokens exceeds the KV budget of {service.max_request_tokens} tokens",
            )
        stops = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
        stop = StopConfig(
            max_tokens=body.max_tokens,
            stop_token_ids=backend.eos_token_ids,
            stop_strings=tuple(stops),
        )
        sampling = SamplingParams(body.temperature, body.top_p, body.seed)
        try:
            sub = await service.submit(prompt, stop, sampling)
        except ServiceUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        if not sub.accepted:
            raise HTTPException(
                429, "server is at capacity, retry later", headers={"Retry-After": "1"}
            )
        return sub, prompt, stops

    async def collect(
        sub: Submission, stops: list[str], request: Request
    ) -> tuple[TextStreamer, str | None]:
        streamer = TextStreamer(service.backend.detokenize, stops)
        watcher = asyncio.create_task(
            _cancel_on_disconnect(request, lambda: service.cancel(sub.request_id))
        )
        reason: str | None = None
        try:
            async with contextlib.aclosing(service.events(sub)) as events:
                async for event in events:
                    if event.token is not None:
                        streamer.push(event.token)
                    if event.final is not None:
                        reason = event.finish_reason or event.final
        finally:
            watcher.cancel()
        streamer.flush()
        return streamer, reason

    def sse(payloads: AsyncIterator[str]) -> StreamingResponse:
        return StreamingResponse(
            payloads,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def stream_events(
        sub: Submission,
        stops: list[str],
        render: Callable[[str, str | None, int | None], str],
        include_empty: bool = False,
        usage_builder: Callable[[int], dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        streamer = TextStreamer(service.backend.detokenize, stops)
        async with contextlib.aclosing(service.events(sub)) as events:
            async for event in events:
                if event.token is not None:
                    delta = streamer.push(event.token)
                    if delta or include_empty:
                        yield render(delta, None, event.token)
                if event.final is not None:
                    tail = streamer.flush()
                    yield render(tail, event.finish_reason or event.final, None)
        if usage_builder is not None:
            yield f"data: {json.dumps(usage_builder(len(streamer.tokens)))}\n\n"
        yield "data: [DONE]\n\n"

    @app.post("/v1/completions", response_model=None)
    async def completions(body: CompletionRequest, request: Request) -> Any:
        sub, prompt, stops = await submit(body)
        cid = f"cmpl-{sub.request_id}"
        created = int(time.time())
        model = body.model or model_name

        def chunk(text: str, reason: str | None) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": reason}],
            }

        if body.stream:
            include_usage = bool((body.stream_options or {}).get("include_usage"))

            def usage_chunk(count: int) -> dict[str, Any]:
                return {
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": _usage(len(prompt), count),
                }

            return sse(
                stream_events(
                    sub,
                    stops,
                    lambda text, reason, _: f"data: {json.dumps(chunk(text, reason))}\n\n",
                    usage_builder=usage_chunk if include_usage else None,
                )
            )
        streamer, reason = await collect(sub, stops, request)
        result = chunk(streamer.text, reason)
        result["usage"] = _usage(len(prompt), len(streamer.tokens))
        return result

    @app.post("/generate", response_model=None)
    async def generate(body: GenerateRequest, request: Request) -> Any:
        sub, prompt, stops = await submit(body)
        streamer, reason = await collect(sub, stops, request)
        return {
            "request_id": sub.request_id,
            "text": streamer.text,
            "token_ids": streamer.tokens,
            "finish_reason": reason,
            "usage": _usage(len(prompt), len(streamer.tokens)),
        }

    @app.post("/generate/stream", response_model=None)
    async def generate_stream(body: GenerateRequest) -> Any:
        sub, _, stops = await submit(body)

        def render(text: str, reason: str | None, token: int | None) -> str:
            payload = {
                "request_id": sub.request_id,
                "token_id": token,
                "text": text,
                "finish_reason": reason,
            }
            return f"data: {json.dumps(payload)}\n\n"

        return sse(stream_events(sub, stops, render, include_empty=True))

    @app.get("/health", response_model=None)
    async def health() -> Any:
        if service.healthy:
            return {"status": "ok"}
        return JSONResponse({"status": "unavailable", "error": service.error}, status_code=503)

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(service.registry.render(), media_type="text/plain; version=0.0.4")

    @app.get("/scheduler/status")
    async def scheduler_status() -> dict[str, Any]:
        return service.status()

    return app


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


async def _cancel_on_disconnect(request: Request, cancel: Callable[[], None]) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(0.25)
    cancel()

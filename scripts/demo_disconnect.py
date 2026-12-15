"""Operational demo: mid-stream client disconnect cancels the request and releases KV.

Starts a real uvicorn server (in-process), then over HTTP:
1. streams one long generation, drops the connection after the first token, and shows
   `miniserve_requests_cancelled_total` incrementing while `miniserve_kv_blocks_used` and
   `miniserve_kv_cache_bytes` return to zero;
2. serves a few requests to completion and scrapes `/metrics` with histograms populated.

Every scrape (idle / during generation / after disconnect / after load) is appended to
`benchmarks/results/metrics_demo.txt` so docs can quote the real output.

Usage:
  .venv/bin/python scripts/demo_disconnect.py                    # simulated backend (no GPU)
  .venv/bin/python scripts/demo_disconnect.py --model <hf-id>    # real MLX model
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from miniserve.api.app import create_app
from miniserve.backends.simulated_backend import SimulatedBackend
from miniserve.engine.service import EngineService
from miniserve.sched_ref import SchedulerConfig

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_service(args: argparse.Namespace) -> EngineService:
    config = SchedulerConfig(
        total_blocks=256,
        block_size=16,
        max_active_seqs=4,
        max_batch_tokens=512,
        max_queue=8,
    )
    if args.model:
        from miniserve.backends.mlx_batched_backend import BatchedMLXBackend

        backend: Any = BatchedMLXBackend.from_pretrained(args.model)
        return EngineService(backend, config)
    # Simulated backend with a per-step pause stands in for a slow model so the
    # disconnect lands mid-generation deterministically.
    return EngineService(SimulatedBackend(), config, step_pause_s=args.step_pause)


async def scrape(client: httpx.AsyncClient, section: str, out: list[str]) -> dict[str, float]:
    """Append a labeled `/metrics` scrape to `out` and return the headline gauges."""
    metrics = (await client.get("/metrics")).text
    status: dict[str, Any] = (await client.get("/scheduler/status")).json()
    out.append(f"## {section}\n```")
    out.extend(metrics.rstrip().splitlines())
    out.append("```")
    out.append(f"Scheduler status: {status}\n")
    return {
        "blocks_used": float(status.get("blocks_used", 0)),
        "active": float(status.get("active", 0)),
        "cancelled": float(status.get("cancelled", 0)),
    }


async def disconnect_mid_stream(client: httpx.AsyncClient, max_tokens: int) -> int:
    """Open a stream, read until the first token arrives, then drop the connection."""
    body = {"prompt": "hello", "max_tokens": max_tokens}
    async with client.stream("POST", "/generate/stream", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                break  # first token received; now abort the request
    # Leaving the async-with block closes the HTTP connection mid-generation.
    return max_tokens


async def wait_for(predicate: Any, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.05)


async def run_demo(args: argparse.Namespace) -> list[str]:
    out: list[str] = [
        "# MiniServe live `/metrics` scrape",
        "",
        f"Produced by `scripts/demo_disconnect.py` ({args.date_note or 'simulated backend'}).",
        "",
    ]
    service = make_service(args)
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(service), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    await wait_for(lambda: server.started)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            deadline = time.monotonic() + 10.0
            while True:
                try:
                    if (await client.get("/health")).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                assert time.monotonic() < deadline, "timed out waiting for server"
                await asyncio.sleep(0.05)
            out.append("## 1. Idle (fresh server)\n```")
            out.extend((await client.get("/metrics")).text.rstrip().splitlines())
            out.append("```\n")

            # --- Scenario: disconnect mid-stream ---
            max_tokens = 500
            async with client.stream(
                "POST", "/generate/stream", json={"prompt": "hello", "max_tokens": max_tokens}
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        break  # first token received; now drop the connection
            await wait_for(lambda: service.status()["active"] == 1)
            during = await scrape(client, "2. During generation (client just disconnected)", out)
            assert during["blocks_used"] > 0, "expected blocks held right after disconnect"

            await wait_for(lambda: service.status()["cancelled"] == 1)
            await wait_for(lambda: service.status()["blocks_used"] == 0)
            after = await scrape(client, "3. After disconnect (cancel + release observed)", out)
            assert after["cancelled"] == 1
            assert after["blocks_used"] == 0

            # --- Completed traffic so histograms are populated ---
            for _ in range(3):
                r = await client.post("/generate", json={"prompt": "hello", "max_tokens": 16})
                assert r.status_code == 200
            await wait_for(lambda: service.status()["completed"] == 3)
            await scrape(client, "4. After 3 completed requests (histograms populated)", out)
    finally:
        server.should_exit = True
        await asyncio.to_thread(thread.join, 10)
        await service.stop()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="HF model id or path; omit for simulated")
    parser.add_argument("--step-pause", type=float, default=0.02, help="simulated step pause (s)")
    parser.add_argument(
        "--date-note", default=None, help="note recorded in the output header (e.g. date)"
    )
    args = parser.parse_args()

    out = asyncio.run(run_demo(args))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "metrics_demo.txt"
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path}")
    print("\n".join(line for line in out if line.startswith(("## ", "Scheduler status"))))


if __name__ == "__main__":
    main()

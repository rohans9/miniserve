"""Head-to-head HTTP benchmark: MiniServe vs stock `mlx_lm.server`.

Both servers run as separate localhost processes (sequentially so only one copy of the model
resides in memory) and are driven with the exact same OpenAI-style `/v1/completions` SSE client
on identical real-text prompts (`temperature=0.0`, no `seed` field so `mlx_lm.server` keeps
continuous batching active).

Scenarios:
1. normal_rate8: 16 uniform requests at 8 req/s (check throughput/latency parity).
2. mix_rate3: 16 mixed short/512-token requests at 3 req/s.
3. long_prompt_interference: 20 requests at 4 req/s with 20% 1024-token prompts
   (MiniServe `max_batch_tokens=128` vs stock `prefill_step_size=2048`).
4. overload_burst: 24 requests at 16 req/s (MiniServe bounded `max_queue=4` returning
   429 + Retry-After vs stock `mlx_lm.server` unbounded queue).

Usage: .venv/bin/python scripts/bench_stock_mlx.py [--cooldown 5]
Writes benchmarks/results/stock_vs_miniserve.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from _common import DEFAULT_MODEL
from miniserve.loadgen import (
    Fixed,
    Mixed,
    Uniform,
    WorkloadSpec,
    generate_trace,
    run_open_loop,
)
from miniserve.loadgen.runner import Sender
from miniserve.loadgen.trace import TraceEntry
from miniserve.metrics import RequestResult, write_results_csv
from miniserve.metrics.records import COMPLETED, FAILED, REJECTED
from miniserve.metrics.summary import percentile

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
SEED = 20260201
SLO_TTFT_S = 2.0  # same SLO as scripts/_bench.py, which this module must not import (mlx only)


def thermal() -> str:
    """Thin wrapper so the module itself stays importable without mlx installed."""
    from _bench import thermal_state

    return thermal_state()


PROSE_SENTENCES = (
    "Modern operating systems schedule runnable threads across CPU cores while balancing cache "
    "locality, memory bandwidth, and tail latency under bursty load. "
    "Database storage engines flush write-ahead logs sequentially to disk, compact sorted string "
    "tables in the background, and maintain bloom filters to skip unnecessary block reads. "
    "Distributed consensus protocols replicate a deterministic state machine across fault domains "
    "by electing a leader, appending log entries, and committing once a quorum acknowledges. "
    "Network congestion controllers adjust the sending window from round-trip delay and packet "
    "loss signals so competing flows share bottleneck capacity without collapsing throughput. "
    "Compiler optimizers lower high-level loops into vector instructions, hoist invariant "
    "expressions out of inner blocks, and allocate hot variables to registers across call sites. "
    "Inference servers batch concurrent decoding steps to amortize weight reads across requests, "
    "chunk long prompts so active streams avoid stalls, and evict finished cache entries promptly. "
    "Observability pipelines collect structured metrics, latency histograms, and request traces "
    "while bounding cardinality so alerting remains fast during incidents. "
    "Memory allocators segregate size classes into thread-local slabs to reduce lock contention "
    "and return unused pages to the operating system when working sets shrink. "
    "Stream processors partition keyed events across workers, checkpoint offsets periodically, "
    "and replay bounded windows after worker restarts to preserve exactly-once semantics. "
    "File systems journal metadata updates before modifying directory blocks so power loss "
    "cannot leave inode pointers inconsistent with allocated bitmaps. "
)


@dataclass(frozen=True)
class Scenario:
    name: str
    spec: WorkloadSpec
    miniserve_batch_tokens: int = 512
    miniserve_max_queue: int = 8
    miniserve_max_active: int = 4


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="normal_rate8",
        spec=WorkloadSpec(
            n=16,
            rate=8.0,
            prompt=Uniform(32, 128),
            output=Uniform(24, 64),
            seed=SEED + 101,
        ),
        miniserve_batch_tokens=512,
        miniserve_max_queue=8,
    ),
    Scenario(
        name="mix_rate3",
        spec=WorkloadSpec(
            n=16,
            rate=3.0,
            prompt=Mixed(((0.8, Uniform(16, 64)), (0.2, Fixed(512)))),
            output=Mixed(((0.8, Uniform(16, 32)), (0.2, Fixed(96)))),
            seed=SEED + 1,
        ),
        miniserve_batch_tokens=512,
        miniserve_max_queue=8,
    ),
    Scenario(
        name="long_prompt_interference",
        spec=WorkloadSpec(
            n=20,
            rate=4.0,
            prompt=Mixed(((0.8, Uniform(16, 64)), (0.2, Fixed(1024)))),
            output=Uniform(32, 64),
            seed=SEED + 102,
        ),
        miniserve_batch_tokens=128,
        miniserve_max_queue=16,
    ),
    Scenario(
        name="overload_burst",
        spec=WorkloadSpec(
            n=24,
            rate=16.0,
            prompt=Uniform(32, 128),
            output=Uniform(32, 64),
            seed=SEED + 103,
        ),
        miniserve_batch_tokens=512,
        miniserve_max_queue=4,
    ),
)


def build_prose_pool(encode: Callable[[str], list[int]], min_tokens: int = 3000) -> list[int]:
    """Build a deterministic token pool of at least `min_tokens` tokens from English prose."""
    parts: list[str] = []
    token_ids: list[int] = []
    i = 0
    while len(token_ids) < min_tokens:
        parts.append(f"Section {i + 1}: {PROSE_SENTENCES} ")
        token_ids = encode("".join(parts))
        i += 1
    return token_ids


def build_text_prompts(
    trace: Sequence[TraceEntry],
    pool: Sequence[int],
    decode: Callable[[list[int]], str],
) -> dict[int, str]:
    """Assign each trace entry a distinct text prompt of approximately `entry.prompt_len` tokens."""
    prompts: dict[int, str] = {}
    span = max(len(pool) - 1100, 1)
    for entry in trace:
        body_len = max(entry.prompt_len - 6, 8)
        start = ((entry.request_id - 1) * 53) % span
        end = min(start + body_len, len(pool))
        prompts[entry.request_id] = f"Item {entry.request_id}: {decode(list(pool[start:end]))}"
    return prompts


def parse_sse_line(line: str) -> tuple[str, str | None, int | None] | None:
    """Parse one OpenAI `/v1/completions` SSE line.

    Returns `(text_delta, finish_reason, completion_tokens)` or `None` for comments/blank/DONE.
    """
    if not line.startswith("data: "):
        return None
    raw = line[6:].strip()
    if not raw or raw == "[DONE]":
        return None
    payload = json.loads(raw)
    text = ""
    finish_reason: str | None = None
    choices = payload.get("choices") or []
    if choices:
        choice = choices[0]
        text = str(choice.get("text") or "")
        finish_reason = choice.get("finish_reason")
    usage = payload.get("usage")
    completion_tokens = None
    if isinstance(usage, dict) and "completion_tokens" in usage:
        completion_tokens = int(usage["completion_tokens"])
    return text, finish_reason, completion_tokens


class OpenAIHttpSender:
    """Streams `/v1/completions` from either MiniServe or stock `mlx_lm.server`."""

    def __init__(self, client: httpx.AsyncClient, model: str, prompts: dict[int, str]) -> None:
        self._client = client
        self._model = model
        self._prompts = prompts

    async def __call__(self, entry: TraceEntry, t0: float) -> RequestResult:
        body = {
            "model": self._model,
            "prompt": self._prompts[entry.request_id],
            "max_tokens": entry.max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        times: list[float] = []
        usage_tokens: int | None = None
        status = FAILED
        try:
            async with self._client.stream("POST", "/v1/completions", json=body) as response:
                if response.status_code == 429:
                    return RequestResult(
                        entry.request_id,
                        REJECTED,
                        entry.prompt_len,
                        0,
                        entry.arrival_time,
                        finish_time=time.monotonic() - t0,
                    )
                response.raise_for_status()
                async for line in response.aiter_lines():
                    parsed = parse_sse_line(line)
                    if parsed is None:
                        continue
                    text, finish_reason, comp_tokens = parsed
                    if comp_tokens is not None:
                        usage_tokens = comp_tokens
                    if text or finish_reason is not None:
                        times.append(time.monotonic() - t0)
                    if finish_reason is not None:
                        status = COMPLETED
        except Exception:
            status = FAILED
        output_tokens = usage_tokens if usage_tokens is not None else len(times)
        return RequestResult(
            entry.request_id,
            status,
            entry.prompt_len,
            output_tokens,
            entry.arrival_time,
            first_token_time=times[0] if times else None,
            finish_time=time.monotonic() - t0,
            token_times=tuple(times),
        )


def summarize_http_run(
    results: Sequence[RequestResult],
    scenario: str,
    server: str,
    rate: float,
    has_metrics: bool,
) -> dict[str, Any]:
    done = [r for r in results if r.status == COMPLETED]
    rejected = sum(1 for r in results if r.status == REJECTED)
    ttfts = [r.ttft for r in done if r.ttft is not None]
    itls = [x for r in done for x in r.inter_token_latencies]
    e2es = [r.e2e for r in done if r.e2e is not None]
    starts = [r.arrival_time for r in results]
    ends = [r.finish_time for r in done if r.finish_time is not None]
    duration = (max(ends) - min(starts)) if starts and ends else 0.0
    out_toks = sum(r.output_tokens for r in done)
    return {
        "scenario": scenario,
        "server": server,
        "rate": rate,
        "requests": len(results),
        "completed": len(done),
        "rejected": rejected,
        "rejection_rate": rejected / len(results) if results else 0.0,
        "mean_output_tokens": out_toks / len(done) if done else 0.0,
        "ttft_p50": percentile(ttfts, 50),
        "ttft_p95": percentile(ttfts, 95),
        "ttft_p99": percentile(ttfts, 99),
        "itl_mean": sum(itls) / len(itls) if itls else float("nan"),
        "itl_p95": percentile(itls, 95),
        "itl_p99": percentile(itls, 99),
        "e2e_p50": percentile(e2es, 50),
        "e2e_p95": percentile(e2es, 95),
        "output_tokens_per_s": out_toks / duration if duration > 0 else 0.0,
        "goodput_per_s": (
            sum(1 for t in ttfts if t <= SLO_TTFT_S) / duration if duration > 0 else 0.0
        ),
        "duration_s": duration,
        "prometheus_metrics": has_metrics,
    }


def wait_for_health(url: str, proc: subprocess.Popen[bytes], timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            r = httpx.get(f"{url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server at {url} did not become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def start_stock_mlx_server(model: str, port: int) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--decode-concurrency",
        "4",
        "--prompt-concurrency",
        "4",
        "--prefill-step-size",
        "2048",
        "--prompt-cache-size",
        "0",
        "--log-level",
        "ERROR",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def start_miniserve(
    model: str, port: int, batch_tokens: int, max_queue: int, max_active: int
) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "serve.py"),
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--total-blocks",
        "4096",
        "--max-active-seqs",
        str(max_active),
        "--max-batch-tokens",
        str(batch_tokens),
        "--max-queue",
        str(max_queue),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


async def run_http_scenario(
    url: str,
    model: str,
    trace: Sequence[TraceEntry],
    prompts: dict[int, str],
) -> list[RequestResult]:
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=0)
    timeout = httpx.Timeout(180.0)
    async with httpx.AsyncClient(base_url=url, limits=limits, timeout=timeout) as client:
        sender: Sender = OpenAIHttpSender(client, model, prompts)
        return await run_open_loop(trace, sender)


async def run_warmup(
    url: str, model: str, pool: Sequence[int], decode: Callable[[list[int]], str]
) -> None:
    warm_trace = generate_trace(
        WorkloadSpec(n=2, rate=8.0, prompt=Fixed(64), output=Fixed(16), seed=99)
    )
    prompts = build_text_prompts(warm_trace, pool, decode)
    await run_http_scenario(url, model, warm_trace, prompts)


def check_metrics_endpoint(url: str) -> bool:
    try:
        r = httpx.get(f"{url}/metrics", timeout=5.0)
        return r.status_code == 200 and "miniserve_" in r.text
    except httpx.HTTPError:
        return False


def load_tokenizer_codec(
    model: str,
) -> tuple[Callable[[str], list[int]], Callable[[list[int]], str]]:
    from transformers import AutoTokenizer

    tok: Any = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def encode(text: str) -> list[int]:
        return list(tok.encode(text))

    def decode(ids: list[int]) -> str:
        return str(tok.decode(ids))

    return encode, decode


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


async def main_async(args: argparse.Namespace) -> None:
    encode, decode = load_tokenizer_codec(args.model)
    pool = build_prose_pool(encode)
    (RESULTS / "requests").mkdir(parents=True, exist_ok=True)
    (RESULTS / "traces").mkdir(parents=True, exist_ok=True)

    prepared: list[tuple[Scenario, list[TraceEntry], dict[int, str]]] = []
    for sc in SCENARIOS:
        trace = generate_trace(sc.spec)
        prompts = build_text_prompts(trace, pool, decode)
        prepared.append((sc, trace, prompts))

    rows: list[dict[str, Any]] = []
    stock_port = args.stock_port
    stock_url = f"http://127.0.0.1:{stock_port}"

    print("=== Running stock mlx_lm.server ===", flush=True)
    proc = start_stock_mlx_server(args.model, stock_port)
    try:
        wait_for_health(stock_url, proc)
        stock_has_metrics = check_metrics_endpoint(stock_url)
        await run_warmup(stock_url, args.model, pool, decode)
        for sc, trace, prompts in prepared:
            res = await run_http_scenario(stock_url, args.model, trace, prompts)
            write_results_csv(RESULTS / "requests" / f"stock_{sc.name}.csv", res)
            row = summarize_http_run(res, sc.name, "stock_mlx_lm", sc.spec.rate, stock_has_metrics)
            rows.append(row)
            print(
                f"[stock     ] {sc.name:24s} tok/s={row['output_tokens_per_s']:6.1f} "
                f"rej={row['rejection_rate'] * 100:4.1f}% out={row['mean_output_tokens']:4.1f} "
                f"ttft95={row['ttft_p95']:5.2f}s itl_p99={row['itl_p99'] * 1000:5.1f}ms "
                f"goodput={row['goodput_per_s']:4.2f}",
                flush=True,
            )
            await asyncio.sleep(args.cooldown)
    finally:
        stop_server(proc)
    await asyncio.sleep(args.cooldown)

    print("=== Running MiniServe HTTP server ===", flush=True)
    mini_port = args.miniserve_port
    mini_url = f"http://127.0.0.1:{mini_port}"
    # Group scenarios by MiniServe server config to minimize model reloads.
    by_cfg: dict[tuple[int, int, int], list[tuple[Scenario, list[TraceEntry], dict[int, str]]]] = {}
    for item in prepared:
        sc = item[0]
        key = (sc.miniserve_batch_tokens, sc.miniserve_max_queue, sc.miniserve_max_active)
        by_cfg.setdefault(key, []).append(item)

    for (batch_tokens, max_queue, max_active), items in by_cfg.items():
        proc = start_miniserve(args.model, mini_port, batch_tokens, max_queue, max_active)
        try:
            wait_for_health(mini_url, proc)
            mini_has_metrics = check_metrics_endpoint(mini_url)
            await run_warmup(mini_url, args.model, pool, decode)
            for sc, trace, prompts in items:
                res = await run_http_scenario(mini_url, args.model, trace, prompts)
                write_results_csv(RESULTS / "requests" / f"miniserve_{sc.name}.csv", res)
                row = summarize_http_run(res, sc.name, "miniserve", sc.spec.rate, mini_has_metrics)
                rows.append(row)
                print(
                    f"[miniserve ] {sc.name:24s} tok/s={row['output_tokens_per_s']:6.1f} "
                    f"rej={row['rejection_rate'] * 100:4.1f}% out={row['mean_output_tokens']:4.1f} "
                    f"ttft95={row['ttft_p95']:5.2f}s itl_p99={row['itl_p99'] * 1000:5.1f}ms "
                    f"goodput={row['goodput_per_s']:4.2f}",
                    flush=True,
                )
                await asyncio.sleep(args.cooldown)
        finally:
            stop_server(proc)
        await asyncio.sleep(args.cooldown)

    out_path = RESULTS / "stock_vs_miniserve.csv"
    write_csv(out_path, rows)
    print(f"wrote {out_path}")
    print(f"thermal after run: {thermal()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--stock-port", type=int, default=8091)
    parser.add_argument("--miniserve-port", type=int, default=8092)
    parser.add_argument("--cooldown", type=float, default=5.0)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()

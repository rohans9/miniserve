"""Cross-framework baseline: llama.cpp `llama-server` (Metal) vs MiniServe over HTTP.

Drives both servers with the same OpenAI `/v1/completions` SSE client on the same traces
and prose prompts as `bench_stock_mlx.py` (normal_rate8, mix_rate3). This is a reference
point, not an apples-to-apples shootout: llama.cpp runs a Q4_K_M GGUF quantization with
Metal kernels, MiniServe runs the MLX 4-bit model — report the numbers side by side with
that caveat. No overload scenario: llama.cpp's slot queueing model differs.

Requires `llama-server` on PATH (`brew install llama.cpp`). The first run downloads the
~750 MB GGUF (`-hf`), so give the server a generous startup timeout.

Usage:
  .venv/bin/python scripts/bench_llamacpp.py --cooldown 5
  .venv/bin/python scripts/bench_llamacpp.py --gguf /path/to/model-Q4_K_M.gguf
Writes benchmarks/results/llamacpp_vs_miniserve.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from _common import DEFAULT_MODEL
from bench_stock_mlx import (
    SCENARIOS,
    build_prose_pool,
    build_text_prompts,
    check_metrics_endpoint,
    load_tokenizer_codec,
    run_http_scenario,
    run_warmup,
    start_miniserve,
    stop_server,
    summarize_http_run,
    wait_for_health,
    write_csv,
)
from miniserve.loadgen import generate_trace
from miniserve.metrics import write_results_csv

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
DEFAULT_HF_REPO = "bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M"


def start_llama_server(
    port: int, hf_repo: str, gguf: str | None, log_path: Path
) -> subprocess.Popen[bytes]:
    cmd = ["llama-server", "--port", str(port), "-c", "8192", "-np", "4", "--temp", "0.0"]
    cmd += ["--model", gguf] if gguf else ["-hf", hf_repo]
    log = log_path.open("wb")
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)


async def main_async(args: argparse.Namespace) -> None:
    if shutil.which("llama-server") is None:
        raise SystemExit(
            "llama-server not found on PATH. Install it with `brew install llama.cpp`, "
            "or pass --gguf and install llama.cpp first."
        )
    encode, decode = load_tokenizer_codec(args.model)
    pool = build_prose_pool(encode)
    (RESULTS / "requests").mkdir(parents=True, exist_ok=True)

    prepared = []
    for sc in SCENARIOS[:2]:  # normal_rate8, mix_rate3
        trace = generate_trace(sc.spec)
        prompts = build_text_prompts(trace, pool, decode)
        prepared.append((sc, trace, prompts))

    rows: list[dict[str, Any]] = []

    llama_port = args.llama_port
    llama_url = f"http://127.0.0.1:{llama_port}"
    print(f"=== llama-server ({args.hf_repo or args.gguf}) ===", flush=True)
    proc = start_llama_server(llama_port, args.hf_repo, args.gguf, RESULTS / "llama_server.log")
    try:
        wait_for_health(llama_url, proc, timeout_s=args.server_timeout)
        llama_has_metrics = check_metrics_endpoint(llama_url)
        await run_warmup(llama_url, args.model, pool, decode)
        for sc, trace, prompts in prepared:
            res = await run_http_scenario(llama_url, args.model, trace, prompts)
            write_results_csv(RESULTS / "requests" / f"llamacpp_{sc.name}.csv", res)
            row = summarize_http_run(res, sc.name, "llama_cpp", sc.spec.rate, llama_has_metrics)
            rows.append(row)
            print(
                f"[llama_cpp ] {sc.name:24s} tok/s={row['output_tokens_per_s']:6.1f} "
                f"rej={row['rejection_rate'] * 100:4.1f}% out={row['mean_output_tokens']:4.1f} "
                f"ttft95={row['ttft_p95']:5.2f}s goodput={row['goodput_per_s']:4.2f}",
                flush=True,
            )
            await asyncio.sleep(args.cooldown)
    finally:
        stop_server(proc)
    await asyncio.sleep(args.cooldown)

    mini_port = args.miniserve_port
    mini_url = f"http://127.0.0.1:{mini_port}"
    print("=== MiniServe HTTP server ===", flush=True)
    proc = start_miniserve(args.model, mini_port, 512, 8, 4)
    try:
        wait_for_health(mini_url, proc)
        mini_has_metrics = check_metrics_endpoint(mini_url)
        await run_warmup(mini_url, args.model, pool, decode)
        for sc, trace, prompts in prepared:
            res = await run_http_scenario(mini_url, args.model, trace, prompts)
            write_results_csv(RESULTS / "requests" / f"miniserve_{sc.name}.csv", res)
            row = summarize_http_run(res, sc.name, "miniserve", sc.spec.rate, mini_has_metrics)
            rows.append(row)
            print(
                f"[miniserve ] {sc.name:24s} tok/s={row['output_tokens_per_s']:6.1f} "
                f"rej={row['rejection_rate'] * 100:4.1f}% out={row['mean_output_tokens']:4.1f} "
                f"ttft95={row['ttft_p95']:5.2f}s goodput={row['goodput_per_s']:4.2f}",
                flush=True,
            )
            await asyncio.sleep(args.cooldown)
    finally:
        stop_server(proc)

    out_path = RESULTS / "llamacpp_vs_miniserve.csv"
    write_csv(out_path, rows)
    print(f"wrote {out_path}")
    print(f"finished at {time.strftime('%H:%M:%S')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="tokenizer source for prompts")
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="GGUF repo for llama-server -hf")
    parser.add_argument("--gguf", default=None, help="local GGUF path instead of --hf-repo")
    parser.add_argument("--llama-port", type=int, default=8093)
    parser.add_argument("--miniserve-port", type=int, default=8094)
    parser.add_argument("--server-timeout", type=float, default=600.0)
    parser.add_argument("--cooldown", type=float, default=5.0)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()

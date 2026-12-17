# Operating MiniServe: metrics, disconnect handling and live evidence

MiniServe exposes two operational endpoints while the server runs:

| Endpoint | Contents |
|---|---|
| `GET /metrics` | Prometheus text exposition: request counters, TTFT/E2E histograms, queue/KV gauges |
| `GET /scheduler/status` | JSON snapshot: queue depth, active/prefilling/running counts, blocks used/free, tokens in use, lifecycle counts, scheduler seconds and iterations |

`scripts/demo_disconnect.py` runs a real uvicorn server in-process, drives it over HTTP and
records every scrape it sees into `benchmarks/results/metrics_demo.txt`.

## What the demo shows

A client opens a streaming generation (`max_tokens=500`, so admission reserves
`ceil((5 + 500) / 16) = 32` blocks), reads the first token, and **drops the connection**.
Within one cancel-poll interval MiniServe marks the request cancelled and returns every
reserved block to the pool — no GPU work is spent on a consumer that is gone.

Timeline from the recorded scrape (`benchmarks/results/metrics_demo.txt`, simulated backend,
2026-12-15):

| Phase | `active_requests` | `kv_blocks_used` | `kv_cache_bytes` | `requests_cancelled_total` |
|---|---:|---:|---:|---:|
| 1. Idle server | 0 | 0 | 0 | 0 |
| 2. Client just disconnected | 1 | 32 | 196,608 | 0 |
| 3. After disconnect settles | 0 | **0** | **0** | **1** |
| 4. After 3 completed requests | 0 | 0 | 0 | 1 |

Key lines from phases 2 and 3:

```
miniserve_active_requests 1
miniserve_kv_blocks_used 32          # full prompt+max_tokens reservation held
miniserve_kv_cache_bytes 196608
miniserve_requests_cancelled_total 0
```

```
miniserve_requests_cancelled_total 1  # disconnect observed, request cancelled
miniserve_active_requests 0
miniserve_kv_blocks_used 0            # every reserved block released
miniserve_kv_cache_bytes 0            # backend cache fully returned
```

Phase 4 of the recorded file additionally shows populated `miniserve_ttft_seconds` and
`miniserve_e2e_seconds` histograms and the `miniserve_output_tokens_total` counter after
three completed requests — i.e. the scrape a monitoring system would alert on.

## Prefix-cache counters

When prefix caching is enabled (default; `serve.py --prefix-cache-entries 0` disables),
`/metrics` also carries:

| Metric | Meaning |
|---|---|
| `miniserve_prefix_cache_hits_total` | Requests whose prompt matched a cached prefix |
| `miniserve_prefix_cache_tokens_reused_total` | Prompt tokens adopted from the cache instead of prefilled |
| `miniserve_prefix_cache_bytes` | Bytes held by stored cache entries — real memory outside the block budget; cap it with `serve.py --prefix-cache-max-bytes` |

Design and guarantees: [ADR 0003](adr/0003-prefix-caching.md).

## Run it yourself

```sh
# Simulated backend, no GPU, ~5 seconds:
.venv/bin/python scripts/demo_disconnect.py

# Real model (Apple Silicon):
.venv/bin/python scripts/demo_disconnect.py --model mlx-community/Llama-3.2-1B-Instruct-4bit
```

Both write `benchmarks/results/metrics_demo.txt`. To scrape continuously, point a Prometheus
server at `http://<host>:<port>/metrics`; the exposition format is plain Prometheus text
(`version=0.0.4`).

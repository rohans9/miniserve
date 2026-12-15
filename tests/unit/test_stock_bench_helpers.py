"""Unit tests for the pure helpers in scripts/bench_stock_mlx.py (no MLX required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from miniserve.loadgen import Fixed, WorkloadSpec, generate_trace
from miniserve.metrics.records import COMPLETED, REJECTED, RequestResult

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load_bench_module() -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "bench_stock_mlx", SCRIPTS / "bench_stock_mlx.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # @dataclass resolution needs the module registered while it executes.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    return load_bench_module()


class TestParseSSELine:
    def test_miniserve_delta_chunk(self, bench: ModuleType) -> None:
        line = (
            'data: {"id": "cmpl-1", "object": "text_completion", '
            '"choices": [{"index": 0, "text": "Hello", "finish_reason": null}]}'
        )
        assert bench.parse_sse_line(line) == ("Hello", None, None)

    def test_final_chunk_with_finish(self, bench: ModuleType) -> None:
        line = 'data: {"id": "cmpl-1", "choices": [{"text": " world", "finish_reason": "length"}]}'
        assert bench.parse_sse_line(line) == (" world", "length", None)

    def test_usage_chunk(self, bench: ModuleType) -> None:
        line = (
            'data: {"id": "cmpl-1", "object": "chat.completion", "choices": [], '
            '"usage": {"prompt_tokens": 10, "completion_tokens": 42, "total_tokens": 52}}'
        )
        assert bench.parse_sse_line(line) == ("", None, 42)

    def test_ignores_comments_done_and_blanks(self, bench: ModuleType) -> None:
        assert bench.parse_sse_line(": keepalive 3/8") is None
        assert bench.parse_sse_line("data: [DONE]") is None
        assert bench.parse_sse_line("") is None
        assert bench.parse_sse_line("event: ping") is None


class TestProsePool:
    def test_pool_meets_minimum_and_is_deterministic(self, bench: ModuleType) -> None:
        encode = lambda text: list(range(len(text.split())))  # noqa: E731
        first = bench.build_prose_pool(encode, min_tokens=50)
        second = bench.build_prose_pool(encode, min_tokens=50)
        assert len(first) >= 50
        assert first == second


class TestTextPrompts:
    def test_prompts_cover_all_requests_and_are_distinct(self, bench: ModuleType) -> None:
        encode = lambda text: list(range(len(text.split())))  # noqa: E731
        decode = lambda ids: " ".join(str(i) for i in ids)  # noqa: E731
        pool = bench.build_prose_pool(encode, min_tokens=60)
        workload = WorkloadSpec(n=6, rate=8.0, prompt=Fixed(24), output=Fixed(8), seed=5)
        trace = generate_trace(workload)
        prompts = bench.build_text_prompts(trace, pool, decode)
        assert set(prompts) == {e.request_id for e in trace}
        assert len(set(prompts.values())) == len(trace)
        for entry in trace:
            text = prompts[entry.request_id]
            assert text.startswith(f"Item {entry.request_id}: ")
            body_words = len(text.split()) - 2  # minus the "Item N:" prefix
            assert body_words == entry.prompt_len - 6


class TestSummarizeHTTPRun:
    def _results(self) -> list[RequestResult]:
        def done(rid: int, ttft: float, finish: float, tokens: int) -> RequestResult:
            return RequestResult(
                rid,
                COMPLETED,
                64,
                tokens,
                arrival_time=float(rid),
                first_token_time=float(rid) + ttft,
                finish_time=float(rid) + finish,
                token_times=(1.0, 2.0, 3.0),
            )

        return [
            done(1, 0.10, 1.0, 40),
            done(2, 0.50, 1.5, 60),
            done(3, 3.00, 4.0, 50),
            RequestResult(4, REJECTED, 64, 0, arrival_time=4.0, finish_time=4.01),
        ]

    def test_summary_counts_and_percentiles(self, bench: ModuleType) -> None:
        row = bench.summarize_http_run(self._results(), "sc", "miniserve", 8.0, True)
        assert row["requests"] == 4
        assert row["completed"] == 3
        assert row["rejected"] == 1
        assert row["rejection_rate"] == pytest.approx(0.25)
        # TTFTs: 0.10, 0.50, 3.00 -> p95 close to the max, SLO keeps the two under 2 s
        assert row["ttft_p95"] == pytest.approx(0.50 * 0.1 + 3.00 * 0.9, abs=1e-6)
        assert row["goodput_per_s"] > 0
        assert row["prometheus_metrics"] is True
        assert row["mean_output_tokens"] == pytest.approx(150 / 3)

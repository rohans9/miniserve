import math
from pathlib import Path

import pytest

from miniserve.metrics import (
    MetricsRegistry,
    RequestResult,
    percentile,
    read_results_csv,
    summarize,
    write_results_csv,
)


def result(i: int, arrival: float, ttft: float, e2e: float, tokens: int = 4) -> RequestResult:
    times = tuple(arrival + ttft + k * 0.1 for k in range(tokens))
    return RequestResult(i, "completed", 8, tokens, arrival, times[0], arrival + e2e, times)


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 99) == 5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4
    assert math.isnan(percentile([], 50))
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_summary_metrics() -> None:
    results = [
        result(1, 0.0, 0.5, 1.0),
        result(2, 1.0, 3.0, 4.0),
        RequestResult(3, "rejected", 8, 0, 2.0),
    ]
    s = summarize(results, slo_ttft_s=2.0)
    assert (s.requests, s.completed, s.rejected) == (3, 2, 1)
    assert s.rejection_rate == pytest.approx(1 / 3)
    assert s.itl_mean == pytest.approx(0.1)
    assert s.duration_s == pytest.approx(5.0)  # first arrival 0 to last finish 5
    assert s.output_tokens_per_s == pytest.approx(8 / 5)
    assert s.requests_per_s == pytest.approx(2 / 5)
    assert s.goodput_per_s == pytest.approx(1 / 5)  # only request 1 met the 2 s TTFT SLO


def test_csv_round_trip(tmp_path: Path) -> None:
    rows = [result(1, 0.0, 0.5, 1.0), RequestResult(2, "rejected", 8, 0, 1.5)]
    path = tmp_path / "r.csv"
    write_results_csv(path, rows)
    back = read_results_csv(path)
    assert [(r.request_id, r.status, r.output_tokens) for r in back] == [
        (1, "completed", 4),
        (2, "rejected", 0),
    ]
    assert back[1].first_token_time is None
    assert back[0].ttft == pytest.approx(0.5)


def test_prometheus_text_format() -> None:
    reg = MetricsRegistry()
    reg.counter("c_total", "a counter").inc(3)
    reg.gauge("g", "a gauge").set(7)
    h = reg.histogram("h_seconds", "a histogram", [1, 5])
    for v in (0.5, 2, 9):
        h.observe(v)
    text = reg.render()
    assert "# TYPE c_total counter\nc_total 3" in text
    assert "g 7" in text
    assert 'h_seconds_bucket{le="1"} 1' in text
    assert 'h_seconds_bucket{le="5"} 2' in text
    assert 'h_seconds_bucket{le="+Inf"} 3' in text
    assert "h_seconds_count 3" in text


def test_registry_rejects_duplicates_and_negative_counter() -> None:
    reg = MetricsRegistry()
    counter = reg.counter("x", "x")
    with pytest.raises(ValueError):
        reg.gauge("x", "again")
    with pytest.raises(ValueError):
        counter.inc(-1)

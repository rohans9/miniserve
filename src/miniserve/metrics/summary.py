"""Aggregate per-request results into the headline serving metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from miniserve.metrics.records import REJECTED, RequestResult, completed


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, `q` in [0, 100]. Returns NaN for no data."""
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    if not values:
        return math.nan
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


@dataclass(frozen=True)
class RunSummary:
    requests: int
    completed: int
    rejected: int
    rejection_rate: float
    ttft_p50: float
    ttft_p95: float
    ttft_p99: float
    itl_mean: float
    itl_p95: float
    e2e_p50: float
    e2e_p95: float
    e2e_p99: float
    output_tokens_per_s: float
    requests_per_s: float
    goodput_per_s: float
    duration_s: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize(
    results: Sequence[RequestResult], slo_ttft_s: float = 2.0, duration_s: float | None = None
) -> RunSummary:
    """Summarize a run.

    Throughput is measured over `duration_s`, by default from the first arrival to the last
    completion. Goodput counts completed requests whose TTFT met the SLO.
    """
    done = completed(results)
    ttfts = [r.ttft for r in done if r.ttft is not None]
    e2es = [r.e2e for r in done if r.e2e is not None]
    itls = [x for r in done for x in r.inter_token_latencies]
    if duration_s is None:
        starts = [r.arrival_time for r in results]
        ends = [r.finish_time for r in done if r.finish_time is not None]
        duration_s = (max(ends) - min(starts)) if starts and ends else 0.0
    rate = (lambda n: n / duration_s) if duration_s > 0 else (lambda n: math.nan)
    rejected = sum(1 for r in results if r.status == REJECTED)
    return RunSummary(
        requests=len(results),
        completed=len(done),
        rejected=rejected,
        rejection_rate=rejected / len(results) if results else 0.0,
        ttft_p50=percentile(ttfts, 50),
        ttft_p95=percentile(ttfts, 95),
        ttft_p99=percentile(ttfts, 99),
        itl_mean=sum(itls) / len(itls) if itls else math.nan,
        itl_p95=percentile(itls, 95),
        e2e_p50=percentile(e2es, 50),
        e2e_p95=percentile(e2es, 95),
        e2e_p99=percentile(e2es, 99),
        output_tokens_per_s=rate(sum(r.output_tokens for r in done)),
        requests_per_s=rate(len(done)),
        goodput_per_s=rate(sum(1 for t in ttfts if t <= slo_ttft_s)),
        duration_s=duration_s,
    )

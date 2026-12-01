"""Client-visible per-request results and their CSV form."""

from __future__ import annotations

import csv
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

COMPLETED = "completed"
REJECTED = "rejected"
CANCELLED = "cancelled"
FAILED = "failed"

CSV_FIELDS = (
    "request_id",
    "status",
    "prompt_tokens",
    "output_tokens",
    "arrival_time",
    "first_token_time",
    "finish_time",
)


@dataclass(frozen=True)
class RequestResult:
    """Times are seconds on one clock, relative to the start of the run."""

    request_id: int
    status: str
    prompt_tokens: int
    output_tokens: int
    arrival_time: float
    first_token_time: float | None = None
    finish_time: float | None = None
    token_times: tuple[float, ...] = ()

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def e2e(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def inter_token_latencies(self) -> list[float]:
        t = self.token_times
        return [b - a for a, b in itertools.pairwise(t)]


def write_results_csv(path: Path, results: Iterable[RequestResult]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        for r in results:
            writer.writerow(
                [
                    r.request_id,
                    r.status,
                    r.prompt_tokens,
                    r.output_tokens,
                    f"{r.arrival_time:.6f}",
                    "" if r.first_token_time is None else f"{r.first_token_time:.6f}",
                    "" if r.finish_time is None else f"{r.finish_time:.6f}",
                ]
            )


def read_results_csv(path: Path) -> list[RequestResult]:
    """Read results back. Per-token times are not stored, so inter-token latency is lost."""
    results: list[RequestResult] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            results.append(
                RequestResult(
                    request_id=int(row["request_id"]),
                    status=row["status"],
                    prompt_tokens=int(row["prompt_tokens"]),
                    output_tokens=int(row["output_tokens"]),
                    arrival_time=float(row["arrival_time"]),
                    first_token_time=_opt(row["first_token_time"]),
                    finish_time=_opt(row["finish_time"]),
                )
            )
    return results


def _opt(value: str) -> float | None:
    return float(value) if value else None


def completed(results: Sequence[RequestResult]) -> list[RequestResult]:
    return [r for r in results if r.status == COMPLETED]

"""Workload traces: generate from a spec, record to JSONL, replay identically."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from miniserve.loadgen.arrivals import bursty_arrivals, poisson_arrivals, sustained_arrivals
from miniserve.loadgen.lengths import Fixed, LengthDist


@dataclass(frozen=True)
class TraceEntry:
    request_id: int
    arrival_time: float
    prompt_len: int
    max_tokens: int
    seed: int  # seeds the synthetic prompt tokens and the sampler


@dataclass(frozen=True)
class WorkloadSpec:
    n: int
    rate: float
    arrival: str = "poisson"  # poisson | bursty | sustained
    prompt: LengthDist = field(default_factory=lambda: Fixed(64))
    output: LengthDist = field(default_factory=lambda: Fixed(32))
    seed: int = 0


def generate_trace(spec: WorkloadSpec) -> list[TraceEntry]:
    rng = random.Random(spec.seed)
    if spec.arrival == "poisson":
        times = poisson_arrivals(rng, spec.rate, spec.n)
    elif spec.arrival == "bursty":
        times = bursty_arrivals(rng, spec.rate, spec.n)
    elif spec.arrival == "sustained":
        times = sustained_arrivals(spec.rate, spec.n)
    else:
        raise ValueError(f"unknown arrival process {spec.arrival!r}")
    return [
        TraceEntry(
            request_id=i + 1,
            arrival_time=t,
            prompt_len=spec.prompt.sample(rng),
            max_tokens=spec.output.sample(rng),
            seed=rng.randrange(2**31),
        )
        for i, t in enumerate(times)
    ]


def prompt_tokens_for(
    entry: TraceEntry, vocab_low: int = 1000, vocab_high: int = 30000
) -> list[int]:
    """Deterministic synthetic prompt of `entry.prompt_len` tokens drawn from a safe id range."""
    rng = random.Random(entry.seed)
    return [rng.randrange(vocab_low, vocab_high) for _ in range(entry.prompt_len)]


def write_trace(path: Path, trace: list[TraceEntry]) -> None:
    with path.open("w") as f:
        for entry in trace:
            f.write(json.dumps(asdict(entry)) + "\n")


def read_trace(path: Path) -> list[TraceEntry]:
    with path.open() as f:
        return [TraceEntry(**json.loads(line)) for line in f if line.strip()]

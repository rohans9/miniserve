"""Load generator: arrival processes, length distributions, traces and open/closed-loop runners.

Independent of the engine: runners drive any `Sender`, so the same trace can be replayed
against the in-process engine, the HTTP API or another server.
"""

from miniserve.loadgen.arrivals import bursty_arrivals, poisson_arrivals, sustained_arrivals
from miniserve.loadgen.lengths import (
    Fixed,
    LengthDist,
    Lognormal,
    Mixed,
    Uniform,
    parse_length_dist,
)
from miniserve.loadgen.runner import Sender, run_closed_loop, run_open_loop
from miniserve.loadgen.trace import (
    TraceEntry,
    WorkloadSpec,
    generate_trace,
    prompt_tokens_for,
    read_trace,
    write_trace,
)

__all__ = [
    "Fixed",
    "LengthDist",
    "Lognormal",
    "Mixed",
    "Sender",
    "TraceEntry",
    "Uniform",
    "WorkloadSpec",
    "bursty_arrivals",
    "generate_trace",
    "parse_length_dist",
    "poisson_arrivals",
    "prompt_tokens_for",
    "read_trace",
    "run_closed_loop",
    "run_open_loop",
    "sustained_arrivals",
    "write_trace",
]

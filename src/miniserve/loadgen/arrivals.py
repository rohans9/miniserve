"""Arrival-time processes. All take a `random.Random` so runs are reproducible."""

from __future__ import annotations

import random


def _check(rate: float, n: int) -> None:
    if rate <= 0:
        raise ValueError("rate must be positive")
    if n < 0:
        raise ValueError("n must not be negative")


def poisson_arrivals(rng: random.Random, rate: float, n: int) -> list[float]:
    """`n` arrival times (seconds) of a Poisson process with `rate` requests per second."""
    _check(rate, n)
    t = 0.0
    times: list[float] = []
    for _ in range(n):
        t += rng.expovariate(rate)
        times.append(t)
    return times


def sustained_arrivals(rate: float, n: int) -> list[float]:
    """Evenly spaced arrivals at `rate` requests per second."""
    _check(rate, n)
    return [(i + 1) / rate for i in range(n)]


def bursty_arrivals(
    rng: random.Random, rate: float, n: int, on_s: float = 2.0, off_s: float = 6.0
) -> list[float]:
    """ON/OFF bursts. The long-run mean rate is `rate`; arrivals only occur in ON windows.

    The ON-window rate is scaled up by (on_s + off_s) / on_s to compensate for the silence.
    """
    _check(rate, n)
    if on_s <= 0 or off_s < 0:
        raise ValueError("on_s must be positive and off_s non-negative")
    burst_rate = rate * (on_s + off_s) / on_s
    times: list[float] = []
    window_start = 0.0
    while len(times) < n:
        t = window_start
        while len(times) < n:
            t += rng.expovariate(burst_rate)
            if t >= window_start + on_s:
                break
            times.append(t)
        window_start += on_s + off_s
    return times

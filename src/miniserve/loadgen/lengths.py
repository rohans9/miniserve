"""Prompt and output length distributions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol


class LengthDist(Protocol):
    def sample(self, rng: random.Random) -> int: ...


@dataclass(frozen=True)
class Fixed:
    value: int

    def __post_init__(self) -> None:
        if self.value < 1:
            raise ValueError("length must be at least 1")

    def sample(self, rng: random.Random) -> int:
        return self.value


@dataclass(frozen=True)
class Uniform:
    low: int
    high: int

    def __post_init__(self) -> None:
        if not 1 <= self.low <= self.high:
            raise ValueError("need 1 <= low <= high")

    def sample(self, rng: random.Random) -> int:
        return rng.randint(self.low, self.high)


@dataclass(frozen=True)
class Lognormal:
    """Lognormal with the given median; `sigma` is the shape. Clamped to [low, high]."""

    median: float
    sigma: float
    low: int = 1
    high: int = 4096

    def __post_init__(self) -> None:
        if self.median <= 0 or self.sigma < 0 or not 1 <= self.low <= self.high:
            raise ValueError("invalid lognormal parameters")

    def sample(self, rng: random.Random) -> int:
        value = rng.lognormvariate(math.log(self.median), self.sigma)
        return max(self.low, min(self.high, round(value)))


@dataclass(frozen=True)
class Mixed:
    """A weighted mixture, e.g. mostly short with some long requests."""

    components: tuple[tuple[float, LengthDist], ...]

    def __post_init__(self) -> None:
        if not self.components or any(w <= 0 for w, _ in self.components):
            raise ValueError("need components with positive weights")

    def sample(self, rng: random.Random) -> int:
        weights = [w for w, _ in self.components]
        _, dist = rng.choices(self.components, weights=weights)[0]
        return dist.sample(rng)


def parse_length_dist(spec: str) -> LengthDist:
    """Parse `fixed:64`, `uniform:16:128`, `lognormal:64:0.6[:low:high]` or `mixed:w=spec,w=spec`.

    Mixture parts are joined with `+`, e.g. `mixed:0.8=fixed:32+0.2=fixed:256`.
    """
    kind, _, rest = spec.partition(":")
    args = rest.split(":") if rest else []
    try:
        if kind == "fixed":
            return Fixed(int(args[0]))
        if kind == "uniform":
            return Uniform(int(args[0]), int(args[1]))
        if kind == "lognormal":
            extra = [int(a) for a in args[2:]]
            return Lognormal(float(args[0]), float(args[1]), *extra)
        if kind == "mixed":
            parts = []
            for part in rest.split("+"):
                weight, _, sub = part.partition("=")
                parts.append((float(weight), parse_length_dist(sub)))
            return Mixed(tuple(parts))
    except (IndexError, ValueError) as exc:
        raise ValueError(f"bad length spec {spec!r}: {exc}") from exc
    raise ValueError(f"unknown length distribution {kind!r}")

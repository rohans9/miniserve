"""Minimal thread-safe metrics registry that renders the Prometheus text format."""

from __future__ import annotations

import bisect
import threading
from collections.abc import Sequence


class _Metric:
    def __init__(self, name: str, help_text: str, kind: str) -> None:
        self.name = name
        self.help = help_text
        self.kind = kind

    def lines(self) -> list[str]:
        raise NotImplementedError


class Counter(_Metric):
    def __init__(self, name: str, help_text: str, lock: threading.Lock) -> None:
        super().__init__(name, help_text, "counter")
        self._lock = lock
        self._value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("a counter cannot decrease")
        with self._lock:
            self._value += amount

    def lines(self) -> list[str]:
        return [f"{self.name} {self._value:g}"]


class Gauge(_Metric):
    def __init__(self, name: str, help_text: str, lock: threading.Lock) -> None:
        super().__init__(name, help_text, "gauge")
        self._lock = lock
        self._value = 0.0

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value

    def lines(self) -> list[str]:
        return [f"{self.name} {self._value:g}"]


class Histogram(_Metric):
    def __init__(
        self, name: str, help_text: str, buckets: Sequence[float], lock: threading.Lock
    ) -> None:
        super().__init__(name, help_text, "histogram")
        if list(buckets) != sorted(set(buckets)):
            raise ValueError("buckets must be strictly increasing")
        self._lock = lock
        self._bounds = list(buckets)
        self._counts = [0] * (len(self._bounds) + 1)  # last slot is +Inf
        self._sum = 0.0

    def observe(self, value: float) -> None:
        with self._lock:
            self._counts[bisect.bisect_left(self._bounds, value)] += 1
            self._sum += value

    def lines(self) -> list[str]:
        out: list[str] = []
        running = 0
        for bound, count in zip([*self._bounds, float("inf")], self._counts, strict=True):
            running += count
            label = "+Inf" if bound == float("inf") else f"{bound:g}"
            out.append(f'{self.name}_bucket{{le="{label}"}} {running}')
        out.append(f"{self.name}_sum {self._sum:g}")
        out.append(f"{self.name}_count {running}")
        return out


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: dict[str, _Metric] = {}

    def counter(self, name: str, help_text: str) -> Counter:
        return self._add(Counter(name, help_text, self._lock))

    def gauge(self, name: str, help_text: str) -> Gauge:
        return self._add(Gauge(name, help_text, self._lock))

    def histogram(self, name: str, help_text: str, buckets: Sequence[float]) -> Histogram:
        return self._add(Histogram(name, help_text, buckets, self._lock))

    def render(self) -> str:
        with self._lock:
            out: list[str] = []
            for m in self._metrics.values():
                out += [f"# HELP {m.name} {m.help}", f"# TYPE {m.name} {m.kind}", *m.lines()]
        return "\n".join(out) + "\n"

    def _add[M: _Metric](self, metric: M) -> M:
        if metric.name in self._metrics:
            raise ValueError(f"metric {metric.name} already registered")
        self._metrics[metric.name] = metric
        return metric

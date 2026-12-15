"""Shared harness for the real-model benchmarks: run a trace, sample memory, check for leaks."""

from __future__ import annotations

import asyncio
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from _common import DEFAULT_MODEL, MEMORY_LIMIT_BYTES
from miniserve.backends.mlx_batched_backend import BatchedMLXBackend
from miniserve.engine.service import EngineService
from miniserve.loadgen import run_open_loop
from miniserve.loadgen.senders import EngineSender
from miniserve.loadgen.trace import TraceEntry
from miniserve.metrics import RequestResult, RunSummary, summarize
from miniserve.metrics.process import current_rss_bytes, peak_rss_bytes
from miniserve.sched_ref import SchedulerConfig

RSS_ABORT_BYTES = 8 * 1024**3  # 50% of a 16 GiB machine
SLO_TTFT_S = 2.0


@dataclass
class RunOutcome:
    results: list[RequestResult]
    summary: RunSummary
    peak_mlx_bytes: int = 0
    peak_rss_bytes: int = 0
    peak_cache_bytes: int = 0
    peak_blocks_used: int = 0
    total_blocks: int = 0
    block_size: int = 0
    mean_block_utilization: float = 0.0
    mean_internal_fragmentation: float = 0.0
    scheduler_seconds: float = 0.0
    iterations: int = 0
    blocks_used_at_end: int = 0
    cache_bytes_at_end: int = 0
    memory_trace: list[tuple[float, int, int]] = field(default_factory=list)  # t, mlx, rss

    @property
    def scheduler_overhead_per_iteration_ms(self) -> float:
        return 1000 * self.scheduler_seconds / self.iterations if self.iterations else 0.0


def load_backend(model: str = DEFAULT_MODEL, **backend_kwargs: Any) -> BatchedMLXBackend:
    global _baseline_pressure
    _baseline_pressure = memory_pressure_level()
    if _baseline_pressure > 1:
        print(f"note: memory pressure level is already {_baseline_pressure}; stopping on any rise")
    mx.set_memory_limit(MEMORY_LIMIT_BYTES)
    return BatchedMLXBackend.from_pretrained(model, **backend_kwargs)


def thermal_state() -> str:
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, check=False)
    return " ".join(out.stdout.split()) or "unknown"


def memory_pressure_level() -> int:
    """1 normal, 2 warning, 4 critical (macOS `kern.memorystatus_vm_pressure_level`)."""
    out = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
        capture_output=True,
        text=True,
        check=False,
    )
    return int(out.stdout.strip() or 1)


_baseline_pressure = 1


def pressure_rose() -> bool:
    """True when memory pressure is above where it was when the model was loaded."""
    return memory_pressure_level() > _baseline_pressure


def machine_info() -> dict[str, Any]:
    def sysctl(name: str) -> str:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
        return r.stdout.strip()

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "ram_bytes": int(sysctl("hw.memsize") or 0),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": _version("mlx"),
        "mlx_lm": _version("mlx-lm"),
        "thermal": thermal_state(),
    }


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


class WatchdogTripped(RuntimeError):
    """The run was aborted because RSS or system memory pressure crossed its limit."""


async def wait_for_calm(timeout_s: float = 300.0) -> bool:
    """Wait until memory pressure is back to its level at model load."""
    deadline = time.monotonic() + timeout_s
    while pressure_rose():
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(2.0)
    return True


async def run_real(
    backend: BatchedMLXBackend,
    config: SchedulerConfig,
    trace: Sequence[TraceEntry],
    *,
    sample_interval_s: float = 0.1,
    step_pause_s: float = 0.0,
    prompt_fn: Callable[[TraceEntry], list[int]] | None = None,
) -> RunOutcome:
    """Replay `trace` open-loop against the real backend and collect results and memory data."""
    mx.reset_peak_memory()
    service = EngineService(backend, config, step_pause_s=step_pause_s)
    await service.start()
    outcome = RunOutcome([], summarize([]))
    outcome.total_blocks = config.total_blocks
    outcome.block_size = config.block_size
    stop = asyncio.Event()
    util: list[float] = []
    frag: list[float] = []
    t_start = time.monotonic()

    async def sampler() -> None:
        last_pressure_check = 0.0
        while not stop.is_set():
            status = service.status()
            used = status.get("blocks_used", 0)
            outcome.peak_blocks_used = max(outcome.peak_blocks_used, used)
            outcome.peak_cache_bytes = max(outcome.peak_cache_bytes, backend.cache_bytes())
            util.append(used / config.total_blocks)
            if used:
                frag.append(1 - status["tokens_in_use"] / (used * config.block_size))
            now = time.monotonic()
            rss = current_rss_bytes() if now - last_pressure_check >= 1.0 else 0
            if rss:
                outcome.memory_trace.append((now - t_start, mx.get_active_memory(), rss))
                if rss > RSS_ABORT_BYTES or pressure_rose():
                    level = memory_pressure_level()
                    cause = f"rss={rss / 1024**3:.1f} GiB" if rss > RSS_ABORT_BYTES else ""
                    if level > _baseline_pressure:
                        cause = (f"{cause}; " if cause else "") + (
                            f"memory pressure level {level} > baseline {_baseline_pressure}"
                        )
                    raise WatchdogTripped(cause)
                last_pressure_check = now
            await asyncio.sleep(sample_interval_s)

    watchdog = asyncio.create_task(sampler())
    try:
        sender = EngineSender(service, prompt_fn) if prompt_fn else EngineSender(service)
        outcome.results = await _run_guarded(trace, service, watchdog, sender)
    finally:
        stop.set()
        watchdog.cancel()
        await asyncio.gather(watchdog, return_exceptions=True)
        await _wait_idle(service)
        status = service.status()
        outcome.blocks_used_at_end = status.get("blocks_used", -1)
        outcome.cache_bytes_at_end = backend.cache_bytes()
        outcome.scheduler_seconds = status.get("scheduler_seconds", 0.0)
        outcome.iterations = status.get("iterations", 0)
        await service.stop()
    outcome.summary = summarize(outcome.results, SLO_TTFT_S)
    outcome.peak_mlx_bytes = mx.get_peak_memory()
    outcome.peak_rss_bytes = peak_rss_bytes()
    outcome.mean_block_utilization = sum(util) / len(util) if util else 0.0
    outcome.mean_internal_fragmentation = sum(frag) / len(frag) if frag else 0.0
    return outcome


async def _run_guarded(
    trace: Sequence[TraceEntry],
    service: EngineService,
    watchdog: asyncio.Task[None],
    sender: EngineSender,
) -> list[RequestResult]:
    run = asyncio.create_task(run_open_loop(trace, sender))
    done, _ = await asyncio.wait({run, watchdog}, return_when=asyncio.FIRST_COMPLETED)
    if watchdog in done:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        watchdog.result()  # re-raises the watchdog error
    return run.result()


async def _wait_idle(service: EngineService, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        s = service.status()
        if s.get("queued", 0) == 0 and s.get("active", 0) == 0:
            return
        await asyncio.sleep(0.05)

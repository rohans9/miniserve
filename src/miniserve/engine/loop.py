"""The engine loop: one `plan -> backend step -> update` cycle per iteration."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from miniserve.backends.base import DecodeOutput, ModelBackend, PrefillOutput
from miniserve.sched_ref.protocol import SchedulerLike
from miniserve.sched_ref.scheduler import IterationPlan


@dataclass(frozen=True)
class StepResult:
    plan: IterationPlan
    end_time: float
    decode: tuple[DecodeOutput, ...] = ()


class Engine:
    """Drives a scheduler and a backend. The caller owns time and supplies step durations."""

    def __init__(
        self,
        scheduler: SchedulerLike,
        backend: ModelBackend,
        step_duration: Callable[[IterationPlan], float],
    ) -> None:
        self._scheduler = scheduler
        self._backend = backend
        self._step_duration = step_duration
        self.scheduler_seconds = 0.0  # wall time spent in plan() + update(), all iterations
        self.iterations = 0

    @property
    def scheduler(self) -> SchedulerLike:
        return self._scheduler

    def release_finished(self) -> None:
        """Drop backend state for sequences that ended (completed, cancelled or failed)."""
        for seq_id in self._scheduler.take_released():
            self._backend.remove_sequence(seq_id)

    def step(self, now: float) -> StepResult:
        self.release_finished()
        t0 = time.perf_counter()
        plan = self._scheduler.plan(now)
        self.scheduler_seconds += time.perf_counter() - t0
        for seq_id in plan.admitted:
            request = self._scheduler.get(seq_id).request
            self._backend.add_sequence(
                seq_id, request.prompt_tokens, request.sampling, request.stop
            )
        prefill: list[PrefillOutput] = [
            self._backend.prefill(w.seq_id, w.tokens) for w in plan.prefill
        ]
        decode: list[DecodeOutput] = self._backend.decode(plan.decode) if plan.decode else []
        end_time = now + self._step_duration(plan)
        t0 = time.perf_counter()
        self._scheduler.update(prefill, decode, end_time)
        self.scheduler_seconds += time.perf_counter() - t0
        self.iterations += 1
        self.release_finished()
        return StepResult(plan, end_time, tuple(decode))

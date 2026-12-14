"""Discrete-event simulator: replays a request trace on a virtual clock, no GPU needed.

Results from this module are simulated and must be labelled as such wherever reported.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass

from miniserve.backends.base import DecodeOutput
from miniserve.backends.cost_model import CostModel
from miniserve.backends.simulated_backend import SimulatedBackend
from miniserve.engine.loop import Engine
from miniserve.engine.request import Request, Sequence
from miniserve.engine.states import RequestState
from miniserve.sched_ref.protocol import SchedulerLike
from miniserve.sched_ref.scheduler import IterationPlan, Scheduler, SchedulerConfig


@dataclass(frozen=True)
class RequestRecord:
    request_id: int
    state: RequestState
    prompt_tokens: int
    output_tokens: int
    arrival_time: float
    admitted_time: float | None
    first_token_time: float | None
    finish_time: float | None
    finish_reason: str | None

    @classmethod
    def from_sequence(cls, seq: Sequence) -> RequestRecord:
        return cls(
            request_id=seq.seq_id,
            state=seq.state,
            prompt_tokens=seq.request.prompt_len,
            output_tokens=len(seq.output_tokens),
            arrival_time=seq.request.arrival_time,
            admitted_time=seq.admitted_time,
            first_token_time=seq.first_token_time,
            finish_time=seq.finish_time,
            finish_reason=seq.finish_reason,
        )


@dataclass(frozen=True)
class SimulationResult:
    records: tuple[RequestRecord, ...]
    end_time: float
    steps: int
    peak_used_blocks: int


class Simulator:
    def __init__(
        self,
        config: SchedulerConfig,
        cost_model: CostModel | None = None,
        backend: SimulatedBackend | None = None,
        on_step: Callable[[SchedulerLike, SimulatedBackend], None] | None = None,
        scheduler_factory: Callable[[SchedulerConfig], SchedulerLike] = Scheduler,
        on_tokens: Callable[[float, SequenceABC[DecodeOutput]], None] | None = None,
    ) -> None:
        self._cost = cost_model or CostModel()
        self._backend = backend or SimulatedBackend()
        self._scheduler = scheduler_factory(config)
        self._engine = Engine(self._scheduler, self._backend, self._duration)
        self._on_step = on_step
        self._on_tokens = on_tokens

    @property
    def scheduler(self) -> SchedulerLike:
        return self._scheduler

    def _duration(self, plan: IterationPlan) -> float:
        return self._cost.step_time(len(plan.decode), plan.prefill_tokens)

    def run(
        self,
        requests: SequenceABC[Request],
        cancel_at: Mapping[int, float] | None = None,
    ) -> SimulationResult:
        arrivals = sorted(requests, key=lambda r: (r.arrival_time, r.request_id))
        cancels = sorted((t, rid) for rid, t in (cancel_at or {}).items())
        records: list[RequestRecord] = []
        now = 0.0
        steps = 0
        peak_used = 0
        next_arrival = 0
        next_cancel = 0

        while True:
            while next_arrival < len(arrivals) and arrivals[next_arrival].arrival_time <= now:
                self._scheduler.submit(arrivals[next_arrival], now)
                next_arrival += 1
            while next_cancel < len(cancels) and cancels[next_cancel][0] <= now:
                self._scheduler.cancel(cancels[next_cancel][1], now)
                next_cancel += 1
            self._engine.release_finished()

            if self._scheduler.has_work:
                result = self._engine.step(now)
                if result.plan.is_empty:
                    raise RuntimeError("scheduler made no progress")
                now = result.end_time
                steps += 1
                if self._on_tokens is not None:
                    self._on_tokens(now, result.decode)
                peak_used = max(peak_used, self._scheduler.blocks.used_blocks)
                if self._on_step is not None:
                    self._on_step(self._scheduler, self._backend)
            else:
                upcoming = []
                if next_arrival < len(arrivals):
                    upcoming.append(arrivals[next_arrival].arrival_time)
                if next_cancel < len(cancels):
                    upcoming.append(cancels[next_cancel][0])
                if not upcoming:
                    records.extend(
                        RequestRecord.from_sequence(s) for s in self._scheduler.drain_finished()
                    )
                    break
                now = max(now, min(upcoming))
            records.extend(RequestRecord.from_sequence(s) for s in self._scheduler.drain_finished())

        return SimulationResult(tuple(records), now, steps, peak_used)

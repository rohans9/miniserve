"""The scheduler interface the engine depends on, shared by the Python and Rust implementations."""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from typing import Protocol

from miniserve.backends.base import DecodeOutput, PrefillOutput
from miniserve.engine.request import Request, Sequence
from miniserve.engine.states import RequestState
from miniserve.sched_ref.scheduler import IterationPlan, SchedulerConfig, SchedulerStats


class BlocksLike(Protocol):
    @property
    def total_blocks(self) -> int: ...

    @property
    def free_blocks(self) -> int: ...

    @property
    def used_blocks(self) -> int: ...

    def blocks_needed(self, num_tokens: int) -> int: ...

    def block_table(self, seq_id: int) -> tuple[int, ...]: ...

    def has_sequence(self, seq_id: int) -> bool: ...

    def check_invariants(self) -> None: ...


class SchedulerLike(Protocol):
    @property
    def config(self) -> SchedulerConfig: ...

    @property
    def blocks(self) -> BlocksLike: ...

    @property
    def has_work(self) -> bool: ...

    def get(self, seq_id: int) -> Sequence: ...

    def submit(self, request: Request, now: float) -> RequestState: ...

    def cancel(self, seq_id: int, now: float) -> bool: ...

    def fail(self, seq_id: int, now: float) -> bool: ...

    def plan(self, now: float) -> IterationPlan: ...

    def update(
        self,
        prefill: SequenceABC[PrefillOutput],
        decode: SequenceABC[DecodeOutput],
        now: float,
    ) -> None: ...

    def take_released(self) -> list[int]: ...

    def drain_finished(self) -> list[Sequence]: ...

    def stats(self) -> SchedulerStats: ...

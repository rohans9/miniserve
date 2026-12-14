"""Scheduler backed by the Rust core (`miniserve_core_py`).

Decisions (admission, bypass, budgets, block accounting) are made in Rust from metadata only.
This wrapper keeps the Python-side objects the engine needs: `Sequence` with its state machine,
output tokens and timestamps. It exposes the same interface as `sched_ref.Scheduler`.

Contract: `update` must report results for the plan just returned by `plan`.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence as SequenceABC
from typing import Any

from miniserve.backends.base import DecodeOutput, PrefillOutput
from miniserve.engine.request import Request, Sequence
from miniserve.engine.states import RequestState
from miniserve.sched_ref.scheduler import (
    IterationPlan,
    PrefillWork,
    SchedulerConfig,
    SchedulerStats,
)

CoreScheduler: Any
try:
    CoreScheduler = importlib.import_module("miniserve_core_py").CoreScheduler
except ImportError:  # pragma: no cover - exercised only when the extension is not built
    CoreScheduler = None

S = RequestState


def rust_available() -> bool:
    return CoreScheduler is not None


class RustBlocks:
    """Read-only view of the Rust block manager."""

    def __init__(self, core: Any) -> None:
        self._core = core

    @property
    def total_blocks(self) -> int:
        return int(self._core.total_blocks)

    @property
    def block_size(self) -> int:
        return int(self._core.block_size)

    @property
    def free_blocks(self) -> int:
        return int(self._core.free_blocks)

    @property
    def used_blocks(self) -> int:
        return int(self._core.used_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        return int(self._core.blocks_needed(num_tokens))

    def block_table(self, seq_id: int) -> tuple[int, ...]:
        return tuple(self._core.block_table(seq_id))

    def has_sequence(self, seq_id: int) -> bool:
        return bool(self._core.has_sequence(seq_id))

    def check_invariants(self) -> None:
        self._core.check_invariants()


class RustScheduler:
    def __init__(self, config: SchedulerConfig) -> None:
        if CoreScheduler is None:
            raise RuntimeError(
                "miniserve_core_py is not installed; build it with "
                "`maturin develop --release` in rust/miniserve-py"
            )
        self._config = config
        self._core = CoreScheduler(
            config.total_blocks,
            config.block_size,
            config.max_active_seqs,
            config.max_batch_tokens,
            config.max_queue,
            config.max_bypass,
            config.static_batching,
        )
        self._blocks = RustBlocks(self._core)
        self._live: dict[int, Sequence] = {}  # queued or active
        self._active: set[int] = set()
        self._finished: list[Sequence] = []

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    @property
    def blocks(self) -> RustBlocks:
        return self._blocks

    @property
    def has_work(self) -> bool:
        return bool(self._core.has_work)

    def get(self, seq_id: int) -> Sequence:
        return self._live[seq_id]

    def submit(self, request: Request, now: float) -> RequestState:
        if request.request_id in self._live:
            raise ValueError(f"request {request.request_id} is already in the scheduler")
        seq = Sequence(request)
        if not self._core.submit(seq.seq_id, request.prompt_len, request.reserved_tokens):
            seq.machine.transition(S.REJECTED)
            seq.finish_time = now
            self._finished.append(seq)
            return S.REJECTED
        self._live[seq.seq_id] = seq
        return S.QUEUED

    def cancel(self, seq_id: int, now: float) -> bool:
        return self._terminate(seq_id, S.CANCELLED, now)

    def fail(self, seq_id: int, now: float) -> bool:
        return self._terminate(seq_id, S.FAILED, now)

    def plan(self, now: float) -> IterationPlan:
        admitted, prefill, decode = self._core.plan()
        for sid in admitted:
            seq = self._live[sid]
            seq.machine.transition(S.ADMITTED)
            seq.admitted_time = now
            self._active.add(sid)
        work = []
        for sid, tokens in prefill:
            seq = self._live[sid]
            if seq.state is S.ADMITTED:
                seq.machine.transition(S.PREFILLING)
            work.append(PrefillWork(sid, tokens))
        return IterationPlan(tuple(admitted), tuple(work), tuple(decode))

    def update(
        self,
        prefill: SequenceABC[PrefillOutput],
        decode: SequenceABC[DecodeOutput],
        now: float,
    ) -> None:
        prefill_args: list[tuple[int, int, bool]] = []
        for p in prefill:
            if p.seq_id not in self._active:
                continue
            seq = self._live[p.seq_id]
            seq.prefilled += p.tokens_processed
            if p.done:
                seq.machine.transition(S.RUNNING)
            prefill_args.append((p.seq_id, p.tokens_processed, p.done))
        decode_args: list[tuple[int, bool]] = []
        for d in decode:
            if d.seq_id not in self._active:
                continue
            seq = self._live[d.seq_id]
            seq.output_tokens.append(d.token)
            if seq.first_token_time is None:
                seq.first_token_time = now
            if d.finished:
                seq.finish_reason = d.finish_reason
            decode_args.append((d.seq_id, d.finished))
        for sid in self._core.update(prefill_args, decode_args):
            seq = self._live.pop(sid)
            self._active.discard(sid)
            seq.machine.transition(S.COMPLETED)
            seq.finish_time = now
            self._finished.append(seq)

    def take_released(self) -> list[int]:
        return [int(i) for i in self._core.take_released()]

    def drain_finished(self) -> list[Sequence]:
        finished, self._finished = self._finished, []
        return finished

    def stats(self) -> SchedulerStats:
        return SchedulerStats(*self._core.stats())

    def _terminate(self, seq_id: int, target: RequestState, now: float) -> bool:
        seq = self._live.get(seq_id)
        if seq is None:
            return False
        seq.machine.transition(target)  # raises on an illegal move before the core changes
        if target is S.CANCELLED:
            self._core.cancel(seq_id)
        else:
            self._core.fail(seq_id)
        seq.finish_time = now
        self._active.discard(seq_id)
        del self._live[seq_id]
        self._finished.append(seq)
        return True

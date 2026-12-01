"""Pure-Python reference scheduler: FIFO with memory-aware admission and bounded bypass.

No model dependency and no randomness, so decisions depend only on the config and the
sequence of calls. The engine loop calls, once per iteration, `plan` then `update`.

Policy
- Admission is FIFO. A request is admitted when fewer than `max_active_seqs` are active and
  the block pool can hold `prompt + max_tokens` tokens (full reservation, so no preemption).
- If the request at the head cannot fit, later requests that do fit may be admitted ahead of
  it ("bypass"), but each request is bypassed by at most `max_bypass` later arrivals. After
  that it blocks everything behind it until it fits.
- Starvation bound: once a request reaches `max_bypass`, no later arrival is admitted before
  it. Every active sequence finishes within `max_tokens` decode steps, which frees blocks, and
  the request fits once the pool drains, because requests that could never fit are rejected
  on submission. `max_bypass=0` is strict FIFO.
- `static_batching` is the baseline policy: a new batch is admitted only once every active
  sequence has finished, so there are no mid-flight joins. `max_active_seqs=1` is sequential.
- Each iteration spends at most `max_batch_tokens`: one token per running sequence first, then
  prompt chunks for prefilling sequences in admission order.
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass

from miniserve.backends.base import DecodeOutput, PrefillOutput
from miniserve.engine.queue import BoundedQueue
from miniserve.engine.request import Request, Sequence
from miniserve.engine.states import RequestState
from miniserve.sched_ref.block_manager import BlockManager

S = RequestState


@dataclass(frozen=True)
class SchedulerConfig:
    total_blocks: int = 4096
    block_size: int = 16
    max_active_seqs: int = 4
    max_batch_tokens: int = 2048
    max_queue: int = 64
    max_bypass: int = 8
    static_batching: bool = False  # admit only when idle, i.e. no mid-flight joins

    def __post_init__(self) -> None:
        if min(self.total_blocks, self.block_size, self.max_active_seqs, self.max_queue) < 1:
            raise ValueError("block and queue sizes and max_active_seqs must be at least 1")
        if self.max_bypass < 0:
            raise ValueError("max_bypass must not be negative")
        if self.max_batch_tokens <= self.max_active_seqs:
            raise ValueError("max_batch_tokens must exceed max_active_seqs so prefill can progress")


@dataclass(frozen=True)
class PrefillWork:
    seq_id: int
    tokens: int


@dataclass(frozen=True)
class IterationPlan:
    admitted: tuple[int, ...]
    prefill: tuple[PrefillWork, ...]
    decode: tuple[int, ...]

    @property
    def prefill_tokens(self) -> int:
        return sum(w.tokens for w in self.prefill)

    @property
    def is_empty(self) -> bool:
        return not self.prefill and not self.decode


@dataclass(frozen=True)
class SchedulerStats:
    queued: int
    active: int
    prefilling: int
    running: int
    free_blocks: int
    used_blocks: int
    tokens_in_use: int  # prompt tokens prefilled plus tokens generated, over active sequences
    completed: int
    rejected: int
    cancelled: int
    failed: int


class Scheduler:
    def __init__(self, config: SchedulerConfig) -> None:
        self._config = config
        self._blocks = BlockManager(config.total_blocks, config.block_size)
        self._queue: BoundedQueue[Sequence] = BoundedQueue(config.max_queue)
        self._active: dict[int, Sequence] = {}  # insertion order is admission order
        self._live: dict[int, Sequence] = {}  # queued or active
        self._released: list[int] = []
        self._finished: list[Sequence] = []
        self._totals = {S.COMPLETED: 0, S.REJECTED: 0, S.CANCELLED: 0, S.FAILED: 0}

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    @property
    def blocks(self) -> BlockManager:
        return self._blocks

    @property
    def has_work(self) -> bool:
        return bool(self._live)

    def get(self, seq_id: int) -> Sequence:
        return self._live[seq_id]

    def submit(self, request: Request, now: float) -> RequestState:
        """Queue a request, or reject it if the queue is full or it can never fit."""
        if request.request_id in self._live:
            raise ValueError(f"request {request.request_id} is already in the scheduler")
        seq = Sequence(request)
        needs = self._blocks.blocks_needed(request.reserved_tokens)
        if needs > self._blocks.total_blocks or not self._queue.push(seq):
            seq.machine.transition(S.REJECTED)
            seq.finish_time = now
            self._record_terminal(seq)
            return S.REJECTED
        self._live[seq.seq_id] = seq
        return S.QUEUED

    def cancel(self, seq_id: int, now: float) -> bool:
        return self._terminate(seq_id, S.CANCELLED, now)

    def fail(self, seq_id: int, now: float) -> bool:
        return self._terminate(seq_id, S.FAILED, now)

    def plan(self, now: float) -> IterationPlan:
        decode = tuple(sid for sid, s in self._active.items() if s.state is S.RUNNING)
        admitted = self._admit(now)
        budget = self._config.max_batch_tokens - len(decode)
        prefill: list[PrefillWork] = []
        for sid, seq in self._active.items():
            if seq.state not in (S.ADMITTED, S.PREFILLING) or budget <= 0:
                continue
            chunk = min(seq.remaining_prompt, budget)
            if seq.state is S.ADMITTED:
                seq.machine.transition(S.PREFILLING)
            prefill.append(PrefillWork(sid, chunk))
            budget -= chunk
        return IterationPlan(tuple(admitted), tuple(prefill), decode)

    def update(
        self,
        prefill: SequenceABC[PrefillOutput],
        decode: SequenceABC[DecodeOutput],
        now: float,
    ) -> None:
        """Apply backend results for the iteration that just ran; `now` is its end time."""
        for p in prefill:
            seq = self._active.get(p.seq_id)
            if seq is None:
                continue
            seq.prefilled += p.tokens_processed
            if p.done:
                seq.machine.transition(S.RUNNING)
        for d in decode:
            seq = self._active.get(d.seq_id)
            if seq is None:
                continue
            seq.output_tokens.append(d.token)
            if seq.first_token_time is None:
                seq.first_token_time = now
            if d.finished:
                seq.finish_reason = d.finish_reason
                self._terminate(seq.seq_id, S.COMPLETED, now)

    def take_released(self) -> list[int]:
        """Ids of admitted sequences that ended since the last call; the backend must drop them."""
        released, self._released = self._released, []
        return released

    def drain_finished(self) -> list[Sequence]:
        """Sequences that reached a terminal state since the last call, in order."""
        finished, self._finished = self._finished, []
        return finished

    def stats(self) -> SchedulerStats:
        states = [s.state for s in self._active.values()]
        return SchedulerStats(
            queued=len(self._queue),
            active=len(self._active),
            prefilling=states.count(S.PREFILLING) + states.count(S.ADMITTED),
            running=states.count(S.RUNNING),
            free_blocks=self._blocks.free_blocks,
            used_blocks=self._blocks.used_blocks,
            tokens_in_use=sum(s.prefilled + len(s.output_tokens) for s in self._active.values()),
            completed=self._totals[S.COMPLETED],
            rejected=self._totals[S.REJECTED],
            cancelled=self._totals[S.CANCELLED],
            failed=self._totals[S.FAILED],
        )

    def _admit(self, now: float) -> list[int]:
        admitted: list[int] = []
        if self._config.static_batching and self._active:
            return admitted
        skipped: list[Sequence] = []
        for seq in list(self._queue):
            if len(self._active) >= self._config.max_active_seqs:
                break
            needs = self._blocks.blocks_needed(seq.request.reserved_tokens)
            if not self._blocks.can_allocate(needs):
                skipped.append(seq)
                continue
            # Admitting past a request already at its bypass limit would break the bound.
            if any(s.bypassed >= self._config.max_bypass for s in skipped):
                break
            self._queue.remove(seq)
            self._blocks.allocate(seq.seq_id, needs)
            seq.machine.transition(S.ADMITTED)
            seq.admitted_time = now
            self._active[seq.seq_id] = seq
            for passed_over in skipped:
                passed_over.bypassed += 1
            admitted.append(seq.seq_id)
        return admitted

    def _terminate(self, seq_id: int, target: RequestState, now: float) -> bool:
        seq = self._live.get(seq_id)
        if seq is None:
            return False
        seq.machine.transition(target)
        seq.finish_time = now
        if seq_id in self._active:
            del self._active[seq_id]
            self._blocks.free(seq_id)
            self._released.append(seq_id)
        else:
            self._queue.remove(seq)
        del self._live[seq_id]
        self._record_terminal(seq)
        return True

    def _record_terminal(self, seq: Sequence) -> None:
        self._totals[seq.state] += 1
        self._finished.append(seq)

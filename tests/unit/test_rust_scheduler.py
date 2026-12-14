"""Differential tests: the Rust scheduler must make exactly the Python reference's decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from miniserve.backends.base import DecodeOutput, PrefillOutput
from miniserve.engine.request import Sequence
from miniserve.sched_ref import Scheduler, SchedulerConfig
from miniserve.sched_ref.rust_scheduler import RustScheduler, rust_available
from tests.unit.helpers import make_request

pytestmark = pytest.mark.skipif(not rust_available(), reason="Rust extension not built")


@dataclass(frozen=True)
class Submit:
    prompt: int
    max_tokens: int


@dataclass(frozen=True)
class Cancel:
    pick: int


@dataclass(frozen=True)
class Fail:
    pick: int


@dataclass(frozen=True)
class Step:
    chunk_cut: int  # a backend that processes fewer tokens than planned, sometimes
    stop_seed: int  # decides which sequences stop early


ops = st.lists(
    st.one_of(
        st.builds(Submit, st.integers(1, 60), st.integers(1, 30)),
        st.builds(Submit, st.integers(1, 12), st.integers(1, 8)),
        st.builds(Cancel, st.integers(0, 63)),
        st.builds(Fail, st.integers(0, 63)),
        st.builds(Step, st.integers(0, 3), st.integers(0, 10**6)),
    ),
    min_size=1,
    max_size=100,
)

configs = st.builds(
    lambda total, bs, active, extra, bypass, static, queue: SchedulerConfig(
        total_blocks=total,
        block_size=bs,
        max_active_seqs=active,
        max_batch_tokens=active + extra,
        max_queue=queue,
        max_bypass=bypass,
        static_batching=static,
    ),
    st.integers(1, 30),
    st.integers(1, 8),
    st.integers(1, 5),
    st.integers(1, 40),
    st.integers(0, 2),
    st.booleans(),
    st.integers(1, 8),
)


def snapshot(seq: Sequence) -> tuple[Any, ...]:
    return (
        seq.seq_id,
        seq.state,
        tuple(seq.machine.history),
        seq.prefilled,
        tuple(seq.output_tokens),
        seq.admitted_time,
        seq.first_token_time,
        seq.finish_time,
        seq.finish_reason,
    )


def call(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except Exception as exc:
        return type(exc)


def same_stats_and_blocks(ref: Scheduler, rust: RustScheduler, live: list[int]) -> None:
    assert ref.stats() == rust.stats()
    assert ref.has_work == rust.has_work
    assert ref.blocks.free_blocks == rust.blocks.free_blocks
    for sid in live:
        assert ref.blocks.has_sequence(sid) == rust.blocks.has_sequence(sid)
        if ref.blocks.has_sequence(sid):
            assert ref.blocks.block_table(sid) == rust.blocks.block_table(sid)
    rust.blocks.check_invariants()


@settings(max_examples=10000, deadline=None)
@given(config=configs, program=ops)
def test_rust_matches_reference(config: SchedulerConfig, program: list[Any]) -> None:
    ref = Scheduler(config)
    rust = RustScheduler(config)
    next_id = 0
    ids: list[int] = []
    now = 0.0
    token = 100

    def step(op: Step) -> None:
        nonlocal now, token
        plan_ref = ref.plan(now)
        plan_rust = rust.plan(now)
        assert plan_ref == plan_rust
        prefill = []
        for w in plan_ref.prefill:
            seq = ref.get(w.seq_id)
            n = max(1, w.tokens - op.chunk_cut) if w.tokens > 1 else w.tokens
            prefill.append(PrefillOutput(w.seq_id, n, seq.remaining_prompt - n <= 0))
        decode = []
        for sid in plan_ref.decode:
            token += 1
            seq = ref.get(sid)
            length_done = len(seq.output_tokens) + 1 >= seq.request.max_tokens
            stopped = (sid * 7919 + op.stop_seed + len(seq.output_tokens)) % 13 == 0
            reason = "length" if length_done else ("stop" if stopped else None)
            decode.append(DecodeOutput(sid, token, reason is not None, reason))
        now += 0.01
        ref.update(prefill, decode, now)
        rust.update(prefill, decode, now)
        assert ref.take_released() == rust.take_released()

    for op in program:
        match op:
            case Submit(prompt, max_tokens):
                request = make_request(next_id, prompt, max_tokens, arrival_time=now)
                ids.append(next_id)
                next_id += 1
                assert call(ref.submit, request, now) == call(rust.submit, request, now)
            case Cancel(pick) | Fail(pick):
                if not ids:
                    continue
                sid = ids[pick % len(ids)]
                method = "cancel" if isinstance(op, Cancel) else "fail"
                assert call(getattr(ref, method), sid, now) == call(getattr(rust, method), sid, now)
                assert ref.take_released() == rust.take_released()
            case Step():
                if ref.has_work:
                    step(op)
        assert [snapshot(s) for s in ref.drain_finished()] == [
            snapshot(s) for s in rust.drain_finished()
        ]
        same_stats_and_blocks(ref, rust, ids)

    for i in range(5000):
        if not ref.has_work:
            break
        step(Step(0, i))
        assert [snapshot(s) for s in ref.drain_finished()] == [
            snapshot(s) for s in rust.drain_finished()
        ]
        same_stats_and_blocks(ref, rust, ids)
    assert not ref.has_work and not rust.has_work
    assert rust.blocks.used_blocks == 0


def test_duplicate_submit_raises_in_both() -> None:
    config = SchedulerConfig(total_blocks=8, max_batch_tokens=64)
    for sched in (Scheduler(config), RustScheduler(config)):
        sched.submit(make_request(1), 0.0)
        with pytest.raises(ValueError, match="already in the scheduler"):
            sched.submit(make_request(1), 0.0)


def test_simulation_records_identical() -> None:
    from miniserve.engine.simulator import Simulator

    config = SchedulerConfig(
        total_blocks=24, block_size=16, max_active_seqs=3, max_batch_tokens=48, max_queue=8
    )
    requests = [
        make_request(
            i, prompt_len=8 + 13 * (i % 5), max_tokens=4 + 3 * (i % 4), arrival_time=i * 0.01
        )
        for i in range(40)
    ]
    ref = Simulator(config).run(requests, cancel_at={5: 0.05, 9: 0.1})
    rust = Simulator(config, scheduler_factory=RustScheduler).run(
        requests, cancel_at={5: 0.05, 9: 0.1}
    )
    assert ref == rust
    assert ref.steps > 0


async def test_engine_service_runs_on_rust_scheduler() -> None:
    from miniserve.backends.base import SamplingParams, StopConfig
    from miniserve.backends.simulated_backend import SimulatedBackend
    from miniserve.engine.service import EngineService

    config = SchedulerConfig(total_blocks=32, max_active_seqs=3, max_queue=8)
    service = EngineService(SimulatedBackend(), config, scheduler_factory=RustScheduler)
    await service.start()
    try:
        subs = [
            await service.submit([1, 2, 3, 4], StopConfig(max_tokens=6), SamplingParams())
            for _ in range(5)
        ]
        for sub in subs:
            events = [e async for e in service.events(sub)]
            assert events[-1].final is not None
    finally:
        await service.stop()
    assert service.status()["completed"] == 5
    service.check_invariants()
    assert service.status()["blocks_used"] == 0

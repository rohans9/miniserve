from typing import Any

import pytest

from miniserve.backends.base import DecodeOutput, PrefillOutput
from miniserve.engine import IllegalTransitionError, RequestState
from miniserve.sched_ref import Scheduler, SchedulerConfig
from tests.unit.helpers import make_request

S = RequestState


def small_config(**overrides: Any) -> SchedulerConfig:
    values: dict[str, Any] = {
        "total_blocks": 8,
        "block_size": 16,
        "max_active_seqs": 2,
        "max_batch_tokens": 64,
        "max_queue": 4,
        "max_bypass": 2,
    }
    return SchedulerConfig(**{**values, **overrides})


def finish_prefill(sched: Scheduler, seq_id: int, tokens: int, now: float = 1.0) -> None:
    sched.update([PrefillOutput(seq_id, tokens, True)], [], now)


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_active_seqs": 0},
        {"max_bypass": -1},
        {"max_batch_tokens": 2, "max_active_seqs": 2},
    ],
)
def test_invalid_config_rejected(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        small_config(**overrides)


def test_admission_reserves_prompt_plus_max_tokens() -> None:
    sched = Scheduler(small_config())
    sched.submit(make_request(1, prompt_len=20, max_tokens=13), 0.0)  # 33 tokens -> 3 blocks
    plan = sched.plan(0.0)
    assert plan.admitted == (1,)
    assert len(sched.blocks.block_table(1)) == 3


def test_max_active_seqs_limits_admission() -> None:
    sched = Scheduler(small_config(max_active_seqs=2))
    for i in range(4):
        sched.submit(make_request(i, 4, 4), 0.0)
    assert sched.plan(0.0).admitted == (0, 1)
    assert sched.stats().queued == 2


def test_request_that_can_never_fit_is_rejected() -> None:
    sched = Scheduler(small_config(total_blocks=2))
    assert sched.submit(make_request(1, 40, 10), 0.0) is S.REJECTED  # needs 4 blocks
    (seq,) = sched.drain_finished()
    assert seq.state is S.REJECTED
    assert not sched.has_work


def test_full_queue_rejects() -> None:
    sched = Scheduler(small_config(max_queue=2))
    states = [sched.submit(make_request(i), 0.0) for i in range(3)]
    assert states == [S.QUEUED, S.QUEUED, S.REJECTED]
    assert sched.stats().rejected == 1


def test_duplicate_request_id_raises() -> None:
    sched = Scheduler(small_config())
    sched.submit(make_request(1), 0.0)
    with pytest.raises(ValueError):
        sched.submit(make_request(1), 0.0)


def test_memory_blocks_admission_until_blocks_free() -> None:
    sched = Scheduler(small_config(total_blocks=4, max_bypass=0))
    sched.submit(make_request(1, 40, 20), 0.0)  # 60 tokens -> 4 blocks
    sched.submit(make_request(2, 4, 4), 0.0)
    assert sched.plan(0.0).admitted == (1,)
    assert sched.plan(0.0).admitted == ()
    sched.cancel(1, 1.0)
    assert sched.plan(1.0).admitted == (2,)


def test_bypass_is_bounded() -> None:
    # Head needs the whole pool and is blocked by a running request; small ones may pass it twice.
    sched = Scheduler(small_config(total_blocks=4, max_active_seqs=4, max_bypass=2))
    sched.submit(make_request(0, 4, 4), 0.0)  # 1 block, admitted first
    assert sched.plan(0.0).admitted == (0,)
    sched.submit(make_request(1, 40, 24), 0.0)  # 4 blocks, cannot fit while 0 runs
    for i in (2, 3, 4):
        sched.submit(make_request(i, 4, 4), 0.0)
    admitted = sched.plan(0.0).admitted
    assert admitted == (2, 3)  # request 4 must wait: request 1 hit its bypass limit
    assert sched.get(1).bypassed == 2


def test_strict_fifo_when_bypass_is_zero() -> None:
    sched = Scheduler(small_config(total_blocks=4, max_active_seqs=4, max_bypass=0))
    sched.submit(make_request(0, 4, 4), 0.0)
    sched.plan(0.0)
    sched.submit(make_request(1, 40, 24), 0.0)
    sched.submit(make_request(2, 4, 4), 0.0)
    assert sched.plan(0.0).admitted == ()


def test_plan_spends_token_budget_on_decode_first() -> None:
    sched = Scheduler(small_config(max_batch_tokens=10, max_active_seqs=3))
    sched.submit(make_request(1, 4, 4), 0.0)
    sched.plan(0.0)
    finish_prefill(sched, 1, 4)
    sched.submit(make_request(2, 30, 4), 1.0)
    plan = sched.plan(1.0)
    assert plan.decode == (1,)
    assert [(w.seq_id, w.tokens) for w in plan.prefill] == [(2, 9)]
    assert len(plan.decode) + plan.prefill_tokens <= 10


def test_lifecycle_through_update() -> None:
    sched = Scheduler(small_config())
    sched.submit(make_request(1, 20, 2), 0.0)
    plan = sched.plan(0.0)
    assert [(w.seq_id, w.tokens) for w in plan.prefill] == [(1, 20)]
    assert sched.get(1).state is S.PREFILLING
    finish_prefill(sched, 1, 20)
    assert sched.get(1).state is S.RUNNING
    assert sched.plan(1.0).decode == (1,)
    sched.update([], [DecodeOutput(1, 7, False)], 2.0)
    assert sched.get(1).first_token_time == 2.0
    sched.update([], [DecodeOutput(1, 8, True, "length")], 3.0)
    (seq,) = sched.drain_finished()
    assert (seq.state, seq.output_tokens, seq.finish_reason) == (S.COMPLETED, [7, 8], "length")
    assert sched.take_released() == [1]
    assert sched.blocks.used_blocks == 0
    assert not sched.has_work


def test_cancel_while_queued_needs_no_backend_release() -> None:
    sched = Scheduler(small_config(max_active_seqs=1))
    sched.submit(make_request(1), 0.0)
    sched.submit(make_request(2), 0.0)
    sched.plan(0.0)
    assert sched.cancel(2, 1.0)
    assert sched.take_released() == []
    assert sched.stats().queued == 0


@pytest.mark.parametrize("stage", ["admitted", "prefilling", "running"])
def test_cancel_releases_blocks_in_every_active_state(stage: str) -> None:
    sched = Scheduler(small_config(max_batch_tokens=3, max_active_seqs=2))
    sched.submit(make_request(1, 8, 4), 0.0)
    sched.submit(make_request(2, 8, 4), 0.0)
    sched.plan(0.0)  # request 1 takes the whole prefill budget, request 2 stays ADMITTED
    target = {"admitted": 2, "prefilling": 1, "running": 1}[stage]
    if stage == "running":
        finish_prefill(sched, 1, 8)
    assert (
        sched.get(target).state
        is {
            "admitted": S.ADMITTED,
            "prefilling": S.PREFILLING,
            "running": S.RUNNING,
        }[stage]
    )
    assert sched.cancel(target, 2.0)
    assert sched.take_released() == [target]
    assert not sched.blocks.has_sequence(target)
    sched.blocks.check_invariants()


def test_cancel_unknown_or_finished_is_a_noop() -> None:
    sched = Scheduler(small_config())
    assert not sched.cancel(42, 0.0)
    sched.submit(make_request(1), 0.0)
    assert sched.cancel(1, 0.0)
    assert not sched.cancel(1, 0.0)


def test_fail_active_sequence_but_not_queued_one() -> None:
    sched = Scheduler(small_config(max_active_seqs=1))
    sched.submit(make_request(1), 0.0)
    sched.submit(make_request(2), 0.0)
    sched.plan(0.0)
    assert sched.fail(1, 1.0)
    assert sched.stats().failed == 1
    with pytest.raises(IllegalTransitionError):
        sched.fail(2, 1.0)  # QUEUED -> FAILED is not a legal transition
    assert sched.stats().queued == 1


def test_update_ignores_unknown_sequences() -> None:
    sched = Scheduler(small_config())
    sched.update([PrefillOutput(9, 1, True)], [DecodeOutput(9, 1, True, "length")], 0.0)
    assert sched.stats().completed == 0


def test_static_batching_admits_only_when_idle() -> None:
    sched = Scheduler(SchedulerConfig(max_active_seqs=2, static_batching=True))
    sched.submit(make_request(1, prompt_len=4, max_tokens=2), 0.0)
    plan = sched.plan(0.0)
    assert plan.admitted == (1,)
    sched.submit(make_request(2, prompt_len=4, max_tokens=2), 0.0)
    assert sched.plan(0.0).admitted == ()  # request 1 is still active, so 2 must wait
    sched.cancel(1, 1.0)
    assert sched.plan(1.0).admitted == (2,)

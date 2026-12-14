import random
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from miniserve.backends import SimulatedBackend
from miniserve.backends.cost_model import CostModel
from miniserve.engine import Request, RequestState
from miniserve.engine.simulator import Simulator
from miniserve.sched_ref import SchedulerConfig
from miniserve.sched_ref.protocol import SchedulerLike
from tests.unit.helpers import make_request

S = RequestState
TERMINAL = {S.COMPLETED, S.REJECTED, S.CANCELLED, S.FAILED}


def config(**overrides: Any) -> SchedulerConfig:
    values: dict[str, Any] = {
        "total_blocks": 32,
        "block_size": 16,
        "max_active_seqs": 4,
        "max_batch_tokens": 64,
        "max_queue": 8,
        "max_bypass": 3,
    }
    return SchedulerConfig(**{**values, **overrides})


def check_invariants(scheduler: SchedulerLike, backend: SimulatedBackend) -> None:
    scheduler.blocks.check_invariants()
    stats = scheduler.stats()
    assert stats.active <= scheduler.config.max_active_seqs
    assert stats.free_blocks + stats.used_blocks == scheduler.config.total_blocks
    assert backend.cache_bytes() >= 0


def test_cost_model_formula() -> None:
    cost = CostModel(fixed=1.0, per_decode_seq=0.5, per_prefill_token=0.01)
    assert cost.step_time(decode_batch=4, prefill_tokens=100) == 4.0


def test_single_request_runs_to_completion() -> None:
    sim = Simulator(config(), on_step=check_invariants)
    result = sim.run([make_request(1, prompt_len=40, max_tokens=5)])
    (rec,) = result.records
    assert rec.state is S.COMPLETED
    assert rec.output_tokens == 5
    assert rec.finish_reason == "length"
    assert rec.arrival_time <= rec.admitted_time <= rec.first_token_time <= rec.finish_time  # type: ignore[operator]
    assert sim.scheduler.blocks.used_blocks == 0


def test_idle_gap_between_arrivals_advances_the_clock() -> None:
    sim = Simulator(config())
    result = sim.run([make_request(1, arrival_time=0.0), make_request(2, arrival_time=50.0)])
    second = next(r for r in result.records if r.request_id == 2)
    assert second.admitted_time == 50.0
    assert result.end_time > 50.0


def test_overload_rejects_but_finishes_the_rest() -> None:
    reqs = [make_request(i, 16, 8) for i in range(20)]
    result = Simulator(config(max_queue=4), on_step=check_invariants).run(reqs)
    states = [r.state for r in result.records]
    assert len(states) == 20
    assert states.count(S.REJECTED) > 0
    assert states.count(S.COMPLETED) + states.count(S.REJECTED) == 20


def test_cancellation_mid_flight_frees_everything() -> None:
    sim = Simulator(config(), on_step=check_invariants)
    reqs = [make_request(i, 16, 200) for i in range(3)]
    result = sim.run(reqs, cancel_at={1: 0.05})
    by_id = {r.request_id: r for r in result.records}
    assert by_id[1].state is S.CANCELLED
    assert by_id[0].state is S.COMPLETED
    assert sim.scheduler.blocks.used_blocks == 0


def test_large_run_with_many_cancellations_leaks_nothing() -> None:
    rng = random.Random(3)
    reqs = [
        make_request(i, rng.randint(8, 64), rng.randint(8, 48), arrival_time=i * 0.01)
        for i in range(1000)
    ]
    cancel_at = {
        r.request_id: r.arrival_time + rng.uniform(0, 0.2) for r in reqs if rng.random() < 0.1
    }
    sim = Simulator(config(total_blocks=64, max_queue=1000), on_step=check_invariants)
    result = sim.run(reqs, cancel_at=cancel_at)
    assert len(result.records) == 1000
    assert all(r.state in TERMINAL for r in result.records)
    assert any(r.state is S.CANCELLED for r in result.records)
    assert sim.scheduler.blocks.used_blocks == 0
    assert sim.scheduler.stats().active == 0


def requests_strategy() -> st.SearchStrategy[list[Request]]:
    # Mix big and small requests arriving together so big ones block on memory and get bypassed.
    small = st.tuples(st.integers(1, 16), st.integers(1, 8))
    big = st.tuples(st.integers(100, 300), st.integers(20, 60))
    one = st.tuples(st.floats(0, 0.05), st.one_of(small, small, big))
    return st.lists(one, min_size=1, max_size=25).map(
        lambda rows: [
            make_request(i, prompt_len=p, max_tokens=m, arrival_time=t)
            for i, (t, (p, m)) in enumerate(rows)
        ]
    )


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    reqs=requests_strategy(),
    max_active=st.integers(1, 6),
    max_bypass=st.integers(0, 4),
    total_blocks=st.integers(20, 40),
)
def test_random_traces_keep_invariants_and_bounds(
    reqs: list[Request], max_active: int, max_bypass: int, total_blocks: int
) -> None:
    cfg = config(
        max_active_seqs=max_active,
        max_bypass=max_bypass,
        total_blocks=total_blocks,
        max_batch_tokens=max_active + 16,
    )
    sim = Simulator(cfg, on_step=check_invariants)
    result = sim.run(reqs)

    assert len(result.records) == len(reqs)
    assert all(r.state in TERMINAL for r in result.records)
    assert sim.scheduler.blocks.used_blocks == 0  # no leaks
    assert sim.scheduler.blocks.free_blocks == total_blocks
    assert result.peak_used_blocks <= total_blocks

    # Starvation bound: at most `max_bypass` later arrivals are admitted before a request.
    order = {r.request_id: (r.arrival_time, r.request_id) for r in reqs}
    admitted = [r for r in result.records if r.admitted_time is not None]
    for rec in admitted:
        overtakers = [
            o
            for o in admitted
            if order[o.request_id] > order[rec.request_id] and o.admitted_time < rec.admitted_time  # type: ignore[operator]
        ]
        assert len(overtakers) <= max_bypass


@settings(max_examples=25, deadline=None)
@given(reqs=requests_strategy())
def test_same_trace_gives_identical_results(reqs: list[Request]) -> None:
    first = Simulator(config()).run(reqs)
    second = Simulator(config()).run(reqs)
    assert first == second

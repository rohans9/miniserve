import itertools

import pytest

from miniserve.engine import IllegalTransitionError, RequestState, RequestStateMachine
from miniserve.engine.states import LEGAL_TRANSITIONS, TERMINAL_STATES

S = RequestState
HAPPY = [S.ADMITTED, S.PREFILLING, S.RUNNING, S.COMPLETED]


def test_happy_path() -> None:
    sm = RequestStateMachine()
    for target in HAPPY:
        sm.transition(target)
    assert sm.state is S.COMPLETED
    assert sm.is_terminal
    assert sm.history == [S.QUEUED, *HAPPY]


@pytest.mark.parametrize("terminal", [S.REJECTED, S.CANCELLED])
def test_queued_exits(terminal: RequestState) -> None:
    sm = RequestStateMachine()
    sm.transition(terminal)
    assert sm.is_terminal


@pytest.mark.parametrize("stop_at", [S.ADMITTED, S.PREFILLING, S.RUNNING])
@pytest.mark.parametrize("terminal", [S.CANCELLED, S.FAILED])
def test_cancel_or_fail_while_active(stop_at: RequestState, terminal: RequestState) -> None:
    sm = RequestStateMachine()
    for target in HAPPY[: HAPPY.index(stop_at) + 1]:
        sm.transition(target)
    sm.transition(terminal)
    assert sm.state is terminal


@pytest.mark.parametrize(
    ("source", "target"),
    [(s, t) for s, t in itertools.product(S, S) if t not in LEGAL_TRANSITIONS[s]],
)
def test_every_illegal_transition_raises(source: RequestState, target: RequestState) -> None:
    sm = RequestStateMachine(source)
    assert not sm.can_transition(target)
    with pytest.raises(IllegalTransitionError):
        sm.transition(target)
    assert sm.state is source
    assert sm.history == [source]


def test_specific_illegal_cases() -> None:
    sm = RequestStateMachine()
    with pytest.raises(IllegalTransitionError):
        sm.transition(S.RUNNING)  # cannot skip admission/prefill
    with pytest.raises(IllegalTransitionError):
        sm.transition(S.QUEUED)  # no self-transition
    sm.transition(S.ADMITTED)
    with pytest.raises(IllegalTransitionError):
        sm.transition(S.REJECTED)  # rejection only happens before admission


def test_terminal_states_are_final() -> None:
    for t in TERMINAL_STATES:
        assert LEGAL_TRANSITIONS[t] == frozenset()

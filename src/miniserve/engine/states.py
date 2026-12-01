"""Request lifecycle state machine with explicit legal transitions."""

from __future__ import annotations

from enum import Enum


class RequestState(Enum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    PREFILLING = "prefilling"
    RUNNING = "running"
    COMPLETED = "completed"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    FAILED = "failed"


S = RequestState

TERMINAL_STATES: frozenset[RequestState] = frozenset(
    {S.COMPLETED, S.REJECTED, S.CANCELLED, S.FAILED}
)

LEGAL_TRANSITIONS: dict[RequestState, frozenset[RequestState]] = {
    S.QUEUED: frozenset({S.ADMITTED, S.REJECTED, S.CANCELLED}),
    S.ADMITTED: frozenset({S.PREFILLING, S.CANCELLED, S.FAILED}),
    S.PREFILLING: frozenset({S.RUNNING, S.CANCELLED, S.FAILED}),
    S.RUNNING: frozenset({S.COMPLETED, S.CANCELLED, S.FAILED}),
    S.COMPLETED: frozenset(),
    S.REJECTED: frozenset(),
    S.CANCELLED: frozenset(),
    S.FAILED: frozenset(),
}


class IllegalTransitionError(Exception):
    def __init__(self, source: RequestState, target: RequestState) -> None:
        super().__init__(f"illegal transition {source.name} -> {target.name}")
        self.source = source
        self.target = target


class RequestStateMachine:
    """Tracks one request's state; every change goes through `transition`."""

    def __init__(self, state: RequestState = S.QUEUED) -> None:
        self._state = state
        self.history: list[RequestState] = [state]

    @property
    def state(self) -> RequestState:
        return self._state

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    def can_transition(self, target: RequestState) -> bool:
        return target in LEGAL_TRANSITIONS[self._state]

    def transition(self, target: RequestState) -> RequestState:
        if not self.can_transition(target):
            raise IllegalTransitionError(self._state, target)
        self._state = target
        self.history.append(target)
        return target

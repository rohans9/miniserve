"""Request and per-request tracking types."""

from __future__ import annotations

from dataclasses import dataclass, field

from miniserve.backends.base import SamplingParams, StopConfig
from miniserve.engine.states import RequestState, RequestStateMachine


@dataclass(frozen=True)
class Request:
    request_id: int
    prompt_tokens: tuple[int, ...]
    arrival_time: float
    stop: StopConfig
    sampling: SamplingParams = field(default_factory=SamplingParams)

    def __post_init__(self) -> None:
        if not self.prompt_tokens:
            raise ValueError("prompt_tokens must not be empty")
        if self.stop.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.arrival_time < 0:
            raise ValueError("arrival_time must not be negative")

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    @property
    def max_tokens(self) -> int:
        return self.stop.max_tokens

    @property
    def reserved_tokens(self) -> int:
        """Tokens of KV cache reserved at admission: the prompt plus the full `max_tokens`."""
        return self.prompt_len + self.max_tokens


@dataclass
class Sequence:
    """A request together with its lifecycle state and progress."""

    request: Request
    machine: RequestStateMachine = field(default_factory=RequestStateMachine)
    prefilled: int = 0
    output_tokens: list[int] = field(default_factory=list)
    bypassed: int = 0
    admitted_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    finish_reason: str | None = None

    @property
    def seq_id(self) -> int:
        return self.request.request_id

    @property
    def state(self) -> RequestState:
        return self.machine.state

    @property
    def remaining_prompt(self) -> int:
        return self.request.prompt_len - self.prefilled

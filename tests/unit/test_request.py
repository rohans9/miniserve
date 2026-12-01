import pytest

from miniserve.backends.base import StopConfig
from miniserve.engine import BoundedQueue, Request, RequestState, Sequence
from tests.unit.helpers import make_request


def test_request_reservation_covers_prompt_and_max_tokens() -> None:
    assert make_request(1, prompt_len=10, max_tokens=5).reserved_tokens == 15


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt_tokens": ()},
        {"stop": StopConfig(max_tokens=0)},
        {"arrival_time": -1.0},
    ],
)
def test_invalid_requests_rejected(kwargs: dict[str, object]) -> None:
    base: dict[str, object] = {
        "request_id": 1,
        "prompt_tokens": (1,),
        "arrival_time": 0.0,
        "stop": StopConfig(max_tokens=1),
    }
    with pytest.raises(ValueError):
        Request(**{**base, **kwargs})  # type: ignore[arg-type]


def test_sequence_tracks_prompt_progress() -> None:
    seq = Sequence(make_request(1, prompt_len=10))
    assert seq.state is RequestState.QUEUED
    seq.prefilled = 4
    assert seq.remaining_prompt == 6


def test_bounded_queue_is_fifo_and_bounded() -> None:
    q: BoundedQueue[int] = BoundedQueue(2)
    assert q.push(1) and q.push(2)
    assert not q.push(3)
    assert list(q) == [1, 2]
    q.remove(1)
    assert q.push(3)
    assert list(q) == [2, 3]
    with pytest.raises(ValueError):
        q.remove(99)


def test_bounded_queue_needs_positive_capacity() -> None:
    with pytest.raises(ValueError):
        BoundedQueue(0)

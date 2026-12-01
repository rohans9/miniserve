from miniserve.backends.base import StopConfig
from miniserve.engine.request import Request


def make_request(
    request_id: int, prompt_len: int = 8, max_tokens: int = 8, arrival_time: float = 0.0
) -> Request:
    return Request(
        request_id=request_id,
        prompt_tokens=tuple(range(1, prompt_len + 1)),
        arrival_time=arrival_time,
        stop=StopConfig(max_tokens=max_tokens),
    )

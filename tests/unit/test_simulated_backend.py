import pytest

from miniserve.backends import (
    DecodeOutput,
    ModelBackend,
    SamplingParams,
    SimulatedBackend,
    StopConfig,
)


def run(b: ModelBackend, seq_id: int, n_prompt: int, max_tokens: int) -> list[int]:
    b.add_sequence(seq_id, [5] * n_prompt, SamplingParams(seed=1), StopConfig(max_tokens))
    while not b.prefill(seq_id, 4).done:
        pass
    out: list[int] = []
    while True:
        (o,) = b.decode([seq_id])
        out.append(o.token)
        if o.finished:
            assert o.finish_reason in ("stop", "length")
            return out


def test_chunked_prefill_and_length_stop() -> None:
    b = SimulatedBackend()
    assert len(run(b, 1, 10, 7)) == 7


def test_same_seed_same_output() -> None:
    assert run(SimulatedBackend(), 1, 3, 5) == run(SimulatedBackend(), 2, 3, 5)


def test_cache_add_remove() -> None:
    b = SimulatedBackend(kv_bytes_per_token=10)
    b.add_sequence(1, [1] * 8, SamplingParams(), StopConfig(4))
    b.prefill(1, 8)
    assert b.cache_bytes() == 80
    b.remove_sequence(1)
    assert b.cache_bytes() == 0
    with pytest.raises(KeyError):
        b.prefill(1, 1)


def test_decode_before_prefill_rejected() -> None:
    b = SimulatedBackend()
    b.add_sequence(1, [1] * 8, SamplingParams(), StopConfig(4))
    with pytest.raises(ValueError):
        b.decode([1])


def _decode_all(b: SimulatedBackend, stop: StopConfig) -> list[DecodeOutput]:
    b.add_sequence(1, [1], SamplingParams(seed=3), stop)
    b.prefill(1, 1)
    outs: list[DecodeOutput] = []
    while not outs or not outs[-1].finished:
        outs.extend(b.decode([1]))
    return outs


def test_max_tokens_boundary() -> None:
    outs = _decode_all(SimulatedBackend(), StopConfig(max_tokens=1))
    assert len(outs) == 1
    assert outs[0].finish_reason == "length"


def test_stop_token_wins_before_length() -> None:
    probe = _decode_all(SimulatedBackend(), StopConfig(max_tokens=3))
    stop_token = probe[1].token
    outs = _decode_all(
        SimulatedBackend(), StopConfig(max_tokens=50, stop_token_ids=frozenset({stop_token}))
    )
    assert outs[-1].finish_reason == "stop"
    assert len(outs) <= 2


def test_stop_string() -> None:
    b = SimulatedBackend()
    probe = _decode_all(SimulatedBackend(), StopConfig(max_tokens=2))
    target = b.detokenize([probe[0].token])
    outs = _decode_all(b, StopConfig(max_tokens=50, stop_strings=(target,)))
    assert len(outs) == 1
    assert outs[0].finish_reason == "stop"


def test_duplicate_sequence_id_rejected() -> None:
    b = SimulatedBackend()
    b.add_sequence(1, [1], SamplingParams(), StopConfig(2))
    with pytest.raises(ValueError):
        b.add_sequence(1, [1], SamplingParams(), StopConfig(2))

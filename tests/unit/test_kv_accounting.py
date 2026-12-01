import pytest

from miniserve.backends.kv_accounting import KVShape, allocated_tokens

LLAMA_1B = KVShape(layers=16, kv_heads=8, head_dim=64)


def test_bytes_per_token_matches_formula() -> None:
    assert LLAMA_1B.bytes_per_token == 2 * 16 * 8 * 64 * 2 == 32_768


@pytest.mark.parametrize(
    ("tokens", "expected"), [(0, 0), (1, 256), (256, 256), (257, 512), (1000, 1024)]
)
def test_allocation_rounds_up_to_step(tokens: int, expected: int) -> None:
    assert allocated_tokens(tokens) == expected


def test_allocated_bytes_never_below_logical() -> None:
    assert all(LLAMA_1B.allocated_bytes(n) >= LLAMA_1B.logical_bytes(n) for n in range(0, 600, 37))


def test_from_model_args_derives_head_dim() -> None:
    class Args:
        num_hidden_layers = 16
        num_key_value_heads = 8
        head_dim = None
        hidden_size = 2048
        num_attention_heads = 32

    assert KVShape.from_model_args(Args()) == LLAMA_1B


def test_invalid_shape_rejected() -> None:
    with pytest.raises(ValueError):
        KVShape(0, 8, 64)
    with pytest.raises(ValueError):
        allocated_tokens(-1)

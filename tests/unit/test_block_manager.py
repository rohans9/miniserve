import pytest
from hypothesis import given
from hypothesis import strategies as st

from miniserve.sched_ref import BlockManager, BlockManagerError


def test_blocks_needed_rounds_up() -> None:
    bm = BlockManager(total_blocks=10, block_size=16)
    assert [bm.blocks_needed(n) for n in (1, 16, 17, 32, 33)] == [1, 1, 2, 2, 3]


def test_allocate_and_free() -> None:
    bm = BlockManager(4, 16)
    table = bm.allocate(1, 3)
    assert bm.block_table(1) == table
    assert (bm.free_blocks, bm.used_blocks) == (1, 3)
    assert bm.free(1) == 3
    assert (bm.free_blocks, bm.used_blocks) == (4, 0)
    bm.check_invariants()


def test_blocks_are_reused_after_free() -> None:
    bm = BlockManager(2, 16)
    bm.allocate(1, 2)
    bm.free(1)
    assert sorted(bm.allocate(2, 2)) == [0, 1]


def test_exhaustion_and_misuse_raise() -> None:
    bm = BlockManager(2, 16)
    bm.allocate(1, 2)
    with pytest.raises(BlockManagerError):
        bm.allocate(2, 1)
    with pytest.raises(BlockManagerError):
        bm.allocate(1, 1)
    with pytest.raises(BlockManagerError):
        bm.free(99)
    with pytest.raises(BlockManagerError):
        bm.block_table(99)
    assert bm.free_blocks == 0
    bm.check_invariants()


@given(
    st.lists(
        st.tuples(st.sampled_from(["alloc", "free"]), st.integers(0, 7), st.integers(1, 5)),
        max_size=60,
    )
)
def test_random_operations_keep_invariants(ops: list[tuple[str, int, int]]) -> None:
    bm = BlockManager(total_blocks=12, block_size=16)
    for op, seq_id, n in ops:
        if op == "alloc" and not bm.has_sequence(seq_id) and bm.can_allocate(n):
            bm.allocate(seq_id, n)
        elif op == "free" and bm.has_sequence(seq_id):
            bm.free(seq_id)
        assert bm.free_blocks + bm.used_blocks == bm.total_blocks
        bm.check_invariants()
    for seq_id in range(8):
        if bm.has_sequence(seq_id):
            bm.free(seq_id)
    assert bm.free_blocks == bm.total_blocks

"""KV block accounting (level 1): logical blocks and per-sequence block tables.

MLX still stores each sequence's KV cache contiguously; this only tracks how much of
the budget is spoken for, and drives admission.
"""

from __future__ import annotations

from collections import deque


class BlockManagerError(Exception):
    pass


class BlockManager:
    def __init__(self, total_blocks: int, block_size: int) -> None:
        if total_blocks < 1 or block_size < 1:
            raise ValueError("total_blocks and block_size must be at least 1")
        self._total = total_blocks
        self._block_size = block_size
        # FIFO reuse keeps block ids deterministic.
        self._free: deque[int] = deque(range(total_blocks))
        self._tables: dict[int, list[int]] = {}

    @property
    def total_blocks(self) -> int:
        return self._total

    @property
    def block_size(self) -> int:
        return self._block_size

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self._total - len(self._free)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self._block_size)

    def can_allocate(self, num_blocks: int) -> bool:
        return num_blocks <= len(self._free)

    def allocate(self, seq_id: int, num_blocks: int) -> tuple[int, ...]:
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        if seq_id in self._tables:
            raise BlockManagerError(f"sequence {seq_id} already has blocks")
        if not self.can_allocate(num_blocks):
            raise BlockManagerError(
                f"need {num_blocks} blocks for sequence {seq_id}, only {len(self._free)} free"
            )
        table = [self._free.popleft() for _ in range(num_blocks)]
        self._tables[seq_id] = table
        return tuple(table)

    def free(self, seq_id: int) -> int:
        """Return a sequence's blocks to the pool and report how many were freed."""
        table = self._tables.pop(seq_id, None)
        if table is None:
            raise BlockManagerError(f"sequence {seq_id} has no blocks")
        self._free.extend(table)
        return len(table)

    def block_table(self, seq_id: int) -> tuple[int, ...]:
        try:
            return tuple(self._tables[seq_id])
        except KeyError:
            raise BlockManagerError(f"sequence {seq_id} has no blocks") from None

    def has_sequence(self, seq_id: int) -> bool:
        return seq_id in self._tables

    def check_invariants(self) -> None:
        """Raise if `free + used != total`, or any block is lost, duplicated or out of range."""
        owned = [b for table in self._tables.values() for b in table]
        everything = owned + list(self._free)
        if len(everything) != self._total or set(everything) != set(range(self._total)):
            raise BlockManagerError("blocks are lost, duplicated or out of range")
        if len(owned) != self.used_blocks:
            raise BlockManagerError("used block count does not match the block tables")

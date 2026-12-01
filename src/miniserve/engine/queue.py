"""A bounded FIFO queue that supports removal from the middle (for cancellation)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator


class BoundedQueue[T]:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._capacity = capacity
        self._items: deque[T] = deque()

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def full(self) -> bool:
        return len(self._items) >= self._capacity

    def push(self, item: T) -> bool:
        """Append the item, or return False without changing the queue if it is full."""
        if self.full:
            return False
        self._items.append(item)
        return True

    def remove(self, item: T) -> None:
        self._items.remove(item)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[T]:
        return iter(self._items)

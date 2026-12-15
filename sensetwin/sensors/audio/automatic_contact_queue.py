"""Bounded sequential capture queue with blocking backpressure."""
from __future__ import annotations

from queue import Empty, Full, Queue


class BoundedRecordQueue:
    """A fixed-capacity handoff; producers block instead of accumulating."""

    def __init__(self, capacity: int = 128):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._queue = Queue(maxsize=capacity)

    def put(self, record, *, block=True, timeout=None) -> None:
        self._queue.put(record, block=block, timeout=timeout)

    def get(self, *, block=True, timeout=None):
        return self._queue.get(block=block, timeout=timeout)

    def try_put(self, record) -> bool:
        try:
            self._queue.put_nowait(record)
        except Full:
            return False
        return True

    def try_get(self):
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    @property
    def qsize(self) -> int:
        return self._queue.qsize()

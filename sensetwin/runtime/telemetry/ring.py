"""Fixed-capacity live record history with cumulative drop accounting."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from sensetwin.runtime.telemetry.records import Record, with_seq


@dataclass(frozen=True, slots=True)
class RingSnapshot:
    """An ordered copy of retained records and their sequence bounds."""

    records: tuple[Record, ...]
    first_seq: int | None
    last_seq: int | None
    next_seq: int
    dropped_count: int


class BoundedRing:
    """Keeps the newest records in O(1) append time and fixed storage."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("ring capacity must be positive")
        self.capacity = capacity
        self._records: deque[Record] = deque(maxlen=capacity)
        self._next_seq = 0
        self._dropped_count = 0

    @property
    def next_seq(self) -> int:
        """Sequence that the next appended record will receive."""
        return self._next_seq

    @property
    def dropped_count(self) -> int:
        """Cumulative records evicted by capacity pressure."""
        return self._dropped_count

    @property
    def first_seq(self) -> int | None:
        """Oldest retained sequence, or None for an empty ring."""
        return self._records[0].seq if self._records else None

    @property
    def last_seq(self) -> int | None:
        """Newest retained sequence, or None for an empty ring."""
        return self._records[-1].seq if self._records else None

    def append(self, record: Record) -> Record:
        """Stamps and appends one record, evicting the oldest if full."""
        was_full = len(self._records) == self.capacity
        stamped = with_seq(record, self._next_seq)
        self._next_seq += 1
        self._records.append(stamped)
        if was_full:
            self._dropped_count += 1
        return stamped

    def snapshot(self) -> RingSnapshot:
        """Copies retained records without changing ring state."""
        return RingSnapshot(
            records=tuple(self._records),
            first_seq=self.first_seq,
            last_seq=self.last_seq,
            next_seq=self._next_seq,
            dropped_count=self._dropped_count,
        )

    def clear(self) -> None:
        """Releases records while preserving sequence and drop counters."""
        self._records.clear()

    def __len__(self) -> int:
        return len(self._records)

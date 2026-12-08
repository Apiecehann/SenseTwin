"""Thread-safe monotonic ring buffer for multi-rate physical sensor synchronization."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TimedItem(Generic[T]):
    """Single sensor sample stamped with host `time.monotonic()` seconds."""

    timestamp_s: float
    value: T


class TimeBuffer(Generic[T]):
    """Bounded thread-safe monotonic timestamped ring buffer with nearest-neighbor lookup."""

    def __init__(self, maxlen: int = 300) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be positive; got {maxlen}")
        self._items: deque[TimedItem[T]] = deque(maxlen=int(maxlen))
        self._lock = threading.Lock()

    def append(self, timestamp_s: float, value: T) -> None:
        item = TimedItem(timestamp_s=float(timestamp_s), value=value)
        with self._lock:
            self._items.append(item)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def latest(self) -> TimedItem[T] | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def nearest(
        self,
        target_timestamp_s: float,
        *,
        max_dt_s: float | None = None,
    ) -> TimedItem[T] | None:
        target = float(target_timestamp_s)
        with self._lock:
            if not self._items:
                return None
            best = min(self._items, key=lambda item: abs(item.timestamp_s - target))
        if max_dt_s is not None and abs(best.timestamp_s - target) > float(max_dt_s):
            return None
        return best

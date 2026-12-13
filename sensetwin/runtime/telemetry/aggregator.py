"""Fixed-cardinality O(1) scalar aggregation for diagnostic summaries."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True, slots=True)
class ScalarAggregate:
    """Sufficient statistics for one named scalar series."""

    count: int = 0
    total: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf
    last: float = 0.0

    def update(self, value: float) -> "ScalarAggregate":
        """Consumes one finite value with constant additional storage."""
        return ScalarAggregate(
            count=self.count + 1,
            total=self.total + value,
            minimum=min(self.minimum, value),
            maximum=max(self.maximum, value),
            last=value,
        )

    def to_dict(self) -> dict[str, Any]:
        """Returns a detached summary representation."""
        return {
            "count": self.count,
            "total": self.total,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "last": self.last,
        }


class ScalarAggregator:
    """Aggregates a bounded set of named scalar series."""

    def __init__(self, max_series: int = 256) -> None:
        if max_series <= 0:
            raise ValueError("max_series must be positive")
        self.max_series = max_series
        self._series: dict[str, ScalarAggregate] = {}
        self.overflow_count = 0
        self.invalid_count = 0

    def update(self, name: str, value: float) -> bool:
        """Updates one series; rejects non-finite or excess cardinality."""
        if not math.isfinite(value):
            self.invalid_count += 1
            return False
        current = self._series.get(name)
        if current is None and len(self._series) >= self.max_series:
            self.overflow_count += 1
            return False
        previous = current or ScalarAggregate()
        self._series[name] = previous.update(value)
        return True

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Copies bounded aggregates for an explicit summary boundary."""
        return {name: value.to_dict() for name, value in self._series.items()}

"""Immutable point evidence and independent source lifecycle identity."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def array(self):
        """Return a read-only view without sharing mutable array metadata."""
        return np.frombuffer(self.data, self.dtype).reshape(self.shape)


@dataclass(frozen=True, slots=True)
class Lifecycle:
    world: int
    source_id: str
    segment_id: str
    start_s: float
    end_s: float
    occupied: bool
    power_w: float


@dataclass(frozen=True, slots=True)
class BoundPoint:
    ordinal: int
    world: int
    shapes: tuple[int, int]
    bodies: tuple[int, int]
    signed_work_j: tuple[float, float, float, float]
    owner: Lifecycle | None
    status: Literal["ignored", "context", "zero_power", "active",
                    "normal_only"]

    @property
    def participates(self):
        return self.status in ("active", "zero_power", "normal_only")

    @property
    def interaction(self):
        return self.world, tuple(sorted(self.shapes))


@dataclass(frozen=True, slots=True)
class Step:
    substep_index: int
    start_s: float
    end_s: float
    points: tuple[BoundPoint, ...]


@dataclass(frozen=True, slots=True)
class Binding:
    sample_index: int
    capture_sequence: int
    columns: tuple[Column, ...]
    clock: tuple[Step, ...]
    rows: tuple[Lifecycle, ...]

    def contact_points(self):
        """Reconstruct the original arrays indexed by point ordinal."""
        return {column.name: column.array() for column in self.columns}

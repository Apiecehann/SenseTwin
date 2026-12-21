"""Immutable point evidence and independent source lifecycle identity."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .constants import SR


def absolute_sample(time):
    """Resolve cumulative capture times on the session audio grid."""
    index = round(SR * time)
    if abs(time - index / SR) > 1e-10:
        raise ValueError("substep off absolute sample grid")
    return index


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
class PairClaim(Lifecycle):
    sample_time_s: float
    shape_pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class OriginalRow(PairClaim):
    shape0: int
    shape1: int
    port_a: str
    port_b: str
    member_a_poses_xyzw: tuple[float, ...]
    member_b_poses_xyzw: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class BoundPoint:
    ordinal: int
    world: int
    shapes: tuple[int, int]
    bodies: tuple[int, int]
    signed_work_j: tuple[float, float, float, float] | None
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
class CoupledSolve:
    """Producer verification of simultaneous rows for one interaction."""

    sample_index: int
    capture_sequence: int
    substep_index: int
    start_s: float
    end_s: float
    interaction: tuple[int, tuple[int, int]]
    points: tuple[BoundPoint, ...]
    solve_id: str


@dataclass(frozen=True, slots=True)
class Face:
    """Independent support geometry for an ordered planar manifold."""

    solve: CoupledSolve
    nominal_a_to_b: tuple[float, float, float]
    max_chord: float


@dataclass(frozen=True, slots=True)
class InputFault:
    """One invalid row indexed independently of measured ordinals."""

    ordinal: int
    reason: int
    interaction: tuple[int, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class SurfaceLoad:
    """Last measured wrench in the opening frame of the first surface."""

    point: BoundPoint
    sample_index: int
    end_s: float
    ports: tuple[str, str]
    anchors: tuple[tuple, tuple]
    normal: tuple
    force: tuple
    couple: tuple


@dataclass(frozen=True, slots=True)
class Prediction:
    """A prescribed drive for a prefix of this step, never a measurement."""

    source: SurfaceLoad
    stop_s: float
    position: tuple
    normal: tuple
    wrench: tuple


@dataclass(frozen=True, slots=True)
class Step:
    substep_index: int
    start_s: float
    end_s: float
    points: tuple[BoundPoint, ...]
    coupled_solves: tuple[CoupledSolve, ...] = ()
    faces: tuple[Face, ...] = ()
    faults: tuple[InputFault, ...] = ()
    predictions: tuple[Prediction, ...] = ()


@dataclass(frozen=True, slots=True)
class Binding:
    sample_index: int
    capture_sequence: int
    columns: tuple[Column, ...]
    clock: tuple[Step, ...]
    rows: tuple[Lifecycle, ...]
    original_rows: tuple[PairClaim, ...] = ()
    context: object | None = None

    def contact_points(self):
        """Reconstruct the original arrays indexed by point ordinal."""
        return {column.name: column.array() for column in self.columns}

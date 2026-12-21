"""Constitutive data and observations of a unilateral elastic contact."""

from dataclasses import dataclass

import numpy as np

from .micro_opening import _finite, _positive


@dataclass(frozen=True)
class Foundation:
    area_m2: float
    foundation_pa_m: float
    max_pressure_pa: float

    def __post_init__(self):
        _positive(self.area_m2, self.foundation_pa_m,
                  self.max_pressure_pa, self.stiffness)

    @property
    def stiffness(self):
        return self.area_m2 * self.foundation_pa_m


@dataclass(frozen=True)
class State:
    """Gap, elastic shear and equivalent travel of elastic rotations."""

    elastic_m: tuple
    stiffness: float
    shear: float = 0.
    preload_n: float = 0.
    sliding: bool = False


@dataclass(frozen=True)
class Mechanism:
    """Reciprocal [6, modes] pickups, per-sample SI law and motion."""

    event: tuple
    pickup: dict
    stiffness: object
    shear: object = 0.
    friction: object = 0.
    preload_n: object = 0.
    radius_m: float = 0.
    movement: object = None
    opening: State | None = None

    def __post_init__(self):
        _finite(self.radius_m)
        if self.radius_m < 0:
            raise ValueError("negative footprint radius")

    @property
    def scale(self):
        return np.repeat([1., self.radius_m], 3)

    def initial(self, row):
        state = self.opening
        if state is None:
            state = State((0.,) * 6, row[0], row[1], row[3])
        return (*state.elastic_m, state.stiffness, state.shear,
                state.preload_n, state.sliding)


@dataclass(frozen=True)
class Trace:
    """Wrench and increments in N, Nm, m and rad in local port axes."""

    closing: State
    wrench: np.ndarray
    displacement: np.ndarray
    elastic_m: np.ndarray
    motion_j: np.ndarray
    parameter_j: np.ndarray
    dissipation_j: np.ndarray
    stored_j: np.ndarray
    divisions: np.ndarray
    peak_depth_m: np.ndarray
    baseline_j: np.ndarray
    sliding: np.ndarray

    @classmethod
    def unpack(cls, link, control, data):
        scale = link.scale
        k, kt, _, preload = control[-1, :4]
        state = State(tuple(data[-1, :6]), k, kt, preload,
                      bool(data[-1, 25]))
        dx = data[:, 12:18] / np.where(scale, scale, 1.)
        return cls(state, data[:, 6:12] * scale, dx, data[:, :6],
                   *data[:, 18:].T)


@dataclass(frozen=True)
class History:
    terminal: np.ndarray
    gap_m: float
    force_n: np.ndarray
    depth_m: np.ndarray
    closing_work_j: float
    trace: Trace

    def storage_change(self, law):
        start, end = np.maximum(self.depth_m[[0, -1]], 0.)
        return .5 * law.stiffness * (end - start) * (end + start)

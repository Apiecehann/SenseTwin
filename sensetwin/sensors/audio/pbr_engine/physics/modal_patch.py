"""One compression-only patch coupled to a complete forced modal basis."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from .micro_opening import (
    Measurement, _finite, _force, _positive, fit_impulse,
)
from .modal_forced_coefficients import forced_coefficients
from .prefix_balance import Infeasible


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
class History:
    terminal: np.ndarray
    gap_m: float
    force_n: np.ndarray
    depth_m: np.ndarray
    closing_work_j: float

    def storage_change(self, law):
        start, end = np.maximum(self.depth_m[[0, -1]], 0.)
        return .5 * law.stiffness * (end - start) * (end + start)


def _trial(law, response, initial, gap, step, terminal):
    a, b, c, d, dq, dv, pickup, compliance = response
    q, v = initial
    gaps = np.linspace(gap, terminal, step.samples + 1)
    forces = np.empty(step.samples)
    depth = np.empty(step.samples + 1)
    depth[0] = -gap - pickup @ q
    for i, end in enumerate(gaps[1:]):
        free = a * q + b * v
        unloaded = -end - pickup @ free
        force = _force(depth[i], unloaded, compliance, law.stiffness)
        forces[i] = force
        v = c * q + d * v + dv * force
        q = free + dq * force
        depth[i + 1] = -end - pickup @ q
    work = -fsum(forces * np.diff(gaps))
    return History(np.array([q, v]), terminal, forces, depth, work)


def _response(modes, pickup, step):
    coeff = forced_coefficients(modes, 1 / step.dt_s)
    a, b, c, d, u, w = coeff.T[:6]
    acceleration = pickup / modes[:, 2]
    dq = u * acceleration
    compliance = pickup @ dq
    _positive(compliance)
    return a, b, c, d, dq, w * acceleration, pickup, compliance


def coupled(law: Foundation, modes, pickup, initial, gap_m,
            step: Measurement) -> History:
    """Use the same signed vector for force and opening displacement."""
    _finite(gap_m)
    response = _response(modes, pickup, step)

    def trial(gap):
        return _trial(law, response, initial, gap_m, step, gap)

    result = fit_impulse(step, trial, lambda h: h.force_n)
    pressure = max(0., result.depth_m.max()) * law.foundation_pa_m
    _finite(pressure, result.closing_work_j, *result.depth_m)
    if pressure > law.max_pressure_pa:
        raise Infeasible("Local pressure exceeds measured bound")
    return result

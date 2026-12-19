"""Project interval impulse evidence into disjoint work accounts."""
from dataclasses import dataclass
from math import isclose

import numpy as np


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def vector(value):
    v = np.asarray(value, dtype=float)
    require(v.shape == (3,) and np.isfinite(v).all(), "invalid vector")
    return v


@dataclass(frozen=True)
class Transfer:
    # Unique interval and contact identity within this recording.
    identity: str
    normal: tuple
    impulse_ns: tuple
    relative_velocity_m_s: tuple
    loss_j: float

    @classmethod
    def from_interval(cls, identity, normal, impulse_ns, loss_j, *,
                      before, after, boundary_before, boundary_after,
                      **measurements):
        """World-space contact point velocities bracketing transfer."""
        start = vector(before) - vector(boundary_before)
        end = vector(after) - vector(boundary_after)
        return cls(identity, normal, impulse_ns, tuple((start + end) / 2),
                   loss_j, **measurements)


@dataclass(frozen=True)
class Drive:
    process: str
    work_j: float
    speed_m_s: float
    radius_m: float


def _components(row):
    normal = vector(row.normal)
    require(isclose(np.linalg.norm(normal), 1.), "unit normal required")
    impulse = vector(row.impulse_ns)
    velocity = vector(row.relative_velocity_m_s)
    load = float(impulse @ normal)
    speed = float(velocity @ normal)
    require(load >= 0., "normal must point into moving material")
    slip = velocity - speed * normal
    shear = impulse - load * normal
    return (
        max(0., -load * speed), abs(speed),
        max(0., -float(shear @ slip)), float(np.linalg.norm(slip)),
    )


def _bounded(row, drives):
    work = sum(d.work_j for d in drives)
    require(np.isfinite(row.loss_j), "finite loss required")
    require(work <= row.loss_j or isclose(work, row.loss_j),
            "contact exceeds independent loss")
    return tuple(d for d in drives if d.work_j > 0.)


@dataclass(frozen=True)
class Wall(Transfer):
    def drives(self):
        impact, vn, shear, vt = _components(self)
        return _bounded(self, (
            Drive("wall", impact, vn, 0.),
            Drive("wall_flow", shear, vt, 0.),
        ))


@dataclass(frozen=True)
class Surface(Transfer):
    crossing_m3: float
    entrained_m3: float

    def drives(self):
        impact, vn, shear, vt = _components(self)
        require(0. < self.crossing_m3 < np.inf, "invalid crossing")
        ratio = self.entrained_m3 / self.crossing_m3
        require(0. <= ratio <= 1., "invalid entrainment")
        return _bounded(self, (
            Drive("splash", impact * (1. - ratio), vn, 0.),
            Drive("bubble", impact * ratio, vn, 0.),
            Drive("surface_flow", shear, vt, 0.),
        ))


def _grain(row, process):
    require(0. < row.radius_m < np.inf, "physical grain radius required")
    impact, vn, shear, vt = _components(row)
    return (
        Drive(process, impact, vn, row.radius_m),
        Drive("grain_slip", shear, vt, row.radius_m),
    )


@dataclass(frozen=True)
class Parcel(Transfer):
    # Both impulse and loss already cover the whole parcel.
    radius_m: float

    def drives(self):
        return _bounded(self, _grain(self, "grain"))


@dataclass(frozen=True)
class Bead(Parcel):
    rolling_impulse_nms: tuple
    omega_rad_s: tuple

    def drives(self):
        torque = vector(self.rolling_impulse_nms)
        spin = vector(self.omega_rad_s)
        normal = vector(self.normal)
        rolling = spin - (spin @ normal) * normal
        speed = self.radius_m * np.linalg.norm(rolling)
        work = max(0., -float(torque @ rolling))
        drive = Drive("rolling", work, speed, self.radius_m)
        return _bounded(self, (*_grain(self, "bead"), drive))

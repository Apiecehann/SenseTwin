"""Frozen posture midpoint solve with shared pair and drive accounts."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from ..core.point_binding import BoundPoint
from .exterior import require
from .exterior_fit import ExteriorState
from .mechanical_audit import MechanicalAudit
from .prefix_balance import Check, Infeasible, Work
from .robot_drive import reference, vector


def _funded(*terms):
    excess, tolerance = Check(terms, strict=False).evaluate()
    if not excess <= tolerance:
        raise Infeasible("unfunded motor vibration work")


@dataclass(frozen=True)
class Reaction:
    point: BoundPoint
    normal_ns: tuple[float, float, float]  # on body zero
    tangent_ns: tuple[float, float, float]
    other_j: Work  # other body and any other pair debits

    def project(self, model, dt):
        p = self.point
        require(p.world == model.world, "wrong world")
        require(p.participates, "inactive contact")
        hits = set(model.bodies).intersection(p.bodies)
        require(len(hits) == 1, "expected one external contact")
        body, = hits
        i = model.bodies.index(body)
        sign = 1 - 2 * p.bodies.index(body)
        impulse = vector((self.normal_ns, self.tangent_ns), (2, 3))
        vector(self.other_j, (2,))
        if p.status == "normal_only":
            require(not any(self.tangent_ns), "unexpected friction")
        result = np.zeros((2, len(model.bodies)))
        result[:, i] = sign * (impulse @ model.axes[i]) / dt
        return result


@dataclass(frozen=True)
class Posture:
    world: int
    serial: str
    bodies: tuple[int, ...]  # gripper, wrist, links, base
    pose_ref: str
    mount: str
    mechanics_ref: str
    axes: np.ndarray  # one unit displacement direction per body
    mass_kg: np.ndarray
    stiffness_n_m: np.ndarray  # distal to proximal, then base to ground
    damping_ns_m: np.ndarray  # intrinsic only
    trace: np.ndarray  # signed normal velocity map to exterior

    def validate(self, air):
        reference(self.serial)
        for name in (self.pose_ref, self.mount, self.mechanics_ref):
            reference(name)
        n = len(self.bodies)
        require(n >= 4 and len(set(self.bodies)) == n, "incomplete chain")
        axes = vector(self.axes, (n, 3))
        require(np.allclose(np.linalg.norm(axes, axis=1), 1,
                            atol=1e-9, rtol=0), "bad axes")
        require((vector(self.mass_kg, (n,)) > 0).all(), "missing mass")
        require((vector(self.stiffness_n_m, (n,)) > 0).all(), "bad joint")
        require((vector(self.damping_ns_m, (n,)) >= 0).all(), "bad loss")
        trace = vector(self.trace, (len(air.area_m2), n))
        require(trace.any(), "no radiating surface")
        return trace

    def operator(self, coefficient):
        n = len(self.bodies)
        incidence = np.eye(n) - np.eye(n, k=1)
        scalar = incidence.T @ np.diag(coefficient) @ incidence
        return scalar * (self.axes @ self.axes.T)


@dataclass(frozen=True)
class Interval:
    surface_m_s: np.ndarray
    body_m_s: np.ndarray
    pairs_j: dict
    drives_j: dict  # joint -> magnetic, switching, mesh, bearing
    loss_j: float
    radiated_j: float
    opening_j: float
    closing_j: float

    def audit(self):
        return MechanicalAudit(
            self.opening_j, self.closing_j,
            fsum(map(fsum, self.pairs_j.values())),
            fsum(map(fsum, self.drives_j.values())),
            self.loss_j, self.radiated_j, self.loss_j >= 0,
        )


def _drives(motors, model, dt, benchmark):
    result = {}
    for motor in motors:
        require(motor.sample.device.serial == model.serial, "wrong robot")
        key = motor.sample.device.joint
        require(key not in result, "duplicate motor")
        rows = motor.project(model.axes, model.mount, dt, benchmark)
        result[key] = rows, motor.available_j
    return result


def _contacts(contacts, model, dt):
    result = {}
    for contact in contacts:
        key = contact.point.interaction
        require(key not in result, "duplicate interaction")
        result[key] = contact.project(model, dt), contact
    return result


def _work(dx, contacts, drives):
    pairs = {}
    motors = {}
    for key, (rows, contact) in contacts.items():
        pairs[key] = Work(*(rows @ dx))
    for key, (rows, budget) in drives.items():
        motors[key] = tuple(rows @ dx)
        _funded(-budget, fsum(motors[key]))
    return pairs, motors


class Robot:
    """One structure owns one initially resting exterior realization."""

    def __init__(self, model: Posture, air: ExteriorState, *, benchmark=False):
        require(type(benchmark) is bool, "invalid benchmark flag")
        require(air.stored_j == air.radiated_j == 0, "used exterior")
        self.trace = model.validate(air)
        self.model = model
        self.air = air
        self.benchmark = benchmark
        self.mass = np.diag(model.mass_kg)
        self.k = model.operator(model.stiffness_n_m)
        self.c = model.operator(model.damping_ns_m)
        self.q = np.zeros(len(model.bodies))
        self.v = self.q.copy()

    @property
    def stored_j(self):
        twice = self.q @ self.k @ self.q + self.v @ self.mass @ self.v
        return twice / 2 + self.air.stored_j

    def _speed(self, dt, applied):
        bias, z = self.air.reaction(dt)
        inertia = 2 * self.mass / dt
        matrix = inertia + self.c + dt / 2 * self.k
        matrix += self.trace.T @ z @ self.trace
        rhs = inertia @ self.v - self.k @ self.q + applied
        return np.linalg.solve(matrix, rhs - self.trace.T @ bias)

    def advance(self, dt_s, contacts=(), motors=()):
        require(0 < dt_s < np.inf, "invalid interval")
        pairs = _contacts(contacts, self.model, dt_s)
        drives = _drives(motors, self.model, dt_s, self.benchmark)
        applied = np.zeros_like(self.v)
        for rows, _ in (*pairs.values(), *drives.values()):
            applied += rows.sum(axis=0)
        speed = self._speed(dt_s, applied)
        dx = speed * dt_s
        pair_j, active_j = _work(dx, pairs, drives)
        surface = self.trace @ speed
        stored = self.stored_j
        opening = self.air.radiated_j
        self.air.advance(surface, dt_s)
        self.q += dx
        self.v = 2 * speed - self.v
        return Interval(
            surface, speed, pair_j, active_j,
            dx @ self.c @ speed, self.air.radiated_j - opening,
            stored, self.stored_j,
        )

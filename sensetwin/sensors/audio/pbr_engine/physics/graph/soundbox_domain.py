"""Midpoint structural port coupled to one disposable shared air slab."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, splu

from ..shared_air import AirState, AirStep, SharedAir
from ..string_mesh import array, require
from .soundbox_air import couple
from .soundbox_structure import Structure, structure


@dataclass(frozen=True)
class BoxState:
    q: np.ndarray
    v: np.ndarray
    air: AirState


@dataclass(frozen=True)
class BoxStep:
    state: BoxState
    air_step: AirStep
    bridge_work_j: float
    loss_j: float
    residual_j: float


@dataclass(frozen=True)
class BoxTrial:
    domain: object
    start: BoxState
    dt: float
    axes: tuple
    velocity: np.ndarray
    response: np.ndarray

    @property
    def velocity_m_s(self):
        return self.domain.saddle @ self.velocity

    @property
    def mobility(self):
        return self.domain.saddle @ self.response

    def advance(self, world_force_n):
        force = array(world_force_n, (3,))
        v = self.velocity + self.response @ force
        j, b = self.domain.trace, self.domain.structure
        before = self.start
        h = self.dt
        wet = self.domain.air.step(before.air, h, j @ v, self.axes)
        after = BoxState(before.q + h*v, 2*v - before.v, wet.state)
        work = h * (force @ (self.domain.saddle @ v))
        loss = h * b.viscosity_s * (v @ (b.stiffness @ v))
        change = b.energy(after) - b.energy(before)
        exchange = wet.work_j - wet.motion_j
        residual = change + loss - work + exchange + wet.residual_j
        return BoxStep(after, wet, work, loss, residual)


def _solve(operator, rhs):
    v, info = gmres(operator, rhs, rtol=1e-11, atol=0., maxiter=4)
    require(info == 0, "air reaction did not converge")
    return v


@dataclass(frozen=True)
class BoxDomain:
    structure: Structure
    air: SharedAir
    trace: object
    saddle: np.ndarray
    saddle_m: np.ndarray

    def initial(self, field=None, time_s=0.):
        size = self.saddle.shape[1]
        state = self.air.initial(field, time_s)
        return BoxState(np.zeros(size), np.zeros(size), state)

    def trial(self, state, dt, end_axes=None):
        """Use matrix-free pressure differences for the air reaction."""
        j, b = self.trace, self.structure
        resting = np.zeros(self.air.size)
        base = self.air.step(state.air, dt, resting, end_axes)
        h = dt/2
        lhs = b.mass + (h*(h+b.viscosity_s))*b.stiffness
        inverse = splu(lhs.tocsc()).solve
        rhs = b.mass @ state.v - h*(b.stiffness @ state.q)
        rhs += h*(j.T @ base.force_n)

        def action(v):
            wet = self.air.step(state.air, dt, j @ v, end_axes)
            load = j.T @ (wet.force_n - base.force_n)
            return v - inverse(h*load)

        operator = LinearOperator(lhs.shape, matvec=action, dtype=float)
        velocity = _solve(operator, inverse(rhs))
        dry = inverse(h*self.saddle.T)
        response = np.stack([_solve(operator, col) for col in dry.T], axis=1)
        return BoxTrial(self, state, dt, base.state.axes, velocity, response)


def installed(box, body, axes, base, rotation, radiating):
    base, rotation = array(base, (3,)), array(rotation, (3,))
    require(rotation[2] == 1, "expected upright panels")
    require(np.all(abs(rotation) == 1), "expected axis-aligned body")
    air, trace = couple(box, body, axes, base, rotation, radiating)
    point = base + rotation * box.saddle
    point[2] += box.depth + box.top/2
    return BoxDomain(body, air, trace, rotation[:, None]*body.saddle, point)


def _change(old, new):
    delta = np.linalg.norm(old-new, axis=1)
    scale = np.linalg.norm(new, axis=1)
    return np.max(delta/scale)


def _probes(box, cells, reference_hz, rates):
    body = structure(box, cells, reference_hz)
    return body, np.stack([body.compliance(r) for r in (0., *rates)])


def refine(box, cells, limit, tolerance, rates, reference_hz):
    """Compare all three force columns for static and transient probes."""
    require(0 < tolerance < 1, "invalid compliance tolerance")
    require(len(rates) and np.min(rates) > 0, "positive rates required")
    require(2 <= cells <= limit, "invalid refinement range")
    _, previous = _probes(box, cells, reference_hz, rates)
    history = []
    while cells*2 <= limit:
        cells *= 2
        body, values = _probes(box, cells, reference_hz, rates)
        change = _change(previous, values)
        history.append((cells, float(change)))
        if change <= tolerance:
            return body, tuple(history)
        previous = values
    raise ValueError(f"unresolved saddle compliance {history}")

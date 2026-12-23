"""Dry assembly and moving sheets in a single open acoustic field."""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from ...core.constants import AIR_IMPEDANCE as Z, C_AIR as C
from ..shared_air import _indices
from ..string_mesh import require


@dataclass(frozen=True)
class Sheets:
    xyz: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    trace: np.ndarray
    imposed: np.ndarray


@dataclass(frozen=True)
class State:
    q: np.ndarray
    v: np.ndarray
    air: object


@dataclass(frozen=True)
class Exchange:
    state: State
    reaction_ns: np.ndarray
    motion_j: float
    slip_j: float
    solid_loss_j: float
    air_loss_j: float
    radiated_j: float
    residual_j: float


def _stencil(axes, xyz):
    ijk = [_indices(a, x) for a, x in zip(axes, xyz.T)]
    shape = tuple(2 * (len(a) - 1) for a in axes)
    for corner in np.ndindex(2, 2, 2):
        index = tuple(i + b for (i, _), b in zip(ijk, corner))
        weight = [abs(1 - b - t) for (_, t), b in zip(ijk, corner)]
        yield np.ravel_multi_index(index, shape), np.prod(weight, axis=0)


def _sampling(axes, sheets):
    ids, weights = zip(*_stencil(axes, sheets.xyz))
    counts = len(sheets.xyz)
    rows = np.tile(np.arange(counts), 8)
    idx, cols = np.unique(np.ravel(ids), return_inverse=True)
    dims = (counts, len(idx))
    sample = csr_matrix((np.ravel(weights), (rows, cols.ravel())), dims)
    shape = tuple(2 * (len(a) - 1) for a in axes)
    volume = np.ones(len(idx))
    for a, i in zip(axes, np.unravel_index(idx, shape)):
        volume *= np.diff(a)[i // 2] / 2
    return idx, sample, C / (Z * volume)


def _normals(sheets, sample):
    return tuple(sample.multiply(n[:, None]).tocsr()
                 for n in sheets.normals.T)


def _velocity(field, ids):
    if isinstance(field, np.ndarray):
        return field.reshape(-1, 4)[ids, 1:]
    return field.gather(ids)[:, 1:]


def _add(field, ids, delta):
    if not isinstance(field, np.ndarray):
        return field.add_velocity(ids, delta)
    updated = field.copy()
    updated.reshape(-1, 4)[ids, 1:] += delta
    updated.setflags(write=False)
    return updated


class _Fluid:
    def __init__(self, air, sheets):
        self.air = air
        self.ids, sample, self.inverse = _sampling(air.axes, sheets)
        self.rows = _normals(sheets, sample)
        block = _velocity(air.field, self.ids)
        self.speed = sum(r @ u for r, u in zip(self.rows, block.T)) / Z
        inverse = diags(self.inverse)
        self.mobility = sum(r @ inverse @ r.T for r in self.rows).toarray()

    def push(self, impulse):
        change = [Z * self.inverse * (row.T @ impulse) for row in self.rows]
        field = _add(self.air.field, self.ids, np.column_stack(change))
        return replace(self.air, field=field)


class Structure:
    """Evolve every independent coordinate in the component basis."""

    def __init__(self, reference, prescribed):
        require(not len(reference.constraints), "need independent rows")
        require(not reference.preload.any(), "unbalanced reference")
        self.mass = csr_matrix(reference.mass)
        self.k = csr_matrix(reference.stiffness)
        self.d = csr_matrix(reference.damping)
        self.free = diags(np.logical_not(prescribed).astype(float))
        self.fixed = diags(np.asarray(prescribed, float))
        self.factor = lru_cache(8)(self._factor)

    def _factor(self, h):
        lhs = self.mass + h * (self.d + h * self.k)
        lhs = self.free @ lhs @ self.free + self.fixed
        return splu(lhs.tocsc())

    def initial(self, domain):
        return State(np.zeros(self.k.shape[0]), np.zeros(self.k.shape[0]),
                     domain.initial())

    def energy(self, state):
        q, v = state.q, state.v
        return (q @ (self.k @ q) + v @ (self.mass @ v)) / 2


class Midpoint:
    """Eliminate linear air and solid reactions before contact iteration."""

    def __init__(self, solid, domain, state, sheets, dt, impedance):
        require(domain.size == 0, "sheet domain must have no other drives")
        require(np.all(sheets.areas > 0), "invalid surface quadrature")
        require(impedance > 0, "invalid interface impedance")
        self.state, self.solid, self.domain = state, solid, domain
        self.h = h = dt / 2
        self.first = domain.step(state.air, h, [])
        self.fluid = _Fluid(self.first.state, sheets)
        self.sheets = sheets
        self.resistance = 1 / (dt * impedance * sheets.areas)
        self.lhs = solid.factor(h)
        self.response = self.lhs.solve(solid.free @ sheets.trace.T) / 2
        mobility = sheets.trace @ self.response + self.fluid.mobility / 2
        self.factor = cho_factor(mobility + np.diag(self.resistance))
        self.rhs = solid.mass @ state.v - h * (solid.k @ state.q)

    def solve(self, contact_ns):
        rhs = self.rhs + contact_ns / 2
        free = self.lhs.solve(self.solid.free @ rhs)
        sheet = self.sheets
        relative = sheet.trace @ free + sheet.imposed - self.fluid.speed
        impulse = cho_solve(self.factor, relative)
        velocity = free - self.response @ impulse
        return velocity, impulse

    def finish(self, contact_ns):
        velocity, impulse = self.solve(contact_ns)
        old = self.state
        fluid = self.fluid.push(impulse)
        last = self.domain.step(fluid, self.h, [])
        state = State(old.q + 2 * self.h * velocity,
                      2 * velocity - old.v, last.state)
        solid = self.solid
        motion = self.sheets.imposed @ impulse
        slip = impulse @ (self.resistance * impulse)
        loss = 2 * self.h * velocity @ (solid.d @ velocity)
        air = self.first.dissipated_j + last.dissipated_j
        out = self.first.radiated_j + last.radiated_j
        change = solid.energy(state) - solid.energy(old)
        change += state.air.energy_j - old.air.energy_j
        balance = change + slip + loss + air + out
        balance -= motion + velocity @ contact_ns
        require(abs(balance) < 1e-9, f"coupled work residual {balance:g} J")
        return Exchange(state, -impulse, motion, slip, loss, air, out,
                        balance)

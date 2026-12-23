"""Trial evolution for a coherent, moving pressure and velocity field."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..core.constants import AIR_IMPEDANCE as Z, C_AIR as C
from .exterior import real_array, require
from .shared_air_flux import flux
from .shared_air_mesh import AirGrid, Wall, edges

if TYPE_CHECKING:
    from .shared_air_gpu import DeviceField


class AirCFL(ValueError):
    """The mesh needs a shorter step."""


@dataclass(frozen=True)
class AirState:
    axes: tuple
    field: "np.ndarray | DeviceField"
    time_s: float

    @property
    def energy_j(self):
        if not isinstance(self.field, np.ndarray):
            return self.field.energy_j
        weights = tuple(np.diff(a).repeat(2) / 2 for a in self.axes)
        norm = np.einsum("ijkd,ijkd,i,j,k->", self.field, self.field,
                         *weights, optimize=True)
        return norm / (2 * Z * C)


@dataclass(frozen=True)
class AirStep:
    state: AirState
    pressure_pa: np.ndarray
    force_n: np.ndarray
    port_work_j: np.ndarray
    port_motion_j: np.ndarray
    work_j: float
    radiated_j: float
    dissipated_j: float
    motion_j: float
    swept_j: float
    residual_j: float


class Propagation(Protocol):
    """No receiver is required to initialize or advance a trial."""

    def initial(self) -> AirState: ...

    def step(self, state, dt, speeds, end_axes=None) -> AirStep: ...

    def observe(self, state, xyz) -> tuple: ...


def _freeze(axes, field, time):
    require(np.isfinite(time), "invalid time")
    require(np.isfinite(field).all(), "field overflow")
    field.setflags(write=False)
    return AirState(axes, field, time)


def _mesh_velocity(start, end, dt):
    require(np.isfinite(dt) and dt > 0, "invalid step")
    speed = []
    for a, b in zip(start, end):
        require(a.shape == b.shape, "changing topology")
        w = (b - a) / dt
        require(np.max(abs(w)) < C, "supersonic mesh")
        speed.append(w)
    return tuple(speed)


def _check_cfl(start, end, mesh, dt):
    rate = 0.
    for a, b, w in zip(start, end, mesh):
        length = min(np.diff(a).min(), np.diff(b).min())
        rate += (C + abs(w).max()) / length
    if dt * rate > .5:
        raise AirCFL("refine time step to satisfy CFL")


def _sample(speeds, time, size):
    value = speeds(time) if callable(speeds) else speeds
    v = real_array(value)
    require(v.shape == (size,), "one relative speed per port")
    return v


def _rk4(state, dt, end, mesh, speeds, traces, size):
    require(isinstance(state.field, np.ndarray), "need CPU state")
    mid = tuple((a + b) / 2 for a, b in zip(state.axes, end))
    q, t = state.field, state.time_s
    first = _sample(speeds, t, size)
    half = _sample(speeds, t + dt / 2, size)
    last = _sample(speeds, t + dt, size)
    a = flux(state.axes, mesh, q, first, traces)
    b = flux(mid, mesh, q + a.derivative * (dt / 2), half, traces)
    c = flux(mid, mesh, q + b.derivative * (dt / 2), half, traces)
    d = flux(end, mesh, q + c.derivative * dt, last, traces)

    def average(key):
        x, y, z, w = (getattr(s, key) for s in (a, b, c, d))
        return (x + 2 * (y + z) + w) / 6

    after = _freeze(end, q + dt * average("derivative"), t + dt)
    return _result(state, after, dt, average("ports"), dt * average("ledger"))


def _result(state, after, dt, ports, ledger):
    load, area, work, motion = ports
    require(np.isfinite(ledger).all(), "invalid air work")
    change = after.energy_j - state.energy_j
    residual = change + ledger[1] + ledger[2] - ledger[0] - ledger[4]
    return AirStep(after, load / area, -load, work * dt, motion * dt,
                   *ledger, residual)


def _indices(axis, x):
    require(np.all((axis[0] <= x) & (x <= axis[-1])),
            "receiver outside air")
    cell = np.searchsorted(axis, x, side="right") - 1
    i = np.minimum(cell, len(axis) - 2)
    return i * 2, (x - axis[i]) / (axis[i + 1] - axis[i])


def _corners(ijk):
    for corner in np.ndindex(2, 2, 2):
        index = tuple(i + b for (i, _), b in zip(ijk, corner))
        weights = [abs(1 - b - t) for (_, t), b in zip(ijk, corner)]
        yield index, np.prod(weights, axis=0)[..., None]


def interpolate(state, xyz):
    """Use the higher-index trace at an interior cell interface."""
    x = real_array(xyz)
    require(x.shape[-1:] == (3,), "expected world positions")
    ijk = [_indices(a, x[..., k]) for k, a in enumerate(state.axes)]
    if not isinstance(state.field, np.ndarray):
        return state.field.interpolate(_corners(ijk))
    values = np.zeros((*x.shape[:-1], 4))
    for index, weight in _corners(ijk):
        values += state.field[index] * weight
    return values


class SharedAir:
    """A fixed topology with independent, disposable continuation states."""

    def __init__(self, grid: AirGrid, *, device="cpu"):
        self.grid = grid
        self.size, self.traces = grid.traces()
        self.shape = tuple(2 * (len(a) - 1) for a in grid.axes)
        self._advance = _rk4
        self._initial = _freeze
        if device != "cpu":
            from .shared_air_gpu import CudaAir
            backend = CudaAir(self, device)
            self._advance = backend.advance
            self._initial = backend.initial

    def initial(self, field=None, time_s=0.):
        """Initializer receives broadcast nodal xyz and returns p, Z u."""
        if field is None:
            q = np.zeros((*self.shape, 4))
        else:
            nodes = [a.repeat(2)[1:-1] for a in self.grid.axes]
            q = real_array(field(*np.meshgrid(*nodes, indexing="ij")))
        require(q.shape == (*self.shape, 4), "incorrect field dimensions")
        return self._initial(self.grid.axes, q, time_s)

    def quadrature(self, state):
        """Yield port ids, xyz, area, axis, sign per driven orientation."""
        for trace in self.traces:
            if len(trace.port):
                xyz, weights = trace.coordinates(state.axes)
                yield (trace.port.copy(), xyz, weights, trace.axis,
                       trace.side)

    def step(self, state, dt, speeds, end_axes=None):
        """Trial RK4 slab. A callable supplies relative speeds in m/s."""
        end = state.axes if end_axes is None else edges(end_axes)
        require(state.field.shape == (*self.shape, 4), "wrong mesh")
        mesh = _mesh_velocity(state.axes, end, dt)
        _check_cfl(state.axes, end, mesh, dt)
        for patch in self.grid.openings:
            require(mesh[patch.axis][patch.index] == 0,
                    "moving radiation plane")
        return self._advance(state, dt, end, mesh, speeds, self.traces,
                             self.size)

    def observe(self, state, xyz):
        """Instantaneous passive pressure (Pa) and velocity (m/s)."""
        q = interpolate(state, xyz)
        return q[..., 0], q[..., 1:] / Z

    def reaction(self, state, dt, trace, end_axes=None):
        """Signed mechanical force offset + matrix @ mean velocity."""
        j = real_array(trace)
        require(j.ndim == 2 and j.shape[0] == self.size, "invalid trace")
        resting = np.zeros(self.size)
        base = self.step(state, dt, resting, end_axes)
        offset = j.T @ base.force_n
        matrix = np.empty((len(offset), len(offset)))
        for index, speed in enumerate(j.T):
            r = self.step(state, dt, speed, end_axes)
            matrix[:, index] = j.T @ (r.force_n - base.force_n)
        return offset, matrix

    def directional(self, state, xyz, facing, omni):
        """First-order polar pattern. Facing points towards the source."""
        axis = real_array(facing)
        require(np.allclose(np.linalg.norm(axis, axis=-1), 1),
                "unit facing required")
        p, u = self.observe(state, xyz)
        return omni * p - (1 - omni) * Z * np.sum(axis * u, axis=-1)


__all__ = ["AirGrid", "AirState", "AirStep", "Propagation", "SharedAir",
           "Wall"]

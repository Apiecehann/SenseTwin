"""Independent time and space refinement of prescribed acoustic trials."""
from dataclasses import dataclass
from math import prod
from typing import Callable

import numpy as np

from .exterior import require
from .shared_air import AirCFL, AirState, SharedAir, interpolate


@dataclass(frozen=True)
class Accuracy:
    relative: float
    pressure_pa: float
    force_n: float
    energy_j: float
    max_cells: int
    max_steps: int

    def __post_init__(self):
        for value in vars(self).values():
            require(0 < value < np.inf, "positive finite limits required")


@dataclass(frozen=True)
class Trial:
    """Pure mesh, trajectory, initial data and drive suppliers."""

    grid: Callable
    speed: Callable
    duration_s: float
    axes: Callable | None = None
    field: Callable | None = None
    start_s: float = 0.


@dataclass(frozen=True)
class Estimate:
    level: int
    steps: int
    time: float
    space: float
    balance: float


@dataclass(frozen=True)
class VerifiedAir:
    domain: SharedAir
    state: AirState
    history: tuple
    ledger_j: np.ndarray


class AirFailure(RuntimeError):
    def __init__(self, trial, history, cause):
        self.history = tuple(history)
        self.interval = (trial.start_s, trial.start_s + trial.duration_s)
        super().__init__(f"air interval {self.interval}: {cause}, "
                         f"refinement {history}")


def _grid(trial, level, limits):
    grid = trial.grid(level)
    cells = prod(len(a) - 1 for a in grid.axes)
    require(cells <= limits.max_cells, "air mesh budget exhausted")
    return SharedAir(grid)


def _points(edges):
    delta = np.diff(edges)
    middle = (edges[:-1] + edges[1:]) / 2
    shift = delta / np.sqrt(12.)
    return np.column_stack((middle - shift, middle + shift)).ravel()


def _field_error(a, b, limits):
    if not isinstance(a.field, np.ndarray) and not isinstance(
            b.field, np.ndarray):
        return _device_error(a, b, limits)
    return _host_error(a, b, limits)


def _device_error(a, b, limits):
    nodes = None
    if a.field.shape != b.field.shape:
        nodes = _common_nodes(a, b)
    return a.field.error(b.field, nodes, a.axes, b.axes, limits)


def _common_nodes(a, b):
    for x, y in zip(a.axes, b.axes):
        require(np.isin(x, y).all(), "need nested spatial refinements")
    return [_points(axis) for axis in b.axes]


def _host_error(a, b, limits):
    if a.field.shape == b.field.shape:
        return _ratio(np.asarray(a.field), np.asarray(b.field),
                      limits, limits.pressure_pa)
    nodes = _common_nodes(a, b)
    xyz = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1)
    return _ratio(interpolate(a, xyz), interpolate(b, xyz),
                  limits, limits.pressure_pa)


def _peak(values):
    return np.max(np.abs(values), initial=0.)


def _ratio(a, b, limits, floor):
    scale = np.maximum(abs(a), abs(b))
    return _peak((a - b) / (floor + limits.relative * scale))


def _ledger(step):
    energy = [step.work_j, step.motion_j, step.radiated_j,
              step.swept_j, step.dissipated_j, abs(step.residual_j)]
    return np.concatenate((energy, step.port_work_j, step.port_motion_j))


@dataclass
class _Run:
    air: SharedAir
    state: AirState
    ledger: np.ndarray
    pressure: np.ndarray | None = None
    force: np.ndarray | None = None

    @classmethod
    def create(cls, air, trial):
        state = air.initial(trial.field, trial.start_s)
        return cls(air, state, np.zeros(6 + 2 * air.size))

    def advance(self, trial, level, dt, count):
        self.pressure, self.force = 0., 0.
        for _ in range(count):
            t = self.state.time_s + dt
            end = trial.axes(level, t) if trial.axes else None
            r = self.air.step(self.state, dt, trial.speed, end)
            self.state = r.state
            self.pressure += r.pressure_pa / count
            self.force += r.force_n / count
            self.ledger += _ledger(r)

    def compare(self, other, limits):
        return max(
            _field_error(self.state, other.state, limits),
            _ratio(self.pressure, other.pressure, limits,
                   limits.pressure_pa),
            _ratio(self.force, other.force, limits, limits.force_n),
            _ratio(self.ledger, other.ledger, limits, limits.energy_j),
        )


def _check(trial, level, steps, limits):
    a = _grid(trial, level, limits)
    b = _grid(trial, level + 1, limits)
    require(a.size == b.size, "port identity must survive refinement")
    require(a.shape != b.shape, "unchanged spatial discretization")
    low = _Run.create(a, trial)
    fast = _Run.create(a, trial)
    high = _Run.create(b, trial)
    dt = trial.duration_s / steps
    time = space = 0.
    initial = high.state.energy_j
    for _ in range(steps // 2):
        low.advance(trial, level, dt * 2, 1)
        fast.advance(trial, level, dt, 2)
        high.advance(trial, level + 1, dt, 2)
        time = max(time, low.compare(fast, limits))
        space = max(space, fast.compare(high, limits))
    magnitude = initial + _peak(high.ledger)
    scale = limits.energy_j + limits.relative * magnitude
    balance = (high.ledger[4] + high.ledger[5]) / scale
    return Estimate(level, steps, time, space, balance), high


def _attempt(trial, level, steps, limits):
    try:
        return _check(trial, level, steps, limits)
    except AirCFL:
        return Estimate(level, steps, np.inf, 0., 0.), None


def _refine(level, steps, error):
    if error.time > 1:
        return level, steps * 2
    return level + 1, steps


def _verify(trial, limits, steps, history):
    level = 0
    while steps <= limits.max_steps:
        error, run = _attempt(trial, level, steps, limits)
        history.append(error)
        if max(error.time, error.space, error.balance) <= 1:
            return VerifiedAir(run.air, run.state, tuple(history),
                               run.ledger)
        level, steps = _refine(level, steps, error)
    raise ValueError("air time budget exhausted")


def verify(trial, limits, initial_steps=2):
    """Replay from original data. All error ratios must be at most one."""
    require(0 < trial.duration_s < np.inf, "positive duration required")
    require(initial_steps > 0 and initial_steps % 2 == 0,
            "need even number of time steps")
    history = []
    try:
        return _verify(trial, limits, initial_steps, history)
    except (ValueError, FloatingPointError, MemoryError) as exc:
        raise AirFailure(trial, history, exc) from exc

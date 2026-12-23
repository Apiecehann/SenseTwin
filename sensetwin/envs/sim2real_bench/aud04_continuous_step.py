"""Private interval integration with reciprocal contact and air reactions."""

from dataclasses import dataclass

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.physics.graph.air_coupling import (
    Midpoint,
)
from sensetwin.sensors.audio.pbr_engine.physics.shared_air import (
    AirGrid, SharedAir, Wall,
)
from .aud04_continuous_contact import charts, measure
from .aud04_continuous_geometry import Motion
from .aud04_continuous_preload import settle
from .audio_publication import require


def domain(level, *, device="cpu"):
    extent = ((0., 1.), (-.5, .5), (-.2, .6))
    cells = (10, 10, 8)
    counts = tuple(n * 2**level for n in cells)
    axes = tuple(np.linspace(*span, n+1) for span, n in zip(extent, counts))
    walls = tuple(Wall(k, 0, 1) for k in range(3))
    walls += tuple(Wall(k, n, -1) for k, n in enumerate(counts))
    return SharedAir(AirGrid(axes, openings=walls), device=device)


@dataclass(frozen=True)
class State:
    solid: object
    fields: dict
    time: float


@dataclass(frozen=True)
class Step:
    state: State
    loads: dict
    exchange: object
    work: np.ndarray


def _contact(fields, motion, span, times, q, dq):
    impulse = np.zeros_like(q)
    updated, loads = {}, {}
    for pair, chart in fields.items():
        successor, load = chart.step(motion, span, times, q, dq)
        updated[pair] = successor
        loads[pair] = load
        impulse += chart.patch.project.T @ load.generalized_impulse
    return updated, loads, impulse


def _check(exchange, q, loads, contact_ns, dt):
    solid_work = contact_ns @ ((exchange.state.q - q) / dt)
    modal = sum(load.modal_j for load in loads.values())
    defect = solid_work - modal
    require(abs(defect) < 1e-10, f"contact projection {defect:g} J")
    imposed = sum(load.imposed_j for load in loads.values())
    heat = sum(load.heat_j for load in loads.values())
    stored = sum(load.closing_j - load.opening_j for load in loads.values())
    air = exchange
    return np.array([
        modal, imposed, heat, stored, air.motion_j, air.slip_j,
        air.solid_loss_j, air.air_loss_j, air.radiated_j, air.residual_j,
    ])


def _solve(mid, fields, motion, span, times):
    q = mid.state.q
    dt = mid.h * 2
    velocity, _ = mid.solve(np.zeros_like(q))
    for _ in range(12):
        data = _contact(fields, motion, span, times, q, velocity*dt)
        updated, loads, impulse = data
        next_v, _ = mid.solve(impulse)
        # Keep the projected end gap continuous for the next panel.
        if np.linalg.norm(next_v - velocity) < 1e-13:
            return updated, loads, impulse
        velocity = next_v
    raise ArithmeticError("contact iteration did not converge")


class Trial:
    """Immutable openings, with one independently disposable successor."""

    def __init__(self, model, level, state=None, *, device="cpu"):
        self.model = model
        self.level = level
        self.air = domain(level, device=device)
        self.state = state or State(model.solid.initial(self.air), {}, 0.)

    def open(self, part):
        old = self.state
        fields = charts(self.model, part, old.fields)
        self.motion = Motion(self.model, part)
        solid = old.solid
        if old.time == 0 and not old.fields:
            solid, fields = settle(self.model, solid, fields,
                                   self.motion, part)
        self.state = State(solid, fields, old.time)
        self.totals = {pair: np.zeros(6) for pair in fields}
        self.work = np.zeros(10)
        self.start = old.time
        self.part = part

    def step(self, span):
        old = self.state
        q = old.solid.q
        motion = self.motion
        end = self.start + span[1] * motion.dt
        dt = end - old.time
        sheets = motion.sheets(sum(span) / 2, q)
        impedance = 2**(self.level+1) * AIR_IMPEDANCE
        mid = Midpoint(self.model.solid, self.air, old.solid, sheets,
                       dt, impedance)
        data = _solve(mid, old.fields, motion, span, (old.time, end))
        updated, loads, impulse = data
        exchange = mid.finish(impulse)
        work = _check(exchange, q, loads, impulse, dt)
        for pair, load in loads.items():
            self.totals[pair] += load.integral[:6]
        self.work += work
        self.state = State(exchange.state, updated, end)
        return Step(self.state, loads, exchange, work)

    def verify(self):
        errors = {}
        for pair, integral in self.totals.items():
            target = measure(self.part, pair)
            errors[pair] = _error(target, integral)
        return errors


def _error(target, integral):
    linear = integral[:3] - target.linear
    angular = integral[3:6] + target.couple - target.angular
    return float(np.linalg.norm(linear)), float(np.linalg.norm(angular))

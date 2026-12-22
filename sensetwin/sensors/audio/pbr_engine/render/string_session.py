"""Transactional live and recorded string trajectories at audio rate."""

from copy import deepcopy
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from math import fsum

import numpy as np

from ..core.constants import SR
from ..physics.cavity_modes import CavityState
from ..physics.exterior_fit import ExteriorState
from ..physics.mechanical_audit import MechanicalAudit
from ..physics.string_bridge import Bridge, Interval, Load
from ..physics.string_mesh import array, require
from .exterior_field import ExteriorField
from . import native_string


@dataclass(frozen=True)
class Balance:
    mechanical_j: float
    cavity_j: tuple[float, ...]
    exterior_j: float
    radiated_j: float

    @property
    def stored_j(self):
        return fsum((self.mechanical_j, *self.cavity_j, self.exterior_j))


@dataclass(frozen=True)
class StringBlock:
    start_sample: int
    pressure_pa: np.ndarray  # sample by receiver
    intervals: Sequence[Interval]  # cavity work first, exterior last
    opening: Balance
    closing: Balance
    tension_n: np.ndarray  # final span forces

    @property
    def start_s(self):
        return self.start_sample / SR

    def audit(self):
        """Nut travel changes tension through signed actuator work."""
        steps = self.intervals
        if hasattr(steps, "totals"):
            return MechanicalAudit(
                self.opening.stored_j, self.closing.stored_j,
                *steps.totals[:3],
                self.closing.radiated_j - self.opening.radiated_j,
                bool(steps.totals[3] >= 0),
            )
        return MechanicalAudit(
            self.opening.stored_j, self.closing.stored_j,
            fsum(s.pick_work_j for s in steps),
            fsum(s.tuning_work_j for s in steps),
            fsum(s.damping_j + s.sliding_j for s in steps),
            self.closing.radiated_j - self.opening.radiated_j,
            all(min(s.damping_j, s.sliding_j) >= 0 for s in steps),
        )


@dataclass
class _State:
    inputs: tuple
    terminal: np.ndarray | None = None
    filters: np.ndarray | None = None
    sample: int = 0
    legacy_factor: bool = False
    legacy_group: bool = False

    @cached_property
    def field(self):
        data, paths = self.inputs[4], self.inputs[7]
        field = ExteriorField(data, paths)
        if self.filters is not None:
            field._paths = tuple(
                (i, 0, int(row[0]), row[1:])
                for i, row in enumerate(self.filters)
            )
        return field

    @cached_property
    def bridge(self):
        body, wires, pick, tip, data, sources, trace, _, loads = self.inputs
        outside = ExteriorState(data, sources)
        outside.reaction(1 / SR)
        radiation = Load(outside, trace)
        bridge = Bridge(body, wires, pick, tip, (*loads, radiation))
        if self.terminal is not None:
            self._publish(bridge)
        return bridge

    def _publish(self, bridge):
        if len(bridge.loads) == 2:
            native_string._commit(bridge, self.terminal)
            return
        outside = bridge.loads[-1].state
        parts = bridge.q, bridge.v, bridge.tip, outside._x, outside._v
        offset = 0
        for a in parts:
            a[:] = self.terminal[offset:offset+a.size].reshape(a.shape)
            offset += a.size
        outside.radiated_j = float(self.terminal[-1])

    def publish(self, terminal):
        self.terminal = terminal
        if "bridge" in vars(self):
            self._publish(self.bridge)

    def balance(self):
        *inside, outside = self.bridge.loads
        cavity = tuple(load.state.energy_j for load in inside)
        stored = outside.state.stored_j
        exported = outside.state.radiated_j
        energy = self.bridge.energy_j
        values = (energy, *cavity, stored, exported)
        require(np.isfinite(values).all(), "nonfinite energy")
        return Balance(energy, cavity, stored, exported)

    def step(self, nut, tip):
        interval = self.bridge.advance(1 / SR, nut, tip)
        trace = self.bridge.loads[-1].trace
        speed = trace @ interval.body_velocity
        pressure = self.field.advance(speed)
        self.sample += 1
        return pressure, interval

    def run(self, nuts, tips):
        opening = self.balance()
        start = self.sample
        result = native_string.run(self, nuts, tips)
        if result is None:
            result = self._reference(nuts, tips)
        pressure, steps = result
        return StringBlock(start, pressure, steps, opening,
                           self.balance(), self.bridge.tension_n)

    def _reference(self, nuts, tips):
        results = [self.step(nut, tip)
                   for nut, tip in zip(nuts, tips, strict=True)]
        pressure, steps = zip(*results)
        require(np.isfinite(pressure).all(), "nonfinite receiver field")
        return np.stack(pressure), steps


def _mechanical(body, strings, pick, tip):
    modes = np.size(body.omega)
    require(modes > 0, "missing body")
    for values in (body.omega, body.decay_per_s):
        require((array(values, (modes,)) >= 0).all(), "active body")
    for wire in strings:
        wire.check(modes)
    require(0 <= pick.string < len(strings), "unknown string")
    require(1 <= pick.node < strings[pick.string].spans, "invalid node")
    return array(tip, (3,))


def _exterior(data, paths, sources):
    count = len(data.area_m2)
    require(len(sources) == count, "loss provenance required")
    for source in sources:
        source.check()
    require((array(data.area_m2, (count,)) > 0).all(),
            "invalid port areas")
    distances = array(paths, (len(paths), count))
    require(distances.size and (distances > 0).all(), "invalid distance")
    n = len(data.hz)
    require(np.shape(data.force_impedance) == (n, count, count),
            "invalid load shape")
    require(np.shape(data.pressure_transfer) == (n, len(paths), count),
            "invalid transfer shape")
    return distances


def _initial(body, strings, pick, tip, data, sources, trace, paths, loads):
    require(all(isinstance(x.state, CavityState) for x in loads),
            "only cavity loads allowed alongside the exterior")
    unique = {id(load.state) for load in loads}
    require(len(unique) == len(loads), "duplicate acoustic state")
    sources = tuple(sources)
    paths = _exterior(data, paths, sources)
    tip = _mechanical(body, strings, pick, tip)
    shape = (len(data.area_m2), np.size(body.omega))
    outward = array(trace, shape)
    require(outward.any(), "missing exterior participation")
    inputs = body, strings, pick, tip, data, sources, outward, paths, loads
    return _State(deepcopy(inputs))


class StringSession:
    """Each endpoint pair controls one complete interval."""

    def __init__(self, body, strings, pick, tip_m, *, exterior, sources,
                 outward_trace, distances_m, cavities=()):
        strings = tuple(strings)
        initial = _initial(body, strings, pick, tip_m, exterior, sources,
                           outward_trace, distances_m, tuple(cavities))
        self.graph = None
        self._state = initial
        self._response = None

    def enable_response(self, policy="B", diagnostics=False):
        """Select the response solver at sample zero."""
        from .response_session import Response

        require(self.position == 0, "response requires sample zero")
        self._response = Response(self._state, policy, diagnostics)
        return self

    @property
    def position(self):
        return self._state.sample

    def checkpoint(self):
        """An independent resumable session including pending arrivals."""
        return deepcopy(self)

    def replay(self, start_sample, takeup_m, tips_m):
        """Render from this checkpoint without consuming it."""
        return self.checkpoint().render(start_sample, takeup_m, tips_m)

    def render(self, start_sample, takeup_m, tips_m):
        require(type(start_sample) is int and start_sample == self.position,
                "nonconsecutive string block")
        count = len(tips_m)
        require(count > 0, "empty trajectory")
        strings = len(self._state.inputs[1])
        nuts = array(takeup_m, (count, strings))
        tips = array(tips_m, (count, 3))
        if self._response is not None:
            return self._response.render(self._state, nuts, tips)
        trial = deepcopy(self._state)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            block = trial.run(nuts, tips)
        self._state = trial
        return block

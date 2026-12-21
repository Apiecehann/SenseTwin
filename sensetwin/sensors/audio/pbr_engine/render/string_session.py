"""Transactional live and recorded string trajectories at audio rate."""

from copy import deepcopy
from dataclasses import dataclass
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
    intervals: tuple[Interval, ...]  # cavity work first, exterior last
    opening: Balance
    closing: Balance
    tension_n: np.ndarray  # final span forces

    @property
    def start_s(self):
        return self.start_sample / SR

    def audit(self):
        """Nut travel changes tension through signed actuator work."""
        steps = self.intervals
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
    bridge: Bridge
    field: ExteriorField
    sample: int = 0
    legacy_factor: bool = False
    legacy_group: bool = False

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


def _initial(body, strings, pick, tip, data, sources, trace, paths, loads):
    require(all(isinstance(x.state, CavityState) for x in loads),
            "only cavity loads allowed alongside the exterior")
    field = ExteriorField(data, paths)
    outside = ExteriorState(data, sources)
    outside.reaction(1 / SR)
    shape = (len(data.area_m2), np.size(body.omega))
    outward = array(trace, shape)
    require(outward.any(), "missing exterior participation")
    radiation = Load(outside, outward)
    bridge = Bridge(body, strings, pick, tip, (*loads, radiation))
    return _State(bridge, field)


class StringSession:
    """Each endpoint pair controls one complete interval."""

    def __init__(self, body, strings, pick, tip_m, *, exterior, sources,
                 outward_trace, distances_m, cavities=()):
        initial = _initial(body, strings, pick, tip_m, exterior, sources,
                           outward_trace, distances_m, tuple(cavities))
        self.graph = None
        self._state = deepcopy(initial)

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
        strings = len(self._state.bridge.mesh.preload)
        nuts = array(takeup_m, (count, strings))
        tips = array(tips_m, (count, 3))
        trial = deepcopy(self._state)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            block = trial.run(nuts, tips)
        self._state = trial
        return block

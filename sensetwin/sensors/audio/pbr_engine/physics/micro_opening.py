"""Isolated CPU trial of one measured patch between two vibrating ports."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import NamedTuple

from ..core.numeric import numeric
from .prefix_balance import Infeasible


def _finite(*values):
    if not all(map(isfinite, values)):
        raise ValueError("Need finite patch evidence and state")


def _positive(*values):
    _finite(*values)
    if min(values) <= 0:
        raise ValueError("Need positive physical parameters")


@dataclass(frozen=True, slots=True)
class Port:
    mass_kg: float
    stiffness_n_m: float
    damping_ns_m: float

    def __post_init__(self):
        _positive(self.mass_kg, self.stiffness_n_m)
        _finite(self.damping_ns_m)
        if self.damping_ns_m < 0:
            raise ValueError("Active port")

    def energy(self, motion):
        q, v = motion
        return .5 * (self.mass_kg * v * v + self.stiffness_n_m * q * q)

    def response(self, motion, dt):
        """Affine midpoint speed versus force in local outward coordinates."""
        q, v = motion
        half = .5 * dt
        z = self.damping_ns_m + half * self.stiffness_n_m
        inv = 1 / (self.mass_kg + half * z)
        free = (self.mass_kg * v - half * self.stiffness_n_m * q) * inv
        return free, half * inv


class Motion(NamedTuple):
    outward_m: float
    speed_m_s: float


class State(NamedTuple):
    a: Motion
    b: Motion
    gap_m: float

    def depth(self):
        return -fsum((self.gap_m, self.a.outward_m, self.b.outward_m))


@dataclass(frozen=True, slots=True)
class Patch:
    a: Port
    b: Port
    area_m2: float
    foundation_pa_m: float
    max_pressure_pa: float

    def __post_init__(self):
        _positive(self.area_m2, self.foundation_pa_m,
                  self.max_pressure_pa, self.stiffness())

    def stiffness(self):
        return self.area_m2 * self.foundation_pa_m

    def energy(self, state):
        elastic = .5 * self.stiffness() * max(state.depth(), 0.) ** 2
        return elastic + self.a.energy(state.a) + self.b.energy(state.b)


@dataclass(frozen=True, slots=True)
class Measurement:
    samples: int
    dt_s: float
    impulse_ns: float
    end_gap_m: float
    gap_error_m: float

    def __post_init__(self):
        _positive(self.samples, self.dt_s)
        _finite(self.impulse_ns, self.end_gap_m, self.gap_error_m)
        if min(self.impulse_ns, self.gap_error_m) < 0:
            raise ValueError("Negative impulse or measurement error")
        if type(self.samples) is not int:
            raise ValueError("Need integer sample count")


class Sample(NamedTuple):
    state: State
    force_n: float
    loss_j: float
    work_j: float


def _port(port):
    return port.mass_kg, port.stiffness_n_m, port.damping_ns_m


def _sample(row):
    qa, va, qb, vb, gap, force, loss, work = map(float, row)
    state = State(Motion(qa, va), Motion(qb, vb), gap)
    return Sample(state, force, loss, work)


def _trial(patch, initial, step, terminal, *, target=-1.):
    params = (*_port(patch.a), *_port(patch.b), patch.stiffness(),
              step.dt_s, terminal, target, step.gap_error_m)
    state = (*initial.a, *initial.b, initial.gap_m)
    try:
        raw = numeric(751, params, state, 8 * step.samples)
    except (ValueError, RuntimeError) as exc:
        raise Infeasible("No resolved impulse bracket") from exc
    return tuple(map(_sample, raw.reshape(-1, 8)))


def refine(patch: Patch, initial: State,
           step: Measurement) -> tuple[Sample, ...]:
    """Return a replacement force history only after the full trial passes."""
    _finite(*initial.a, *initial.b, initial.gap_m)

    history = _trial(patch, initial, step, step.end_gap_m,
                     target=step.impulse_ns)
    peak = max(s.state.depth() for s in history)
    pressure = max(peak, initial.depth(), 0.) * patch.foundation_pa_m
    if pressure > patch.max_pressure_pa:
        raise Infeasible("Local pressure exceeds measured bound")
    return history

"""Isolated CPU trial of one measured patch between two vibrating ports."""

from dataclasses import dataclass
from math import fsum, isclose, isfinite, ulp
from typing import NamedTuple

from scipy.optimize import brentq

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


def _slope(a, b):
    """Divided difference of half the squared positive part."""
    low, high = sorted((a, b))
    if high <= 0:
        return 0.
    if low >= 0:
        return .5 * (low + high)
    return .5 * high * (high / (high - low))


def _force(a, free, compliance, k):
    # Endpoint depth = free - compliance * force. The elastic slope
    # increases with depth, so the implicit force has exactly one root.
    upper = k * _slope(a, free)
    if upper == 0:
        return 0.
    closed = upper / (1 + .5 * k * compliance)
    if min(a, free - compliance * closed) >= 0:
        return closed

    def residual(force):
        return force - k * _slope(a, free - compliance * force)

    return brentq(residual, 0., upper, xtol=ulp(0.))


def _advance(motion, speed, dt):
    q, v = motion
    return Motion(q + dt * speed, 2 * speed - v)


def _step(patch, state, end_gap, dt):
    va, ma = patch.a.response(state.a, dt)
    vb, mb = patch.b.response(state.b, dt)
    closing = state.gap_m - end_gap
    depth = state.depth()
    free = fsum((depth, closing, -dt * va, -dt * vb))
    force = _force(depth, free, dt * (ma + mb), patch.stiffness())
    va += ma * force
    vb += mb * force
    end = State(_advance(state.a, va, dt), _advance(state.b, vb, dt),
                end_gap)
    loss = patch.a.damping_ns_m * va ** 2 + patch.b.damping_ns_m * vb ** 2
    sample = Sample(end, force, dt * loss, force * closing)
    _finite(*end.a, *end.b, end_gap, *sample[1:])
    return sample


def _trial(patch, initial, step, terminal):
    state = initial
    result = []
    distance = terminal - initial.gap_m
    for i in range(1, step.samples + 1):
        gap = initial.gap_m + distance * (i / step.samples)
        gap = terminal if i == step.samples else gap
        sample = _step(patch, state, gap, step.dt_s)
        result.append(sample)
        state = sample.state
    return tuple(result)


def _impulse(history, dt):
    return dt * fsum(s.force_n for s in history)


def _matches(history, step):
    return isclose(_impulse(history, step.dt_s), step.impulse_ns,
                   rel_tol=1e-11)


def _fit(patch, initial, step):
    gap = step.end_gap_m
    nominal = _trial(patch, initial, step, gap)
    if _matches(nominal, step):
        return nominal
    if step.gap_error_m == 0:
        raise Infeasible("Measured gap conflicts with impulse")
    return _bracket(patch, initial, step)


def _bracket(patch, initial, step):
    def residual(terminal):
        history = _trial(patch, initial, step, terminal)
        return _impulse(history, step.dt_s) - step.impulse_ns

    gap, error = step.end_gap_m, step.gap_error_m
    try:
        terminal = brentq(residual, gap - error, gap + error,
                          xtol=ulp(0.))
    except (ValueError, RuntimeError) as exc:
        raise Infeasible("No resolved impulse bracket") from exc
    return _trial(patch, initial, step, terminal)


def refine(patch: Patch, initial: State,
           step: Measurement) -> tuple[Sample, ...]:
    """Return a replacement force history only after the full trial passes."""
    _finite(*initial.a, *initial.b, initial.gap_m)
    history = _fit(patch, initial, step)
    if not _matches(history, step):
        raise Infeasible("Unresolved impulse")
    peak = max(s.state.depth() for s in history)
    pressure = max(peak, initial.depth(), 0.) * patch.foundation_pa_m
    if pressure > patch.max_pressure_pa:
        raise Infeasible("Local pressure exceeds measured bound")
    return history

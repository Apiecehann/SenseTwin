"""Bounded CPU re-solve for a declared common point-load envelope."""

from dataclasses import dataclass
from math import copysign, fsum, hypot, isclose, isfinite, sqrt, ulp
from typing import Callable, NamedTuple, Protocol

import numpy as np

from ..core.constants import SR
from ..core.point_binding import Binding, absolute_sample
from .prefix_balance import (
    Bank, Contact, Infeasible, Interaction, Modal, State, Trial,
    advance, constraints,
)


@dataclass(frozen=True)
class Family:
    """The model permits every convex blend under fixed contact claims."""

    first: tuple[float, ...]
    second: tuple[float, ...]
    sample_rate: float
    contacts: tuple[tuple[Interaction, Contact], ...]


class Measurement(Protocol):
    banks: tuple[tuple[Bank, Modal], ...]
    terminal: dict[Bank, np.ndarray]


class Solution(NamedTuple):
    fraction: float
    state: State
    measurement: Measurement


def _profile(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not p.size:
        raise ValueError("expected nonempty envelope")
    _unit_mean(p)
    return p


def _unit_mean(p):
    if not np.all(np.isfinite(p) & (p >= 0)):
        raise ValueError("invalid envelope")
    if fsum(p) != p.size:
        raise ValueError("envelope changes impulse")


def _profiles(step, family):
    if not isinstance(family, Family):
        raise ValueError("expected a declared contact model")
    _duration(step, family.sample_rate, len(family.first))
    a, b = _profile(family.first), _profile(family.second)
    _compatible(a, b)
    return a, b


def _compatible(a, b):
    if not np.array_equal(a > 0, b > 0):
        raise ValueError("different load support")
    if not np.array_equal(a[[0, -1]], b[[0, -1]]):
        raise ValueError("different boundary loads")


def _duration(step, rate, size):
    if not isfinite(rate) or rate <= 0:
        raise ValueError("invalid sample rate")
    slack = ulp(step.start_s) + ulp(step.end_s)
    if isclose(step.end_s - step.start_s, size / rate,
               abs_tol=slack, rel_tol=2 * ulp(1.)):
        return
    _rebased_duration(step, rate, size)


def _rebased_duration(step, rate, size):
    if rate != SR:
        raise ValueError("wrong envelope duration")
    if absolute_sample(step.end_s) - absolute_sample(step.start_s) != size:
        raise ValueError("wrong envelope duration")


def _wrench(data, i):
    if i < 0:
        raise ValueError("invalid point ordinal")
    force = data["force_on_body0_world_n"][i]
    couple = data["torque_on_body0_contact_nm"][i]
    rows = np.asarray([force, couple], dtype=float)
    if rows.shape != (2, 3) or not np.isfinite(rows).all():
        raise ValueError("invalid point wrench")
    return rows.reshape(6, 1)


def compressive_load(force, normal):
    """Return the compressive magnitude and unit body-zero reaction axis."""
    length = hypot(*normal)
    if not 0 < length < np.inf:
        raise ValueError("invalid normal")
    load = -fsum(float(f) * float(n) for f, n in zip(force, normal))
    if not isfinite(load):
        raise ValueError("invalid measured normal impulse")
    return max(0., load / length), -np.asarray(normal, dtype=float) / length


def _load(data, point):
    wrench = _wrench(data, point.ordinal)
    if point.status != "normal_only":
        return wrench
    normal = data["normal_a_to_b"][point.ordinal]
    load, axis = compressive_load(wrench[:3, 0], normal)
    wrench[:3, 0] = axis * load
    wrench[3:] = 0.
    return wrench


def _loads(step, binding, duration):
    data = binding.contact_points()
    try:
        _measured_time(data["duration_s"][step.substep_index], duration)
        loads = {p.ordinal: _load(data, p) for p in step.points
                 if p.participates}
    except (KeyError, IndexError) as error:
        raise ValueError("missing measured wrench or duration") from error
    if not loads:
        raise ValueError("no current contact")
    return loads


def held_loads(step, binding, samples):
    """Keep measured wrench components constant over the entire span."""
    loads = _loads(step, binding, samples / SR)
    return {i: np.broadcast_to(w, (6, samples)) for i, w in loads.items()}


def _measured_time(measured, duration):
    if not isclose(measured, duration, rel_tol=2 * ulp(1.)):
        raise ValueError("inconsistent measured duration")


def _step(state, binding, index):
    if not 0 <= index < len(binding.clock):
        raise ValueError("unknown substep")
    step = binding.clock[index]
    if (step.start_s, step.substep_index) != (state.time_s, index):
        raise ValueError("discontinuous clock")
    return step


def solve(
    state: State, binding: Binding, index: int, family: Family,
    measure: Callable[[dict[int, np.ndarray]], Measurement],
) -> Solution:
    """Measure body-zero force and free couple rows with fixed linear ports.

    The pure evaluator must use the family sample rate and identical
    initial q,v for every call. Only the returned trajectory may commit.
    """
    step = _step(state, binding, index)
    first, second = _profiles(step, family)
    loads = _loads(step, binding, first.size / family.sample_rate)

    def evaluate(x):
        envelope = (1 - x) * first + x * second
        result = measure({i: load * envelope for i, load in loads.items()})
        if set(result.terminal) != set(dict(state.banks)):
            raise ValueError("missing terminal state")
        trial = Trial(index, step.end_s, result.banks, family.contacts)
        return trial, result

    if np.array_equal(first, second):
        trial, result = evaluate(0.)
        return Solution(0., advance(state, binding, trial), result)
    return _search(state, binding, evaluate)


def _search(state, binding, evaluate):
    samples = []
    for x in (0., .5, 1.):
        trial, result = evaluate(x)
        try:
            return Solution(x, advance(state, binding, trial), result)
        except Infeasible:
            samples.append(constraints(state, binding, trial)[1])
    return _retry(state, binding, evaluate, samples)


def _retry(state, binding, evaluate, samples):
    for x in _candidates(samples):
        trial, result = evaluate(x)
        try:
            return Solution(x, advance(state, binding, trial), result)
        except Infeasible:
            continue
    raise Infeasible("no verified admissible history")


def _candidates(samples):
    cuts = {0., .5, 1.}
    for key in samples[0]:
        cuts.update(_boundaries([s[key] for s in samples]))
    edges = sorted(cuts)
    for low, high in zip(edges, edges[1:]):
        yield (low + high) / 2
    yield from sorted(cuts - {0., .5, 1.})


def _boundaries(checks):
    fixed = tuple(fsum((*c.signed, -c.local_j)) for c in checks)
    rows = [check.positive for check in checks]
    terms = tuple(zip(*rows, strict=True))
    edges = {0., 1.}
    for values in terms:
        edges.update(_interior(values))
    yield from edges
    ordered = sorted(edges)
    for low, high in zip(ordered, ordered[1:]):
        values = _piece(fixed, terms, (low + high) / 2)
        yield from _interior(values)


def _interior(values):
    return (x for x in _cuts(values) if 0 < x < 1)


def _piece(fixed, terms, x):
    active = [row for row in terms if _positive(row, x)]
    return tuple(map(fsum, zip(fixed, *active)))


def _positive(values, x):
    a, b, c = _coefficients(values)
    return (a * x + b) * x + c > 0


def _coefficients(values):
    # Reconstruct a*x*x + b*x + c on the unit interval.
    scale = max(map(abs, values)) or 1.
    c, mid, end = (v / scale for v in values)
    a = 2 * fsum((end, c, -2 * mid))
    b = fsum((end, -c, -a))
    return a, b, c


def _cuts(values):
    a, b, c = _coefficients(values)
    if a:
        yield from _quadratic(a, b, c)
    elif b:
        yield -c / b


def _quadratic(a, b, c):
    # Include the extremum even if a double root rounds off the real axis.
    yield -.5 * b / a
    discriminant = b * b - 4 * a * c
    if discriminant > 0:
        q = -.5 * (b + copysign(sqrt(discriminant), b))
        yield q / a
        yield c / q

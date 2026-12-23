"""Elastic unilateral foundation with orthotropic elastic friction."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq

from ..linear_response import _snapshot, _vector
from .events import roots


@dataclass(frozen=True)
class Law:
    """Normal and shear stiffness per area (Pa/m), axial slip ratios."""

    normal: float
    shear: float
    friction: tuple[float, float]

    def __post_init__(self):
        ratios = _vector(self.friction, 2)
        object.__setattr__(self, "friction", tuple(ratios))
        if not np.all(ratios >= 0):
            raise ValueError("negative friction")
        k = _vector([self.normal, self.shear], 2)
        if min(k) <= 0:
            raise ValueError("nonpositive stiffness")

    def storage(self, stress):
        shear = np.dot(stress[:2], stress[:2])/self.shear
        return (shear + stress[2]**2/self.normal)/2


@dataclass(frozen=True, eq=False)
class Path:
    """World SI vectors, ascending coefficient rows on normalized time.

    position is the common application point. trace @ modal + imposed
    is A minus B relative displacement, normal component positive open.
    frame columns are transported tangent axes and normal in world space.
    """

    position: np.ndarray
    trace: np.ndarray
    modal: np.ndarray
    imposed: np.ndarray
    frame: np.ndarray

    def __post_init__(self):
        for key in vars(self):
            object.__setattr__(self, key, _snapshot(getattr(self, key)))
        self._validate()

    def _validate(self):
        n = self.trace.shape[1]
        if self.trace.shape != (3, n):
            raise ValueError("expected three velocity components")
        _rows(self.position, 3)
        _rows(self.modal, n)
        _rows(self.imposed, 3)
        _rotation(self.frame)

    @property
    def motion(self):
        p = self.modal @ self.trace.T
        size = max(len(p), len(self.imposed))
        q = np.zeros((size, 3))
        q[:len(p)] += p
        q[:len(self.imposed)] += self.imposed
        return tuple(map(Polynomial, (q @ self.frame).T))


def _rows(matrix, n):
    if matrix.shape != (len(matrix), n) or len(matrix) == 0:
        raise ValueError("expected nonempty polynomial matrix")


def _rotation(frame):
    if frame.shape != (3, 3) or np.linalg.det(frame) <= 0:
        raise ValueError("expected right-handed contact frame")
    if np.max(abs(frame.T @ frame - np.eye(3))) > 1.e-12:
        raise ValueError("nonorthogonal contact frame")


def _yield_time(diff, a, b):
    if diff(a) >= 0:
        return a
    return brentq(diff, a, b, xtol=1.e-16)


def _increment(a, b, free, cap):
    # Both distances to the two limits are monotone on this span.
    if abs(free(b)) <= max(0., cap(b)):
        return [(a, free, False)]
    sign = np.sign(free(b))
    start = _yield_time(sign*free-cap, a, b)
    return [(a, free, False), (start, sign*cap, True)]


def _slider(a, b, opening, displacement, cap, k):
    free = -k*displacement
    maxima = roots((free-cap).deriv().coef)
    minima = roots((free+cap).deriv().coef)
    turns = {x for x in (*maxima, *minima) if a < x < b}
    phases = {}
    for left, right in pairwise([a, *sorted(turns), b]):
        trial = free + (opening-free(left))
        steps = _increment(left, right, trial, cap)
        for start, stress, sliding in steps:
            phases[start] = (stress, sliding)
        opening = steps[-1][1](right)
    return phases


@dataclass(frozen=True)
class Span:
    a: float
    b: float
    traction: tuple
    sliding: tuple
    losses: Polynomial


def _piece(law, motion, normal, axes, left, right):
    phases = [axis[max(x for x in axis if x <= left)] for axis in axes]
    shear, flags = zip(*phases)
    heat = Polynomial([0.])
    for t, u, slide in zip(shear, motion[:2], flags):
        if slide:
            heat -= t*(u.deriv()+t.deriv()/law.shear)
    return Span(left, right, (*shear, normal), flags, heat)


def _loaded(law, motion, opening, a, b):
    normal = -motion[2]*law.normal
    axes = [
        _slider(a, b, prev, u, mu*normal, law.shear)
        for prev, u, mu in zip(opening[:2], motion[:2], law.friction)
    ]
    ends = sorted({b, *axes[0], *axes[1]})
    for left, right in pairwise(ends):
        yield _piece(law, motion, normal, axes, left, right)


def history(law, path, previous):
    """Return opening stress, loaded spans, closing stress and touches."""
    motion = path.motion
    gap = motion[2]
    pressure = law.normal*max(0., -gap(0.))
    opening = _start(previous, pressure)
    events = roots(gap.coef)
    chunks = []
    for a, b in pairwise([0., *events, 1.]):
        initial = opening if a == 0 else np.zeros(3)
        chunks.extend(_segment(law, motion, initial, a, b))
    return opening, chunks, _end(chunks, gap), _touches(gap, events)


def _touches(gap, events):
    if gap(1.) == 0. and np.any(gap.coef):
        return (*events, 1.)
    return events


def _segment(law, motion, initial, a, b):
    mid = (a+b)/2
    if not a < mid < b:
        raise ArithmeticError("unresolved contact interval")
    if motion[2](mid) < 0.:
        yield from _loaded(law, motion, initial, a, b)


def _start(previous, pressure):
    if previous is None:
        return np.array([0., 0., pressure])
    if not np.isclose(previous[2], pressure, rtol=1.e-10, atol=1.e-12):
        raise ArithmeticError("discontinuous normal history")
    return previous


def _end(chunks, gap):
    if gap(1.) >= 0:
        return np.zeros(3)
    return np.array([p(1.) for p in chunks[-1].traction])

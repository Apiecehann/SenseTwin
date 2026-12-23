"""Power conjugate force and motion at common Gaussian nodes."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import ceil

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial.polynomial import polyder, polyval

from ..linear_response import _snapshot
from .local import history


@dataclass(frozen=True, eq=False)
class Node:
    """Area integrated force at time_s, with time weight weight_s."""

    time_s: float
    weight_s: float
    force_n: np.ndarray
    moment_nm: np.ndarray
    generalized: np.ndarray
    modal_w: float
    imposed_w: float
    heat_w: float
    sliding: tuple

    def impulse(self):
        return self.weight_s*np.concatenate((
            self.force_n, self.moment_nm, self.generalized,
            [self.modal_w, self.imposed_w, self.heat_w],
        ))


@dataclass(frozen=True, eq=False)
class Cell:
    pair: object
    uv: tuple
    area: float
    opening_j: float
    closing_j: float
    stress_pa: np.ndarray
    touches_s: tuple
    nodes: tuple
    integral: np.ndarray
    estimate: np.ndarray


@dataclass(frozen=True)
class Panel:
    """Rectangle (u0,u1,v0,v1) in metres. sample(u,v) is replayable."""

    start: float
    end: float
    pair: object
    bounds: tuple
    sample: object

    @property
    def dt(self):
        return self.end-self.start

    def at(self, x):
        return self.start+x*self.dt

    def __post_init__(self):
        hash(self.pair)
        a, b, c, d = _snapshot(self.bounds)
        object.__setattr__(self, "bounds", (a, b, c, d))
        if not all((a < b, c < d, 0 < self.dt < np.inf)):
            raise ValueError("invalid panel extent")


@lru_cache(maxsize=32)
def _gauss(order):
    return leggauss(order)


def _nodes(path, span, panel, accuracy):
    # Products of tractions with positions, velocities or slip rates.
    degree = max(len(path.modal), len(path.imposed), len(path.position))
    xs, ws = _gauss(degree+accuracy.moment_order//2)
    count = ceil((span.b-span.a)*panel.dt/accuracy.max_step_s)
    if not 0 < count <= accuracy.capacity:
        raise ArithmeticError("unresolved force sampling")
    for a, b in pairwise(np.linspace(span.a, span.b, count+1)):
        yield from zip((a+b)/2+xs*(b-a)/2, ws*(b-a)/2)


def _node(span, path, panel, area, x, w):
    traction = np.array([p(x) for p in span.traction])
    force = area*(path.frame @ traction)
    moment = np.cross(polyval(x, path.position), force)
    generalized = path.trace.T @ force
    v = polyval(x, polyder(path.modal))/panel.dt
    drive = polyval(x, polyder(path.imposed))/panel.dt
    loss = area*span.losses(x)/panel.dt
    return Node(
        panel.at(x), panel.dt*w, _snapshot(force), _snapshot(moment),
        _snapshot(generalized), generalized @ v, force @ drive,
        max(0., loss), span.sliding,
    )


def _integrate(nodes, n, opening, closing, accuracy, panel):
    values = np.zeros((2+accuracy.moment_order, 9+n))
    for node in nodes:
        row = node.impulse()
        values[0] += row
        values[1] += abs(row)
        x = 2*(node.time_s-panel.start)/panel.dt-1
        basis = np.polynomial.legendre.legvander(x, accuracy.moment_order)
        values[2:] += np.outer(basis[0, 1:], row)
    energy = values[0, -3:].sum()+closing-opening
    if abs(energy) > accuracy.energy_j:
        raise ArithmeticError(f"unresolved local work {energy:g} J")
    estimate = np.append(values.ravel(), [opening, closing])
    return _snapshot(values[0]), _snapshot(estimate)


def evaluate(law, panel, uv, area, previous, accuracy):
    path = panel.sample(*uv)
    initial, spans, final, events = history(law, path, previous)
    nodes = tuple(
        _node(span, path, panel, area, x, w)
        for span in spans for x, w in _nodes(path, span, panel, accuracy)
    )
    before, after = area*law.storage(initial), area*law.storage(final)
    n = path.trace.shape[1]
    integral, estimate = _integrate(nodes, n, before, after, accuracy, panel)
    touches = tuple(map(panel.at, events))
    return Cell(
        panel.pair, uv, area, before, after, _snapshot(final),
        touches, nodes, integral, estimate,
    )

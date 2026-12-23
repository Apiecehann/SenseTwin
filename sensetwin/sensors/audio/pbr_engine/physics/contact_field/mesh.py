"""Integrate chart intersections, replaying material history on refinement."""

from dataclasses import dataclass
from itertools import chain, pairwise, product

import numpy as np

from .local import history
from .quadrature import evaluate


@dataclass(frozen=True)
class Accuracy:
    """Absolute tolerance applies componentwise to SI quadrature totals."""

    absolute: float = 1.e-7
    relative: float = 1.e-5
    energy_j: float = 1.e-9
    max_step_s: float = 1.
    depth: int = 10
    seed: int = 1
    capacity: int = 100000
    moment_order: int = 1

    def __post_init__(self):
        values = np.array(list(vars(self).values()))
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("invalid quadrature controls")


def _inside(panel, uv):
    u, v = uv
    a, b, c, d = panel.bounds
    return a <= u < b and c <= v < d


def _cuts(bounds, past, i, seed):
    lo, hi = bounds[i:i+2]
    edges = {e for p in past for e in p.bounds[i:i+2]}
    edges.update(np.linspace(lo, hi, seed+1))
    return pairwise(sorted(e for e in edges if lo <= e <= hi))


def _tiles(bounds, past=(), seed=2):
    u = _cuts(bounds, past, 0, seed)
    v = _cuts(bounds, past, 2, seed)
    for x, y in product(u, v):
        yield (*x, *y)


def _mid(bounds):
    a, b, c, d = bounds
    return (a+b)/2, (c+d)/2


def _gauss(bounds):
    a, b, c, d = bounds
    offset = np.array([-1., 1.]) / np.sqrt(3.)
    return product((a+b+(b-a)*offset)/2, (c+d+(d-c)*offset)/2)


def _area(bounds):
    a, b, c, d = bounds
    return (b-a)*(d-c)


def _previous(law, past, uv):
    state = None
    for panel in past:
        if _inside(panel, uv):
            state = history(law, panel.sample(*uv), state)[2]
        else:
            state = np.zeros(3)
    return state


def _retired(old, new, uv):
    return old.pair != new.pair or not _inside(new, uv)


def _require_open(stress):
    if np.any(stress):
        raise ArithmeticError("lost loaded pairing before unloading")


def _check_retired(law, past, panel, old_cells, seed):
    old = past[-1]
    for cell in old_cells:
        if _retired(old, panel, cell.uv):
            _require_open(cell.stress_pa)
    _check_edges(law, past, panel, seed)


def _check_edges(law, past, panel, seed):
    old = past[-1]
    for tile in _tiles(old.bounds, (*past, panel), seed):
        uv = _mid(tile)
        if _retired(old, panel, uv):
            _require_open(_previous(law, past, uv))


def _overlap(law, past, panel, cells, seed):
    if not past:
        return past
    _changed_chart(law, past, panel, cells, seed)
    return past if past[-1].pair == panel.pair else ()


def _changed_chart(law, past, panel, cells, seed):
    if (past[-1].bounds, past[-1].pair) != (panel.bounds, panel.pair):
        _check_retired(law, past, panel, cells, seed)


class Mesh:
    def __init__(self, law, accuracy):
        self.law = law
        self.accuracy = accuracy
        self.remaining = accuracy.capacity

    def _prior(self, past, uv):
        if self.new_pair:
            return np.zeros(3)
        previous = self.old.get(uv)
        if previous is None:
            previous = _previous(self.law, past, uv)
        return previous

    def _sample(self, past, panel, uv, area):
        previous = self._prior(past, uv)
        cell = evaluate(self.law, panel, uv, area, previous, self.accuracy)
        self.new[uv] = cell.stress_pa
        self.remaining -= len(cell.nodes)+1
        if self.remaining < 0:
            raise ArithmeticError("contact quadrature capacity exhausted")
        return cell

    def _evaluate(self, past, panel, tile):
        area = _area(tile)/4
        return [self._sample(past, panel, uv, area) for uv in _gauss(tile)]

    def _refine(self, past, panel, tile, coarse, depth):
        subtiles = tuple(_tiles(tile))
        fine = [self._evaluate(past, panel, sub) for sub in subtiles]
        estimate = sum(c.estimate for c in chain.from_iterable(fine))
        baseline = sum(c.estimate for c in coarse)
        acc = self.accuracy
        limit = acc.absolute*_area(tile)/_area(panel.bounds)
        limit += acc.relative*abs(estimate)
        if np.all(abs(estimate-baseline) <= limit):
            yield from chain.from_iterable(fine)
            return
        _depth(depth)
        for sub, cell in zip(subtiles, fine):
            yield from self._refine(past, panel, sub, cell, depth-1)

    def advance(self, past, panel, cells, memory):
        if past and past[-1].end != panel.start:
            raise ValueError("noncontiguous contact panels")
        seed = self.accuracy.seed
        old = _overlap(self.law, past, panel, cells, seed)
        self.old, self.new = memory, {}
        self.new_pair = bool(past) != bool(old)
        new = []
        for tile in _tiles(panel.bounds, old, seed):
            coarse = self._evaluate(old, panel, tile)
            depth = self.accuracy.depth
            new.extend(self._refine(old, panel, tile, coarse, depth))
        return (*old, panel), tuple(new), self.new


def _depth(depth):
    if depth <= 1:
        raise ArithmeticError("unresolved material quadrature")

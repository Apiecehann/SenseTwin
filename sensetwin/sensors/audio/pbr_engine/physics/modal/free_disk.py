"""Regular Kirchhoff disk modes with a moment- and shear-free edge."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np

from scipy.special import jv, iv, ive
from scipy.optimize import brentq

from .convergence import refine


def _basis(n, k):
    return np.array([jv(n, k), iv(n, k)])


def edge(order, k, poisson):
    """Moment and Kirchhoff shear of J and I at unit radius.

    The radial Laplacian eigenvalues are -k² and +k². Differentiate
    that Laplacian for transverse shear and add the twist derivative.
    """
    n = order
    value = _basis(n, k)
    j, i = _basis(n + 1, k)
    slope = n * value + k * np.array([-j, i])
    eigen = np.array([-k * k, k * k])
    moment = eigen * value - (1 - poisson) * (slope - n * n * value)
    shear = eigen * slope - (1 - poisson) * n * n * (slope - value)
    return moment, shear


@dataclass(frozen=True)
class Mode:
    k: float
    order: int
    sine: bool
    mixture: float
    scale: float

    def value(self, xy):
        x, y = np.asarray(xy).T[:2]
        ratio = np.hypot(x, y)
        if not np.all(ratio <= 1 + 1e-12):
            raise ValueError("free disk point outside radius")
        phase = self.order * np.arctan2(y, x)
        angular = np.sin(phase) if self.sine else np.cos(phase)
        z = self.k * ratio
        j, i = _basis(self.order, z)
        shape = j + self.mixture * i
        return self.scale * angular * shape


@lru_cache(maxsize=256)
def _grid(size):
    nodes, weights = np.polynomial.legendre.leggauss(size)
    return (nodes + 1) / 2, weights / 2


def _family(k, n, poisson):
    r, weight = _grid(int(np.ceil(k)) + 12)
    (a, b), _ = edge(n, k, poisson)
    mixture = -a / b
    j, i = _basis(n, k * r)
    radial = j + mixture * i
    mean_square = (2 if n == 0 else 1) * (weight @ (r * radial ** 2))
    scale = 1 / np.sqrt(mean_square)
    phases = (False, True) if n else (False,)
    return tuple(Mode(k, n, sine, mixture, scale) for sine in phases)


def valid_budget(count):
    return isinstance(count, Integral) and 2 <= count


def _check_parameters(poisson, count):
    if not valid_budget(count):
        raise ValueError("free disk needs at least two modes")
    if not 0 <= poisson <= 0.5:
        raise ValueError("unsupported free disk Poisson ratio")


def _zeros(n, limit, poisson):
    def determinant(k):
        (a, b), (c, d) = edge(n, k, poisson)
        return a * d - b * c

    grid = np.arange(max(.5, .5 * n), limit + .25, .25)
    signs = np.signbit(determinant(grid))
    for i in np.flatnonzero(np.diff(signs)):
        yield brentq(determinant, grid[i], grid[i + 1], xtol=1.e-14), n


@lru_cache(maxsize=64)
def free_modes(poisson, count):
    """Lowest complete angular families in ascending frequency order."""
    _check_parameters(poisson, count)
    limit = int(3 * np.sqrt(count)) + 6
    roots = sorted(root for n in range(limit + 4)
                   for root in _zeros(n, limit, poisson))
    modes = []
    for k, n in roots:
        family = _family(k, n, poisson)
        if len(modes) + len(family) > count:
            return tuple(modes)
        modes.extend(family)
    raise ValueError("free disk mode search incomplete")


def _average(modes, xy, sigma, count):
    r, weights = _grid(count)
    d = np.hypot(*xy)
    theta = np.arctan2(xy[1], xy[0])
    angular = r * d / sigma**2
    mass = r * weights * np.exp(-.5 * ((r - d) / sigma)**2)
    mass /= mass @ ive(0, angular)
    values = []
    for mode in modes:
        n = mode.order
        phase = np.sin if mode.sine else np.cos
        j, i = _basis(n, mode.k * r)
        ring = ive(n, angular) * (j + mode.mixture * i)
        values.append(mode.scale * phase(n * theta) * (mass @ ring))
    return np.array(values)


@lru_cache(maxsize=512)
def _cell(modes, xy, sigma):
    size = max(int(modes[-1].k) + 2, int(2 / sigma))
    coarse = _average(modes, xy, sigma, size)
    while size < 2048:
        size *= 2
        fine = _average(modes, xy, sigma, size)
        if np.allclose(coarse, fine, rtol=1.e-8, atol=1.e-10):
            return fine
        coarse = fine
    raise ArithmeticError("unresolved disk footprint quadrature")


def pickup(modes, position, radius, cell=None):
    xy = np.asarray(position[:2]) / radius
    if cell is None:
        return np.array([mode.value(xy) for mode in modes])
    if np.linalg.norm(xy) > 1 + 1.e-12:
        raise ValueError("free disk point outside radius")
    sigma = np.sqrt(np.prod(cell) / 12) / radius
    return _cell(modes, tuple(xy), sigma)


def basis(spec, poisson):
    if spec.max_modes is not None:
        return free_modes(poisson, spec.max_modes)

    def trial(count):
        modes = free_modes(poisson, count)
        points = [pickup(modes, p.position, spec.dims_m[0], p.cell_m)
                  for p in spec.ports if p.kind == "point"]
        traces = np.array(points).T if points else np.ones(len(modes))
        return modes, np.array([m.k**2 for m in modes]), traces

    return refine(trial, (2**level for level in range(3, 12)))

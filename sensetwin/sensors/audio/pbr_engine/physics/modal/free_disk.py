"""Regular Kirchhoff disk modes with a moment- and shear-free edge."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv, jv


def edge(order, k, poisson):
    """Moment and Kirchhoff shear of J and I at unit radius.

    The radial Laplacian eigenvalues are -k² and +k². Differentiate
    that Laplacian for transverse shear and add the twist derivative.
    """
    n = order
    value = np.array([jv(n, k), iv(n, k)])
    slope = n * value + k * np.array([-jv(n + 1, k), iv(n + 1, k)])
    eigen = np.array([-k * k, k * k])
    moment = eigen * value - (1 - poisson) * (slope - n * n * value)
    shear = eigen * slope - (1 - poisson) * n * n * (slope - value)
    return moment, shear


def _det(k, order, poisson):
    (a, b), (c, d) = edge(order, k, poisson)
    return a * d - b * c


def _roots(order, poisson, limit):
    # Exclude the rigid k=0 nullspace. Resolve each radial half-wave.
    grid = np.arange(0.5, limit + 0.25, 0.25)
    negative = _det(grid, order, poisson) < 0
    for i in np.flatnonzero(np.diff(negative)):
        yield brentq(_det, grid[i], grid[i + 1], args=(order, poisson))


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
        shape = jv(self.order, z) + self.mixture * iv(self.order, z)
        return self.scale * angular * shape


def _family(k, n, poisson, r, weight):
    (a, b), _ = edge(n, k, poisson)
    mixture = -a / b
    radial = jv(n, k * r) + mixture * iv(n, k * r)
    mean_square = (2 if n == 0 else 1) * (weight @ (r * radial ** 2))
    scale = 1 / np.sqrt(mean_square)
    phases = (False, True) if n else (False,)
    return tuple(Mode(k, n, sine, mixture, scale) for sine in phases)


def valid_budget(count):
    return isinstance(count, Integral) and 2 <= count <= 256


def _check_parameters(poisson, count):
    if not valid_budget(count):
        raise ValueError("free disk mode budget must be 2 through 256")
    if not 0 <= poisson <= 0.5:
        raise ValueError("unsupported free disk Poisson ratio")


@lru_cache(maxsize=64)
def free_modes(poisson, count):
    """Lowest complete angular families in ascending frequency order."""
    _check_parameters(poisson, count)
    # Weyl estimate k ~ 2 sqrt(count), with extra radial and angular
    # coverage. Check the retained spectrum fits inside the search.
    limit = int(3 * np.sqrt(count)) + 6
    roots = sorted((k, n) for n in range(limit + 4)
                   for k in _roots(n, poisson, limit))
    nodes, weights = np.polynomial.legendre.leggauss(64)
    modes = []
    for k, n in roots:
        family = _family(k, n, poisson, (nodes + 1) / 2, weights / 2)
        if len(modes) + len(family) > count:
            return tuple(modes)
        modes.extend(family)
    raise ValueError("free disk mode search incomplete")


def pickup(modes, position, radius):
    xy = np.asarray(position[:2]) / radius
    return np.array([mode.value(xy) for mode in modes])

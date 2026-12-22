"""Regular Kirchhoff disk modes with a moment- and shear-free edge."""

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np

from ...core.numeric import numeric


def _basis(n, k):
    data = np.asarray(k)
    if not data.size:
        return np.empty((2, *data.shape))
    raw = numeric(746, [n], data, 2 * data.size)
    return raw.reshape(2, *data.shape)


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


def _family(k, n, poisson, r, weight):
    (a, b), _ = edge(n, k, poisson)
    mixture = -a / b
    j, i = _basis(n, k * r)
    radial = j + mixture * i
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
    size = 4 * limit * (limit + 4)
    grid = numeric(745, [limit, poisson], [], size).reshape(limit + 4, -1)
    roots = sorted((grid[n, i], int(n)) for n, i in zip(*np.nonzero(grid)))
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

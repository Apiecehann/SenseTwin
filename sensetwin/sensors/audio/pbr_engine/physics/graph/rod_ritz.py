"""Free isotropic cylinder in a complete Cartesian polynomial space."""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

from .numeric import run


def _powers(degree):
    terms = []
    for n in range(degree + 1):
        indices = combinations_with_replacement(range(3), n)
        terms.extend(np.bincount(i, minlength=3) for i in indices)
    return np.array(terms)


@lru_cache(maxsize=16)
def solve(length, radius, nu, budget, degree=8):
    """Return squared wavenumbers and unit mean-square displacements."""
    scale = np.array([length / 2, radius, radius])
    powers = _powers(degree)
    n = powers.size
    result = run(800, [*scale, nu], (n + 1)*(n - 6), powers)
    waves = result[:n - 6]
    count = budget
    while np.isclose(waves[count], waves[count - 1], rtol=1e-8, atol=0):
        count -= 1
    if not count:
        raise ValueError("rod budget must retain a complete multiplet")
    coeff = result[n - 6:].reshape(len(powers), 3, -1)
    return waves[:count], (powers, scale, coeff[:, :, :count])


def displacement(basis, points):
    """Return point by mode by Cartesian component."""
    powers, scale, coeff = basis
    xyz = np.atleast_2d(points)
    modes = coeff.shape[2]
    if not len(xyz):
        return np.empty((0, modes, 3))
    params = [len(powers), len(xyz), modes, *scale]
    values = run(801, params, xyz.size*modes, powers, coeff, xyz)
    return values.reshape(len(xyz), 3, -1).transpose(0, 2, 1)

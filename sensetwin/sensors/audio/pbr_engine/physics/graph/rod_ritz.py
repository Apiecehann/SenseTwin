"""Free isotropic cylinder in a complete Cartesian polynomial space."""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy.linalg import eigh
from scipy.special import gamma


def _powers(degree):
    terms = []
    for n in range(degree + 1):
        indices = combinations_with_replacement(range(3), n)
        terms.extend(np.bincount(i, minlength=3) for i in indices)
    return np.array(terms)


def _average(powers):
    """Mean monomial on [-1,1] times the unit disk, by beta integrals."""
    x, y, z = np.maximum(powers, 0).T
    value = gamma((y + 1) / 2) * gamma((z + 1) / 2)
    value /= np.pi * gamma(2 + (y + z) / 2) * (x + 1)
    return np.where(np.any(powers.T % 2, axis=0), 0., value).T


def _matrices(powers, axes, scale, nu):
    """Lamé energy divided by Young's modulus and cylinder volume."""
    i, j = axes[:, None], axes[None, :]
    same = i == j
    sums = powers[:, None] + powers[None, :]
    grad = powers / scale
    unit = np.eye(3)
    normal = grad[np.arange(len(i)), axes]
    cross = grad[:, axes]
    mixed = _average(sums - unit[i] - unit[j])
    trace = np.outer(normal, normal) * mixed
    shear = cross * cross.T * mixed
    for k in range(3):
        dot = np.outer(grad[:, k], grad[:, k])
        shear += same * dot * _average(sums - 2 * unit[k])
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    stiffness = lam * trace + shear / (2 * (1 + nu))
    return stiffness, same * _average(sums)


def _spectrum(powers, scale, nu):
    """Reflection parity splits the pencil into eight independent blocks."""
    axes = np.tile(np.arange(3), len(powers))
    terms = np.repeat(powers, 3, axis=0)
    parity = (terms + np.eye(3)[axes]) % 2 @ [1, 2, 4]
    values = np.empty(len(axes))
    vectors = np.zeros((len(axes), len(axes)))
    for code in range(8):
        idx = np.flatnonzero(parity == code)
        pair = _matrices(terms[idx], axes[idx], scale, nu)
        values[idx], vectors[np.ix_(idx, idx)] = eigh(*pair)
    order = np.argsort(values)[6:]
    return values[order], vectors[:, order]


@lru_cache(maxsize=16)
def solve(length, radius, nu, budget, degree=8):
    """Return squared wavenumbers and unit mean-square displacements."""
    scale = np.array([length / 2, radius, radius])
    powers = _powers(degree)
    waves, vectors = _spectrum(powers, scale, nu)
    count = budget
    while np.isclose(waves[count], waves[count - 1], rtol=1e-8, atol=0):
        count -= 1
    if not count:
        raise ValueError("rod budget must retain a complete multiplet")
    coeff = vectors[:, :count].reshape(len(powers), 3, count)
    return waves[:count], (powers, scale, coeff)


def displacement(basis, points):
    """Return point by mode by Cartesian component."""
    powers, scale, coeff = basis
    xyz = np.atleast_2d(points) / scale
    result = np.ones((len(xyz), len(powers)))
    for k in range(3):
        table = np.vander(xyz[:, k], powers.max() + 1, increasing=True)
        result *= table[:, powers[:, k]]
    values = result @ coeff.reshape(len(powers), -1)
    return values.reshape(len(xyz), 3, -1).transpose(0, 2, 1)

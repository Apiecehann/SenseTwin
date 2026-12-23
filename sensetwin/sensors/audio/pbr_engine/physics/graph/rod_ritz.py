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


def _reference_degree(budget):
    degree = 2
    while _powers(degree).size - 6 <= budget:
        degree += 1
    return degree + 6


@lru_cache(maxsize=16)
def solve(length, radius, nu, budget=None, degree=None):
    """Return squared wavenumbers and unit mean-square displacements."""
    if degree is None:
        degree = _reference_degree(budget or 0)
    scale = np.array([length / 2, radius, radius])
    powers = _powers(degree)
    n = powers.size
    result = run(800, [*scale, nu], (n + 1)*(n - 6), powers)
    waves = result[:n - 6]
    count = _complete_count(waves, budget)
    coeff = result[n - 6:].reshape(len(powers), 3, -1)
    return waves[:count], (powers, scale, coeff[:, :, :count])


def _complete_count(waves, budget):
    count = min(budget or len(waves), len(waves))
    while _split(waves, count):
        count -= 1
    if not count:
        raise ValueError("rod budget must retain a complete multiplet")
    return count


def _split(waves, count):
    return count < len(waves) and np.isclose(
        waves[count], waves[count - 1], rtol=1e-8, atol=0)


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


def _rule(location, degree):
    # The weight is quadratic in each variable. Integrate its product
    # with the polynomial field and the cylindrical Jacobian exactly.
    q, w = np.polynomial.legendre.leggauss(degree + 3)
    n = 2 * (degree + 3)
    angle = np.arange(n) * (2 * np.pi / n)
    xy = np.array([np.cos(angle), np.sin(angle)]).T
    axis = location[0]
    if abs(axis) >= 1 - 1.e-10:
        r = .5 * (q + 1)
        wall = (r[:, None, None] * xy).reshape(-1, 2)
        x = np.full(len(wall), axis)
        weights = np.repeat(w * r, n)
    else:
        x = np.repeat(q, n)
        wall = np.tile(xy, (len(q), 1))
        weights = np.repeat(w, n) * (1 + x * axis)**2
    weights *= (1 + wall @ location[1:])**2
    return np.column_stack((x, wall)), weights / weights.sum()


def average(basis, position):
    powers, scale, coeff = basis
    xyz, weights = _rule(np.asarray(position) / scale, int(powers.max()))
    table = np.prod(xyz[:, None] ** powers, axis=-1)
    moments = weights @ table
    return np.einsum("p,pci->ic", moments, coeff)


@lru_cache(maxsize=16)
def adaptive(length, radius, nu, positions):
    from ..modal.convergence import refine

    def trial(degree):
        waves, basis = solve(length, radius, nu, degree=degree)
        fields = [average(basis, point) for point in positions]
        return (waves, basis), np.sqrt(waves), np.hstack(fields)

    return refine(trial, range(4, 13, 2))

"""Mass-orthogonal Kirchhoff disk polynomials and curvature energy."""

from functools import lru_cache

import numpy as np
from scipy.special import eval_jacobi

from .convergence import refine

BOUNDARIES = ("clamped", "simply_supported")


def exponent(boundary):
    return 2 if boundary == "clamped" else 1


def disk_shape(index, ratio, boundary):
    x = np.clip(ratio, 0, 1)**2
    p = exponent(boundary)
    return (1 - x)**p * eval_jacobi(index, 0, 2 * p, 1 - 2 * x)


def disk_mean_square(boundary, index):
    return 1 / (2 * index + 2 * exponent(boundary) + 1)


def area_mean(boundary, index):
    p = exponent(boundary)
    return (-1)**index * p / ((index + p) * (index + p + 1))


def _derivatives(order, p, x):
    y = 1 - x
    value = eval_jacobi(order, 0, 2 * p, 1 - 2 * x)
    first = -(order + 2 * p + 1) * eval_jacobi(
        order - 1, 1, 2 * p + 1, 1 - 2 * x)
    second = (order + 2 * p + 1) * (order + 2 * p + 2) * eval_jacobi(
        order - 2, 2, 2 * p + 2, 1 - 2 * x)
    slope = y**p * first - p * y**(p - 1) * value
    curvature = y**p * second - 2 * p * y**(p - 1) * first
    curvature += p * (p - 1) * y**(p - 2) * value
    return 2 * slope + 4 * x * curvature, 2 * slope


@lru_cache(maxsize=128)
def stiffness(boundary, poisson, count):
    # Exact polynomial products for x = (r/R)^2 and unit disk area.
    p = exponent(boundary)
    q, w = np.polynomial.legendre.leggauss(count + p)
    index = np.arange(count)[:, None]
    rr, tt = _derivatives(index, p, (q + 1) / 2)
    factor = np.sqrt(w * .5 / disk_mean_square(boundary, index))
    rr *= factor
    tt *= factor
    cross = rr @ tt.T
    return rr @ rr.T + tt @ tt.T + poisson * (cross + cross.T)


def radial_stiffness(boundary, poisson, count):
    def trial(size):
        k = stiffness(boundary, poisson, size)
        values, vectors = np.linalg.eigh(k)
        indices = np.arange(size)
        mean = area_mean(boundary, indices)
        shapes = np.array([np.ones(size), mean])
        scale = np.sqrt(disk_mean_square(boundary, indices))
        return k, np.sqrt(values), vectors.T @ (shapes / scale).T

    if count is not None:
        return stiffness(boundary, poisson, count)
    return refine(trial, (2**level for level in range(1, 7)))

"""Euler-Bernoulli eigenvalues and overflow-safe bending shapes."""

from functools import lru_cache
import math

import numpy as np
from scipy.optimize import brentq

from .convergence import spectral


@lru_cache(maxsize=4096)
def root(boundary, order):
    if boundary == "simply_supported":
        return (order + 1) * math.pi
    sign = -1 if boundary == "cantilever" else 1
    first = order + (sign > 0)

    def residual(x):
        e = math.exp(-x)
        return math.cos(x) - sign * 2 * e / (1 + e * e)

    return brentq(residual, first * math.pi, (first + 1) * math.pi)


def shape(x, beta, boundary):
    # Scale sigma by 2 exp(-beta) and expand 1-sigma analytically.
    tip = 1 if boundary == "cantilever" else -1
    side = 1 if boundary == "free" else -1
    e = math.exp(-beta)
    c, s = tip * math.cos(beta), tip * math.sin(beta)
    den = 1 - e**2 + 2 * e * s
    sigma = (1 + e**2 + 2 * e * c) / den
    b = x * beta
    growing = (s - c - e) * math.exp(b - beta) / den
    hyperbolic = growing + .5 * (1 + sigma) * math.exp(-b)
    return hyperbolic + side * (math.cos(b) - sigma * math.sin(b))


def roots(boundary, count):
    return np.array([root(boundary, j) for j in range(count)])


def bending(boundary, budget=None):
    def trial(count):
        values = roots(boundary, count)
        return values, values**2, np.ones(count)

    if budget is not None:
        return roots(boundary, budget)
    return spectral(trial)


def axial(boundary, budget=None):
    def trial(count):
        orders = np.arange(count) + 1
        if boundary == "clamped":
            orders = 2 * orders - 1
        return orders, orders, np.ones(count)

    if budget is not None:
        return trial(budget)[0]
    return spectral(trial)

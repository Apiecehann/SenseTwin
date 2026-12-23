"""Frozen modal flow and Duhamel integrals of nodal force histories."""

from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre


@lru_cache(maxsize=128)
def rule(order):
    x, w = roots_legendre(order)
    return (x + 1)/2, w/2


def green(squared, t, drag):
    """Displacement and speed caused by unit initial speed."""
    alpha = drag/2
    omega = np.sqrt(squared - alpha**2 + 0j)
    phase = t[..., None]*omega
    decay = np.exp(-alpha*t[..., None])
    q = t[..., None]*np.sinc(phase/np.pi).real*decay
    v = decay*np.cos(phase).real - alpha*q
    return q, v


def interpolation(nodes, at):
    matrix = np.polynomial.legendre.legvander
    degree = len(nodes)-1
    values = matrix(2*at-1, degree)
    return values @ np.linalg.inv(matrix(2*nodes-1, degree))


@lru_cache(maxsize=64)
def _history(nodes, count):
    x, w = rule(count)
    targets = np.r_[nodes, 1.]
    at = targets[:, None]*x
    weights = interpolation(np.array(nodes), at)
    weighted = weights * (targets[:, None]*w)[..., None]
    return targets[:, None]*(1-x), weighted


class Propagator:
    def __init__(self, squared, drag, h, nodes):
        self.drag = drag
        self.squared = squared
        self.q, self.v = green(squared, h*np.r_[nodes, 1.], drag)
        # Resolve the fastest pole in the convolution quadrature too.
        radius = (np.sqrt(squared.max()) + drag)*h
        count = len(nodes) + 8 + int(np.ceil(radius))
        lag, weights = _history(tuple(nodes), count)
        q, v = green(squared, h*lag, drag)
        self.integral = h*(weights.swapaxes(1, 2) @ q)
        self.integral_v = h*(weights.swapaxes(1, 2) @ v)

    def free(self, q, v):
        displacement = (self.v + self.drag*self.q)*q + self.q*v
        velocity = self.v*v - self.squared*self.q*q
        return displacement, velocity

    def forced(self, q, force):
        return q + np.einsum("tij,ij->tj", self.integral, force)

    def velocities(self, v, force):
        return v + np.einsum("tij,ij->tj", self.integral_v, force)

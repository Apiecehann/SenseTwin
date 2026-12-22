"""Pack modal arrays and geometry for the shared native element jobs."""

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR
from .numeric import run


def stiffness(hz):
    if not len(hz):
        return np.empty((0, 0))
    return np.diag(run(812, [], len(hz), hz))


def damping(mat, hz, extra=0., scale=1., floor=1.e-5, ratio=0.):
    params = [mat.loss_factor_eta, mat.eta_freq_exp, extra, scale,
              floor, ratio]
    if not len(hz):
        return np.empty(0)
    return run(813, params, len(hz), hz)


def radiation(hz, area, masses=1., weight=1.):
    if not len(hz):
        return np.empty(0)
    blocks = np.broadcast_arrays(hz, area, weight, masses)
    return run(814, [C_AIR, AIR_IMPEDANCE], len(hz), *blocks)


def coupling(weights, mass, factor=1.):
    weights, mass = np.broadcast_arrays(weights, mass)
    if not weights.size:
        return np.empty(0)
    return run(815, [factor], weights.size, weights, mass)


def scaled(rows, factors):
    if not len(factors):
        return np.empty((0, 1))
    rows = np.asarray(rows).reshape(len(factors), -1)
    return run(816, rows.shape, rows.size, factors, rows).reshape(rows.shape)


def rigid_head(dims, mass, tilt_x, tilt_y, points):
    params = [*dims[:2], mass, tilt_x, tilt_y]
    return run(817, params, np.size(points), points).reshape(3, -1)


def line(port, direction):
    params = [*port.position, *direction, port.length_m]
    return run(818, params, 3*port.samples, []).reshape(-1, 3)


def ring(position, radius, samples):
    return run(819, [*position, radius], 3*samples, []).reshape(-1, 3)


def vector_map(frame, field, masses):
    return run(828, [], 3*len(masses), frame, field, masses).reshape(-1, 3)


def local_point(anchor, rotation, offset):
    return run(829, [], 3, anchor, rotation, offset)


def elastic(rows, rotation, masses, change):
    n, k = rows.shape
    if not k:
        return np.empty((0, 3))
    return run(830, [n, k], 3*k, rotation, rows, masses, change).reshape(k, 3)

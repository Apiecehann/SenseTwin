"""Rectangular panel spectral ordering and distributed cell loads."""

import math

import numpy as np

from .convergence import family_order, spectral
from .plate import _orthotropic, _plate_f, _plate_is_clamped
from .shapes import plate_shape


def _candidates(mat, geom, target):
    # Grow each side until every excluded row is above the retained edge.
    size = math.ceil(math.sqrt(target))
    x = y = size
    while True:
        data = _rectangle(mat, geom, x, y)
        edge = data[target - 1][0] * (1 + 1.e-9)
        grow_x = _plate_f(mat, geom, x + 1, 1) <= edge
        grow_y = _plate_f(mat, geom, 1, y + 1) <= edge
        if not any((grow_x, grow_y)):
            return data
        x *= 1 + int(grow_x)
        y *= 1 + int(grow_y)


def _rectangle(mat, geom, x, y):
    return sorted((_plate_f(mat, geom, m, n), min(m, n), max(m, n), m, n)
                  for m in range(1, x + 1) for n in range(1, y + 1))


def _envelope(mat, geom, rows):
    """Location-independent loading for a scalar family."""
    if any((not _orthotropic(geom, mat), _plate_is_clamped(geom),
            geom.shape == "closed_hollow_box")):
        return np.ones(len(rows))
    span = np.asarray(geom.dims_m[:2])
    gauge = geom.wall_thickness_m or geom.dims_m[2]
    width = min(gauge, *span)
    orders = np.asarray(rows)[:, :2]
    return np.prod(np.sinc(orders * width / (2 * span)), axis=1)


def table(mat, geom, count=None, projection=None):
    def trial(size):
        candidates = _candidates(mat, geom, size)
        hz = np.array([item[0] for item in candidates])
        order = family_order(hz, size)
        rows = [(m, n, f) for f, _, _, m, n in candidates[:len(order)]]
        traces = projection(rows) if projection else _envelope(mat, geom, rows)
        return rows, hz[order], traces

    if count is not None:
        return trial(count)[0]
    return spectral(trial)


def cell_shape(dims, clamped, point, cell, orders):
    m, n = np.asarray(orders).T
    if cell is None:
        return plate_shape(dims, clamped, np.array([point]), m, n)
    span = np.asarray(dims[:2])
    xy = .5 + np.asarray(point[:2]) / span
    half = .5 * np.asarray(cell) / span
    lo = np.clip(xy - half, 0, 1)
    hi = np.clip(xy + half, 0, 1)
    if np.any(hi <= lo):
        raise ValueError("contact cell misses the panel")
    centre = .5 * np.pi * (lo + hi)
    delta = .5 * (hi - lo)

    def axis(i, k):
        def cosine(j):
            return np.cos(j * centre[i]) * np.sinc(j * delta[i])

        if clamped:
            return .5 * (cosine(k - 1) - cosine(k + 1))
        return np.sin(k * centre[i]) * np.sinc(k * delta[i])

    return axis(0, m) * axis(1, n)

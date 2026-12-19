"""Polar quadrature for non-radial or paired disk faces."""
from __future__ import annotations

import numpy as np

from ..core.constants import PI
from .modal.shapes import disk_shape
from .radiation import SurfaceAperture, _quadrature_order


def _grid(radius, rows, minimum=0):
    order = _quadrature_order(2.0 * radius, max(
        (frequency for _, frequency, _ in rows), default=1.0))
    order = max(order, minimum)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    ratio = (nodes + 1.0) / 2.0
    radial = ratio * radius
    radial_weight = weights / 2.0 * radius
    count = max(16, 2 * order)
    angle = 2.0 * PI * (np.arange(count) + 0.5) / count
    angular = 2.0 * PI / count
    xx = np.outer(radial, np.cos(angle))
    yy = np.outer(radial, np.sin(angle))
    cell = np.outer(radial * radial_weight, np.full(count, angular))
    return xx, yy, cell


def rigid_value(face, point, radius=0.0):
    """Normal heave or rim-normalized tilt over a disk."""
    if face.axis == 2:
        return np.ones_like(point[0])
    # Positive generalized tilts rotate about +y and -x.
    return -point[face.axis] / face.dims[0]


def radial_disk(face, rows):
    """Redirect bending and rigid motion to the same receiver."""
    def shape(index, values):
        ratios = np.hypot(values[:, 0], values[:, 1]) / face.dims[0]
        order = rows[index][0][0]
        return np.array([disk_shape(order, r, face.boundary) for r in ratios])

    return _surface(face, rows, shape)


def free_disk(radius, modes, rows, receiver):
    """Resolve both angular bending lobes and acoustic phase."""
    minimum = int(np.ceil(modes[-1].k)) + 8
    xx, yy, cell = _grid(radius, rows, minimum)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    table = [(frequency, mass) for _, frequency, mass in rows]
    values = tuple(mode.value(points[:, :2] / radius) for mode in modes)

    def shape(index, samples):
        if samples is points:
            return values[index]
        return modes[index].value(samples[:, :2] / radius)

    return SurfaceAperture(points, cell.ravel(), table, shape,
                           receiver=receiver)


def rigid_disk(face, rows):
    def shape(index, values):
        return rigid_value(face, values.T)

    return _surface(face, rows, shape)


def _surface(face, rows, shape):
    xx, yy, cell = _grid(face.dims[0], rows)
    points = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    table = [(frequency, mass) for _, frequency, mass in rows]

    return SurfaceAperture(points, cell.ravel(), table, shape,
                           receiver=face.receiver)


def disk_pair(face, rows):
    """Two circular ends of a rod's stretch mode, both moving outward."""
    radius, separation = face.dims
    xx, yy, cell = _grid(radius, rows)
    halves, cells = [], []
    for offset in (-separation / 2.0, separation / 2.0):
        halves.append(np.column_stack((
            xx.ravel(), yy.ravel(), np.full(xx.size, offset),
        )))
        cells.append(cell.ravel())
    table = [(frequency, mass) for _, frequency, mass in rows]

    def shape(index, values):
        return np.ones(len(values))

    return SurfaceAperture(np.vstack(halves), np.concatenate(cells), table,
                           shape, receiver=face.receiver)

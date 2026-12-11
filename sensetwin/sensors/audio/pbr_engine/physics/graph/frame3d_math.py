"""Shared mass normalization and rigid fields for three-dimensional frames."""
from __future__ import annotations

import numpy as np

from .frame3d_geometry import beams, corners


def skew(vector):
    """The cross-product matrix of one three-vector."""
    x, y, z = vector
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rigid_field(points, length):
    """Scaled rigid displacement field at world points."""
    points = np.atleast_2d(points)
    fields = np.zeros((len(points), 3, 6))
    fields[:, :, :3] = np.eye(3)
    fields[:, 0, 3] = -0.0
    fields[:, 1, 4] = -0.0
    fields[:, 2, 5] = -0.0
    x, y, z = points.T
    fields[:, 1, 3] = -np.asarray(z, dtype=float) / length
    fields[:, 2, 3] = -np.asarray(-y, dtype=float) / length
    fields[:, 0, 4] = -np.asarray(-z, dtype=float) / length
    fields[:, 2, 4] = -np.asarray(x, dtype=float) / length
    fields[:, 0, 5] = -np.asarray(y, dtype=float) / length
    fields[:, 1, 5] = -np.asarray(-x, dtype=float) / length
    return fields


def section_area(spec) -> float:
    """Physical area of a frame3d's rectangular section."""
    if spec.section_dims_m is None:
        raise ValueError("A frame3d needs section_dims_m")
    return float(np.prod(spec.section_dims_m))


def rigid_mass(spec, mat):
    """Consistent rigid mass of twelve rails about the cage centre."""
    length = max(spec.dims_m)
    points = np.asarray(corners(spec.dims_m))
    nodes, weights = np.polynomial.legendre.leggauss(2)
    mass = np.zeros((6, 6))
    area = section_area(spec)
    for start, end, span, *_ in beams(spec.dims_m):
        samples = ((points[start] + points[end]) / 2
                   + nodes[:, None] * span / 2 * (points[end] - points[start])
                   / span)
        fields = rigid_field(samples, length)
        mass += mat.density_kg_m3 * area * np.einsum(
            "n,nai,naj->ij", weights * span / 2, fields, fields)
    return mass


def hermite(position):
    """Cubic Hermite displacement functions on a normalized member."""
    s = np.asarray(position)
    return (2 * s ** 3 - 3 * s ** 2 + 1,
            s ** 3 - 2 * s ** 2 + s,
            -2 * s ** 3 + 3 * s ** 2,
            s ** 3 - s ** 2)


def normalization(mass):
    """Cholesky transform to unit modal mass and effective masses."""
    lower = np.linalg.cholesky(mass)
    inverse = np.linalg.inv(lower)
    effective = 1.0 / np.diag(np.linalg.inv(mass))
    return lower, inverse, effective


def normalized_map(mapping, inverse):
    """Physical port map into mass-normalized coordinates."""
    return inverse @ mapping

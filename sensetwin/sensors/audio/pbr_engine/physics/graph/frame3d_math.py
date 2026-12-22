"""Shared mass normalization and rigid fields for three-dimensional frames."""
from __future__ import annotations

import numpy as np

from .numeric import project, run
from .frame3d_geometry import beams, corners


def skew(vector):
    """The cross-product matrix of one three-vector."""
    x, y, z = vector
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rigid_field(points, length):
    """Scaled rigid displacement field at world points."""
    points = np.atleast_2d(points)
    if not len(points):
        return np.empty((0, 3, 6))
    integral = np.issubdtype(points.dtype, np.integer)
    values = run(810, [length, integral], 18*len(points), points)
    return values.reshape(-1, 3, 6)


def section_area(spec) -> float:
    """Physical area of a frame3d's rectangular section."""
    if spec.section_dims_m is None:
        raise ValueError("A frame3d needs section_dims_m")
    return float(np.prod(spec.section_dims_m))


def rigid_mass(spec, mat):
    """Consistent rigid mass of twelve rails about the cage centre."""
    length = max(spec.dims_m)
    points = np.asarray(corners(spec.dims_m))
    members = [[*points[a], *points[b], span]
               for a, b, span, *_ in beams(spec.dims_m)]
    params = [length, mat.density_kg_m3, section_area(spec)]
    return run(811, params, 36, members).reshape(6, 6)


def hermite(position):
    """Cubic Hermite displacement functions on a normalized member."""
    s = np.asarray(position)
    return (2 * s ** 3 - 3 * s ** 2 + 1,
            s ** 3 - 2 * s ** 2 + s,
            -2 * s ** 3 + 3 * s ** 2,
            s ** 3 - s ** 2)


def normalization(mass):
    """Cholesky transform to unit modal mass and effective masses."""
    n = len(mass)
    values = run(805, [n], n*(2*n+1), mass)
    lower, inverse = values[:2*n*n].reshape(2, n, n)
    return lower, inverse, values[2*n*n:]


def normalized_map(mapping, inverse):
    """Physical port map into mass-normalized coordinates."""
    return project(inverse.T, mapping)

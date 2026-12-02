"""Metre-scale closed geometry and nominal densities for tasks §18."""

import itertools
import numpy as np
from scipy.spatial import ConvexHull

STRIKER_RADIUS = 0.025
STRIKER_HALF_HEIGHT = 0.03
STRIKER_DENSITY = 2700.0
BOARD_SIZE = (0.24, 0.16, 0.018)
BOARD_DENSITY = 650.0
BOARD_POSITION = (0.5, 0.1, 0.033)
STRIKER_POSITION = (0.45, -0.17, 0.03)


def closed_hull(points):
    points = np.asarray(points, dtype=float)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    for face, equation in zip(faces, hull.equations):
        a, b, c = points[face]
        if np.dot(np.cross(b - a, c - a), equation[:3]) < 0:
            face[1], face[2] = face[2], face[1]
    return points, faces


def striker_mesh(segments=96):
    angles = np.arange(segments) * 2 * np.pi / segments
    rings = ((0.024, -0.03), (0.025, -0.029), (0.025, 0.029), (0.024, 0.03))
    return closed_hull(
        [(r * np.cos(t), r * np.sin(t), z) for r, z in rings for t in angles]
    )


def bevelled_box(size, bevel):
    half = np.asarray(size) / 2
    points = []
    for axis in range(3):
        corner = half - bevel
        corner[axis] = half[axis]
        points.extend(corner * np.asarray(sign) for sign in itertools.product((-1, 1), repeat=3))
    return closed_hull(points)


def board_mesh():
    return bevelled_box(BOARD_SIZE, 0.001)


def mass_properties(points, faces, density):
    """Integrate oriented tetrahedra; inertia is about the resulting centre."""
    triangles = np.asarray(points)[faces]
    volume = np.linalg.det(triangles) / 6
    total = volume.sum()
    if total <= 0:
        raise ValueError("mesh must be closed and outward oriented")
    sums = triangles.sum(axis=1)
    centre = (volume[:, None] * sums).sum(axis=0) / (4 * total)
    second = np.einsum("ni,nj->nij", sums, sums)
    second += np.einsum("nki,nkj->nij", triangles, triangles)
    second = (volume[:, None, None] * second).sum(axis=0) / 20
    mass = density * total
    inertia = density * (np.trace(second) * np.eye(3) - second)
    inertia -= mass * (np.dot(centre, centre) * np.eye(3) - np.outer(centre, centre))
    return float(mass), centre, inertia

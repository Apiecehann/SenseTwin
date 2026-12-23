"""Offline consistent-mass P1 tetrahedral cavity reduction."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from ..core.constants import C_AIR
from ..core.numeric import numeric
from .numeric_physical import modes
from .cavity_modes import CavityModes, Port


def _rows(raw, width):
    a = np.asarray(raw)
    if a.ndim != 2 or a.shape[1] != width:
        raise ValueError("missing mesh connectivity")
    return a


def _indices(raw, width, count):
    a = _rows(raw, width)
    if a.dtype.kind not in "iu" or not a.size:
        raise ValueError("expected integer mesh indices")
    if np.any((a < 0) | (a >= count)):
        raise ValueError("mesh index out of bounds")
    return np.sort(a, axis=1)


def _boundary(cells):
    owners = defaultdict(list)
    for i, cell in enumerate(cells):
        for face in combinations(cell, 3):
            owners[face].append(i)
    return _connected(owners, len(cells))


def _connected(owners, count):
    if max(map(len, owners.values())) > 2:
        raise ValueError("nonmanifold face")
    pairs = [pair for pair in owners.values() if len(pair) == 2]
    labels = numeric(748, [], pairs, count)
    if np.any(labels != labels[0]):
        raise ValueError("disconnected cavity")
    return {key for key, value in owners.items() if len(value) == 1}


def _matrices(points, cells):
    corners = points[cells]
    edges = corners[:, 1:] - corners[:, :1]
    volume = np.abs(np.linalg.det(edges))[:, None, None] / 6
    if not np.all(volume > 0):
        raise ValueError("degenerate tetrahedron")
    basis = np.eye(4)
    gradients = np.linalg.inv(edges) @ (basis[1:] - basis[0])
    local_k = volume * (gradients.transpose(0, 2, 1) @ gradients)
    local_m = volume * (np.eye(4) + 1) / 20
    k = np.zeros((len(points), len(points)))
    m = np.zeros_like(k)
    indices = cells[:, :, None], cells[:, None, :]
    np.add.at(k, indices, local_k)
    np.add.at(m, indices, local_m)
    return k, m


@dataclass(frozen=True)
class TrianglePatch:
    kind: Literal["wall", "aperture"]
    triangles: np.ndarray

    def project(self, points, shapes, available):
        faces = _indices(self.triangles, 3, len(points))
        for face in faces:
            if tuple(face) not in available:
                raise ValueError("invalid or repeated boundary face")
            available.remove(tuple(face))
        a, b, c = points[faces].transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        trace = shapes[faces].mean(axis=1)
        mean = np.average(trace, axis=0, weights=areas)
        return Port(self.kind, areas.sum(), mean)


def _mesh(vertices_m, tetrahedra):
    points = _rows(vertices_m, 3).astype(float)
    if not np.isfinite(points).all():
        raise ValueError("invalid vertex")
    cells = _indices(tetrahedra, 4, len(points))
    _coverage(cells, points)
    return points, cells


def _coverage(cells, points):
    if np.unique(cells).size != len(points):
        raise ValueError("unused vertices")
    if len(np.unique(cells, axis=0)) != len(cells):
        raise ValueError("repeated tetrahedron")


def tetra_modes(vertices_m, tetrahedra, cutoff_hz, patches):
    """Solve K phi = k² M phi and integrate each boundary trace."""
    if cutoff_hz is not None and not 0 < cutoff_hz < np.inf:
        raise ValueError("invalid cavity cutoff")
    points, cells = _mesh(vertices_m, tetrahedra)
    available = _boundary(cells)
    k, m = _matrices(points, cells)
    values, shapes = modes(k, m)
    values, shapes = _window(values, shapes, cutoff_hz)
    if not values.size or np.any(values[1:] <= 0):
        raise ValueError("unresolved cavity nullspace")
    values[0] = 0
    shapes[:, 0] = 1 / np.sqrt(m.sum())
    ports = [p.project(points, shapes, available) for p in patches]
    return CavityModes(C_AIR * np.sqrt(values), ports)


def _window(values, shapes, cutoff_hz):
    if cutoff_hz is None:
        return values, shapes
    keep = values <= (2 * np.pi * cutoff_hz / C_AIR) ** 2
    return values[keep], shapes[:, keep]

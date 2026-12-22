"""Validate fixed boundary elements and assemble work-conjugate ports."""
from dataclasses import dataclass

import numpy as np

from ..core.numeric import numeric

from .exterior import real_array, require


def _shell_labels(tri):
    vertices, index = np.unique(
        tri.reshape(-1, 3), axis=0, return_inverse=True
    )
    i = index.ravel()
    j = np.roll(i.reshape(-1, 3), 1, axis=1).ravel()
    edges = np.column_stack((i, j))
    unique = np.unique(edges, axis=0)
    require(len(unique) == len(i), "duplicate directed edge")
    reverse = np.unique(edges[:, ::-1], axis=0)
    require(np.array_equal(unique, reverse), "open or inconsistent shell")
    label = numeric(748, [], edges, len(vertices))
    return label[i[::3]]


def _closed(tri, normal, receivers, size):
    labels = _shell_labels(tri)
    for part in np.unique(labels):
        own = labels == part
        n = normal[own]
        plane = (n * tri[own, 0]).sum(axis=1)

        def outside(points):
            return (points @ n.T - plane).max(axis=-1)

        require(outside(tri[own]).max() < size * 1e-8,
                "need outward convex shells")
        require(np.all(outside(receivers) >= size),
                "receiver inside or too close")
        for other in np.unique(labels[~own]):
            gap = tri[labels == other].reshape(-1, 3) @ n.T - plane
            require(gap.min(axis=0).max() >= size,
                    "unresolved or overlapping shells")


def _planar(tri, normal, receivers, size):
    require(np.all(tri[:, :, 2] == 0), "baffle requires z=0")
    require(np.all(normal[:, 2] > 0), "baffle must face +z")
    require(np.all(receivers[:, 2] >= size), "receiver too close")
    edges = np.roll(tri, -1, axis=1) - tri
    axis = np.cross(edges, normal[:, None])
    plane = (tri * axis).sum(axis=2)
    gaps = np.einsum("itd,jsd->ijts", axis, tri)
    apart = (gaps.min(axis=3) - plane[:, None]).max(axis=2)
    apart = apart >= -size**2 * 1e-12
    np.fill_diagonal(apart, True)
    require(np.all(apart | apart.T), "overlapping baffle elements")


def _ports(labels, area):
    port = np.asarray(labels)
    require(port.shape == area.shape, "one port per triangle")
    require(port.dtype.kind in "iu", "integer labels required")
    ids = np.unique(port[port >= 0])
    require(len(ids) > 0 and port.min() >= -1, "missing ports")
    require(np.array_equal(ids, np.arange(len(ids))), "port gap")
    return (port[:, None] == ids).astype(float)


@dataclass(frozen=True)
class Boundary:
    triangles: np.ndarray
    area: np.ndarray
    normal: np.ndarray
    basis: np.ndarray
    receivers: np.ndarray
    planar: bool
    wall: bool
    size: float


def boundary(triangles, ports, receivers, planar, wall):
    """Use -1 for rigid panels and contiguous port numbers from zero."""
    t = real_array(triangles)
    r = real_array(receivers)
    require(t.ndim == 3 and t.shape[1:] == (3, 3), "triangle array")
    require(len(t) > 0, "empty boundary")
    require(r.ndim == 2 and r.shape[1:] == (3,), "receiver array")
    edges = np.roll(t, -1, axis=1) - t
    size = np.linalg.norm(edges, axis=2).max()
    cross = np.cross(edges[:, 0], edges[:, 1])
    area = np.linalg.norm(cross, axis=1) / 2
    require(np.all(area > size**2 * 1e-5), "degenerate panel")
    normal = cross / (2 * area[:, None])
    validate = _planar if planar else _closed
    validate(t, normal, r, size)
    if wall:
        require(np.all(t[:, :, 0] >= size / 2), "unresolved wall gap")
        require(np.all(r[:, 0] >= 0), "behind wall")
    return Boundary(t, area, normal, _ports(ports, area),
                    r, planar, wall, size)

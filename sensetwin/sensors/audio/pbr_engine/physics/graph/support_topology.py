"""Extract local bearing features from a triangle mesh's extreme plane."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .spec import PortSpec


@dataclass(frozen=True)
class Candidate:
    port: PortSpec
    path: tuple

    def distance(self, position):
        """Distance to the actual mesh, including a faceted ring's chords."""
        points = np.asarray(self.path)
        delta = position - points
        if len(points) == 1:
            return np.linalg.norm(delta)
        edges = np.diff(points, axis=0)
        along = (edges * delta[:-1]).sum(axis=1)
        ratio = np.clip(along / (edges * edges).sum(axis=1), 0, 1)
        residual = delta[:-1] - edges * ratio[:, None]
        return np.linalg.norm(residual, axis=1).min()


def _triples(values):
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("expected triples")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("missing or invalid mesh")


def _mesh(vertices, triangles):
    xyz = np.asarray(vertices, dtype=float)
    faces = np.asarray(triangles)
    _triples(xyz)
    _triples(faces)
    if faces.dtype.kind not in "iu":
        raise ValueError("expected integer triangle indices")
    if faces.min() < 0 or faces.max() >= len(xyz):
        raise ValueError("invalid triangle indices")
    _check_faces(xyz, faces)
    return xyz, faces


def _check_faces(xyz, faces):
    a, b, c = xyz[faces].transpose(1, 0, 2)
    if (np.linalg.norm(np.cross(b - a, c - a), axis=1) == 0).any():
        raise ValueError("degenerate triangle")


def _region(edges, selected):
    region = {tuple(sorted(pair)) for pair in selected}
    if not region or not region <= edges:
        raise ValueError("expected nonempty subset of bearing edges")
    return region


def _edges(faces, tips, selected):
    plane = [tips.intersection(face) for face in faces]
    edges = {edge for row in plane for edge in combinations(sorted(row), 2)}
    if selected is not None:
        return _region(edges, selected)
    if any(len(row) == 3 for row in plane):
        raise ValueError("area needs authored surface or explicit edges")
    return edges


def _adjacency(edges):
    adjacency = defaultdict(set)
    for i, j in sorted(edges):
        adjacency[i].add(j)
        adjacency[j].add(i)
    if any(len(row) > 2 for row in adjacency.values()):
        raise ValueError("branching mesh needs explicit edges")
    return adjacency


def _paths(edges):
    adjacency = _adjacency(edges)
    for i in sorted(adjacency, key=lambda k: len(adjacency[k])):
        if adjacency[i]:
            yield _walk(adjacency, i)


def _walk(adjacency, start):
    path = [start]
    while adjacency[start]:
        end = min(adjacency[start])
        adjacency[start].remove(end)
        adjacency[end].remove(start)
        path.append(end)
        start = end
    return path


def _corners(path, closed, tol):
    points = path[:-1] if closed else path
    a = np.roll(points, 1, axis=0)
    b = np.roll(points, -1, axis=0)
    chord = b - a
    length = np.linalg.norm(chord, axis=1)
    scale = np.maximum(length, np.finfo(float).tiny)
    cross = np.cross(points - a, chord)
    keep = np.linalg.norm(cross, axis=1) > tol * scale
    if not closed:
        keep[[0, -1]] = True
    return points[keep]


def _circle(points, tol):
    xy = points[:, :2] - points[0, :2]
    offset = np.linalg.lstsq(2 * xy, (xy * xy).sum(axis=1),
                             rcond=None)[0]
    radial = xy - offset
    radii = np.linalg.norm(radial, axis=1)
    if np.ptp(radii) > tol:
        return None
    angles = np.unwrap(np.arctan2(*np.vstack((radial, radial[0])).T[::-1]))
    if not np.isclose(abs(angles[-1] - angles[0]), 2 * np.pi):
        return None
    return tuple(points[0] + (*offset, 0)), float(radii.mean())


def _feature(kind, path, normal, center, **kwargs):
    port = PortSpec("", kind, tuple(center), normal, **kwargs)
    return Candidate(port, tuple(map(tuple, path)))


def _fit_ring(points, closed, tol):
    if closed and len(points) >= 6:
        return _circle(points, tol)
    return None


def _features(path, normal, tol):
    closed = np.array_equal(path[0], path[-1])
    points = _corners(path, closed, tol)
    circle = _fit_ring(points, closed, tol)
    if circle:
        center, radius = circle
        yield _feature("ring", path, normal, center, radius_m=radius,
                       samples=len(points))
        return
    if closed:
        points = np.vstack((points, points[0]))
    yield from _lines(points, normal)


def _lines(points, normal):
    for a, b in zip(points, points[1:]):
        length = float(np.linalg.norm(b - a))
        if length == 0:
            raise ValueError("invalid support segment")
        yield _feature("line", (a, b), normal, (a + b) / 2,
                       length_m=length, direction=tuple((b - a) / length))


def mesh_candidates(vertices_m, triangles, *, side=-1, edges=None,
                    tolerance_m=1e-9):
    """Extract one local Z extreme. Optional edges use asset vertex IDs."""
    xyz, faces = _mesh(vertices_m, triangles)
    if side not in (-1, 1):
        raise ValueError("expected local Z sign")
    if not 0 <= tolerance_m < np.inf:
        raise ValueError("invalid plane tolerance")
    height = xyz[:, 2] * side
    extreme = height[faces].max()
    tips = set(np.unique(faces[height[faces] >= extreme - tolerance_m]))
    boundary = _edges(faces, tips, edges)
    normal = (0., 0., float(side))
    features = _candidates(xyz, tips, boundary, normal, edges, tolerance_m)
    return tuple(_named(i, c) for i, c in enumerate(features))


def _named(index, candidate):
    port = replace(candidate.port, id=f"candidate_{index}")
    return replace(candidate, port=port)


def _candidates(xyz, tips, boundary, normal, edges, tol):
    for path in _paths(boundary):
        yield from _features(xyz[path], normal, tol)
    if edges is None:
        isolated = sorted(tips.difference(*boundary))
        yield from _isolated(xyz, isolated, normal)


def _isolated(xyz, isolated, normal):
    for i in isolated:
        yield _feature("point", (xyz[i],), normal, xyz[i])


def bearing_port(candidates, position, normal, limits, name, radius_m=None):
    """Resolve one measured point in local coordinates, preserving its arm."""
    radius, minimum_dot = limits
    close = (c for c in candidates if c.distance(position) <= radius)
    hits = [c for c in close
            if abs(np.dot(c.port.normal, normal)) >= minimum_dot]
    if len(hits) != 1:
        raise ValueError(f"expected unique mesh support, got {len(hits)}")
    return PortSpec(name, "point", tuple(position), hits[0].port.normal,
                    radius_m=radius_m)

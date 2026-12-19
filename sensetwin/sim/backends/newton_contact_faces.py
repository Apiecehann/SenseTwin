"""Identify a complete rectangular footprint on a horizontal box."""
from collections import defaultdict

import numpy as np

from . import newton_contact_portal as portal

_EPS = float(np.finfo(np.float32).eps)


def assets(model, manager=None):
    """Copy immutable collision geometry at bind, outside graph capture."""
    if getattr(model, "shape_source", None) is None:
        return None
    from newton import GeoType

    kind = model.shape_type.numpy()
    scale = model.shape_scale.numpy().astype(float)
    poses = model.shape_transform.numpy()
    aligned = (poses == [0, 0, 0, 0, 0, 0, 1]).all(axis=1)
    boxes = np.flatnonzero(aligned & (kind == GeoType.BOX))
    hulls = np.flatnonzero(aligned & (kind == GeoType.CONVEX_MESH))
    return ({i: scale[i] for i in boxes},
            {i: _hull(model.shape_source[i], scale[i]) for i in hulls},
            portal.dispatch(model, manager))


def _hull(source, scale):
    if getattr(source, "vertices", None) is None:
        return None
    vertices = np.asarray(source.vertices, float).reshape(-1, 3) * scale
    z = vertices[:, 2]
    bottom = np.unique(vertices[z == z.min()], axis=0)
    if len(bottom) != 4 or z.max() <= z.min():
        return None
    return _rectangle(vertices, bottom)


def _rectangle(vertices, bottom):
    for axis in bottom[:, :2].T:
        if len(np.unique(axis)) != 2:
            return None
    return bottom, np.linalg.norm(vertices, axis=1).max(), vertices


def certify(geometry, rows, order):
    if geometry is None:
        return {}
    boxes, hulls, settings = geometry
    witness = np.zeros(len(rows))
    chord = np.zeros(len(rows))
    for (_, _, a, b), ids in _groups(rows).items():
        box, hull, points = boxes.get(a), hulls.get(b), rows[ids]
        chord[ids] = limit = _limit(box, hull, points)
        witness[ids] = portal.limit(settings, (a, b), box, hull, points,
                                    limit)
    return {"horizontal_face_chord": chord[order],
            "mpr_face_chord": witness[order]}


def _groups(rows):
    groups = defaultdict(list)
    for i in np.flatnonzero(rows["solve_sequence"] > 0):
        row = rows[i]
        key = row["step"], row["world"], row["shape0"], row["shape1"]
        groups[key].append(i)
    return {key: ids for key, ids in groups.items() if len(ids) == 4}


def _limit(box, hull, rows):
    if box is None or hull is None:
        return 0.
    if not _level(rows):
        return 0.
    bottom, radius, _ = hull
    resolution = _EPS * (np.linalg.norm(box) + radius)
    return _footprint(box, bottom, rows, resolution)


def _level(rows):
    for key in ("pose0", "pose1"):
        if not _identity(rows[key].astype(float)):
            return False
    return True


def _identity(poses):
    if not np.all(poses == poses[0]):
        return False
    if abs(poses[0, 6]) != 1:
        return False
    return 2 * np.linalg.norm(poses[0, 3:6]) <= _EPS


def _footprint(box, bottom, rows, resolution):
    center = rows["pose0"][0, :3].astype(float)
    corners = bottom + rows["pose1"][0, :3]
    offsets = np.abs(corners[:, :2] - center[:2])
    if not np.all(offsets + resolution < box[:2]):
        return 0.
    height = center[2] + box[2]
    gap = height - corners[0, 2]
    if not 0 <= gap < box[2]:
        return 0.
    corners[:, 2] += gap / 2
    return _matched_limit(corners, rows["point_world_m"], resolution)


def _matched_limit(corners, points, resolution):
    if not _matches(corners, points, resolution):
        return 0.
    return _chord(np.ptp(corners[:, :2], axis=0), resolution)


def _matches(corners, points, resolution):
    distance = np.linalg.norm(corners[:, None] - points, axis=2)
    match = distance <= resolution
    return np.all(match.sum(axis=0) == 1) and np.all(match.sum(axis=1) == 1)


def _chord(spans, resolution):
    # A candidate plane must resolve both orthogonal corner differences.
    sine = np.linalg.norm(2 * resolution / spans)
    if not sine ** 2 <= _EPS:
        return 0.
    cosine = np.sqrt(1 - sine ** 2)
    return sine * np.sqrt(2 / (1 + cosine))

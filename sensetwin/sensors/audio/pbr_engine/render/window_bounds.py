"""Conservative source extents for bounded retarded render windows."""
from __future__ import annotations

import numpy as np


def source_bounds(bank):
    """World-space source bounds, or None when geometry is unknown."""
    source = getattr(bank, "radiation_source", None)
    if source is None:
        return None
    cached = getattr(source, "_render_bounds", None)
    if cached is not None:
        return cached
    return _source_bounds(source)


def _source_bounds(source):
    poses = getattr(source, "poses", None)
    if poses:
        return _posed_bounds(source, poses)
    return _unposed_bounds(source)


def _unposed_bounds(source):
    apertures = getattr(source, "apertures", ())
    if not apertures:
        return None
    return _aperture_bounds(apertures)


def _posed_bounds(source, poses):
    result = _accumulate_bounds(source, poses)
    if result is not None:
        object.__setattr__(source, "_render_bounds", result)
    return result


def _accumulate_bounds(source, poses):
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    apertures = getattr(source.base, "apertures", ())
    anchors = getattr(source.base, "anchors", ())
    for index, pose in enumerate(poses):
        radius = _indexed_radius(apertures, anchors, index)
        if radius is None:
            return None
        low, high = _expand_bounds(
            low, high, _pose_position_bounds(source, index, pose), radius)
    return _bounds_result(low, high)


def _pose_position_bounds(source, index, pose):
    cached = getattr(source, "position_bounds", None)
    if cached is not None:
        return cached[index]
    return _bounds(pose[:, :3])


def _indexed_radius(apertures, anchors, index):
    aperture = apertures[index] if index < len(apertures) else None
    anchor = anchors[index] if index < len(anchors) else None
    return _component_radius(aperture, anchor)


def _aperture_bounds(apertures):
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for aperture in apertures:
        bounds = _expand_aperture(low, high, aperture)
        if bounds is None:
            return None
        low, high = bounds
    return _bounds_result(low, high)


def _expand_aperture(low, high, aperture):
    points = _aperture_points(aperture)
    if points is None:
        return None
    if len(points):
        return _expand_bounds(low, high, _bounds(points), 0.0)
    return low, high


def _component_radius(aperture, anchor) -> float | None:
    if aperture is not None:
        return _aperture_radius(aperture)
    return _anchor_radius(anchor)


def _anchor_radius(anchor) -> float | None:
    if anchor is None:
        return None
    values = np.asarray(anchor, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        return None
    return float(np.linalg.norm(values))


def _aperture_radius(aperture) -> float | None:
    points = _aperture_points(aperture)
    if points is None:
        return None
    if not len(points):
        return 0.0
    return float(np.max(np.linalg.norm(points, axis=1)))


def _aperture_points(aperture, depth: int = 0):
    """All descendant points; any unknown descendant makes bounds unknown."""
    if aperture is None or depth > 4:
        return None
    if hasattr(aperture, "rotation") and hasattr(aperture, "base"):
        return _posed_points(aperture, depth)
    return _composite_points(aperture, depth)


def _posed_points(aperture, depth):
    points = _aperture_points(aperture.base, depth + 1)
    if points is None:
        return None
    return points @ aperture.rotation.T + aperture.translation


def _composite_points(aperture, depth):
    direct = _direct_points(aperture)
    children = _aperture_children(aperture)
    parts = _direct_parts(direct)
    if not parts and not children:
        return None
    descendants = _child_points(children, depth)
    if descendants is None:
        return None
    return np.concatenate(parts + descendants, axis=0)


def _direct_parts(direct):
    return [] if direct is None else [direct]


def _child_points(children, depth):
    parts = []
    for child in children:
        points = _aperture_points(child, depth + 1)
        if points is None:
            return None
        parts.append(points)
    return parts


def _surface_points(aperture, points):
    sides = getattr(aperture, "sides", ((0.0, 0.0),))
    shifted = [points + z * np.array((0.0, 0.0, 1.0))
               for z, _weight in sides]
    return np.concatenate(shifted, axis=0)


def _direct_points(aperture):
    points = getattr(aperture, "points", None)
    if points is not None:
        values = np.asarray(points, dtype=float)
        if values.ndim == 2 and values.shape[1] == 3:
            return _surface_points(aperture, values)
        return None
    return _geometry_points(aperture)


def _geometry_points(aperture):
    builder = _geometry_builder(aperture)
    if builder is None:
        return _other_geometry_points(aperture)
    return builder(aperture)


def _geometry_builder(aperture):
    from ..physics.radiation import (
        CircularPlateAperture, PlateAperture,
    )

    cases = ((PlateAperture, _plate_points),
             (CircularPlateAperture, _circular_points))
    for kind, builder in cases:
        if isinstance(aperture, kind):
            return builder
    return None


def _other_geometry_points(aperture):
    empty = _empty_geometry_points(aperture)
    if empty is not None:
        return empty
    if type(aperture).__name__ == "WallAperture":
        return _wall_points(aperture)
    return None


def _empty_geometry_points(aperture):
    kinds = {"_SilentAperture", "GroupedAperture"}
    if type(aperture).__name__ in kinds:
        if not getattr(aperture, "groups", ()):
            return np.empty((0, 3))
    return None


def _plate_points(aperture):
    from ..physics.radiation import _plane_axes

    first, second = _plane_axes(aperture.normal)
    x, y = np.asarray(aperture.dims_m)[:2] / 2.0
    corners = np.array(((-x, -y), (-x, y), (x, -y), (x, y)))
    points = (aperture.position + corners[:, :1] * first
              + corners[:, 1:] * second)
    sides = np.array([z for z, _weight in aperture.sides])
    return (points[None, :, :] + sides[:, None, None]
            * aperture.normal).reshape(-1, 3)


def _circular_points(aperture):
    angles = np.arange(4) * np.pi / 2.0
    ring = aperture.radius_m * np.column_stack((
        np.cos(angles), np.sin(angles), np.zeros(4)))
    sides = np.array([z for z, _weight in aperture.sides])
    return (ring[None, :, :] + sides[:, None, None]
            * np.array((0.0, 0.0, 1.0))).reshape(-1, 3)


def _wall_points(aperture):
    x = aperture.basis.width / 2.0
    return np.array(((-x, 0.0, 0.0), (x, 0.0, 0.0),
                     (-x, 0.0, aperture.basis.height),
                     (x, 0.0, aperture.basis.height)))


def _aperture_children(aperture):
    named = tuple(getattr(aperture, name, None) for name in (
        "surface", "base", "boundary", "modal"))
    rigid = tuple(getattr(aperture, "rigid", ()))
    groups = tuple(child for _indices, child in getattr(
        aperture, "groups", ()))
    return tuple(child for child in named + rigid + groups
                 if child is not None)


def _bounds_result(low, high):
    return (low, high) if _valid_bounds(low, high) else None


def _valid_bounds(low, high):
    return bool(np.all(np.isfinite(low)) and np.all(np.isfinite(high))
                and np.all(low <= high))


def _bounds(points):
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        return None
    if not np.all(np.isfinite(values)):
        return None
    return np.min(values, axis=0), np.max(values, axis=0)


def _expand_bounds(low, high, bounds, radius: float):
    if bounds is None:
        return low, high
    return np.minimum(low, bounds[0] - radius), np.maximum(
        high, bounds[1] + radius)


def bound_distance(first, second) -> float:
    """Maximum distance between two axis-aligned boxes."""
    first_low, first_high = first
    second_low, second_high = second
    maximum = 0.0
    for left in (first_low, first_high):
        for right in (second_low, second_high):
            maximum = max(maximum, float(np.linalg.norm(left - right)))
    return maximum

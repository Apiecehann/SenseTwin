"""Forward assembled frequency rows through composed radiation apertures."""
from __future__ import annotations

import numpy as np

from .aperture_pose import PosedAperture
from .graph.boundary_aperture import BoundaryAperture
from .graph.drive_calibration import GroupedAperture
from .graph.frame3d_aperture import FrameAperture
from .graph.plate_rigid import _Coordinates, _SilentAperture


_COLUMN_HANDLERS = {
    PosedAperture: lambda aperture, values: _columns(aperture.base, values),
    BoundaryAperture: lambda aperture, values: (
        _columns(aperture.base, values) + _columns(aperture.boundary, values)),
    _Coordinates: lambda aperture, values: sum(
        _columns(each, values) for each in (*aperture.rigid, aperture.modal)),
    GroupedAperture: lambda aperture, values: aperture.size,
    FrameAperture: lambda aperture, values: _columns(aperture.surface, values),
    _SilentAperture: lambda aperture, values: 1,
}


def _columns(aperture, values):
    from . import radiation_track as track

    surfaces = track._surfaces(aperture, values)
    if surfaces is not None:
        return _surface_columns(surfaces)
    handler = _column_handler(aperture)
    return None if handler is None else handler(aperture, values)


def _surface_columns(surfaces):
    return len(surfaces[0].modes) if surfaces else 0


def _column_handler(aperture):
    for kind, handler in _COLUMN_HANDLERS.items():
        if isinstance(aperture, kind):
            return handler
    return None


def _project(track, aperture, values, positions, receiver_at, sample_rate,
             track_geometry, effective_modes):
    return track.project_aperture_track(
        aperture, values, positions, receiver_at, sample_rate,
        track_geometry=track_geometry, effective_modes=effective_modes)


def _posed(aperture, values, positions, receiver_at, sample_rate,
           track_geometry, effective_modes):
    from . import radiation_track as track

    return track._posed(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes)


def _boundary(aperture, values, positions, receiver_at, sample_rate,
              track_geometry, effective_modes):
    from . import radiation_track as track

    first = _columns(aperture.base, values)
    parts = (
        _project(track, aperture.base, values, positions, receiver_at,
                 sample_rate, track_geometry, effective_modes[:, :first]),
        _project(track, aperture.boundary, values, positions, receiver_at,
                 sample_rate, track_geometry, effective_modes[:, first:]),
    )
    track.flush_nodes()
    return np.sum(parts, axis=0)


def _coordinates(aperture, values, positions, receiver_at, sample_rate,
                 track_geometry, effective_modes):
    from . import radiation_track as track

    parts, first = [], 0
    for each in (*aperture.rigid, aperture.modal):
        last = first + _columns(each, values)
        parts.append(_project(
            track, each, values, positions, receiver_at, sample_rate,
            track_geometry, effective_modes[:, first:last]))
        first = last
    track.flush_nodes()
    return np.sum(parts, axis=0)


def _grouped(aperture, values, positions, receiver_at, sample_rate,
             track_geometry, effective_modes):
    from . import radiation_track as track

    out = np.zeros((len(values), len(positions)), dtype=complex)
    for indices, each in aperture.groups:
        local = _project(
            track, each, values, positions, receiver_at, sample_rate,
            track_geometry, effective_modes[:, indices])
        out += local
    track.flush_nodes()
    return out


def _frame(aperture, values, positions, receiver_at, sample_rate,
           track_geometry, effective_modes):
    from . import radiation_track as track

    local_modes = (effective_modes @ aperture.inverse)
    local = _project(
        track, aperture.surface, values, positions, receiver_at, sample_rate,
        track_geometry, local_modes)
    track.flush_nodes()
    return local


_HANDLERS = {
    PosedAperture: _posed,
    BoundaryAperture: _boundary,
    _Coordinates: _coordinates,
    GroupedAperture: _grouped,
    FrameAperture: _frame,
}


def project_effective(aperture, values, positions, receiver_at, sample_rate,
                      track_geometry, effective_modes):
    """Project sliced rows, or return None for the legacy full contraction."""
    if _columns(aperture, values) != effective_modes.shape[1]:
        return None
    handler = _effective_handler(aperture)
    if handler is None:
        return None
    return handler(
        aperture, values, positions, receiver_at, sample_rate,
        track_geometry, effective_modes)


def _effective_handler(aperture):
    for kind, handler in _HANDLERS.items():
        if isinstance(aperture, kind):
            return handler
    return None


def _posed_children(aperture, _values, indices):
    return ((aperture.base, indices),)


def _boundary_children(aperture, values, indices):
    first = _columns(aperture.base, values)
    return ((aperture.base, indices[:first]),
            (aperture.boundary, indices[first:]))


def _coordinate_children(aperture, values, indices):
    children, first = [], 0
    for each in (*aperture.rigid, aperture.modal):
        last = first + _columns(each, values)
        children.append((each, indices[first:last]))
        first = last
    return children


def _grouped_children(aperture, _values, indices):
    return tuple((each, indices[list(group)])
                 for group, each in aperture.groups)


def _frame_children(aperture, _values, indices):
    return ((aperture.surface, indices),)


_LEAF_CHILDREN = {
    PosedAperture: _posed_children,
    BoundaryAperture: _boundary_children,
    _Coordinates: _coordinate_children,
    GroupedAperture: _grouped_children,
    FrameAperture: _frame_children,
}


def _leaf_slices(aperture, values, indices):
    """Return supported surface leaves and their effective-column slices."""
    from .radiation import (
        CircularPlateAperture, PlateAperture, SurfaceAperture,
    )

    if isinstance(aperture, _SilentAperture):
        return ()
    if isinstance(aperture, (PlateAperture, CircularPlateAperture,
                             SurfaceAperture)):
        return ((aperture, indices),)
    handler = next((handler for kind, handler in _LEAF_CHILDREN.items()
                    if isinstance(aperture, kind)), None)
    if handler is None:
        return None
    leaves = []
    for child, columns in handler(aperture, values, indices):
        nested = _leaf_slices(child, values, columns)
        if nested is None:
            return None
        leaves.extend(nested)
    return tuple(leaves)

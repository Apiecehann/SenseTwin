"""Exact fixed-receiver tracks for piecewise-constant component poses."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR
from .radiation_warp import flush_nodes


def fixed_component_track(pose, positions, receiver_at, sample_rate, aperture,
                          frequencies, static, track, mode_count):
    """Reuse static projections outside retarded pose-seam neighborhoods."""
    count = len(pose)
    out = np.zeros((mode_count, count), dtype=complex)
    if _constant(aperture, pose):
        out[:] = static(pose[0])[:, None]
        return out
    runs = _runs(pose)
    margin = _margin(pose, positions[0], aperture, frequencies, sample_rate)
    safe = _safe_runs(runs, margin, count)
    for index, (start, stop) in enumerate(runs):
        _fill_run(out, pose, static, safe, start, stop)
    _fill_seams(out, pose, positions, receiver_at, sample_rate, runs, safe,
                margin, track)
    return out


def _safe_runs(runs, margin, count):
    safe = np.ones(count, dtype=bool)
    for start, _stop in runs[1:]:
        safe[max(0, start - margin):start + margin] = False
    return safe


def _runs(pose):
    changes = np.flatnonzero(np.any(pose[1:] != pose[:-1], axis=1)) + 1
    bounds = np.concatenate(([0], changes, [len(pose)]))
    return tuple((int(start), int(stop))
                 for start, stop in zip(bounds[:-1], bounds[1:]))


def _fill_run(out, pose, static, safe, start, stop):
    active = np.flatnonzero(safe[start:stop])
    if not len(active):
        return
    first = start + int(active[0])
    last = start + int(active[-1]) + 1
    out[:, first:last] = static(pose[start])[:, None]


def _fill_seams(out, pose, positions, receiver_at, sample_rate, runs, safe,
                margin, track):
    unsafe = np.flatnonzero(~safe)
    if not len(unsafe):
        return
    groups = np.split(unsafe, np.flatnonzero(np.diff(unsafe) > 1) + 1)
    for group in groups:
        start = max(0, int(group[0]) - margin)
        stop = min(len(pose), int(group[-1]) + 1 + margin)
        local = track(start, stop)
        flush_nodes()
        out[:, start:stop] = local


def _margin(pose, receiver, aperture, frequencies, sample_rate):
    distance = np.max(np.linalg.norm(pose[:, :3] - receiver, axis=1))
    distance += _radius(aperture, frequencies)
    return max(2, int(np.ceil(distance / C_AIR * sample_rate)) + 2)


def _constant(aperture, pose):
    return aperture is None or np.all(pose == pose[0])


def _posed_radius(aperture, frequencies):
    return _radius(aperture.base, frequencies) + float(
        np.linalg.norm(aperture.translation))


def _coordinate_radius(aperture, frequencies):
    return max((_radius(each, frequencies)
                for each in (*aperture.rigid, aperture.modal)), default=0.0)


def _boundary_radius(aperture, frequencies):
    return max(_radius(aperture.base, frequencies),
               _radius(aperture.boundary, frequencies))


def _grouped_radius(aperture, frequencies):
    return max((_radius(each, frequencies)
                for _, each in aperture.groups), default=0.0)


def _frame_radius(aperture, frequencies):
    return _radius(aperture.surface, frequencies)


def _zero_radius(aperture):
    from .graph.plate_rigid import _SilentAperture

    return aperture is None or isinstance(aperture, _SilentAperture)


def _handler_radius(aperture, frequencies):
    from .aperture_pose import PosedAperture
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates

    handlers = (
        (PosedAperture, _posed_radius),
        (_Coordinates, _coordinate_radius),
        (BoundaryAperture, _boundary_radius),
        (GroupedAperture, _grouped_radius),
        (FrameAperture, _frame_radius),
    )
    for kind, handler in handlers:
        if isinstance(aperture, kind):
            return handler(aperture, frequencies)
    return None


def _surface_radius(aperture, frequencies):
    from .radiation_surfaces import _surfaces

    surfaces = _surfaces(aperture, np.asarray([np.max(frequencies)]))
    if not surfaces:
        return 0.0
    return max(float(np.max(np.linalg.norm(
        surface.points, axis=1))) for surface in surfaces)


def _radius(aperture, frequencies):
    if _zero_radius(aperture):
        return 0.0
    handled = _handler_radius(aperture, frequencies)
    if handled is not None:
        return handled
    return _surface_radius(aperture, frequencies)

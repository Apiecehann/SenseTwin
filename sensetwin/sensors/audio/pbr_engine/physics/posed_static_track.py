"""Exact fixed-receiver tracks for piecewise-constant component poses."""
from __future__ import annotations

import numpy as np

from ..core.constants import C_AIR
from .radiation_warp import flush_nodes

# Bound moving-geometry working sets while amortizing per-seam GPU launches.
_MAX_TRACK_SECONDS = 0.25
_MAX_TRACK_SAMPLES = 12_000


def fixed_component_track(pose, positions, receiver_at, sample_rate, aperture,
                          frequencies, static, track, mode_count):
    """Reuse static runs and bound nearby moving-seam batch working sets."""
    count = len(pose)
    out = np.zeros((mode_count, count), dtype=complex)
    if _constant(aperture, pose):
        out[:] = static(pose[0])[:, None]
        return out
    runs, safe, _unsafe, margin, reusable = fixed_track_plan(
        pose, positions[0], aperture, frequencies, sample_rate)
    covered = _fill_seams(
        out, pose, positions, receiver_at, sample_rate, runs, safe, margin,
        track)
    fill_static_runs(out, pose, static, runs, reusable)
    return out


def fixed_track_plan(pose, receiver, aperture, frequencies, sample_rate):
    """Share exact run boundaries and seam margins with compact projection."""
    runs = _runs(pose)
    margin = _margin(pose, receiver, aperture, frequencies, sample_rate)
    safe = _safe_runs(runs, margin, len(pose))
    covered = _covered_samples(len(pose), safe, margin, sample_rate)
    reusable = safe & ~covered
    return runs, safe, np.flatnonzero(~reusable), margin, reusable


def _covered_samples(count, safe, margin, sample_rate):
    covered = np.zeros(count, dtype=bool)
    for start, stop in _seam_batches(
            _unsafe_groups(safe), margin, count, sample_rate):
        covered[start:stop] = True
    return covered


def fill_static_runs(out, pose, static, runs, safe):
    """Broadcast one fixed-pose projection over each reusable run."""
    for start, stop in runs:
        _fill_run(out, pose, static, safe, start, stop)


def compact_indices(sample_indices, count):
    """Validate sorted unique sample indices for compact device projection."""
    indices = np.asarray(sample_indices)
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= count)
            or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("compact sample indices must be sorted and unique")
    return indices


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
    covered = np.zeros(len(pose), dtype=bool)
    groups = _unsafe_groups(safe)
    if not groups:
        return covered
    batches = _seam_batches(groups, margin, len(pose), sample_rate)
    for start, stop in batches:
        local = track(start, stop)
        flush_nodes()
        out[:, start:stop] = local
        covered[start:stop] = True
    return covered


def _unsafe_groups(safe):
    unsafe = np.flatnonzero(~safe)
    if not len(unsafe):
        return ()
    return np.split(unsafe, np.flatnonzero(np.diff(unsafe) > 1) + 1)


def _seam_batches(groups, margin, count, sample_rate):
    """Bridge only cheap gaps and never exceed the moving-track budget."""
    duration = int(round(sample_rate * _MAX_TRACK_SECONDS))
    limit = max(1, min(_MAX_TRACK_SAMPLES, duration))
    chunks = _seam_chunks(groups, margin, count, limit)
    batch = None
    for start, stop in chunks:
        if _joins_batch(batch, start, stop, margin, limit):
            batch = (batch[0], stop)
            continue
        yield from _finished_batch(batch)
        first = _batch_start(batch, start)
        batch = (first, stop)
    yield from _finished_batch(batch)


def _seam_chunks(groups, margin, count, limit):
    for group in groups:
        start = max(0, int(group[0]) - margin)
        stop = min(count, int(group[-1]) + 1 + margin)
        yield from _bounded_chunks(start, stop, limit)


def _bounded_chunks(start, stop, limit):
    while start < stop:
        end = min(stop, start + limit)
        yield start, end
        start = end


def _joins_batch(batch, start, stop, margin, limit):
    """Bridge gaps costing at most one margin, within the total span cap."""
    return (batch is not None and start - batch[1] <= margin
            and stop - batch[0] <= limit)


def _finished_batch(batch):
    return () if batch is None else (batch,)


def _batch_start(batch, start):
    return start if batch is None else max(start, batch[1])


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

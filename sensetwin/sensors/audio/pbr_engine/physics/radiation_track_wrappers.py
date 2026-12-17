"""Composed-aperture dispatch for sample-tracked radiation projection."""
from __future__ import annotations

import numpy as np


def component_track_tasks(aperture, frequencies, block, receiver_at,
                          sample_rate, output, *, pose=None, times=None,
                          receiver_track=None):
    """Plan effective leaf contractions into an existing component output."""
    effective = np.asarray(block, dtype=complex).T
    leaves = _component_leaves(aperture, frequencies, effective)
    if leaves is None:
        return None
    if pose is not None:
        from .radiation_moving_geometry_warp import _subsonic_bound

        if not all(_subsonic_bound(surface.points, pose)
                   for surface, _modes in leaves):
            return None
    if pose is None:
        receiver_at = _posed_sampler(aperture, receiver_at)
    else:
        pose = _posed_geometry(aperture, pose)
    if times is None:
        times = np.arange(output.shape[1], dtype=float) / sample_rate
    tasks = [_leaf_task(surface, modes, frequencies, receiver_at,
                        sample_rate, output, times, pose, receiver_track)
             for surface, modes in leaves]
    return None if any(task is None for task in tasks) else tasks


def _component_leaves(aperture, frequencies, effective):
    from .radiation_track_effective import _leaf_slices

    if not _batchable_aperture(aperture):
        return None
    leaves = _leaf_slices(
        aperture, frequencies, np.arange(effective.shape[1]))
    if leaves is None:
        return None
    result = []
    for leaf, columns in leaves:
        surface = _component_surface(leaf, frequencies)
        if surface is None or len(columns) != surface.modes.shape[0]:
            return None
        result.append((surface, effective[:, columns]))
    return result


def _batchable_aperture(aperture, allow_posed=True):
    from .aperture_pose import PosedAperture
    from .graph.frame3d_aperture import FrameAperture

    if isinstance(aperture, FrameAperture):
        return False
    if isinstance(aperture, PosedAperture):
        return allow_posed and _batchable_aperture(aperture.base, True)
    children = []
    for name in ("base", "boundary", "surface", "rigid", "modal"):
        value = getattr(aperture, name, None)
        children.extend(value if isinstance(value, (tuple, list)) else (value,))
    groups = getattr(aperture, "groups", ())
    children.extend(child for _indices, child in groups)
    return all(child is None or _batchable_aperture(child)
               for child in children)


def _posed_sampler(aperture, receiver_at):
    from .aperture_pose import PosedAperture

    while isinstance(aperture, PosedAperture):
        inner = receiver_at
        receiver_at = lambda values, pose=aperture, inner=inner: (
            pose.local_receiver(inner(values)))
        aperture = aperture.base
    return receiver_at


def _posed_geometry(aperture, geometry):
    from .aperture_pose import PosedAperture

    while isinstance(aperture, PosedAperture):
        geometry = aperture.track_geometry(geometry)
        aperture = aperture.base
    return geometry


def _component_surface(leaf, frequencies):
    from .radiation_track import _surfaces

    surfaces = _surfaces(leaf, frequencies)
    if surfaces is None or len(surfaces) != 1:
        return None
    return surfaces[0]


def _leaf_task(surface, modes, frequencies, receiver_at, sample_rate, output,
               times, pose, receiver_track):
    projected = modes @ surface.modes
    projected *= (surface.prefactor * frequencies)[:, None]
    task = dict(frequencies=frequencies, weights=surface.weights,
                modes=projected, points=surface.points, times=times,
                sample_rate=sample_rate,
                mode_kind="frequency", output=output)
    if receiver_track is None:
        task["receiver_at"] = receiver_at
    else:
        task["receiver_track"] = receiver_track
    if pose is not None:
        task["track_geometry"] = pose
    return task


def batch_gain_component(source, index, aperture, block, amplitude, anchor,
                         positions, receiver_at, sample_rate, pose, fixed):
    """Return one component output and its deferred ragged task requests."""
    from .posed_radiation_geometry import _track_component

    if aperture is None:
        part = _track_component(
            source.base, aperture, block, amplitude, anchor, positions,
            receiver_at, sample_rate, pose)
        return part, [], []
    if not fixed:
        return _batch_moving_component(
            source, aperture, block, positions, receiver_at, sample_rate,
            pose)
    return _batch_fixed_component(
        source, index, aperture, block, positions, receiver_at, sample_rate,
        pose)


def _batch_moving_component(source, aperture, block, positions, receiver_at,
                            sample_rate, pose):
    from .posed_radiation_geometry import _component_geometry

    geometry = _component_geometry(
        pose, positions, receiver_at, sample_rate, 0, len(positions), None)
    part = np.zeros((len(source.base.frequencies), len(positions)),
                    dtype=complex)
    tasks = component_track_tasks(
        aperture, source.base.frequencies, block, receiver_at, sample_rate,
        part, pose=geometry)
    return None if tasks is None else (part, tasks, [])


def _batch_fixed_component(source, index, aperture, block, positions,
                           receiver_at, sample_rate, pose):
    if source.constant_poses[index]:
        return _batch_constant_component(
            source, index, aperture, block, positions, pose[0])
    from .posed_static_track import fixed_track_plan

    runs, safe, _unsafe, margin, reusable = fixed_track_plan(
        pose, positions[0], aperture, source.base.frequencies, sample_rate)
    requests = _fixed_batch_requests(
        pose, runs, safe, margin, reusable, sample_rate)
    return _materialize_fixed_requests(
        source, requests, aperture, block, positions[0], sample_rate,
        len(positions))


def _batch_constant_component(source, index, aperture, block, positions, row):
    entry = source._constant_gains.get(index)
    if entry is not None and entry[0] == tuple(positions[0]):
        gain = np.broadcast_to(
            entry[1][:, None], (len(source.base.frequencies), len(positions)))
        return gain, [], []
    count = len(source.base.frequencies)
    part = np.zeros((count, len(positions)), dtype=complex)
    gain = np.zeros((count, 1), dtype=complex)
    from .posed_radiation_geometry import _local_receiver

    local = _local_receiver(positions[0], row)
    tasks = component_track_tasks(
        aperture, source.base.frequencies, block, _fixed_sampler(local),
        1.0, gain, times=np.zeros(1))
    return None if tasks is None else (part, tasks, [(gain, part)])


def _fixed_batch_requests(pose, runs, safe, margin, reusable, sample_rate):
    from .posed_static_track import _seam_batches, _unsafe_groups

    requests = []
    for start, stop in runs:
        active = np.flatnonzero(reusable[start:stop])
        if len(active):
            first = start + int(active[0])
            last = start + int(active[-1]) + 1
            requests.append(("static", (
                (slice(None), slice(first, last)), pose[start])))
    for start, stop in _seam_batches(
            _unsafe_groups(safe), margin, len(pose), sample_rate):
        first = max(0, start - margin)
        requests.append(("track", (start, stop, first, pose[first:stop])))
    return requests


def _materialize_fixed_requests(source, requests, aperture, block, receiver,
                               sample_rate, count):
    part = np.zeros((len(source.base.frequencies), count), dtype=complex)
    tasks, copies, plans = [], [], []
    for kind, value in requests:
        plan = _plan_fixed_request(
            source, kind, value, aperture, block, receiver, sample_rate, part)
        if plan is None:
            return None
        plans.append(plan)
    for _output, local_tasks, copy in plans:
        tasks.extend(local_tasks)
        if copy is not None:
            copies.append(copy)
    return part, tasks, copies


def _plan_fixed_request(source, kind, value, aperture, block, receiver,
                        sample_rate, part):
    sampler = _fixed_sampler(receiver)
    if kind == "static":
        target, row = value
        from .posed_radiation_geometry import _local_receiver

        local = _local_receiver(receiver, row)
        gain = np.zeros((len(source.base.frequencies), 1), dtype=complex)
        tasks = component_track_tasks(
            aperture, source.base.frequencies, block,
            _fixed_sampler(local), 1.0,
            gain, times=np.zeros(1))
        copy = None if tasks is None else (gain, part[target])
        return None if tasks is None else (gain, tasks, copy)
    start, stop, first, pose = value
    output = part[:, start:stop]
    absolute = np.arange(start, stop, dtype=float) / sample_rate
    times = absolute - first / sample_rate
    from .posed_geometry import _TrackGeometry

    world = sampler(absolute)
    geometry = _TrackGeometry(pose, times, world, sample_rate)
    tasks = component_track_tasks(
        aperture, source.base.frequencies, block, sampler, sample_rate,
        output, pose=geometry, times=times, receiver_track=world)
    return None if tasks is None else (output, tasks, None)


def _fixed_sampler(receiver):
    return lambda times: np.broadcast_to(
        receiver, np.shape(times) + (3,))


def execute_component_tasks(tasks):
    """Submit bounded ragged chunks without per-component host flushes."""
    from .radiation_batch import execute_window

    limit = 128 * 1024**2
    start, size = 0, 0
    for index, task in enumerate(tasks):
        task_size = task["modes"].nbytes
        if index > start and size + task_size > limit:
            execute_window(tasks[start:index], backend="auto")
            start, size = index, 0
        size += task_size
    execute_window(tasks[start:], backend="auto")


def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None, out=None):
    from . import radiation_track as track
    from .aperture_pose import PosedAperture
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates, _SilentAperture

    cases = (
        (_SilentAperture, track._silent),
        (PosedAperture, track._posed),
        (BoundaryAperture, track._boundary),
        (_Coordinates, track._coordinates),
        (GroupedAperture, track._grouped),
        (FrameAperture, track._frame),
    )
    for kind, project in cases:
        if isinstance(aperture, kind):
            return project(aperture, frequencies, receivers, receiver_at,
                           sample_rate, track_geometry, out)
    return None

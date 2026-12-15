"""Track and fallback geometry helpers for posed assembled radiation."""
from __future__ import annotations

import numpy as np

from .listener import _distance
from .posed_geometry import _TrackGeometry, _rotate
from .posed_track import pose_at
from .posed_static_track import compact_indices
from .radiation_utils import validate_fallback_receiver


def _track_component(base, aperture, block, amplitude, anchor, receivers,
                      receiver_at, sample_rate, pose, span=None,
                      geometry=None):
    start, stop = _component_span(span, len(receivers))
    current = receivers[start:stop]
    if aperture is None:
        return _track_fallback(
            base, block, amplitude, anchor, current, sample_rate,
            pose[start:stop])
    geometry = _component_geometry(
        pose, receivers, receiver_at, sample_rate, start, stop, geometry)
    world = geometry.world
    effective = np.asarray(block, dtype=complex).T
    return base._project_track(
        aperture, world, receiver_at, sample_rate, track_geometry=geometry,
        effective_modes=effective)


def _component_geometry(pose, receivers, receiver_at, sample_rate, start, stop,
                        geometry):
    if geometry is not None:
        return geometry
    if len(pose) != len(receivers):
        raise ValueError("component pose tracks must align with receivers")
    times = np.arange(start, stop, dtype=float) / sample_rate
    world = _positions(receiver_at(times), "receiver")
    return _TrackGeometry(pose, times, world, sample_rate)


def _component_span(span, count):
    return (0, count) if span is None else span


def _track_fallback(base, block, amplitude, anchor, receivers, sample_rate,
                    pose):
    if not np.any(amplitude):
        return np.zeros((base.mode_count, len(receivers)), dtype=complex)
    validate_fallback_receiver(receivers, amplitude)
    local_anchor = _required_anchor(anchor)
    times = np.arange(len(receivers), dtype=float) / sample_rate
    positions, quaternions = pose_at(pose, times, sample_rate)
    world = _world_anchor(local_anchor, positions, quaternions)
    distances = _distance(receivers, world)
    return (block.T @ amplitude)[:, None] / distances[None, :]


def _local_receiver(receiver, pose):
    return _rotate(receiver - pose[:3], pose[3:], inverse=True)


def _world_point(point, pose):
    return pose[:3] + _rotate(point, pose[3:])


def _world_anchor(point, positions, quaternions):
    return positions + _rotate(point, quaternions)


def _required_anchor(anchor):
    if anchor is None:
        raise ValueError("Spatial radiation needs a source anchor")
    return _position(anchor, "fallback anchor")


def _position(values, name):
    out = np.asarray(values, dtype=float)
    if out.shape != (3,) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a finite position triple")
    return out


def _positions(values, name):
    out = np.asarray(values, dtype=float)
    if out.ndim < 1 or out.shape[-1] != 3:
        raise ValueError(f"{name} must end in three coordinates")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite")
    return out


def supported_track_geometry(aperture, frequencies, receivers, receiver_at,
                              sample_rate, pose, effective_modes,
                              sample_indices=None):
    """Validate every leaf for a whole window or compact unsafe samples."""
    from . import radiation_track_device as device

    try:
        capability = _track_capability(
            device, aperture, frequencies, receivers, receiver_at, sample_rate,
            pose, effective_modes, sample_indices)
    except (device._UnsupportedDevice, RuntimeError, ValueError) as error:
        if not device._fallback(error):
            raise
        return None
    return _budgeted_geometry(device, capability, frequencies, receiver_at,
                              sample_rate)


def _track_capability(device, aperture, frequencies, receivers, receiver_at,
                      sample_rate, pose, effective_modes, sample_indices):
    modes = _required_modes(device, aperture, frequencies, effective_modes)
    surfaces = _required_surfaces(aperture, frequencies, modes, device)
    geometry = _sample_geometry(
        pose, receivers, receiver_at, sample_rate, sample_indices)
    from .radiation_moving_geometry_warp import _base_view

    if _base_view(geometry) is None:
        raise device._UnsupportedDevice
    return geometry, surfaces, modes


def _required_modes(device, aperture, frequencies, effective_modes):
    from .radiation_track_effective import _columns

    if effective_modes is None or device._runtime() is None:
        raise device._UnsupportedDevice
    modes = np.asarray(effective_modes)
    valid = (modes.ndim == 2 and np.issubdtype(modes.dtype, np.number)
             and _columns(aperture, frequencies) == modes.shape[1])
    if not valid:
        raise device._UnsupportedDevice
    return modes


def _required_surfaces(aperture, frequencies, modes, device):
    from .radiation_track_effective import _leaf_slices

    leaves = _leaf_slices(aperture, frequencies, np.arange(modes.shape[1]))
    if not leaves:
        raise device._UnsupportedDevice
    surfaces = []
    for each, indices in leaves:
        surfaces.append((_required_surface(each, frequencies, device), indices))
    return surfaces


def _required_surface(aperture, frequencies, device):
    from .radiation_track import _surfaces

    local = _surfaces(aperture, frequencies)
    if local is None or len(local) != 1:
        raise device._UnsupportedDevice
    return local[0]


def _sample_geometry(pose, receivers, receiver_at, sample_rate, sample_indices):
    if sample_indices is None:
        times = np.arange(len(receivers), dtype=float) / sample_rate
        world = _positions(receiver_at(times), "receiver")
    else:
        indices = compact_indices(sample_indices, len(receivers))
        times = indices.astype(float) / sample_rate
        world = np.ascontiguousarray(receivers[indices])
    return _TrackGeometry(pose, times, world, sample_rate)


def _budgeted_geometry(device, capability, frequencies, receiver_at,
                       sample_rate):
    geometry, surfaces, modes = capability
    supported = all(_budget_supported(
        device, surface, indices, frequencies, receiver_at, sample_rate,
        geometry, modes) for surface, indices in surfaces)
    return geometry if supported else None


def _budget_supported(device, surface, indices, frequencies, receiver_at,
                      sample_rate, geometry, modes):
    times = geometry.times
    local = device._payload(
        surface.points, geometry.world, times, receiver_at, sample_rate,
        geometry)
    local_modes = device._modes(surface, modes[:, indices])
    limit = device._node_limit(local, surface, local_modes, frequencies,
                               len(times))
    return limit is not None

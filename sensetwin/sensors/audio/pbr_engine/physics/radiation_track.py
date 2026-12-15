"""Direct Rayleigh projection at static or sample-tracked microphones."""
from __future__ import annotations

import numpy as np

from .radiation import PresetAperture
from .radiation_track_blocks import (
    _block_sizes, _projected_modes, accumulate_blocks)
from .radiation_warp import defer_scale, flush_nodes, node_batch
from .radiation_surfaces import (  # noqa: F401  (re-exported for callers)
    _Surface, _circular_modes, _circular_surface, _plate_modes,
    _plate_surface, _surface, _surface_modes, _surfaces, _wall_surface,
    _wall_surfaces,
)

def _frequencies(values) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if out.ndim != 1 or not np.all(np.isfinite(out)):
        raise ValueError("frequencies must be a finite one-dimensional array")
    return out

def _distance(offset) -> np.ndarray:
    squared = np.sum(offset * offset, axis=-1)
    if np.any(squared <= 0.0) or not np.all(np.isfinite(squared)):
        raise ValueError("a microphone must be a finite nonzero distance away")
    return np.sqrt(squared)

def _retarded_distance(points, receivers, times, receiver_at, sample_rate,
                       track_geometry=None):
    if track_geometry is not None:
        from .radiation_moving_geometry_warp import dispatch_moving_distance

        return dispatch_moving_distance(
            points, receivers, times, receiver_at, sample_rate, track_geometry)
    from .radiation_geometry_warp import dispatch_static_distance

    return dispatch_static_distance(
        points, receivers, times, receiver_at, sample_rate)


def _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out, track_geometry=None, effective_modes=None):
    node_count = len(surface.points)
    nodes, _ = _block_sizes(node_count, len(times), len(frequencies))
    plan = _moving_plan(
        surface.points, receivers, times, receiver_at, sample_rate,
        track_geometry)
    modes = _projected_modes(surface, effective_modes)
    scalar = lambda points: _retarded_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry)
    fallback = plan.fallback if plan is not None else None
    accumulate_blocks(
        surface, frequencies, modes, out, plan, nodes, scalar, fallback)


def _moving_plan(points, receivers, times, receiver_at, sample_rate,
                 track_geometry):
    if track_geometry is None:
        return None
    from .radiation_moving_geometry_warp import prepare_moving_distance

    return prepare_moving_distance(
        points, receivers, times, receiver_at, sample_rate, track_geometry)


def _surface_times(sample_count, sample_rate, track_geometry):
    return (track_geometry.times if track_geometry is not None
            else np.arange(sample_count, dtype=float) / sample_rate)

def _project_surface(surface, frequencies, receivers, receiver_at,
                      sample_rate, sample_count, track_geometry=None,
                      effective_modes=None):
    times = _surface_times(sample_count, sample_rate, track_geometry)
    from .radiation_track_device import project_moving_surface

    out = project_moving_surface(
        surface, frequencies, receivers, receiver_at, sample_rate, times,
        track_geometry, effective_modes)
    if out is None:
        shape = (len(frequencies), sample_count)
        if effective_modes is None:
            shape += (_projected_modes(surface, effective_modes).shape[0],)
        out = np.zeros(shape, dtype=complex)
        if not out.size:
            return out
        _accumulate(surface, frequencies, receivers, times, receiver_at,
                    sample_rate, out, track_geometry, effective_modes)
    scale = surface.prefactor * frequencies
    scale = scale.reshape((-1,) + (1,) * (out.ndim - 1))
    defer_scale(out, scale)
    return out

def _boundary(aperture, frequencies, receivers, receiver_at, sample_rate,
              track_geometry=None):
    parts = [
        project_aperture_track(aperture.base, frequencies, receivers,
                               receiver_at, sample_rate,
                               track_geometry=track_geometry),
        project_aperture_track(aperture.boundary, frequencies, receivers,
                               receiver_at, sample_rate,
                               track_geometry=track_geometry),
    ]
    flush_nodes()
    return np.concatenate(parts, axis=-1)
def _coordinates(aperture, frequencies, receivers, receiver_at, sample_rate,
                 track_geometry=None):
    parts = [project_aperture_track(each, frequencies, receivers,
                                    receiver_at, sample_rate,
                                    track_geometry=track_geometry)
             for each in aperture.rigid]
    parts.append(project_aperture_track(
        aperture.modal, frequencies, receivers, receiver_at, sample_rate,
        track_geometry=track_geometry))
    flush_nodes()
    return np.concatenate(parts, axis=-1)
def _grouped(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None):
    out = np.zeros((len(frequencies), len(receivers), aperture.size),
                   dtype=complex)
    parts = [
        (indices, project_aperture_track(
            each, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=track_geometry))
        for indices, each in aperture.groups
    ]
    flush_nodes()
    for indices, local in parts:
        out[..., indices] = local
    return out
def _frame(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None):
    local = project_aperture_track(aperture.surface, frequencies, receivers,
                                   receiver_at, sample_rate,
                                   track_geometry=track_geometry)
    flush_nodes()
    return np.einsum("ij,ftj->fti", aperture.inverse, local)

def _posed(aperture, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=None, effective_modes=None):
    from .aperture_pose import PosedAperture

    if not isinstance(aperture, PosedAperture):
        return None
    times = np.arange(len(receivers), dtype=float) / sample_rate
    if track_geometry is not None:
        return project_aperture_track(
            aperture.base, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=aperture.track_geometry(track_geometry),
            effective_modes=effective_modes)
    positions, local_at = aperture.local_geometry(
        receivers, receiver_at, times)
    return project_aperture_track(
        aperture.base, frequencies, positions, local_at, sample_rate,
        effective_modes=effective_modes)

def _silent(aperture, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=None):
    return np.zeros((len(frequencies), len(receivers), 1), dtype=complex)

def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate,
              track_geometry=None):
    from .radiation_track_wrappers import _wrapper as dispatch

    return dispatch(aperture, frequencies, receivers, receiver_at,
                    sample_rate, track_geometry)


def project_aperture(aperture, frequencies, receiver, *,
                     effective_modes=None) -> np.ndarray:
    """Project every coordinate at a fixed receiver."""
    values = _frequencies(frequencies)
    position = np.asarray(receiver, dtype=float)
    if position.shape != (3,):
        raise ValueError("receiver must have shape (3,)")
    receivers = np.broadcast_to(position, (1, 3))
    def fixed(times):
        return np.broadcast_to(position, times.shape + (3,))

    track = project_aperture_track(
        aperture, values, receivers, fixed, 1.0,
        effective_modes=effective_modes)
    return track[:, 0] if track.ndim == 2 else track[:, 0, :]
def _track_positions(receivers) -> np.ndarray:
    positions = np.asarray(receivers, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("receivers must have shape (n_samples, 3)")
    return positions
def _sample_rate(sample_rate):
    if not np.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError("sample_rate must be finite and positive")
def _track_sampler(receiver_at, sample_rate):
    if not callable(receiver_at):
        raise ValueError("receiver_at must be callable")
    _sample_rate(sample_rate)

def _varying_surfaces(surfaces, values, positions, receiver_at, sample_rate,
                      track_geometry=None, effective_modes=None):
    shape = (len(values), len(positions))
    if effective_modes is None:
        shape += (_projected_modes(surfaces[0], effective_modes).shape[0],)
    out = np.empty(shape, dtype=complex)
    parts = [
        _project_surface(
            surface, values[index:index + 1], positions, receiver_at,
            sample_rate, len(positions), track_geometry, effective_modes)
        for index, surface in enumerate(surfaces)
    ]
    flush_nodes()
    for index, part in enumerate(parts):
        out[index] = part
    return out
def _empty_surfaces(aperture, surfaces, sample_count, effective_modes=None):
    if effective_modes is not None:
        return np.empty((0, sample_count), dtype=complex)
    count = (aperture.modes.shape[1] if not surfaces
             else len(surfaces[0].modes))
    return np.empty((0, sample_count, count), dtype=complex)
def _project_surfaces(aperture, surfaces, values, positions, receiver_at,
                      sample_rate, track_geometry=None, effective_modes=None):
    if not len(values):
        return _empty_surfaces(aperture, surfaces, len(positions),
                               effective_modes)
    if len(surfaces) == 1:
        return _project_surface(
            surfaces[0], values, positions, receiver_at, sample_rate,
            len(positions), track_geometry, effective_modes)
    return _varying_surfaces(
        surfaces, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes)
def _require_live(aperture):
    if isinstance(aperture, PresetAperture):
        raise ValueError("spatial mode cannot project PresetAperture")
def _effective_contraction(full, effective_modes):
    """Apply assembled frequency rows to a complete coordinate projection."""
    return np.einsum("fsc,cf->fs", full, effective_modes.T)
def _project_prepared(aperture, surfaces, values, positions, receiver_at,
                      sample_rate, track_geometry, effective_modes):
    if not len(values):
        return _empty_surfaces(
            aperture, surfaces, len(positions), effective_modes)
    if (effective_modes is not None
            and effective_modes.shape[1] != surfaces[0].modes.shape[0]):
        full = _project_surfaces(
            aperture, surfaces, values, positions, receiver_at,
            sample_rate, track_geometry)
        flush_nodes()
        return _effective_contraction(full, effective_modes)
    return _project_surfaces(aperture, surfaces, values, positions,
                             receiver_at, sample_rate, track_geometry,
                             effective_modes)

def _project_composed(aperture, values, positions, receiver_at, sample_rate,
                      track_geometry, effective_modes):
    if effective_modes is not None:
        from .radiation_track_effective import project_effective

        projected = project_effective(
            aperture, values, positions, receiver_at, sample_rate,
            track_geometry, effective_modes)
        if projected is not None:
            return projected
    full = _wrapper(aperture, values, positions, receiver_at, sample_rate,
                    track_geometry)
    if full is None:
        raise ValueError(
            f"spatial mode does not support {type(aperture).__name__}"
        )
    if effective_modes is None:
        return full
    flush_nodes()
    return _effective_contraction(full, effective_modes)

@node_batch()
def project_aperture_track(aperture, frequencies, receivers, receiver_at,
                           sample_rate, *, track_geometry=None,
                           effective_modes=None) -> np.ndarray:
    """Project coordinates or assembled frequency rows at each receiver."""
    values = _frequencies(frequencies)
    positions = _track_positions(receivers)
    _track_sampler(receiver_at, sample_rate)
    _require_live(aperture)
    surfaces = _surfaces(aperture, values)
    if surfaces is not None:
        return _project_prepared(
            aperture, surfaces, values, positions, receiver_at, sample_rate,
            track_geometry, effective_modes)
    return _project_composed(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes)

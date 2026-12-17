"""Direct Rayleigh projection at static or sample-tracked microphones."""
from __future__ import annotations

import numpy as np

from .radiation import PresetAperture
from .radiation_track_blocks import (
    _block_sizes, _projected_modes, accumulate_blocks)
from .radiation_track_routing import (
    boundary as _boundary, coordinates as _coordinates, frame as _frame,
    grouped as _grouped, require_full,
)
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
                      effective_modes=None, out=None):
    times = _surface_times(sample_count, sample_rate, track_geometry)
    from .radiation_track_device import project_moving_surface

    out = _surface_output(
        surface, frequencies, sample_count, effective_modes, out)
    if not out.size:
        return out
    projected = project_moving_surface(
        surface, frequencies, receivers, receiver_at, sample_rate, times,
        track_geometry, effective_modes)
    if projected is not None:
        out[...] = projected
        return _scale_surface(out, surface, frequencies)
    _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out, track_geometry, effective_modes)
    return _scale_surface(out, surface, frequencies)


def _surface_output(surface, frequencies, sample_count, effective_modes, out):
    if out is not None:
        return out
    shape = (len(frequencies), sample_count)
    if effective_modes is None:
        shape += (_projected_modes(surface, effective_modes).shape[0],)
    return np.zeros(shape, dtype=complex)


def _scale_surface(out, surface, frequencies):
    scale = surface.prefactor * frequencies
    scale = scale.reshape((-1,) + (1,) * (out.ndim - 1))
    defer_scale(out, scale)
    return out


def _project_child(aperture, frequencies, receivers, receiver_at, sample_rate,
                   track_geometry=None, effective_modes=None, out=None):
    return _project_track(
        aperture, frequencies, receivers, receiver_at, sample_rate,
        track_geometry=track_geometry, effective_modes=effective_modes,
        out=out)


def _posed(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None, effective_modes=None, out=None):
    from .aperture_pose import PosedAperture

    if not isinstance(aperture, PosedAperture):
        return None
    times = np.arange(len(receivers), dtype=float) / sample_rate
    if track_geometry is not None:
        return _project_child(
            aperture.base, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=aperture.track_geometry(track_geometry),
            effective_modes=effective_modes, out=out)
    positions, local_at = aperture.local_geometry(
        receivers, receiver_at, times)
    return _project_child(
        aperture.base, frequencies, positions, local_at, sample_rate,
        effective_modes=effective_modes, out=out)

def _silent(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None, out=None):
    if out is None:
        out = np.zeros((len(frequencies), len(receivers), 1), dtype=complex)
    return out

def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate,
              track_geometry=None, out=None):
    from .radiation_track_wrappers import _wrapper as dispatch

    return dispatch(aperture, frequencies, receivers, receiver_at,
                    sample_rate, track_geometry, out)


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
                      track_geometry=None, effective_modes=None, out=None):
    out = _varying_output(surfaces, values, positions, effective_modes, out)
    for index, surface in enumerate(surfaces):
        _project_surface(
            surface, values[index:index + 1], positions, receiver_at,
            sample_rate, len(positions), track_geometry, effective_modes,
            out=out[index:index + 1])
    return out


def _varying_output(surfaces, values, positions, effective_modes, out):
    if out is not None:
        return out
    shape = (len(values), len(positions))
    if effective_modes is None:
        shape += (_projected_modes(surfaces[0], effective_modes).shape[0],)
    return np.zeros(shape, dtype=complex)
def _empty_surfaces(aperture, surfaces, sample_count, effective_modes=None):
    if effective_modes is not None:
        return np.empty((0, sample_count), dtype=complex)
    count = (aperture.modes.shape[1] if not surfaces
             else len(surfaces[0].modes))
    return np.empty((0, sample_count, count), dtype=complex)
def _project_surfaces(aperture, surfaces, values, positions, receiver_at,
                      sample_rate, track_geometry=None, effective_modes=None,
                      out=None):
    if not len(values):
        return _empty_surfaces(aperture, surfaces, len(positions),
                               effective_modes)
    if len(surfaces) == 1:
        return _project_surface(
            surfaces[0], values, positions, receiver_at, sample_rate,
            len(positions), track_geometry, effective_modes, out)
    return _varying_surfaces(
        surfaces, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes, out)
def _require_live(aperture):
    if isinstance(aperture, PresetAperture):
        raise ValueError("spatial mode cannot project PresetAperture")
def _effective_contraction(full, effective_modes):
    """Apply assembled frequency rows to a complete coordinate projection."""
    return np.einsum("fsc,cf->fs", full, effective_modes.T)
def _project_prepared(aperture, surfaces, values, positions, receiver_at,
                      sample_rate, track_geometry, effective_modes, out=None):
    if not len(values):
        return _empty_surfaces(
            aperture, surfaces, len(positions), effective_modes)
    if _needs_full_projection(surfaces, effective_modes):
        full = _project_surfaces(
            aperture, surfaces, values, positions, receiver_at,
            sample_rate, track_geometry)
        flush_nodes()
        return _effective_contraction(full, effective_modes)
    return _project_surfaces(aperture, surfaces, values, positions,
                             receiver_at, sample_rate, track_geometry,
                              effective_modes, out)


def _needs_full_projection(surfaces, effective_modes):
    return (effective_modes is not None
            and effective_modes.shape[1] != surfaces[0].modes.shape[0])


def _project_composed(aperture, values, positions, receiver_at, sample_rate,
                      track_geometry, effective_modes, out=None):
    projected = _effective_projection(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes)
    if projected is not None:
        return projected
    full = require_full(_wrapper(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        out), aperture)
    if effective_modes is None:
        return full
    flush_nodes()
    return _effective_contraction(full, effective_modes)


def _effective_projection(aperture, values, positions, receiver_at, sample_rate,
                          track_geometry, effective_modes):
    if effective_modes is None:
        return None
    from .radiation_track_effective import project_effective

    return project_effective(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes)

def _project_track(aperture, frequencies, receivers, receiver_at, sample_rate,
                   *, track_geometry=None, effective_modes=None, out=None):
    values = _frequencies(frequencies)
    positions = _track_positions(receivers)
    _track_sampler(receiver_at, sample_rate)
    _require_live(aperture)
    surfaces = _surfaces(aperture, values)
    if surfaces is not None:
        return _project_prepared(
            aperture, surfaces, values, positions, receiver_at, sample_rate,
            track_geometry, effective_modes, out)
    return _project_composed(
        aperture, values, positions, receiver_at, sample_rate, track_geometry,
        effective_modes, out)


@node_batch()
def project_aperture_track(aperture, frequencies, receivers, receiver_at,
                           sample_rate, *, track_geometry=None,
                           effective_modes=None) -> np.ndarray:
    """Project coordinates or assembled frequency rows at each receiver."""
    return _project_track(
        aperture, frequencies, receivers, receiver_at, sample_rate,
        track_geometry=track_geometry, effective_modes=effective_modes)

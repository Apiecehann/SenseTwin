"""Direct Rayleigh projection at static or sample-tracked microphones."""
from __future__ import annotations

import numpy as np

from .radiation import PresetAperture
from .radiation_kernel import ABSOLUTE_PHASE, propagation_kernel
from .radiation_surfaces import (  # noqa: F401  (re-exported for callers)
    _Surface, _circular_modes, _circular_surface, _plate_modes,
    _plate_surface, _surface, _surface_modes, _surfaces, _wall_surface,
    _wall_surfaces,
)

_MAX_KERNEL_ELEMENTS = 1_000_000
_MAX_NODE_BLOCK = 256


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


def _block_sizes(node_count, sample_count, frequency_count):
    nodes = min(node_count, _MAX_NODE_BLOCK,
                max(1, _MAX_KERNEL_ELEMENTS // sample_count))
    frequencies = max(1, _MAX_KERNEL_ELEMENTS // (nodes * sample_count))
    return nodes, min(frequency_count, frequencies)


def _node_rows(modes, out, first, last):
    if out.ndim == 2:
        return modes[first:last], "fn,fnt->ft"
    return modes, "rn,fnt->ftr"


def _accumulate_nodes(surface, frequencies, part, out):
    """Contract propagated kernels with full or effective surface rows."""
    from .radiation_warp import dispatch_nodes

    if dispatch_nodes(part.T, frequencies, surface.weights,
                      surface.modes, out):
        return
    frequency_block = max(1, _MAX_KERNEL_ELEMENTS // part.size)
    for first_hz in range(0, len(frequencies), frequency_block):
        last_hz = first_hz + frequency_block
        kernel = propagation_kernel(
            part[None], frequencies[first_hz:last_hz, None, None],
            ABSOLUTE_PHASE)
        modes, equation = _node_rows(
            surface.modes, out, first_hz, last_hz)
        out[first_hz:last_hz] += np.einsum(
            equation, modes, kernel * surface.weights[None, :, None])

def _projected_modes(surface, effective_modes):
    """Form frequency-by-node rows before the propagation contraction."""
    return (surface.modes if effective_modes is None
            else effective_modes @ surface.modes)

def _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out, track_geometry=None, effective_modes=None):
    node_count = len(surface.points)
    nodes, _ = _block_sizes(node_count, len(times), len(frequencies))
    for first_node in range(0, node_count, nodes):
        last_node = first_node + nodes
        part = _retarded_distance(
            surface.points[first_node:last_node], receivers, times,
            receiver_at, sample_rate, track_geometry)
        modes = _projected_modes(surface, effective_modes)
        modes = modes[:, first_node:last_node]
        weight = surface.weights[first_node:last_node]
        local = _Surface(surface.points[first_node:last_node], weight,
                         modes, surface.prefactor)
        _accumulate_nodes(local, frequencies, part, out)

def _surface_times(sample_count, sample_rate, track_geometry):
    return (track_geometry.times if track_geometry is not None
            else np.arange(sample_count, dtype=float) / sample_rate)

def _project_surface(surface, frequencies, receivers, receiver_at,
                     sample_rate, sample_count, track_geometry=None,
                     effective_modes=None):
    shape = (len(frequencies), sample_count)
    if effective_modes is None:
        shape += (_projected_modes(surface, effective_modes).shape[0],)
    out = np.zeros(shape, dtype=complex)
    if not out.size:
        return out
    times = _surface_times(sample_count, sample_rate, track_geometry)
    _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out, track_geometry, effective_modes)
    scale = surface.prefactor * frequencies
    scale = scale.reshape((-1,) + (1,) * (out.ndim - 1))
    return out * scale

def _boundary(aperture, frequencies, receivers, receiver_at, sample_rate,
              track_geometry=None):
    return np.concatenate((
        project_aperture_track(aperture.base, frequencies, receivers,
                               receiver_at, sample_rate,
                               track_geometry=track_geometry),
        project_aperture_track(aperture.boundary, frequencies, receivers,
                               receiver_at, sample_rate,
                               track_geometry=track_geometry),
    ), axis=-1)
def _coordinates(aperture, frequencies, receivers, receiver_at, sample_rate,
                 track_geometry=None):
    parts = [project_aperture_track(each, frequencies, receivers,
                                    receiver_at, sample_rate,
                                    track_geometry=track_geometry)
             for each in aperture.rigid]
    parts.append(project_aperture_track(
        aperture.modal, frequencies, receivers, receiver_at, sample_rate,
        track_geometry=track_geometry))
    return np.concatenate(parts, axis=-1)
def _grouped(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None):
    out = np.zeros((len(frequencies), len(receivers), aperture.size),
                   dtype=complex)
    for indices, each in aperture.groups:
        local = project_aperture_track(each, frequencies, receivers,
                                       receiver_at, sample_rate,
                                       track_geometry=track_geometry)
        out[..., indices] = local
    return out
def _frame(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None):
    local = project_aperture_track(aperture.surface, frequencies, receivers,
                                   receiver_at, sample_rate,
                                   track_geometry=track_geometry)
    return np.einsum("ij,ftj->fti", aperture.inverse, local)

def _posed(aperture, frequencies, receivers, receiver_at, sample_rate,
           track_geometry=None):
    from .aperture_pose import PosedAperture

    if not isinstance(aperture, PosedAperture):
        return None
    times = np.arange(len(receivers), dtype=float) / sample_rate
    if track_geometry is not None:
        return project_aperture_track(
            aperture.base, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=aperture.track_geometry(track_geometry))
    positions, local_at = aperture.local_geometry(
        receivers, receiver_at, times)
    return project_aperture_track(
        aperture.base, frequencies, positions, local_at, sample_rate)

def _silent(aperture, frequencies, receivers, receiver_at, sample_rate,
            track_geometry=None):
    return np.zeros((len(frequencies), len(receivers), 1), dtype=complex)

def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate,
             track_geometry=None):
    from .aperture_pose import PosedAperture
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates, _SilentAperture
    cases = (
        (_SilentAperture, _silent),
        (PosedAperture, _posed),
        (BoundaryAperture, _boundary),
        (_Coordinates, _coordinates),
        (GroupedAperture, _grouped),
        (FrameAperture, _frame),
    )
    for kind, project in cases:
        if isinstance(aperture, kind):
            return project(aperture, frequencies, receivers, receiver_at,
                           sample_rate, track_geometry)
    return None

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
    for index, surface in enumerate(surfaces):
        out[index] = _project_surface(
            surface, values[index:index + 1], positions, receiver_at,
            sample_rate, len(positions), track_geometry,
            effective_modes)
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
    if (effective_modes is not None
            and effective_modes.shape[1] != surfaces[0].modes.shape[0]):
        full = _project_surfaces(
            aperture, surfaces, values, positions, receiver_at,
            sample_rate, track_geometry)
        return _effective_contraction(full, effective_modes)
    return _project_surfaces(aperture, surfaces, values, positions,
                             receiver_at, sample_rate, track_geometry,
                             effective_modes)

def _project_composed(aperture, values, positions, receiver_at, sample_rate,
                      track_geometry, effective_modes):
    full = _wrapper(aperture, values, positions, receiver_at, sample_rate,
                    track_geometry)
    if full is None:
        raise ValueError(
            f"spatial mode does not support {type(aperture).__name__}"
        )
    if effective_modes is None:
        return full
    return _effective_contraction(full, effective_modes)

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

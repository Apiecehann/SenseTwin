"""Direct Rayleigh projection at static or sample-tracked microphones."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import C_AIR, PI, RHO_AIR
from .radiation import (CircularPlateAperture, PlateAperture,
                        PresetAperture, SurfaceAperture)
from .radiation_kernel import ABSOLUTE_PHASE, propagation_kernel

_MAX_KERNEL_ELEMENTS = 1_000_000
_MAX_NODE_BLOCK = 256


@dataclass
class _Surface:
    points: np.ndarray
    weights: np.ndarray
    modes: np.ndarray
    prefactor: complex = 0.5 * RHO_AIR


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
def _plate_modes(aperture) -> np.ndarray:
    points, _ = aperture._grid
    values = [aperture.shape(points, int(m), int(n))
              for m, n, _, _ in aperture.rows]
    modes = np.asarray(values, dtype=float).reshape(len(aperture.rows), -1)
    mass = np.sqrt([float(row[3]) for row in aperture.rows])
    return aperture.normal_sign * modes / mass[:, None]
def _plate_surface(aperture) -> _Surface:
    _, area = aperture._grid
    modes = _plate_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        points.append(aperture._world(float(z_m)))
        weights.append(side_weight * area)
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))
def _circular_modes(aperture) -> np.ndarray:
    ratio, xx, _, _, _ = aperture._grid
    rows = []
    for index, (_, mass) in enumerate(aperture.rows):
        radial = np.asarray([
            aperture.shape(index, float(value)) for value in ratio
        ])
        cells = np.outer(radial, np.ones(xx.shape[1]))
        rows.append(cells.ravel() / np.sqrt(float(mass)))
    return np.asarray(rows, dtype=float)
def _circular_surface(aperture) -> _Surface:
    _, xx, yy, _, weight = aperture._grid
    modes = _circular_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        points.append(np.column_stack((
            xx.ravel(), yy.ravel(), np.full(xx.size, float(z_m)),
        )))
        weights.append(
            side_weight * np.broadcast_to(weight, xx.shape).ravel())
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))
def _surface_modes(aperture) -> np.ndarray:
    values = [aperture.shape(index, aperture.points)
              for index in range(len(aperture.rows))]
    modes = np.asarray(values, dtype=float)
    mass = np.sqrt([float(row[1]) for row in aperture.rows])
    return modes / mass[:, None]
def _surface(aperture) -> _Surface:
    modes = _surface_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        shifted = aperture.points.copy()
        shifted[:, 2] += float(z_m)
        points.append(shifted)
        weights.append(side_weight * aperture.weights)
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))
def _wall_surface(aperture, frequency) -> _Surface:
    """The wall Ritz field on the same adaptive grid as ``gain_at``."""
    basis = aperture.basis
    k = 2.0 * PI * frequency / C_AIR
    order = basis.order
    extra_x = int(np.ceil(k * basis.width / PI))
    extra_z = int(np.ceil(k * basis.height / PI))
    qx, wx = np.polynomial.legendre.leggauss(order + 1 + extra_x)
    qz, wz = np.polynomial.legendre.leggauss(order + 1 + extra_z)
    xb = np.polynomial.legendre.legval(qx, basis.coeff).T
    zb = (qz[:, None] + 1.0) / 2.0 * np.polynomial.legendre.legval(
        qz, basis.coeff).T
    xx, zz = np.meshgrid(qx * basis.width / 2.0,
                         qz * basis.height / 2.0, indexing="ij")
    points = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel()))
    area = (basis.area / 4.0 * np.kron(wx, wz)).ravel()
    modes = (np.kron(xb, zb) @ aperture.modes).T
    return _Surface(points, area, modes, prefactor=-0.5j * RHO_AIR)
def _wall_surfaces(aperture, frequencies):
    return [_wall_surface(aperture, float(value)) for value in frequencies]
def _surfaces(aperture, frequencies):
    from .graph.element_wall import WallAperture

    cases = (
        (PlateAperture, lambda: [_plate_surface(aperture)]),
        (CircularPlateAperture, lambda: [_circular_surface(aperture)]),
        (SurfaceAperture, lambda: [_surface(aperture)]),
        (WallAperture, lambda: _wall_surfaces(aperture, frequencies)),
    )
    for kind, build in cases:
        if isinstance(aperture, kind):
            return build()
    return None
def _retarded_distance(points, receivers, times, receiver_at, sample_rate):
    from .retarded_time import solve_retarded_geometry
    count = len(times)
    source_now = np.broadcast_to(points[:, None, :], (len(points), count, 3))
    receiver_now = np.broadcast_to(receivers[None, :, :], source_now.shape)

    def source_at(emission):
        return np.broadcast_to(
            points[:, None, :], emission.shape + (3,))

    distance, _ = solve_retarded_geometry(
        source_at, receiver_at, times, sample_rate,
        source_now, receiver_now, reject_zero=True)
    return distance
def _block_sizes(node_count, sample_count, frequency_count):
    nodes = min(node_count, _MAX_NODE_BLOCK,
                max(1, _MAX_KERNEL_ELEMENTS // sample_count))
    frequencies = max(1, _MAX_KERNEL_ELEMENTS // (nodes * sample_count))
    return nodes, min(frequency_count, frequencies)
def _accumulate_nodes(surface, frequencies, part, out):
    frequency_block = max(1, _MAX_KERNEL_ELEMENTS // part.size)
    for first_hz in range(0, len(frequencies), frequency_block):
        last_hz = first_hz + frequency_block
        kernel = propagation_kernel(
            part[None], frequencies[first_hz:last_hz, None, None],
            ABSOLUTE_PHASE)
        out[first_hz:last_hz] += np.einsum(
            "rn,fnt->ftr", surface.modes,
            kernel * surface.weights[None, :, None])
def _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out):
    node_count = len(surface.points)
    nodes, _ = _block_sizes(node_count, len(times), len(frequencies))
    for first_node in range(0, node_count, nodes):
        last_node = first_node + nodes
        part = _retarded_distance(
            surface.points[first_node:last_node], receivers, times,
            receiver_at, sample_rate)
        modes = surface.modes[:, first_node:last_node]
        weight = surface.weights[first_node:last_node]
        local = _Surface(surface.points[first_node:last_node], weight,
                         modes, surface.prefactor)
        _accumulate_nodes(local, frequencies, part, out)
def _project_surface(surface, frequencies, receivers, receiver_at,
                     sample_rate, sample_count):
    out = np.zeros((len(frequencies), sample_count, len(surface.modes)),
                   dtype=complex)
    if not len(frequencies) or not sample_count:
        return out
    times = np.arange(sample_count, dtype=float) / sample_rate
    _accumulate(surface, frequencies, receivers, times, receiver_at,
                sample_rate, out)
    scale = surface.prefactor * frequencies
    return out * scale[:, None, None]
def _boundary(aperture, frequencies, receivers, receiver_at, sample_rate):
    return np.concatenate((
        project_aperture_track(aperture.base, frequencies, receivers,
                               receiver_at, sample_rate),
        project_aperture_track(aperture.boundary, frequencies, receivers,
                               receiver_at, sample_rate),
    ), axis=-1)
def _coordinates(aperture, frequencies, receivers, receiver_at, sample_rate):
    parts = [project_aperture_track(each, frequencies, receivers,
                                    receiver_at, sample_rate)
             for each in aperture.rigid]
    parts.append(project_aperture_track(
        aperture.modal, frequencies, receivers, receiver_at, sample_rate))
    return np.concatenate(parts, axis=-1)
def _grouped(aperture, frequencies, receivers, receiver_at, sample_rate):
    out = np.zeros((len(frequencies), len(receivers), aperture.size),
                   dtype=complex)
    for indices, each in aperture.groups:
        local = project_aperture_track(each, frequencies, receivers,
                                       receiver_at, sample_rate)
        out[..., indices] = local
    return out
def _frame(aperture, frequencies, receivers, receiver_at, sample_rate):
    local = project_aperture_track(aperture.surface, frequencies, receivers,
                                   receiver_at, sample_rate)
    return np.einsum("ij,ftj->fti", aperture.inverse, local)


def _posed(aperture, frequencies, receivers, receiver_at, sample_rate):
    from .aperture_pose import PosedAperture

    if not isinstance(aperture, PosedAperture):
        return None
    positions, local_at = aperture.local_geometry(receivers, receiver_at)
    return project_aperture_track(
        aperture.base, frequencies, positions, local_at, sample_rate)


def _wrapper(aperture, frequencies, receivers, receiver_at, sample_rate):
    from .aperture_pose import PosedAperture
    from .graph.boundary_aperture import BoundaryAperture
    from .graph.drive_calibration import GroupedAperture
    from .graph.frame3d_aperture import FrameAperture
    from .graph.plate_rigid import _Coordinates
    cases = (
        (PosedAperture, _posed),
        (BoundaryAperture, _boundary),
        (_Coordinates, _coordinates),
        (GroupedAperture, _grouped),
        (FrameAperture, _frame),
    )
    for kind, project in cases:
        if isinstance(aperture, kind):
            return project(aperture, frequencies, receivers, receiver_at,
                           sample_rate)
    return None

def project_aperture(aperture, frequencies, receiver) -> np.ndarray:
    """Project every coordinate at a fixed receiver."""
    values = _frequencies(frequencies)
    position = np.asarray(receiver, dtype=float)
    if position.shape != (3,):
        raise ValueError("receiver must have shape (3,)")
    receivers = np.broadcast_to(position, (1, 3))
    def fixed(times):
        return np.broadcast_to(position, times.shape + (3,))

    track = project_aperture_track(aperture, values, receivers, fixed, 1.0)
    return track[:, 0, :]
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

def _varying_surfaces(surfaces, values, positions, receiver_at, sample_rate):
    out = np.empty((len(values), len(positions), surfaces[0].modes.shape[0]),
                   dtype=complex)
    for index, surface in enumerate(surfaces):
        out[index] = _project_surface(
            surface, values[index:index + 1], positions, receiver_at,
            sample_rate, len(positions))[0]
    return out

def _empty_surfaces(aperture, surfaces, sample_count):
    count = aperture.modes.shape[1] if not surfaces else len(surfaces[0].modes)
    return np.empty((0, sample_count, count), dtype=complex)
def _project_surfaces(aperture, surfaces, values, positions, receiver_at,
                      sample_rate):
    if not len(values):
        return _empty_surfaces(aperture, surfaces, len(positions))
    if len(surfaces) == 1:
        return _project_surface(surfaces[0], values, positions, receiver_at,
                                sample_rate, len(positions))
    return _varying_surfaces(surfaces, values, positions, receiver_at,
                             sample_rate)
def _require_live(aperture):
    if isinstance(aperture, PresetAperture):
        raise ValueError("spatial mode cannot project PresetAperture")
def project_aperture_track(aperture, frequencies, receivers, receiver_at,
                           sample_rate) -> np.ndarray:
    """Direct microphone gains shaped (frequency, sample, coordinate)."""
    values = _frequencies(frequencies)
    positions = _track_positions(receivers)
    _track_sampler(receiver_at, sample_rate)
    _require_live(aperture)
    surfaces = _surfaces(aperture, values)
    if surfaces is not None:
        return _project_surfaces(aperture, surfaces, values, positions,
                                 receiver_at, sample_rate)
    projected = _wrapper(aperture, values, positions, receiver_at, sample_rate)
    if projected is None:
        raise ValueError(
            f"spatial mode does not support {type(aperture).__name__}"
        )
    return projected

"""Six static frame boundary coordinates on each full plate edge."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..bodies import BodyGeometrySpec
from ..modal.plate import _plate_area_mean, _plate_is_clamped
from ..modal.shapes import plate_shape
from .contact_patch import plate_grid
from .constraint_modes import _condense, _mode, _rigidities
from .plate_frame_line import FrameEdge, frame_edge

CHANNELS = ("w0", "w1", "dw0", "dw1", "twist0", "twist1")


class BubbleFactor(NamedTuple):
    """One affine multiplier of the double-zero across-normal bubble."""

    constant: float
    linear: float


# Fixed basis enrichment: distinct across polynomials keep four edge lifts
# independent after condensation. Every bubble and its first derivative
# vanish at both across endpoints, so no frame edge trace changes.
_BUBBLE_FACTORS = (
    BubbleFactor(1.0, -1.0), BubbleFactor(1.0, -1.0),
    BubbleFactor(1.0, 0.0), BubbleFactor(0.0, 1.0),
    BubbleFactor(1.0, -1.0), BubbleFactor(-1.0, 2.0),
)


@dataclass(frozen=True)
class FrameBoundaryModes:
    """Condensed six-coordinate blocks for the named frame_line edges."""

    edges: tuple[FrameEdge, ...]
    stiffness: np.ndarray
    mass: np.ndarray
    coupling: np.ndarray
    correction: np.ndarray
    grid: tuple
    transform: np.ndarray
    raw_correction: np.ndarray


def _orthonormal_mass(stiffness, mass, correction, coupling):
    values, vectors = np.linalg.eigh(mass)
    if np.any(values <= 0.0):
        raise ValueError("Frame boundary coordinates have no independent mass")
    transform = vectors / np.sqrt(values)
    return (transform.T @ stiffness @ transform, np.eye(len(values)),
            correction @ transform, coupling @ transform, transform)


def _hermite(position: np.ndarray, channel: int):
    """One endpoint Hermite basis, its derivatives and physical length power."""
    h00 = 2 * position ** 3 - 3 * position ** 2 + 1
    h10 = position ** 3 - 2 * position ** 2 + position
    h01 = -2 * position ** 3 + 3 * position ** 2
    h11 = position ** 3 - position ** 2
    values = (h00, h01, h10, h11)
    first = (6 * position ** 2 - 6 * position,
             -6 * position ** 2 + 6 * position,
             3 * position ** 2 - 4 * position + 1,
             3 * position ** 2 - 2 * position)
    second = (12 * position - 6, -12 * position + 6,
              6 * position - 4, 6 * position - 2)
    return values[channel], first[channel], second[channel], channel // 2


def _along(edge: FrameEdge, channel: int, coordinate: np.ndarray):
    """Along-edge basis in port direction, with physical slope scaling."""
    position = 0.5 + edge.sign * (coordinate - 0.5)
    if channel < 4:
        return _hermite(position, channel)
    endpoints = (1.0 - position, position)
    first = (-np.ones_like(position), np.ones_like(position))
    zero = np.zeros_like(position)
    index = channel - 4
    return endpoints[index], first[index], zero, 0


def _bubble(normal: np.ndarray, channel: int):
    bubble = normal ** 2 * (1.0 - normal) ** 2
    first = 2 * normal - 6 * normal ** 2 + 4 * normal ** 3
    second = 2 - 12 * normal + 12 * normal ** 2
    factor = _BUBBLE_FACTORS[channel]
    affine = factor.constant + factor.linear * normal
    value = bubble * affine
    derivative = first * affine + bubble * factor.linear
    curvature = second * affine + 2 * first * factor.linear
    return value, derivative, curvature


def _across(channel: int, normal: np.ndarray):
    """Across-edge profile plus an edge-trace-preserving interior bubble."""
    bubble, first, second = _bubble(normal, channel)
    if channel < 4:
        value = 3 * normal ** 2 - 2 * normal ** 3
        return (value + bubble, 6 * normal - 6 * normal ** 2 + first,
                6 - 12 * normal + second)
    return 1.0 - normal + bubble, -np.ones_like(normal) + first, second


def _coordinates(edge: FrameEdge, dims, U, V):
    along = (U, V)[edge.along]
    normal = (U, V)[edge.axis]
    if edge.side < 0.0:
        normal = 1.0 - normal
    return along, normal


def _length_scale(edge: FrameEdge, channel: int, dims, power: int):
    across = dims[edge.axis] if channel >= 4 else 1.0
    return edge.length ** power * across


def boundary_lift(edge: FrameEdge, channel: int, dims, U, V):
    """One lift and its normalized second derivatives on the plate grid."""
    along, normal = _coordinates(edge, dims, U, V)
    value, first, second, power = _along(edge, channel, along)
    across, normal_first, normal_second = _across(channel, normal)
    length = _length_scale(edge, channel, dims, power)
    scaled = value * length
    tangent_second = second * across * length
    normal_second = scaled * normal_second
    mixed = edge.sign * first * normal_first * length
    uu, vv = ((normal_second, tangent_second) if edge.axis == 0
              else (tangent_second, normal_second))
    return scaled * across, uu, vv, mixed


def _lifts(spec, ports):
    edges = tuple(frame_edge(port, spec.dims_m) for port in ports)
    U, V, weights = plate_grid()
    fields = [boundary_lift(edge, channel, spec.dims_m, U, V)
              for edge in edges for channel in range(len(CHANNELS))]
    return edges, fields, (U, V, weights)


def frame_boundary_modes(spec, geom: BodyGeometrySpec,
                         mat: SIMaterialPrior, rows, ports):
    """Static-condense each edge's displacement and twist endpoint lifts."""
    edges, lifts, grid = _lifts(spec, ports)
    clamped = _plate_is_clamped(geom)
    thickness = spec.thickness_m or spec.dims_m[2]
    rigidity = _rigidities(mat, thickness)
    areal = mat.density_kg_m3 * thickness
    U, V, weights = grid

    modes = [_mode(rows, index, clamped, U, V)
             for index in range(len(rows))]
    stiffness, mass, correction, coupling = _condense(
        rigidity, areal, spec.dims_m, weights, lifts, modes, rows)
    raw_correction = correction
    stiffness, mass, correction, coupling, transform = _orthonormal_mass(
        stiffness, mass, correction, coupling)
    return FrameBoundaryModes(edges, stiffness, mass, coupling,
                              correction, grid, transform, raw_correction)


def boundary_value(edge: FrameEdge, channel: int, dims, points,
                   correction, rows, column: int, clamped: bool) -> np.ndarray:
    """The full condensed displacement field of one frame boundary channel."""
    points = np.asarray(points, dtype=float)
    U = 0.5 + points[:, 0] / dims[0]
    V = 0.5 + points[:, 1] / dims[1]
    value = boundary_lift(edge, channel, dims, U, V)[0]
    for index, row in enumerate(rows):
        shape = plate_shape(dims, clamped, points, row[0], row[1])
        value += correction[index, column] * shape / math.sqrt(row[3])
    return value


def lift_trace(source: FrameEdge, channel: int, target: FrameEdge, dims,
               positions: np.ndarray) -> np.ndarray:
    """One source lift's three physical traces on any target plate edge."""
    offset = (positions[:, None] - 0.5) * target.length * target.tangent
    points = np.asarray(target.port.position) + offset
    U, V = 0.5 + points[:, 0] / dims[0], 0.5 + points[:, 1] / dims[1]
    along, normal = _coordinates(source, dims, U, V)
    value, first, _, power = _along(source, channel, along)
    across, normal_first, _ = _across(channel, normal)
    length = _length_scale(source, channel, dims, power)
    scaled = value * length
    slope = np.zeros_like(value)
    if source.along == target.along:
        slope = source.sign * first * across * length / dims[target.along]
    normal_term = (value * normal_first if source.axis == target.axis
                   else source.sign * first * across)
    twist = target.side * normal_term * length / dims[target.axis]
    result = np.column_stack((scaled * across, slope, twist))
    return result.ravel()


def boundary_trace(edge: FrameEdge, channel: int, dims, correction, rows,
                   column: int, clamped: bool, positions=None,
                   target: FrameEdge | None = None) -> np.ndarray:
    """One boundary coordinate's interleaved w, slope and twist on its edge."""
    target = edge if target is None else target
    positions = target.positions if positions is None else np.asarray(positions)
    trace = lift_trace(edge, channel, target, dims, positions)
    offset = (positions[:, None] - 0.5) * target.length * target.tangent
    points = np.asarray(target.port.position) + offset
    value = boundary_value(edge, channel, dims, points, correction, rows,
                           column, clamped)
    trace[0::3] = value
    return trace


def boundary_mean(edge: FrameEdge, channel: int, dims, geom, grid,
                  correction, rows, column: int) -> float:
    """The area mean of one condensed frame boundary displacement field."""
    U, V, weights = grid
    value = float(np.sum(weights * boundary_lift(
        edge, channel, dims, U, V)[0]))
    for index, row in enumerate(rows):
        mean = _plate_area_mean(geom, row[0], row[1])
        value += correction[index, column] * mean / math.sqrt(row[3])
    return value

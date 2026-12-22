"""Static boundary constraint modes from the plate's own bending energy.

A plate's bending basis is a node on every edge. A named edge line therefore
uses its first along-edge factor; a local edge point uses a compact C2 tangent
bump. Both multiply the same across-edge settlement. The interior is the
static condensation of the plate's own modes onto that boundary lift, so the
shape, stiffness and mass coupling have no scene-tuned coefficient.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..bodies import BodyGeometrySpec
from ..modal.plate import _plate_is_clamped, _wood_axes
from ..modal.shapes import plate_shape
from .contact_patch import (
    boundary_edge,
    patch_grid,
    plate_grid as _grid,
    validate_element,
)
from .numeric import run
from .spec import ElementSpec, PortSpec
from .element_plate import _line_points

_EDGE_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class BoundaryModes:
    """The static constraint modes of one plate's named boundary ports.

    ``stiffness`` is the condensed boundary block in N/m, ``mass`` the
    boundary mass in kg and ``coupling`` the mass coupling to the element's
    own modal coordinates. ``correction`` is only the static interior
    displacement caused by each lift; physical ports and radiation read it,
    while the mass matrix reads ``coupling = correction + inertia``.
    ``grid`` is the quadrature the shapes were integrated on, so a port that
    samples an area mean can reuse it. An edge is an axis/side pair for a line
    or that pair plus tangent center and footprint radius for a local point.
    """

    edges: tuple
    stiffness: np.ndarray
    mass: np.ndarray
    coupling: np.ndarray
    correction: np.ndarray
    grid: tuple


def _side(points: np.ndarray, axis: int, half: float):
    """The outward side when every sample sits on one edge, else None."""
    offset = np.abs(points[:, axis]) - half
    if not np.all(np.abs(offset) <= _EDGE_TOLERANCE):
        return None
    return 1.0 if points[0, axis] > 0.0 else -1.0


def edge_of(port: PortSpec, dims: tuple[float, float, float]):
    """The plate edge a line port lies on: its normal axis and outward side."""
    points = _line_points(port)
    half = np.asarray(dims[:2], dtype=float) / 2.0
    for axis in (0, 1):
        side = _side(points, axis, half[axis])
        if side is not None:
            return axis, side
    return None


def _named_edge(port: PortSpec, named: frozenset[str], dims) -> bool:
    """Whether a junction names this port and the port lies on a plate edge."""
    return (port.id in named and port.kind == "line"
            and edge_of(port, dims) is not None)


def _named_point(port: PortSpec, named: frozenset[str], dims) -> bool:
    """Whether a named point is strictly inside one rectangular edge."""
    return (port.id in named and port.kind == "point"
            and boundary_edge(port, dims) is not None)


def named_ports(spec: ElementSpec, named: frozenset[str]):
    """Named edge lines and local edge points that carry coordinates."""
    if spec.planform != "rectangular":
        return ()
    return tuple(
        port for port in spec.ports
        if (_named_point(port, named, spec.dims_m)
            or (not spec.frame_boundary
                and _named_edge(port, named, spec.dims_m)))
    )


def _field(operation, params, U, V):
    if not U.size:
        return np.empty((4, *U.shape))
    data = run(operation, params, 4*U.size, U, V)
    return data.reshape(4, *U.shape)


def _settlement(edge, clamped, dims, U: np.ndarray, V: np.ndarray):
    center, radius = edge[2:] if len(edge) > 2 else (0., 0.)
    params = [*edge[:2], clamped, dims[1-edge[0]], center, radius]
    return _field(832, params, U, V)


def settlement_value(edge, clamped, dims, points: np.ndarray) -> np.ndarray:
    """The settlement sampled at physical plate points."""
    points = np.asarray(points, dtype=float)
    x = np.clip(0.5 + points[:, 0] / dims[0], 0.0, 1.0)
    y = np.clip(0.5 + points[:, 1] / dims[1], 0.0, 1.0)
    return _settlement(edge, clamped, dims, x, y)[0]


def settlement_mean(edge, clamped, dims, U, V, weights) -> float:
    """The settlement's area mean over the plate."""
    return float(np.sum(weights * _settlement(edge, clamped, dims, U, V)[0]))


def constraint_value(edge, clamped, dims, points, correction, rows,
                     column: int) -> np.ndarray:
    """The full static-condensed field of one boundary coordinate."""
    points = np.asarray(points, dtype=float)
    value = settlement_value(edge, clamped, dims, points)
    for index, row in enumerate(rows):
        shape = plate_shape(dims, clamped, points, row[0], row[1])
        value = value + correction[index, column] * shape / math.sqrt(row[3])
    return value


def _rigidities(mat: SIMaterialPrior, thickness: float):
    """The plate's four Kirchhoff rigidities, from its bending law."""
    axes, shear = _wood_axes(mat)
    params = [mat.youngs_pa, thickness, mat.poisson, axes[2], shear.lt]
    return run(836, params, 4, [])


def _mode(rows, index: int, clamped: bool, U, V):
    return _field(831, [*rows[index][:2], clamped], U, V)


def _condense(rigidity, areal, dims, weights, lifts, modes, rows):
    """The static-condensed boundary block and its coupling to the modes.

    ``correction`` is the interior part of every constraint mode,
    ``-K_ii^{-1} K_ib`` in the element's own modal basis. The boundary
    stiffness is the Schur complement of the plate's energy, so it cannot be
    negative, and the boundary mass is the settlement's own mass plus the
    interior motion it carries.
    """
    n, m, b = weights.size, len(modes), len(lifts)
    params = [n, m, b, *dims[:2], areal, *rigidity]
    result = run(802, params, 2*b*(m+b), [row[3] for row in rows],
                 weights, modes, lifts).reshape(-1, b)
    return tuple(np.split(result, [b, 2*b, 2*b+m]))


def boundary_modes(spec: ElementSpec, geom: BodyGeometrySpec,
                   mat: SIMaterialPrior, rows, ports) -> BoundaryModes:
    """The static constraint modes of every given boundary port."""
    validate_element(spec, frozenset(port.id for port in ports))
    clamped = _plate_is_clamped(geom)
    dims = spec.dims_m
    thickness = spec.thickness_m or dims[2]
    rigidity = _rigidities(mat, thickness)
    areal = mat.density_kg_m3 * thickness
    edges = [edge_of(port, dims) if port.kind == "line"
             else boundary_edge(port, dims) for port in ports]
    grid = (patch_grid(edges, dims)
            if any(len(edge) > 2 for edge in edges) else _grid())
    U, V, weights = grid
    lifts = [_settlement(edge, clamped, dims, U, V) for edge in edges]
    modes = [_mode(rows, index, clamped, U, V)
             for index in range(len(rows))]
    stiffness, mass, correction, coupling = _condense(
        rigidity, areal, dims, weights, lifts, modes, rows)
    return BoundaryModes(tuple(edges), stiffness, mass, coupling,
                         correction, (U, V, weights))

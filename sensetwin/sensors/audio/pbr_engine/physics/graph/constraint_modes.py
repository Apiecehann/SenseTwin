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
    patch_multiplier,
    plate_grid as _grid,
    validate_element,
)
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


def _factor(order: int, clamped: bool):
    """The plate's mode factor along one axis and its two derivatives."""
    if not clamped:

        def shape(x):
            return (np.sin(math.pi * order * x),
                    math.pi * order * np.cos(math.pi * order * x),
                    -(math.pi * order) ** 2 * np.sin(math.pi * order * x))

        return shape

    def held(x):
        sine, cosine = np.sin(math.pi * x), np.cos(math.pi * x)
        value = sine * np.sin(math.pi * order * x)
        first = (math.pi * cosine * np.sin(math.pi * order * x)
                 + math.pi * order * sine * np.cos(math.pi * order * x))
        second = (-(math.pi ** 2) * (1.0 + order ** 2) * value
                  + 2.0 * math.pi ** 2 * order * cosine
                  * np.cos(math.pi * order * x))
        return value, first, second

    return held


def _profile(clamped: bool):
    """The edge-to-edge settlement: one on the ported edge, zero opposite."""
    if not clamped:
        return lambda x: (x, np.ones_like(x), np.zeros_like(x))

    def held(x):
        return (3.0 * x * x - 2.0 * x ** 3, 6.0 * x - 6.0 * x * x,
                6.0 - 12.0 * x)

    return held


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


def _edge_coordinates(edge, U, V):
    """Tangent and inward normal coordinates, with the outward side."""
    axis, side = edge[:2]
    normal = (U, V)[axis]
    if side < 0.0:
        normal = 1.0 - normal
    return (U, V)[1 - axis], normal, side


def _line_settlement(edge, clamped, U, V):
    """The full-edge interface wave and its second derivatives."""
    across, normal, side = _edge_coordinates(edge, U, V)
    s0, s1, s2 = _factor(1, clamped)(across)
    v0, v1, v2 = _profile(clamped)(normal)
    first, second = s2 * v0, s0 * v2
    uu, vv = (first, second) if edge[0] == 1 else (second, first)
    return s0 * v0, uu, vv, s1 * v1 * side


def _patch_derivatives(edge, v0, v1, v2):
    """Second and mixed normalized derivatives of the across-edge profile."""
    axis, side = edge[:2]
    zero = np.zeros_like(v0)
    if axis == 1:
        return zero, v2, 0.0, side * v1
    return v2, zero, side * v1, 0.0


def _patch_settlement(edge, clamped, dims, U, V):
    """A local C2 tangent bump times the across-edge settlement."""
    _, normal, _ = _edge_coordinates(edge, U, V)
    v0, v1, v2 = _profile(clamped)(normal)
    uu, vv, gx, gy = _patch_derivatives(edge, v0, v1, v2)
    bump, bu, bv, buu, bvv = patch_multiplier(edge, dims, U, V)
    xx = buu * v0 + bump * uu
    yy = bvv * v0 + bump * vv
    xy = bu * gy + bv * gx
    return bump * v0, xx, yy, xy


def _settlement(edge, clamped, dims, U: np.ndarray, V: np.ndarray):
    """The interface settlement and its second derivatives, normalized."""
    if len(edge) == 2:
        return _line_settlement(edge, clamped, U, V)
    return _patch_settlement(edge, clamped, dims, U, V)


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
    plate = mat.youngs_pa * thickness ** 3
    d11 = plate / (12.0 * (1.0 - mat.poisson ** 2 * axes[2]))
    d22 = axes[2] * d11
    return d11, d22, mat.poisson * d22, plate * shear[2] / 12.0


def _mass(areal: float, dims, weights, chi, psi) -> float:
    """The plate's areal-mass inner product of two trial shapes."""
    value = float(np.sum(weights * chi[0] * psi[0]))
    return areal * dims[0] * dims[1] * value


def _energy(rigidity, dims, weights, chi, psi) -> float:
    """The plate's bending energy inner product of two trial shapes."""
    d11, d22, d12, d66 = rigidity
    a, b = dims[0], dims[1]
    square = a * a * b * b
    density = (d11 * chi[1] * psi[1] / a ** 4
               + d22 * chi[2] * psi[2] / b ** 4
               + d12 * (chi[1] * psi[2] + chi[2] * psi[1]) / square
               + 4.0 * d66 * chi[3] * psi[3] / square)
    return a * b * float(np.sum(weights * density))


def _mode(rows, index: int, clamped: bool, U, V):
    """One plate mode's shape and second derivatives on the grid."""
    p, p1, p2 = _factor(rows[index][0], clamped)(U)
    q, q1, q2 = _factor(rows[index][1], clamped)(V)
    return p * q, p2 * q, p * q2, p1 * q1


def _matrix(form, left, right) -> np.ndarray:
    """One bilinear form's values between two lists of trial shapes."""
    return np.asarray([[form(first, second) for second in right]
                       for first in left], dtype=float)


def _condense(rigidity, areal, dims, weights, lifts, modes, rows):
    """The static-condensed boundary block and its coupling to the modes.

    ``correction`` is the interior part of every constraint mode,
    ``-K_ii^{-1} K_ib`` in the element's own modal basis. The boundary
    stiffness is the Schur complement of the plate's energy, so it cannot be
    negative, and the boundary mass is the settlement's own mass plus the
    interior motion it carries.
    """
    masses = np.asarray([row[3] for row in rows], dtype=float)
    root = np.sqrt(masses)

    def stiffness_form(first, second):
        return _energy(rigidity, dims, weights, first, second)

    def mass_form(first, second):
        return _mass(areal, dims, weights, first, second)

    diagonal = np.diag(_matrix(stiffness_form, modes, modes)) / masses
    load = _matrix(stiffness_form, modes, lifts) / root[:, None]
    inertia = _matrix(mass_form, modes, lifts) / root[:, None]
    stiffness = _matrix(stiffness_form, lifts, lifts)
    mass = _matrix(mass_form, lifts, lifts)
    correction = -load / diagonal[:, None]
    stiffness = stiffness + load.T @ correction
    mass = (mass + inertia.T @ correction + correction.T @ inertia
            + correction.T @ correction)
    return stiffness, mass, correction, correction + inertia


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

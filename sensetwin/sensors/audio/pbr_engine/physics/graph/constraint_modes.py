"""A boundary line port's static constraint mode, from the plate's own energy.

A plate compiles its bending basis so that the rim is a node: the supported
shape is ``sin(m pi u)`` and the clamped one ``sin(pi u) sin(m pi u)``, both
zero on every edge. A junction placed on the rim therefore exchanges no work,
which is why a frame rail or a ring bound to an edge compiles silent.

A Craig-Bampton static constraint coordinate is the plate's settlement when
the port's own edge wave moves by one, the other boundary ports hold zero and
every interior coordinate is free. This module computes that shape: the
interface wave is the plate's first factor along the edge, the settlement
across the plate is the lowest function that carries that edge from one to
the held opposite edge, and the interior is the static condensation of the
plate's own modes onto the moving edge. The shape, its stiffness and its
coupling therefore follow from the plate's bending energy and boundary
conditions alone, with no coefficient a scene can tune.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...material.si.prior import SIMaterialPrior
from ..bodies import BodyGeometrySpec
from ..modal.plate import _plate_is_clamped, _wood_axes
from ..modal.shapes import plate_shape
from .spec import ElementSpec, PortSpec
from .element_plate import _line_points

_QUADRATURE = 32
"""Gauss order per axis: it resolves the settlement's cubic and the panel's
highest compiled order, so the integrals below are a numerical rule rather
than an element constant."""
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
    samples an area mean can reuse it.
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


def named_ports(spec: ElementSpec, named: frozenset[str]):
    """The spec's line ports a junction names and that lie on an edge."""
    if spec.planform != "rectangular":
        return ()
    return tuple(port for port in spec.ports
                 if _named_edge(port, named, spec.dims_m))


def _settlement(edge, clamped, U: np.ndarray, V: np.ndarray):
    """The interface settlement and its second derivatives, normalized."""
    axis, side = edge
    toward = 1.0 if side > 0.0 else -1.0
    across, normal = (U, V) if axis == 1 else (V, U)
    normal = normal if side > 0.0 else 1.0 - normal
    s0, s1, s2 = _factor(1, clamped)(across)
    v0, v1, v2 = _profile(clamped)(normal)
    first, second = s2 * v0, s0 * v2
    uu, vv = (first, second) if axis == 1 else (second, first)
    return s0 * v0, uu, vv, s1 * v1 * toward


def settlement_value(edge, clamped, dims, points: np.ndarray) -> np.ndarray:
    """The settlement sampled at physical plate points."""
    points = np.asarray(points, dtype=float)
    x = np.clip(0.5 + points[:, 0] / dims[0], 0.0, 1.0)
    y = np.clip(0.5 + points[:, 1] / dims[1], 0.0, 1.0)
    return _settlement(edge, clamped, x, y)[0]


def settlement_mean(edge, clamped, U, V, weights) -> float:
    """The settlement's area mean over the plate."""
    return float(np.sum(weights * _settlement(edge, clamped, U, V)[0]))


def constraint_value(edge, clamped, dims, points, correction, rows,
                     column: int) -> np.ndarray:
    """The full static-condensed field of one boundary coordinate."""
    points = np.asarray(points, dtype=float)
    value = settlement_value(edge, clamped, dims, points)
    for index, row in enumerate(rows):
        shape = plate_shape(dims, clamped, points, row[0], row[1])
        value = value + correction[index, column] * shape / math.sqrt(row[3])
    return value


def _grid():
    """Gauss nodes on the plate's normalized coordinates."""
    nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE)
    axis = 0.5 * (nodes + 1.0)
    half = 0.5 * weights
    U, V = np.meshgrid(axis, axis, indexing="ij")
    return U, V, np.outer(half, half)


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
    clamped = _plate_is_clamped(geom)
    dims = spec.dims_m
    thickness = spec.thickness_m or dims[2]
    rigidity = _rigidities(mat, thickness)
    areal = mat.density_kg_m3 * thickness
    U, V, weights = _grid()
    edges = [edge_of(port, dims) for port in ports]
    lifts = [_settlement(edge, clamped, U, V) for edge in edges]
    modes = [_mode(rows, index, clamped, U, V)
             for index in range(len(rows))]
    stiffness, mass, correction, coupling = _condense(
        rigidity, areal, dims, weights, lifts, modes, rows)
    return BoundaryModes(tuple(edges), stiffness, mass, coupling,
                         correction, (U, V, weights))

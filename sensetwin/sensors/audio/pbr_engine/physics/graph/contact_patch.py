"""Local rectangular-rim contact footprints and their C2 boundary lifts.

A point footprint is an independent interface coordinate, not a sampled line.
Its compact along-edge bump vanishes with two derivatives at both limits and
multiplies the plate's existing across-edge settlement. Composite Gauss panels
split at footprint limits keep small patches resolved in the shared static
condensation used by line boundary coordinates.
"""
from __future__ import annotations

import math

import numpy as np

from .spec import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    port_index,
    split_port_ref,
)

_EDGE_TOLERANCE = 1.0e-9
_GAUSS_ORDER = 16
_BINDING_JUNCTIONS = frozenset({"contact", "spring", "glue", "support"})


def _edge_side(points: np.ndarray, axis: int, half: float):
    """The outward side of one candidate edge, or None."""
    offset = np.abs(points[:, axis]) - half
    if not np.all(np.abs(offset) <= _EDGE_TOLERANCE):
        return None
    return 1.0 if points[0, axis] > 0.0 else -1.0


def point_edges(port, dims) -> tuple[tuple[int, float], ...]:
    """Every plate edge containing a point, including corner ambiguity."""
    points = np.asarray([port.position], dtype=float)
    half = np.asarray(dims[:2], dtype=float) / 2.0
    sides = (_edge_side(points, axis, half[axis]) for axis in (0, 1))
    return tuple((axis, side) for axis, side in enumerate(sides)
                 if side is not None)


def _footprint(port) -> float:
    """The positive finite footprint radius, or an authoring error."""
    radius = port.footprint_radius_m
    if radius is None:
        raise AssemblySpecError(
            f"element port {port.id!r}: a boundary point needs "
            "footprint_radius_m; state the contact geometry or use an "
            "area, line or frame boundary"
        )
    if not math.isfinite(float(radius)) or radius <= 0.0:
        raise AssemblySpecError(
            f"element port {port.id!r}: footprint_radius_m must be "
            "positive and finite"
        )
    return float(radius)


def _local_edge(port, dims, edges):
    """One unambiguous edge and its strictly fitting local footprint."""
    if len(edges) != 1:
        raise AssemblySpecError(
            f"element port {port.id!r}: a boundary point must be strictly "
            "inside one edge, not a corner or edge-ambiguous position"
        )
    axis, side = edges[0]
    radius = _footprint(port)
    along = float(port.position[1 - axis])
    room = dims[1 - axis] / 2.0 - abs(along)
    if radius >= room:
        raise AssemblySpecError(
            f"element port {port.id!r}: footprint_radius_m reaches or "
            "exceeds an adjacent corner"
        )
    return axis, side, along, radius


def boundary_edge(port, dims):
    """An activated boundary point's local edge, or None for an interior."""
    edges = point_edges(port, dims)
    if not edges:
        return None
    return _local_edge(port, dims, edges)


def _rectangular_plate(element: ElementSpec) -> bool:
    """Whether an element uses the rectangular local-patch contract."""
    return element.kind == "plate" and element.planform == "rectangular"


def _active_point(port, named: frozenset[str]) -> bool:
    """Whether a point port is activated by this assembly."""
    return port.id in named and port.kind == "point"


def _activated_points(element: ElementSpec, named: frozenset[str]):
    """The local point ports an assembly activates, if it is rectangular."""
    if not _rectangular_plate(element):
        return ()
    return tuple(
        port for port in element.ports
        if _active_point(port, named) and point_edges(port, element.dims_m)
    )


def validate_element(element: ElementSpec, named: frozenset[str]) -> None:
    """Reject invalid local footprints on activated rectangular edge points."""
    for port in _activated_points(element, named):
        if port.footprint_radius_m is None:
            raise AssemblySpecError(
                f"element {element.id!r}, port {port.id!r}: a boundary "
                "point needs footprint_radius_m; state the contact geometry "
                "or use an area, line or frame boundary"
            )
        boundary_edge(port, element.dims_m)


def _binding_refs(spec: AssemblySpec) -> list[str]:
    """Junction interfaces plus direct-strike points, grouped by element."""
    kinds = port_index(spec)
    refs = [ref for junction in spec.junctions
            if junction.kind in _BINDING_JUNCTIONS for ref in junction.ports]
    refs += [ref for ref in spec.contact_ports if kinds[ref] == "point"]
    return refs


def _free_lines(elements):
    for element in elements:
        if _rectangular_plate(element) and element.boundary == "free":
            yield from (f"{element.id}.{p.id}" for p in element.ports
                        if p.kind == "line")


def boundary_names(spec: AssemblySpec) -> dict[str, frozenset[str]]:
    """Ports that can activate a boundary coordinate in this assembly.

    Every junction-named line keeps its existing coordinate. A point activates
    through a binding junction or the contact set; a support must state its
    footprint when its point lies on the rim. Interior and area foundations
    keep their existing nodal or area-mean behavior.
    """
    kinds = port_index(spec)
    refs = [ref for junction in spec.junctions
            for ref in junction.ports
            if kinds.get(ref) in {"line", "frame_line"}]
    refs += _binding_refs(spec)
    refs.extend(_free_lines(spec.elements))
    named: dict[str, set[str]] = {}
    for ref in refs:
        element_id, port_id = split_port_ref(ref)
        named.setdefault(element_id, set()).add(port_id)
    return {key: frozenset(value) for key, value in named.items()}


def validate_spec_contacts(spec: AssemblySpec) -> None:
    """Validate local footprints before any component is compiled."""
    named = boundary_names(spec)
    for element in spec.elements:
        validate_element(element, named.get(element.id, frozenset()))


def patch_factor(edge, coordinate: np.ndarray):
    """The compact C2 bump and its first two along-edge derivatives."""
    _, _, center, radius = edge
    scaled = (np.asarray(coordinate) - center) / radius
    inside = np.abs(scaled) < 1.0
    complement = 1.0 - scaled * scaled
    value = np.where(inside, complement ** 3, 0.0)
    first = np.where(inside, -6.0 * scaled * complement ** 2 / radius, 0.0)
    second = np.where(
        inside, (-6.0 + 36.0 * scaled ** 2 - 30.0 * scaled ** 4)
        / radius ** 2, 0.0,
    )
    return value, first, second


def patch_multiplier(edge, dims, U, V):
    """The bump and its normalized derivatives on a plate grid."""
    axis = edge[0]
    length = dims[1 - axis]
    along = ((U, V)[1 - axis] - 0.5) * length
    value, first, second = patch_factor(edge, along)
    first, second = first * length, second * length ** 2
    zero = np.zeros_like(value)
    derivatives = ((first, zero, second, zero)
                   if axis == 1 else (zero, first, zero, second))
    return value, *derivatives


def _knots(edges, dims, axis: int) -> np.ndarray:
    """Normalized panel boundaries at every local footprint limit."""
    limits = []
    for edge in edges:
        if len(edge) > 2 and edge[0] == 1 - axis:
            limits.extend((edge[2] - edge[3], edge[2] + edge[3]))
    normalized = [0.5 + np.asarray(limits) / dims[axis]]
    return np.unique(np.r_[0.0, *normalized, 1.0])


def _composite_axis(knots: np.ndarray):
    """Gauss nodes and normalized weights over partitioned intervals."""
    nodes, weights = np.polynomial.legendre.leggauss(_GAUSS_ORDER)
    half = 0.5 * np.diff(knots)
    middle = 0.5 * (knots[:-1] + knots[1:])
    axis = (middle[:, None] + half[:, None] * nodes).ravel()
    weight = (half[:, None] * weights).ravel()
    return axis, weight


def patch_grid(edges, dims):
    """A whole-plate composite rule resolving every local footprint."""
    x, wx = _composite_axis(_knots(edges, dims, 0))
    y, wy = _composite_axis(_knots(edges, dims, 1))
    U, V = np.meshgrid(x, y, indexing="ij")
    return U, V, np.outer(wx, wy)


def plate_grid():
    """The original fixed whole-plate Gauss rule for line coordinates."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    axis = 0.5 * (nodes + 1.0)
    half = 0.5 * weights
    U, V = np.meshgrid(axis, axis, indexing="ij")
    return U, V, np.outer(half, half)

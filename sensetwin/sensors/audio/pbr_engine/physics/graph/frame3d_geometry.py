"""Rectangular cage topology shared by frame builders and box scenes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spec import PortSpec


@dataclass(frozen=True)
class EdgeLayout:
    """One panel edge and its matching global frame interface."""

    panel_id: str
    port_id: str
    plate: PortSpec
    frame: PortSpec


@dataclass(frozen=True)
class PanelLayout:
    """One box face in the plate element's local coordinate frame."""

    element_id: str
    dims: tuple[float, float, float]
    center: tuple[float, float, float]
    normal: tuple[float, float, float]


def _axes(normal):
    outward = np.asarray(normal, dtype=float)
    helper = np.array([0.0, 0.0, 1.0]) if abs(outward[2]) < 0.9 else (
        np.array([0.0, 1.0, 0.0]))
    first = np.cross(helper, outward)
    first /= np.linalg.norm(first)
    return first, np.cross(outward, first)


def panels(dims):
    """The six faces, with the same local axes as the radiating face."""
    x, y, z = dims
    definitions = (
        ("top", (x, y, 0.0), (0.0, 0.0, z / 2), (0, 0, 1)),
        ("bottom", (x, y, 0.0), (0.0, 0.0, -z / 2), (0, 0, -1)),
        ("left", (y, z, 0.0), (-x / 2, 0.0, 0.0), (-1, 0, 0)),
        ("right", (y, z, 0.0), (x / 2, 0.0, 0.0), (1, 0, 0)),
        ("front", (x, z, 0.0), (0.0, -y / 2, 0.0), (0, -1, 0)),
        ("back", (x, z, 0.0), (0.0, y / 2, 0.0), (0, 1, 0)),
    )
    return tuple(PanelLayout(name, sizes, center, normal)
                 for name, sizes, center, normal in definitions)


def _world(panel, first, second, u, v):
    return (np.asarray(panel.center)
            + u * panel.dims[0] / 2 * first
            + v * panel.dims[1] / 2 * second)


def _edge(panel, first, second, axis, side):
    fixed = side
    ends = ((fixed, -1.0), (fixed, 1.0)) if axis == 0 else (
        ((-1.0, fixed), (1.0, fixed)))
    points = [_world(panel, first, second, u, v) for u, v in ends]
    start, stop = points
    tangent = stop - start
    length = float(np.linalg.norm(tangent))
    unit = tangent / length
    suffix = f"{'u' if axis == 0 else 'v'}{(side + 1) // 2}"
    port_id = f"{panel.element_id}_{suffix}"
    middle = (start + stop) / 2 - np.asarray(panel.center)
    axes = np.array([first, second])
    plate = PortSpec(
        suffix, "line", position=(*tuple(axes @ middle), 0.0),
        direction=(*tuple(axes @ unit), 0.0), length_m=length,
        samples=8,
    )
    frame = PortSpec(
        port_id, "line", position=tuple((start + stop) / 2),
        normal=tuple(panel.normal), direction=tuple(unit), length_m=length,
        samples=8,
    )
    return EdgeLayout(panel.element_id, port_id, plate, frame)


def _panel_edges(panel):
    first, second = _axes(panel.normal)
    return tuple(_edge(panel, first, second, axis, side)
                 for axis in (0, 1) for side in (-1, 1))


def edges(dims):
    """All 24 panel edges, each mapped to the global cage boundary."""
    return tuple(edge for panel in panels(dims)
                 for edge in _panel_edges(panel))


def beam_for_port(port, dims):
    """The cage member carrying one full-edge line port."""
    points = np.asarray(corners(dims))
    for beam in beams(dims):
        start, end = points[beam[0]], points[beam[1]]
        tangent = beam[3]
        offset = np.asarray(port.position) - start
        distance = np.linalg.norm(offset - (offset @ tangent) * tangent)
        aligned = abs(float(np.dot(port.direction, tangent)))
        if distance < 1.0e-9 and aligned > 1.0 - 1.0e-9:
            return beam
    raise ValueError(f"frame3d port {port.id!r} is not on a cage edge")


_CORNER_SIGNS = (
    (-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, 1),
)


def corners(dims):
    """Eight cage corners in bit order, smallest coordinate first."""
    return tuple(tuple(sign * length / 2 for sign, length in zip(row, dims))
                 for row in _CORNER_SIGNS)


def _axis_beams(points, axis):
    result = []
    for index, point in enumerate(points):
        if point[axis] > 0:
            continue
        other = index | (1 << axis)
        tangent = points[other] - point
        tangent /= np.linalg.norm(tangent)
        helper = np.zeros(3)
        helper[(axis + 1) % 3] = 1.0
        first = np.cross(helper, tangent)
        first /= np.linalg.norm(first)
        second = np.cross(tangent, first)
        result.append((index, other, float(np.linalg.norm(
            points[other] - point)), tangent, first, second))
    return tuple(result)


def beams(dims):
    """Twelve axis-aligned members as endpoint indices and local axes."""
    points = np.asarray(corners(dims))
    return tuple(beam for axis in range(3)
                 for beam in _axis_beams(points, axis))

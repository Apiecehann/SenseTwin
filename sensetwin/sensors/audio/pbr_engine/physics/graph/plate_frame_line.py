"""Full-edge frame_line geometry and analytic Kirchhoff plate traces."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import PI
from .spec import AssemblySpecError, PortSpec

_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class FrameEdge:
    """One full rectangular-plate edge in the port's tangent direction."""

    port: PortSpec
    axis: int
    side: float
    sign: float
    length: float

    @property
    def along(self) -> int:
        return 1 - self.axis

    @property
    def tangent(self) -> np.ndarray:
        vector = np.zeros(3)
        vector[self.along] = self.sign
        return vector

    @property
    def normal(self) -> np.ndarray:
        vector = np.zeros(3)
        vector[self.axis] = self.side
        return vector

    @property
    def offsets(self) -> np.ndarray:
        return (np.arange(self.port.samples) + 0.5) / self.port.samples - 0.5

    @property
    def points(self) -> np.ndarray:
        return (np.asarray(self.port.position)
                + self.offsets[:, None] * self.length * self.tangent)

    @property
    def positions(self) -> np.ndarray:
        return self.offsets + 0.5


def _centered(position, tangent, dims, axis: int) -> bool:
    half = dims[axis] / 2.0
    side = 1.0 if position[axis] > 0.0 else -1.0
    return all((
        abs(position[axis] - side * half) <= _TOLERANCE,
        abs(tangent[axis]) <= _TOLERANCE,
        abs(position[1 - axis]) <= _TOLERANCE,
        abs(position[2]) <= _TOLERANCE,
    ))


def _candidate(port: PortSpec, dims, axis: int):
    """The edge side when a port is centered on that complete plate edge."""
    position = np.asarray(port.position, dtype=float)
    tangent = np.asarray(port.direction, dtype=float)
    tangent = tangent / np.linalg.norm(tangent)
    aligned = abs(tangent[1 - axis]) > 1.0 - _TOLERANCE
    full = math.isclose(dims[1 - axis], float(port.length_m),
                        rel_tol=1.0e-9, abs_tol=_TOLERANCE)
    valid = all((_centered(position, tangent, dims, axis), aligned, full))
    if valid:
        side = 1.0 if position[axis] > 0.0 else -1.0
        return axis, side
    return None


def frame_edge(port: PortSpec, dims) -> FrameEdge:
    """Resolve a centered full-edge frame_line port, rejecting partial edges."""
    candidates = [_candidate(port, dims, axis) for axis in (0, 1)]
    matches = [candidate for candidate in candidates if candidate is not None]
    if len(matches) != 1:
        raise AssemblySpecError(
            f"plate frame_line port {port.id!r} must be a centered full edge"
        )
    axis, side = matches[0]
    tangent = np.asarray(port.direction, dtype=float)
    sign = 1.0 if tangent[1 - axis] > 0.0 else -1.0
    return FrameEdge(port, axis, side, sign, float(dims[1 - axis]))


def _factor(order: int, coordinate: np.ndarray, clamped: bool):
    """A one-dimensional plate factor and its normalized first derivative."""
    angle = PI * order * coordinate
    if not clamped:
        return np.sin(angle), PI * order * np.cos(angle)
    base = np.sin(PI * coordinate)
    first = PI * np.cos(PI * coordinate)
    value = base * np.sin(angle)
    derivative = first * np.sin(angle) + base * PI * order * np.cos(angle)
    return value, derivative


def bending_trace(edge: FrameEdge, dims, clamped: bool, rows) -> np.ndarray:
    """Bending modes as interleaved w, dw/ds and outward normal slope."""
    uv = np.clip(0.5 + edge.points[:, :2] / np.asarray(dims[:2]), 0.0, 1.0)
    trace = np.zeros((len(rows), 3 * edge.port.samples))
    for index, (m, n, _, mass) in enumerate(rows):
        p, dp = _factor(m, uv[:, 0], clamped)
        q, dq = _factor(n, uv[:, 1], clamped)
        scale = math.sqrt(mass)
        trace[index, 0::3] = p * q / scale
        if edge.axis == 0:
            slope, twist = p * dq, dp * q
        else:
            slope, twist = dp * q, p * dq
        trace[index, 1::3] = edge.sign * slope / dims[edge.along] / scale
        trace[index, 2::3] = edge.side * twist / dims[edge.axis] / scale
    return trace


def rigid_trace(edge: FrameEdge, dims, mass: float) -> np.ndarray:
    """Mass-normalized heave and tilt traces on a frame_line edge."""
    tilt = math.sqrt(mass / 3.0)
    points = edge.points
    heave = np.full(edge.port.samples, 1.0 / math.sqrt(mass))
    tilt_x = 2.0 * points[:, 0] / (dims[0] * tilt)
    tilt_y = 2.0 * points[:, 1] / (dims[1] * tilt)
    slope_x = 2.0 * edge.tangent[0] / (dims[0] * tilt)
    slope_y = 2.0 * edge.tangent[1] / (dims[1] * tilt)
    twist_x = 2.0 * edge.normal[0] / (dims[0] * tilt)
    twist_y = 2.0 * edge.normal[1] / (dims[1] * tilt)
    return np.vstack((
        _channels(heave, np.zeros_like(heave), np.zeros_like(heave)),
        _channels(tilt_x, slope_x, twist_x),
        _channels(tilt_y, slope_y, twist_y),
    ))


def _channels(value, slope, twist) -> np.ndarray:
    """Interleave three full-edge fields in the frame3d channel order."""
    result = np.empty((value.size, 3))
    result[:, 0], result[:, 1], result[:, 2] = value, slope, twist
    return result.ravel()

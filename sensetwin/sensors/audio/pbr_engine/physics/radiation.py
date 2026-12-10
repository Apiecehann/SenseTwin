"""Coherent Rayleigh apertures: the engine's one radiation representation."""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import C_AIR, PI, RHO_AIR
from .radiation_grids import (  # noqa: F401  (re-exported for callers)
    _quadrature_order,
    cylinder_surface,
    sphere_surface,
    spherical_cap_surface,
    tube_mouths,
)


_ON_AXIS = np.array([0.0, 0.0, 1.0])
# Free-field kernel: the 4 pi solid angle, not the 2 pi baffled one. A face
# that is not mounted in an infinite rigid plane radiates into full space, so
# the 1 m pressure is rho0 f / (4 pi) * integral, half the baffled value. The
# same g then gives R_rad = 4 pi |g|^2 / Z0 for the power crossing the 1 m
# sphere, so pressure and damping stay one operator.
_FREE_FIELD = 0.5
# One side at the face plane. A face with a known back adds one entry per
# side, so a face without one keeps exactly the arithmetic it had.
_ONE_SIDE = ((0.0, 1.0),)


def _kernel(z_positions, weights, distances, frequency_hz) -> np.ndarray:
    """Sum of the retarded kernels over a face's sides, one vector per node."""
    k = 2.0 * PI * float(frequency_hz) / C_AIR
    total = None
    for (_, weight), distance in zip(z_positions, distances):
        term = weight * weights * np.exp(
            -1j * k * (distance - 1.0)) / distance
        total = term if total is None else total + term
    return np.zeros(np.shape(weights), dtype=complex) if total is None else total


def _unit(vector) -> np.ndarray:
    """A unit vector, rejecting one with no direction."""
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if norm <= 0.0:
        raise ValueError("A face normal needs a direction")
    return value / norm


def _plane_axes(normal) -> tuple[np.ndarray, np.ndarray]:
    """A right-handed in-plane frame whose third axis is the outward normal."""
    outward = _unit(normal)
    helper = np.array([0.0, 0.0, 1.0]) if abs(outward[2]) < 0.9 else (
        np.array([0.0, 1.0, 0.0]))
    first = np.cross(helper, outward)
    first = first / np.linalg.norm(first)
    return first, np.cross(outward, first)


class PlateAperture:
    """One rectangular plate's modes projected to a one-metre microphone.

    The aperture is the Rayleigh integral
    ``g_i = rho0 f_i * integral phi_i exp(-jk(r-1))/r dS`` at the plate's
    modal frequency. ``phi_i`` is the mass-normalized mode shape, so ``g_i``
    is the complex pressure per unit modal velocity. The common 90-degree
    far-field phase is dropped, matching the engine's velocity convention.

    The receiver defaults to one metre along the plate normal. A face whose
    symmetric modes must not cancel moves it off axis, which is why the
    distance is measured from the receiver rather than from ``(0, 0, 1)``.

    ``position`` and ``normal`` place the surface in the body's frame. A face
    at the origin facing +z keeps the identity frame, so a single-face object
    computes exactly what it did before; a body with several faces states
    where each one is, and then the microphone measures the retarded phase
    from that face instead of from a shared origin.

    ``sides`` lists the planes the face radiates from as ``(z_m, weight)``.
    The default is the face itself; a thin face adds its back side, whose
    opposite normal is carried by a negative weight.
    """

    def __init__(self, dims_m, rows, shape, normal_sign: float = 1.0,
                 receiver=(0.0, 0.0, 1.0), sides=_ONE_SIDE,
                 position=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0)):
        self.dims_m = tuple(float(value) for value in dims_m)
        self.rows = tuple(rows)
        self.shape = shape
        self.normal_sign = float(normal_sign)
        self.receiver = np.asarray(receiver, dtype=float)
        self.sides = tuple(sides)
        self.position = np.asarray(position, dtype=float)
        self.normal = _unit(normal)
        self._flat = (not np.any(self.position)
                      and np.array_equal(self.normal, _ON_AXIS))
        self._grid = self._make_grid()

    def _world(self, z_m: float) -> np.ndarray:
        """The surface points of one side, placed in the body's frame."""
        points, _ = self._grid
        if self._flat:
            shifted = points.copy()
            shifted[:, 2] += z_m
            return shifted
        first, second = _plane_axes(self.normal)
        return (self.position + np.outer(points[:, 0], first)
                + np.outer(points[:, 1], second) + z_m * self.normal)

    def _distances(self, z_m: float) -> np.ndarray:
        """Distance from the receiver to every surface point on one side."""
        if self._flat and np.array_equal(self.receiver, _ON_AXIS):
            # Keep the on-axis expression exact for the existing scenes.
            points, _ = self._grid
            return np.sqrt((1.0 - z_m) ** 2
                           + points[:, 0] ** 2 + points[:, 1] ** 2)
        offset = self._world(z_m) - self.receiver
        return np.sqrt(np.sum(offset * offset, axis=1))

    def _make_grid(self):
        span = max(self.dims_m[0], self.dims_m[1])
        max_hz = max((row[2] for row in self.rows), default=1.0)
        order = _quadrature_order(span, max_hz)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        x = nodes * self.dims_m[0] / 2.0
        y = nodes * self.dims_m[1] / 2.0
        xx, yy = np.meshgrid(x, y, indexing="ij")
        wx = weights * self.dims_m[0] / 2.0
        wy = weights * self.dims_m[1] / 2.0
        area_weight = np.outer(wx, wy).ravel()
        points = np.column_stack((
            xx.ravel(),
            yy.ravel(),
            np.zeros(xx.size),
        ))
        return points, area_weight

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        """Complex gain of every coordinate at one frequency."""
        points, area_weight = self._grid
        kernel = _kernel(self.sides, area_weight,
                         [self._distances(z_m) for z_m, _ in self.sides],
                         frequency_hz)
        out = np.empty(len(self.rows), dtype=complex)
        for index, (m, n, _, mass) in enumerate(self.rows):
            shape = self.shape(points, int(m), int(n))
            out[index] = (self.normal_sign * _FREE_FIELD * RHO_AIR
                          * float(frequency_hz)
                          * np.dot(shape / math.sqrt(float(mass)), kernel))
        return out

    def gain_modal(self) -> np.ndarray:
        """Complex gain of every coordinate at its own modal frequency."""
        return np.asarray([
            self.gain_at(float(row[2]))[index]
            for index, row in enumerate(self.rows)
        ])


class PresetAperture:
    """A modal gain already evaluated by a shape-specific aperture.

    A single element's assembled mode frequency equals its own modal
    frequency, so the nearest preset row is exact. A mixed assembly that
    needs an arbitrary-frequency projection should use a live aperture.
    """

    def __init__(self, frequencies, gains):
        self.frequencies = np.asarray(frequencies, dtype=float)
        self.gains = np.asarray(gains, dtype=complex)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        index = int(np.argmin(np.abs(self.frequencies - frequency_hz)))
        out = np.zeros(len(self.gains), dtype=complex)
        out[index] = self.gains[index]
        return out


class CircularPlateAperture:
    """Axisymmetric circular plate projected to the one-metre microphone.

    ``rows`` are ``(frequency_hz, modal_mass_kg)`` and ``shape`` maps
    ``(index, radius_ratio)`` to the mass-normalized mode shape.
    """

    def __init__(self, radius_m, rows, shape, sides=_ONE_SIDE):
        self.radius_m = float(radius_m)
        self.rows = tuple(rows)
        self.shape = shape
        self.sides = tuple(sides)
        self._grid = self._make_grid()

    def _make_grid(self):
        max_hz = max((row[0] for row in self.rows), default=1.0)
        order = _quadrature_order(self.radius_m, max_hz)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        ratio = (nodes + 1.0) / 2.0
        radius = ratio * self.radius_m
        radial_weight = weights / 2.0 * self.radius_m
        count = max(16, 2 * order)
        angle = 2.0 * PI * (np.arange(count) + 0.5) / count
        angular_weight = 2.0 * PI / count
        xx = np.outer(radius, np.cos(angle))
        yy = np.outer(radius, np.sin(angle))
        distance = np.sqrt(1.0 + xx ** 2 + yy ** 2)
        weight = (radius * radial_weight)[:, None] * angular_weight
        return ratio, xx, yy, distance, weight

    def _distances(self, z_m: float) -> np.ndarray:
        ratio, xx, yy, distance, weight = self._grid
        if z_m == 0.0:
            return distance
        return np.sqrt((1.0 - z_m) ** 2 + xx ** 2 + yy ** 2)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        ratio, xx, yy, distance, weight = self._grid
        kernel = _kernel(self.sides, weight,
                         [self._distances(z_m) for z_m, _ in self.sides],
                         frequency_hz)
        out = np.empty(len(self.rows), dtype=complex)
        for index, (_, mass) in enumerate(self.rows):
            values = np.asarray([
                self.shape(index, float(r)) for r in ratio
            ])
            cells = np.outer(values, np.ones(weight.shape[1]))
            out[index] = (_FREE_FIELD * RHO_AIR * float(frequency_hz)
                          * np.sum(cells * kernel) / math.sqrt(float(mass)))
        return out

    def gain_modal(self) -> np.ndarray:
        """Complex gain of every coordinate at its own modal frequency."""
        return np.asarray([
            self.gain_at(float(row[0]))[index]
            for index, row in enumerate(self.rows)
        ])


class SurfaceAperture:
    """A mode's radiating surface projected to one local microphone.

    ``rows`` are ``(frequency_hz, modal_mass_kg)`` and ``shape(index, points)``
    returns the raw mode value at each surface point, normalized here by the
    modal mass. ``weights`` are the surface weights, so a caller can fold a
    mouth's sign and its ``1/area`` into them. ``receiver`` is the one-metre
    microphone in the element frame; an axisymmetric body uses an oblique
    direction so that no ring mode falls on the axis, where every
    ``cos(n theta)`` lobe cancels exactly.
    """

    def __init__(self, points, weights, rows, shape,
                 receiver=(0.0, 0.0, 1.0), sides=_ONE_SIDE):
        self.points = np.asarray(points, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.rows = tuple(rows)
        self.shape = shape
        self.receiver = np.asarray(receiver, dtype=float)
        self.sides = tuple(sides)

    def _distances(self, z_m: float) -> np.ndarray:
        shifted = self.points.copy()
        shifted[:, 2] += z_m
        offset = shifted - self.receiver
        return np.sqrt(np.sum(offset * offset, axis=1))

    def _kernel(self, frequency_hz: float) -> np.ndarray:
        return _kernel(self.sides, self.weights,
                       [self._distances(z_m) for z_m, _ in self.sides],
                       frequency_hz)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        """Complex gain of every coordinate at one frequency."""
        kernel = self._kernel(frequency_hz)
        out = np.empty(len(self.rows), dtype=complex)
        for index, (_, mass) in enumerate(self.rows):
            values = np.asarray(self.shape(index, self.points), dtype=float)
            out[index] = (_FREE_FIELD * RHO_AIR * float(frequency_hz)
                          * np.dot(values, kernel) / math.sqrt(float(mass)))
        return out

    def gain_modal(self) -> np.ndarray:
        """Complex gain of every coordinate at its own modal frequency."""
        return np.asarray([
            self.gain_at(float(row[0]))[index]
            for index, row in enumerate(self.rows)
        ])

"""Coherent Rayleigh apertures: the engine's one radiation representation."""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import C_AIR, PI, RHO_AIR


def _quadrature_order(span_m: float, max_hz: float) -> int:
    """Gauss order that resolves the retarded phase across the plate."""
    k_span = 2.0 * PI * max_hz * span_m / C_AIR
    return int(min(64, max(12, math.ceil(k_span / PI) + 8)))


_ON_AXIS = np.array([0.0, 0.0, 1.0])
# Free-field kernel: the 4 pi solid angle, not the 2 pi baffled one. A face
# that is not mounted in an infinite rigid plane radiates into full space, so
# the 1 m pressure is rho0 f / (4 pi) * integral, half the baffled value. The
# same g then gives R_rad = 4 pi |g|^2 / Z0 for the power crossing the 1 m
# sphere, so pressure and damping stay one operator.
_FREE_FIELD = 0.5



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
    """

    def __init__(self, dims_m, rows, shape, normal_sign: float = 1.0,
                 receiver=(0.0, 0.0, 1.0)):
        self.dims_m = tuple(float(value) for value in dims_m)
        self.rows = tuple(rows)
        self.shape = shape
        self.normal_sign = float(normal_sign)
        self.receiver = np.asarray(receiver, dtype=float)
        self._grid = self._make_grid()

    def _distance(self, points):
        """Distance from the receiver to every surface point."""
        if np.array_equal(self.receiver, _ON_AXIS):
            # Keep the on-axis expression exact for the existing scenes.
            return np.sqrt(1.0 + points[:, 0] ** 2 + points[:, 1] ** 2)
        offset = points - self.receiver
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
        return points, area_weight, self._distance(points)

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        """Complex gain of every coordinate at one frequency."""
        points, weights, distance = self._grid
        k = 2.0 * PI * float(frequency_hz) / C_AIR
        kernel = weights * np.exp(-1j * k * (distance - 1.0)) / distance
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

    def __init__(self, radius_m, rows, shape):
        self.radius_m = float(radius_m)
        self.rows = tuple(rows)
        self.shape = shape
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

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        ratio, xx, yy, distance, weight = self._grid
        k = 2.0 * PI * float(frequency_hz) / C_AIR
        kernel = weight * np.exp(-1j * k * (distance - 1.0)) / distance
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
                 receiver=(0.0, 0.0, 1.0)):
        self.points = np.asarray(points, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.rows = tuple(rows)
        self.shape = shape
        self.receiver = np.asarray(receiver, dtype=float)
        offset = self.points - self.receiver
        self._distance = np.sqrt(np.sum(offset * offset, axis=1))

    def _kernel(self, frequency_hz: float) -> np.ndarray:
        k = 2.0 * PI * float(frequency_hz) / C_AIR
        return (self.weights * np.exp(-1j * k * (self._distance - 1.0))
                / self._distance)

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


def cylinder_surface(radius_m: float, height_m: float,
                     max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes on an open cylinder's lateral surface."""
    order = _quadrature_order(max(2.0 * PI * radius_m, height_m), max_hz)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    count = max(16, 2 * order)
    theta = 2.0 * PI * (np.arange(count) + 0.5) / count
    z = (nodes + 1.0) * height_m / 2.0
    cos_t = np.broadcast_to(np.cos(theta)[:, None], (count, order))
    sin_t = np.broadcast_to(np.sin(theta)[:, None], (count, order))
    zz = np.broadcast_to(z[None, :], (count, order))
    points = np.column_stack((
        (radius_m * cos_t).ravel(),
        (radius_m * sin_t).ravel(),
        zz.ravel(),
    ))
    weight = np.outer(np.full(count, 2.0 * PI / count),
                      weights * height_m / 2.0).ravel()
    return points, weight * radius_m


def spherical_cap_surface(radius_m: float, height_m: float,
                          max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes on a spherical cap between its apex and lip."""
    cap = (radius_m ** 2 + height_m ** 2) / (2.0 * height_m)
    lip = 2.0 * math.atan(height_m / radius_m)
    order = _quadrature_order(2.0 * cap * math.sin(lip), max_hz)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    count = max(16, 2 * order)
    phi = (nodes + 1.0) * lip / 2.0
    theta = 2.0 * PI * (np.arange(count) + 0.5) / count
    sin_phi = np.sin(phi)
    xx = cap * np.outer(np.cos(theta), sin_phi)
    yy = cap * np.outer(np.sin(theta), sin_phi)
    zz = np.broadcast_to(cap * (1.0 - np.cos(phi)), (count, order))
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    radial = weights * lip / 2.0 * cap ** 2 * sin_phi
    weight = np.outer(np.full(count, 2.0 * PI / count), radial).ravel()
    return points, weight


def sphere_surface(radius_m: float,
                   max_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss nodes on a full sphere, weighted by its surface area."""
    order = _quadrature_order(2.0 * PI * radius_m, max_hz)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    count = max(16, 2 * order)
    theta = np.arccos(nodes)
    phi = 2.0 * PI * (np.arange(count) + 0.5) / count
    sin_theta = np.sin(theta)
    xx = radius_m * np.outer(sin_theta, np.cos(phi))
    yy = radius_m * np.outer(sin_theta, np.sin(phi))
    zz = np.broadcast_to(radius_m * np.cos(theta)[:, None], (order, count))
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    weight = ((weights * radius_m ** 2)[:, None]
              * np.full(count, 2.0 * PI / count))
    return points, weight.ravel()


def tube_mouths(length_m: float, width_m: float, height_m: float,
                max_hz: float,
                mouths=(-1.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes on a rectangular tube's two mouths.

    The weights integrate to ``mouths[0]`` on the -x face and ``mouths[1]``
    on the +x face, each face normalized by its area. A shape of one then
    describes unit volume velocity at a mouth, with positive flow leaving
    the +x face: a free plug takes ``(-1, 1)`` and cancels into a dipole, a
    port-fed neck takes ``(0, 1)`` and radiates as a monopole from its open
    end.
    """
    area = width_m * height_m
    order = _quadrature_order(max(width_m, height_m), max_hz)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    yy, zz = np.meshgrid(nodes * width_m / 2.0, nodes * height_m / 2.0,
                         indexing="ij")
    cell = np.outer(weights * width_m / 2.0,
                    weights * height_m / 2.0).ravel()
    points = []
    signs = []
    for offset, mouth in zip((0.0, length_m), mouths):
        points.append(np.column_stack((
            np.full(yy.size, offset), yy.ravel(), zz.ravel(),
        )))
        signs.append(np.full(yy.size, float(mouth) / area))
    return np.vstack(points), np.concatenate(signs) * np.tile(cell, 2)

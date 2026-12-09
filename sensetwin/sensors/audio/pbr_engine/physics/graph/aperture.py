"""Coherent Rayleigh aperture for rectangular plate modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import C_AIR, PI, RHO_AIR


def _quadrature_order(span_m: float, max_hz: float) -> int:
    """Gauss order that resolves the retarded phase across the plate."""
    k_span = 2.0 * PI * max_hz * span_m / C_AIR
    return int(min(64, max(12, math.ceil(k_span / PI) + 8)))


class PlateAperture:
    """One rectangular plate's modes projected to a one-metre microphone.

    The aperture is the Rayleigh integral
    ``g_i = rho0 f_i * integral phi_i exp(-jk(r-1))/r dS`` at the plate's
    modal frequency. ``phi_i`` is the mass-normalized mode shape, so ``g_i``
    is the complex pressure per unit modal velocity. The common 90-degree
    far-field phase is dropped, matching the engine's velocity convention.
    """

    def __init__(self, dims_m, rows, shape, normal_sign: float = 1.0):
        self.dims_m = tuple(float(value) for value in dims_m)
        self.rows = tuple(rows)
        self.shape = shape
        self.normal_sign = float(normal_sign)
        self._grid = self._make_grid()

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
        distance = np.sqrt(1.0 + xx.ravel() ** 2 + yy.ravel() ** 2)
        return points, area_weight, distance

    def gain_at(self, frequency_hz: float) -> np.ndarray:
        """Complex gain of every coordinate at one frequency."""
        points, weights, distance = self._grid
        k = 2.0 * PI * float(frequency_hz) / C_AIR
        kernel = weights * np.exp(-1j * k * (distance - 1.0)) / distance
        out = np.empty(len(self.rows), dtype=complex)
        for index, (m, n, _, mass) in enumerate(self.rows):
            shape = self.shape(points, int(m), int(n))
            out[index] = (self.normal_sign * RHO_AIR * float(frequency_hz)
                          * np.dot(shape / math.sqrt(float(mass)), kernel))
        return out

    def gain_modal(self) -> np.ndarray:
        """Complex gain of every coordinate at its own modal frequency."""
        return np.asarray([
            self.gain_at(float(row[2]))[index]
            for index, row in enumerate(self.rows)
        ])

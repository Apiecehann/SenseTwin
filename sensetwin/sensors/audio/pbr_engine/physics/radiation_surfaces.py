"""Radiation quadrature surfaces for static and moving receivers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import C_AIR, PI, RHO_AIR
from .radiation import (CircularPlateAperture, PlateAperture,
                        SurfaceAperture)


@dataclass
class _Surface:
    points: np.ndarray
    weights: np.ndarray
    modes: np.ndarray
    prefactor: complex = 0.5 * RHO_AIR


def _plate_modes(aperture) -> np.ndarray:
    points, _ = aperture._grid
    values = [aperture.shape(points, int(m), int(n))
              for m, n, _, _ in aperture.rows]
    modes = np.asarray(values, dtype=float).reshape(len(aperture.rows), -1)
    mass = np.sqrt([float(row[3]) for row in aperture.rows])
    return aperture.normal_sign * modes / mass[:, None]


def _plate_surface(aperture) -> _Surface:
    _, area = aperture._grid
    modes = _plate_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        points.append(aperture._world(float(z_m)))
        weights.append(side_weight * area)
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))


def _circular_modes(aperture) -> np.ndarray:
    ratio, xx, _, _, _ = aperture._grid
    rows = []
    for index, (_, mass) in enumerate(aperture.rows):
        radial = np.asarray([
            aperture.shape(index, float(value)) for value in ratio
        ])
        cells = np.outer(radial, np.ones(xx.shape[1]))
        rows.append(cells.ravel() / np.sqrt(float(mass)))
    return np.asarray(rows, dtype=float)


def _circular_surface(aperture) -> _Surface:
    _, xx, yy, _, weight = aperture._grid
    modes = _circular_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        points.append(np.column_stack((
            xx.ravel(), yy.ravel(), np.full(xx.size, float(z_m)),
        )))
        weights.append(
            side_weight * np.broadcast_to(weight, xx.shape).ravel())
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))


def _surface_modes(aperture) -> np.ndarray:
    values = [aperture.shape(index, aperture.points)
              for index in range(len(aperture.rows))]
    modes = np.asarray(values, dtype=float)
    mass = np.sqrt([float(row[1]) for row in aperture.rows])
    return modes / mass[:, None]


def _surface(aperture) -> _Surface:
    modes = _surface_modes(aperture)
    points, weights = [], []
    for z_m, side_weight in aperture.sides:
        shifted = aperture.points.copy()
        shifted[:, 2] += float(z_m)
        points.append(shifted)
        weights.append(side_weight * aperture.weights)
    return _Surface(np.vstack(points), np.concatenate(weights),
                    np.tile(modes, (1, len(aperture.sides))))


def _wall_surface(aperture, frequency) -> _Surface:
    """The wall Ritz field on the same adaptive grid as ``gain_at``."""
    basis = aperture.basis
    k = 2.0 * PI * frequency / C_AIR
    order = basis.order
    extra_x = int(np.ceil(k * basis.width / PI))
    extra_z = int(np.ceil(k * basis.height / PI))
    qx, wx = np.polynomial.legendre.leggauss(order + 1 + extra_x)
    qz, wz = np.polynomial.legendre.leggauss(order + 1 + extra_z)
    xb = np.polynomial.legendre.legval(qx, basis.coeff).T
    zb = (qz[:, None] + 1.0) / 2.0 * np.polynomial.legendre.legval(
        qz, basis.coeff).T
    xx, zz = np.meshgrid(qx * basis.width / 2.0,
                         qz * basis.height / 2.0, indexing="ij")
    points = np.column_stack((xx.ravel(), np.zeros(xx.size), zz.ravel()))
    area = (basis.area / 4.0 * np.kron(wx, wz)).ravel()
    modes = (np.kron(xb, zb) @ aperture.modes).T
    return _Surface(points, area, modes, prefactor=-0.5j * RHO_AIR)


def _wall_surfaces(aperture, frequencies):
    return [_wall_surface(aperture, float(value)) for value in frequencies]


def _surfaces(aperture, frequencies):
    from .graph.element_wall import WallAperture

    cases = (
        (PlateAperture, lambda: [_plate_surface(aperture)]),
        (CircularPlateAperture, lambda: [_circular_surface(aperture)]),
        (SurfaceAperture, lambda: [_surface(aperture)]),
        (WallAperture, lambda: _wall_surfaces(aperture, frequencies)),
    )
    for kind, build in cases:
        if isinstance(aperture, kind):
            return build()
    return None

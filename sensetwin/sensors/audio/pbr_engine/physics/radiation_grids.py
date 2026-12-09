"""Surface quadrature grids for the curved and tubular apertures.

The aperture classes own the retarded integral; this module owns where its
nodes sit and what area each node carries. Splitting it keeps the quadrature
rule next to the geometry it samples and the aperture file within its size
budget.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.constants import C_AIR, PI


def _quadrature_order(span_m: float, max_hz: float) -> int:
    """Gauss order that resolves the retarded phase across the plate."""
    k_span = 2.0 * PI * max_hz * span_m / C_AIR
    return int(min(64, max(12, math.ceil(k_span / PI) + 8)))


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

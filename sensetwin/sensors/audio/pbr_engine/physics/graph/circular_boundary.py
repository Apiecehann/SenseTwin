"""Lazy non-axisymmetric constraint lifts for a circular plate's rim."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.constants import PI
from ..modal.shapes import disk_shape
from ..radiation import SurfaceAperture
from .spec import ElementSpec

_QUADRATURE = 48
_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class CircularBoundary:
    """The rim harmonics, their physical mass and condensed stiffness."""

    orders: tuple[int, ...]
    mass: np.ndarray
    stiffness: np.ndarray


def boundary_ring(spec: ElementSpec, named: frozenset[str]):
    """The named ring on the plate's own boundary, if there is one."""
    rings = [port for port in spec.ports if port.id in named
             and port.kind == "ring"]
    boundary = [port for port in rings
                if abs(port.radius_m - spec.dims_m[0]) <= _TOLERANCE
                and np.linalg.norm(port.position[:2]) <= _TOLERANCE]
    if len(boundary) > 1:
        raise ValueError("A circular plate can name one boundary ring")
    return boundary[0] if boundary else None


def radial_coefficients(order: int, boundary: str, poisson: float):
    """The regular radial lift and its first two physical derivatives."""
    if boundary == "clamped":
        return (order + 2.0) / 2.0, -order / 2.0
    moment = ((order + 2.0) * (order + 1.0)
              + poisson * (order + 2.0 - order * order))
    slope = order * (order - 1.0) * (1.0 - poisson)
    b = -slope / (moment - slope)
    return 1.0 - b, b


def radial_lift(order: int, boundary: str, poisson: float,
                ratio: float) -> float:
    """Unit rim displacement of one regular circumferential harmonic."""
    a, b = radial_coefficients(order, boundary, poisson)
    x = np.clip(ratio, 0.0, 1.0)
    return a * x ** order + b * x ** (order + 2)


def _radial_derivatives(order, boundary, poisson, radius, ratio):
    a, b = radial_coefficients(order, boundary, poisson)
    x = np.asarray(ratio)
    first = (a * order * x ** (order - 1)
             + b * (order + 2) * x ** (order + 1)) / radius
    second = (a * order * (order - 1) * x ** (order - 2)
              + b * (order + 2) * (order + 1) * x ** order) / radius ** 2
    return first, second


def _hessian(order, boundary, poisson, radius, ratio, angle):
    first, second = _radial_derivatives(
        order, boundary, poisson, radius, ratio)
    value = radial_lift(order, boundary, poisson, ratio)
    cosine, sine = np.cos(angle), np.sin(angle)
    angular = first / radius - order * order * value / radius ** 2
    mixed = -order * (first / radius - value / radius ** 2) * sine
    rr, rt, tt = second * np.cos(order * angle), mixed, angular * np.cos(
        order * angle)
    xx = cosine ** 2 * rr - 2.0 * cosine * sine * rt + sine ** 2 * tt
    yy = sine ** 2 * rr + 2.0 * cosine * sine * rt + cosine ** 2 * tt
    xy = (cosine * sine * (rr - tt)
          + (cosine ** 2 - sine ** 2) * rt)
    return xx, yy, xy


def _forms(mat, radius, thickness, boundary, orders):
    nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE)
    ratio = (nodes + 1.0) / 2.0
    radial_weight = weights * radius / 2.0
    count = max(32, 8 * max(orders))
    angle = 2.0 * PI * (np.arange(count) + 0.5) / count
    angular_weight = 2.0 * PI / count
    r, theta = np.meshgrid(ratio * radius, angle, indexing="ij")
    weight = (r * radial_weight[:, None]) * angular_weight
    modulus = mat.youngs_pa * thickness ** 3 / (12.0 * (1.0 - mat.poisson ** 2))
    areal = mat.density_kg_m3 * thickness
    masses, stiffnesses = [], []
    for order in orders:
        xx, yy, xy = _hessian(
            order, boundary, mat.poisson, radius, r / radius, theta)
        density = (xx * xx + yy * yy + 2.0 * mat.poisson * xx * yy
                   + 2.0 * (1.0 - mat.poisson) * xy * xy)
        value = radial_lift(order, boundary, mat.poisson, r / radius)
        value *= np.cos(order * theta)
        masses.append(areal * np.sum(weight * value ** 2))
        stiffnesses.append(modulus * np.sum(weight * density))
    return np.asarray(masses), np.asarray(stiffnesses)


def circular_boundary(spec: ElementSpec, mat) -> CircularBoundary:
    """Mass and stiffness of the scene's requested rim harmonics."""
    orders = tuple(spec.rim_orders)
    if not orders:
        raise ValueError("A named circular rim needs rim_orders")
    thickness = spec.thickness_m or spec.dims_m[2]
    mass, stiffness = _forms(
        mat, spec.dims_m[0], thickness, spec.boundary, orders)
    return CircularBoundary(orders, mass, stiffness)


def port_values(port, spec, mat, boundary: CircularBoundary):
    """Every rim coordinate's unit-boundary-amplitude motion at one port."""
    radius = spec.dims_m[0]
    if port.kind == "area":
        return np.zeros((len(boundary.orders), 1))
    if port.kind == "point":
        ratios = np.asarray([np.linalg.norm(port.position[:2]) / radius])
        angles = np.asarray([np.arctan2(port.position[1], port.position[0])])
    else:
        angles = 2.0 * PI * np.arange(port.samples) / port.samples
        ratios = np.full(port.samples, port.radius_m / radius)
    columns = [radial_lift(order, spec.boundary, mat.poisson, ratios)
               * np.cos(order * angles) for order in boundary.orders]
    return np.asarray(columns)


def circular_aperture(radius, boundary, base_rows, rim, hint_hz, receiver,
                      poisson):
    """One polar surface aperture for axisymmetric and rim coordinates."""
    nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE)
    ratio = (nodes + 1.0) / 2.0
    radial_weight = weights * radius / 2.0
    count = max(32, 8 * max(rim.orders))
    angle = 2.0 * PI * (np.arange(count) + 0.5) / count
    angular_weight = 2.0 * PI / count
    r, theta = np.meshgrid(ratio * radius, angle, indexing="ij")
    points = np.column_stack((r.ravel() * np.cos(theta.ravel()),
                              r.ravel() * np.sin(theta.ravel()),
                              np.zeros(r.size)))
    area = (r * radial_weight[:, None] * angular_weight).ravel()
    rows = ([(frequency, mass) for _, frequency, mass in base_rows]
            + [(hint_hz, float(mass)) for mass in rim.mass])
    base_count = len(base_rows)

    def shape(index, values):
        radial = np.linalg.norm(values[:, :2], axis=1) / radius
        angular = np.arctan2(values[:, 1], values[:, 0])
        if index < base_count:
            order = base_rows[index][0][0]
            return np.asarray([disk_shape(order, float(value), boundary)
                               for value in radial])
        order = rim.orders[index - base_count]
        return radial_lift(order, boundary, poisson, radial) * np.cos(
            order * angular)

    return SurfaceAperture(points, area, rows, shape, receiver=receiver)

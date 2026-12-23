"""Ritz integration over a radial polygon with a concentric aperture."""

from dataclasses import dataclass

import numpy as np

from ..string_mesh import require


@dataclass(frozen=True)
class Wood:
    density: float
    modulus: float
    poisson: float
    loss: float


@dataclass(frozen=True)
class BridgeMass:
    center: tuple
    size: tuple
    density: float


@dataclass(frozen=True)
class Soundbox:
    outline: np.ndarray
    center: tuple
    radius: float
    top: float
    back: float
    depth: float
    wall: float
    wall_modulus: float
    support: float
    wood: Wood
    masses: tuple[BridgeMass, ...]
    saddle: tuple


def _integral(rows, weights):
    return rows.T @ (weights[:, None] * rows)


def _quadrature(order):
    knots, weights = np.polynomial.legendre.leggauss(order)
    return (1 + knots) / 2, weights / 2


def _powers(points, powers, scale, dx, dy):
    orders = np.array([dx, dy])
    first = np.where(orders > 0, powers, 1)
    second = np.where(orders > 1, powers - 1, 1)
    factor = np.prod(first * second / scale**orders, axis=1)
    js = np.maximum(powers - orders, 0)
    x, y = points.T
    return factor * (x[:, None] ** js[:, 0]) * (y[:, None] ** js[:, 1])


class Plates:
    """Two vertical displacement fields in one polynomial basis."""

    def __init__(self, box, degree):
        self.box = box
        self.offset = np.mean([box.outline.min(0), box.outline.max(0)], 0)
        self.scale = np.ptp(box.outline, axis=0) / 2
        self.powers = np.array([(i, k - i) for k in range(degree + 1)
                                for i in range(k + 1)])
        self.order = degree + 2

    def rows(self, xy, dx=0, dy=0):
        points = (xy - self.offset) / self.scale
        return _powers(points, self.powers, self.scale, dx, dy)

    def surface(self, inner):
        center = self.box.center
        rays = self.box.outline - center
        next_ray = np.roll(rays, -1, axis=0)
        midpoint = (rays + next_ray) / 2
        radius = np.linalg.norm(midpoint, axis=1)
        x, y = rays.T
        area = (x * np.roll(y, -1) - y * np.roll(x, -1)) / 2
        require(np.all(area > 0), "invalid radial outline")
        require(np.all(radius > inner), "aperture intersects edge")
        u, w = _quadrature(self.order)
        start = inner / radius[:, None]
        r = start + (1 - start) * u
        points = center + r[..., None] * midpoint[:, None]
        weights = 2 * area[:, None] * r * w * (1 - start)
        return points.reshape(-1, 2), weights.ravel()

    def plate(self, thickness, inner):
        xy, w = self.surface(inner)
        wood = self.box.wood
        nu = wood.poisson
        phi = self.rows(xy)
        xx = self.rows(xy, 2, 0)
        yy = self.rows(xy, 0, 2)
        xy_row = self.rows(xy, 1, 1)
        curvature = _integral(xx, w) + _integral(yy, w)
        curvature += 2 * _integral(xy_row, w)
        bend = (1 - nu) * curvature + nu * _integral(xx + yy, w)
        bend *= wood.modulus * thickness**3 / (12 * (1 - nu**2))
        mass = wood.density * thickness * _integral(phi, w)
        return mass, bend, w @ phi, w.sum()

    def sides(self):
        box = self.box
        edge = box.outline
        delta = np.roll(edge, -1, axis=0) - edge
        ds = np.linalg.norm(delta, axis=1)
        rows = self.rows(edge + delta / 2)
        rim = _integral(rows, ds)
        spring = rim * (box.wall_modulus * box.wall / box.depth)
        foundation = rim * box.support
        inertia = rim * (box.wood.density * box.wall * box.depth / 6)
        mass = np.block([[2 * inertia, inertia], [inertia, 2 * inertia]])
        stiffness = np.block([[spring, -spring],
                              [-spring, spring + foundation]])
        return mass, stiffness, ds.sum()

    def bridge(self, item):
        """Bond a cuboid to the top with Kirchhoff rotational inertia."""
        require(np.min(item.size) > 0, "invalid bridge dimensions")
        require(0 < item.density < np.inf, "invalid bridge density")
        x, y, h = item.center
        a, b, c = item.size
        u, w = _quadrature(self.order)
        points = np.meshgrid(x + (u - .5) * a, y + (u - .5) * b)
        xy = np.column_stack([p.ravel() for p in points])
        weights = np.outer(w, w).ravel() * a * b * c * item.density
        rotation = _integral(self.rows(xy, 1), weights)
        rotation += _integral(self.rows(xy, 0, 1), weights)
        return _integral(self.rows(xy), weights) + (
            h**2 + c**2 / 12
        ) * rotation

    def saddle(self):
        x, y, h = self.box.saddle
        xy = np.array([[x, y]])
        return np.vstack((-h * self.rows(xy, 1),
                          -h * self.rows(xy, 0, 1), self.rows(xy)))

    def matrices(self):
        box = self.box
        mass, stiffness, perimeter = self.sides()
        top, kt, vt, area = self.plate(box.top, box.radius)
        back, kb, vb, full = self.plate(box.back, 0.)
        width = len(top)
        for item in box.masses:
            top += self.bridge(item)
        mass[:width, :width] += top
        mass[width:, width:] += back
        stiffness[:width, :width] += kt
        stiffness[width:, width:] += kb
        volume = (full - perimeter * box.wall) * box.depth
        require(volume > 0, "missing cavity volume")
        return mass, stiffness, np.r_[-vt, vb], area + full, volume

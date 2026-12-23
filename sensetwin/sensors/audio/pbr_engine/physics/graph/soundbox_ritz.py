"""Ritz integration over a radial polygon with a concentric aperture."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags, vstack

from ..string_mesh import require
from .soundbox_grid import Grid, mean_basis, product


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
    return rows.T @ rows.multiply(weights[:, None])


def _curvature(h, nu):
    bend = product(h, 2) + product(h, 0, 2)
    twist = 2 * (1 - nu) * product(h, 1, 1)
    mixed = product(h, 2, 0, (0, 2)).reshape(49, 16, 16)
    cross = mixed + mixed.transpose(0, 2, 1)
    return bend + twist + nu * cross.reshape(49, 256)


def _matrix(values, indices, size):
    i = np.repeat(indices, 16, axis=1).ravel()
    j = np.tile(indices, (1, 16)).ravel()
    return coo_matrix((values.ravel(), (i, j)), shape=(size, size)).tocsr()


class Plates:
    """Two Kirchhoff fields on the same Cartesian grid."""

    def __init__(self, box, cells):
        self.box = box
        self.grid = Grid(box, cells)

    def plate(self, moments, thickness):
        g = self.grid
        wood = self.box.wood
        nu = wood.poisson
        good = moments[:, :, 0, 0] > 1e-12 * g.h**2
        indices = g.columns(np.argwhere(good))
        w = moments[good].reshape(-1, 49)
        mass = _matrix(w @ product(g.h), indices, g.size)
        bend = _matrix(w @ _curvature(g.h, nu), indices, g.size)
        v = np.bincount(indices.ravel(), (w @ mean_basis()).ravel(),
                        minlength=g.size)
        bend *= wood.modulus * thickness**3 / (12 * (1 - nu**2))
        return mass * (wood.density * thickness), bend, v

    def bridge(self, item):
        require(np.min(item.size) > 0, "invalid bridge dimensions")
        require(0 < item.density < np.inf, "invalid bridge density")
        g = self.grid
        x, y, z = item.center
        a, b, c = item.size
        xx, wx = g.strip(x, a, 0)
        yy, wy = g.strip(y, b, 1)
        points = np.stack(np.meshgrid(xx, yy, indexing="ij"), axis=-1)
        xy = g.local(points.reshape(-1, 2))
        w = np.outer(wx, wy).ravel() * c * item.density
        rotation = _integral(g.rows(xy, 1), w)
        rotation += _integral(g.rows(xy, 0, 1), w)
        return _integral(g.rows(xy), w) + (z**2 + c**2 / 12) * rotation

    def saddle(self):
        g = self.grid
        x, y, z = self.box.saddle
        xy = g.local(np.array([[x, y]]))
        return vstack((-z*g.rows(xy, 1), -z*g.rows(xy, 0, 1), g.rows(xy)))

    def matrices(self):
        box = self.box
        g = self.grid
        xy, d = g.rim
        ds = np.linalg.norm(d, axis=1) * g.h
        rim = _integral(g.rows(xy), ds)
        spring = rim * (box.wall_modulus * box.wall / box.depth)
        inertia = rim * (box.wood.density * box.wall * box.depth / 6)
        full = g.moments(g.rim)
        mt, kt, vt = self.plate(full - g.moments(g.hole), box.top)
        mb, kb, vb = self.plate(full, box.back)
        for m in box.masses:
            mt += self.bridge(m)
        mass = bmat([[mt + 2*inertia, inertia],
                     [inertia, mb + 2*inertia]], format="csr")
        stiffness = bmat([[kt + spring, -spring],
                          [-spring, kb + spring + rim * box.support]],
                         format="csr")
        volume = (vb.sum() - ds.sum() * box.wall) * box.depth
        require(volume > 0, "missing cavity volume")
        return mass, stiffness, np.r_[-vt, vb], vt.sum()+vb.sum(), volume

    def system(self, mass_floor=1e-11):
        """Scale by inertia after omitting nearly empty cut supports."""
        mass, stiffness, flow, area, volume = self.matrices()
        diagonal = mass.diagonal()
        box = self.box
        unit = box.wood.density * min(box.top, box.back) * self.grid.h**2
        active = diagonal > mass_floor * unit
        weights = 1/np.sqrt(diagonal[active])
        scale = diags(weights)
        m = scale @ mass[active][:, active] @ scale
        k = scale @ stiffness[active][:, active] @ scale
        saddle = self.saddle().toarray()
        xyz = np.pad(saddle, ((0, 0), (0, self.grid.size)))
        traces = np.vstack((xyz, flow))[:, active] * weights
        return m, k, traces, area, volume

"""Unreduced perforated plates, periodic rib bending and solid bridge."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial.polynomial import polyder, polyval
from scipy.sparse import block_diag, coo_matrix, diags, hstack, kron
from scipy.sparse.linalg import splu

from ..string_mesh import require
from .soundbox_grid import _C, gauss
from .soundbox_ritz import Plates, _integral
from .soundbox_solid import solid


class Rib:
    """Periodic cubic splines along the rim, sine series in height."""

    def __init__(self, box, grid):
        edge = np.array(box.outline)
        self.edge = edge
        delta = np.roll(edge, -1, axis=0) - edge
        self.length = np.linalg.norm(delta, axis=1)
        self.tangent = delta / self.length[:, None]
        self.arc = np.r_[0., self.length.cumsum()]
        self.count = int(np.ceil(self.arc[-1] / grid.h))
        self.h = self.arc[-1] / self.count
        self.depth = box.depth
        n = int(np.ceil(box.depth / grid.h))
        self.wave = np.arange(1, n+1) * np.pi / box.depth

    def nearest(self, points):
        chunks = np.array_split(points, 1 + len(points)//1024)
        s, normal = zip(*(self._nearest(part) for part in chunks))
        return np.concatenate(s), np.vstack(normal)

    def _nearest(self, points):
        delta = points[:, None] - self.edge
        s = np.einsum("ijk,jk->ij", delta, self.tangent)
        s = np.clip(s, 0., self.length)
        diff = delta - s[..., None] * self.tangent
        i = np.argmin(np.einsum("ijk,ijk->ij", diff, diff), axis=1)
        t = self.tangent[i]
        return self.arc[i] + s[np.arange(len(i)), i], np.c_[t[:, 1], -t[:, 0]]

    def rows(self, arc, derivative=0):
        x = arc / self.h
        ix = x.astype(int)
        values = polyval(x-ix, polyder(_C, derivative, scl=1/self.h)).T
        cols = (ix[:, None] + np.arange(4)) % self.count
        rows = np.repeat(np.arange(len(x)), 4)
        return coo_matrix((values.ravel(), (rows, cols.ravel())),
                          shape=(len(x), self.count)).tocsr()

    def trace(self, xy, height, axis):
        s, normal = self.nearest(xy)
        shape = np.sin(height[:, None] * self.wave)
        radial = self.rows(s).multiply(normal[:, axis, None])
        return hstack([radial.multiply(v[:, None]) for v in shape.T])

    def matrices(self, box):
        u, w = gauss(4)
        s = (np.arange(self.count)[:, None] + u).ravel() * self.h
        weight = np.tile(w, self.count) * self.h * self.depth/2
        m, d, b = [_integral(self.rows(s, k), weight) for k in range(3)]
        z = self.wave**2
        k = kron(diags(np.ones_like(z)), b) + kron(diags(2*z), d)
        k += kron(diags(z**2), m)
        mass = kron(diags(np.ones_like(z)), m)
        rigidity = box.wood.modulus*box.wall**3 / (12*(1-box.wood.poisson**2))
        return mass * (box.wood.density * box.wall), k * rigidity

    def hinges(self, plates):
        """Panel normal slope plus derivative of outward rib motion."""
        g, b = plates.grid, plates.box
        xy, d = g.rim
        ds = np.linalg.norm(d, axis=1) * g.h
        points = (xy - g.n/2) * g.h + g.origin
        s, normal = self.nearest(points)
        slope = g.rows(xy, 1).multiply(normal[:, :1])
        slope += g.rows(xy, 0, 1).multiply(normal[:, 1:])
        base = self.rows(s)
        top = self.wave * (-1.)**np.arange(1, len(self.wave)+1)
        upper = hstack([slope, slope*0, kron(top, base)])
        lower = hstack([slope*0, slope, kron(self.wave, base)])
        line = b.wall_modulus * b.wall**2 / 12
        return _integral(upper, ds*line) + _integral(lower, ds*line)


def _insert(matrix, indices, size):
    a = matrix.tocoo()
    ij = indices[a.row], indices[a.col]
    return coo_matrix((a.data, ij), shape=(size, size)).tocsr()


def _assemble(plates, rib):
    box = plates.box
    bare = Plates(replace(box, masses=()), plates.grid.n-3)
    mp, kp, *_ = bare.matrices()
    mr, kr = rib.matrices(box)
    mb, kb, trace = solid(box, plates.grid)
    n = plates.grid.size
    size = 2*n + mr.shape[0]
    total = size + mb.shape[0] - n
    idx = np.r_[:n, size:total]
    panels = np.arange(size)
    mass = _insert(block_diag((mp, mr)), panels, total)
    k = block_diag((kp, kr)) + rib.hinges(plates)
    stiffness = _insert(k, panels, total)
    bridge = np.zeros((3, total))
    bridge[:, idx] = trace
    return mass + _insert(mb, idx, total), stiffness + _insert(
        kb, idx, total), bridge


@dataclass(frozen=True)
class Structure:
    grid: object
    rib: Rib
    mass: object
    stiffness: object
    saddle: np.ndarray
    active: np.ndarray
    scale: np.ndarray
    viscosity_s: float

    def compliance(self, rate=0.):
        k = self.stiffness * (1 + rate*self.viscosity_s)
        response = splu((k + rate**2*self.mass).tocsc())
        return self.saddle @ response.solve(self.saddle.T)

    def energy(self, state):
        q, v = state.q, state.v
        return (v @ (self.mass @ v) + q @ (self.stiffness @ q))/2

    def trace(self, xy, height, axis):
        g = self.grid
        rib = 2*g.size
        if axis == 2:
            rows = g.rows(g.local(xy))
            top = (height > self.rib.depth/2)[:, None]
            a = hstack((rows.multiply(top), rows.multiply(~top)))
            return self._project(a, 0)
        return self._project(self.rib.trace(xy, height, axis), rib)

    def _project(self, block, start):
        row = block.tocoo()
        a = coo_matrix((row.data, (row.row, row.col+start)),
                       shape=(block.shape[0], len(self.active))).tocsr()
        return (a[:, self.active] @ diags(self.scale)).tocsr()


def structure(box, cells, reference_hz):
    require(cells >= 2 and int(cells) == cells, "invalid plate spacing")
    require(0 < reference_hz < np.inf, "invalid loss reference")
    require(0 <= box.wood.loss < np.inf, "invalid loss")
    require(0 <= box.wood.poisson < .5, "invalid Poisson ratio")
    positive = [box.top, box.back, box.depth, box.wall, box.radius,
                box.support, box.wall_modulus, box.wood.density,
                box.wood.modulus]
    require(np.min(positive) > 0, "invalid dimensions or material")
    require(np.isfinite(positive).all(), "nonfinite soundbox")
    plates = Plates(box, cells)
    rib = Rib(box, plates.grid)
    m, k, bridge = _assemble(plates, rib)
    unit = box.wood.density * min(box.top, box.back) * plates.grid.h**2
    active = m.diagonal() > unit * 1e-14
    scale = 1 / np.sqrt(m.diagonal()[active])
    normalize = diags(scale)
    mass = normalize @ m[active][:, active] @ normalize
    stiffness = normalize @ k[active][:, active] @ normalize
    return Structure(plates.grid, rib, mass, stiffness,
                     bridge[:, active]*scale, active, scale,
                     box.wood.loss / (2*np.pi*reference_hz))

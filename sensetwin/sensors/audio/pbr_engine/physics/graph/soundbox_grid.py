"""Integrate cardinal cubic splines on a perforated polygon."""

import numpy as np
from numpy.polynomial.polynomial import polyder, polyval
from scipy.sparse import coo_matrix

from ..string_mesh import require

# Ascending powers on [0, 1] of the four nonzero cardinal cubics.
_C = np.array([[1, 4, 1, 0], [-3, 0, 3, 0],
               [3, -6, 3, 0], [-1, 3, -3, 1]]) / 6


def gauss(order):
    knots, weights = np.polynomial.legendre.leggauss(order)
    return (knots + 1) / 2, weights / 2


def _products(left, right, h):
    """One-dimensional polynomial products for every pair of columns."""
    a = polyder(_C, left, scl=1/h)
    b = polyder(_C, right, scl=1/h)
    table = np.zeros((7, 4, 4))
    for i, row in enumerate(a):
        table[i:i+len(b)] += row[:, None] * b[:, None, :]
    return table


def product(h, dx=0, dy=0, other=None):
    a, b = (dx, dy) if other is None else other
    return np.kron(_products(dx, a, h),
                   _products(dy, b, h)).reshape(49, 256)


def mean_basis():
    table = np.zeros((7, 7, 16))
    table[:4, :4] = np.kron(_C, _C).reshape(4, 4, 16)
    return table.reshape(49, 16)


def _check(edge, center, radius):
    rays = edge - center
    delta = np.roll(edge, -1, axis=0) - edge
    area = rays[:, 0] * delta[:, 1] - rays[:, 1] * delta[:, 0]
    require(np.all(area > 0), "invalid radial outline")
    t = -(rays * delta).sum(1) / (delta**2).sum(1)
    near = rays + np.clip(t, 0., 1.)[:, None] * delta
    require(np.min(np.linalg.norm(near, axis=1)) > radius,
            "aperture intersects edge")


def _arcs(start, radius, axis):
    cut = (axis - start) / radius
    return np.arccos(cut[abs(cut) < 1])


class Grid:
    def __init__(self, box, cells):
        edge = np.asarray(box.outline)
        _check(edge, box.center, box.radius)
        self.h = np.ptp(edge, axis=0).max() / cells
        self.origin = (edge.min(0) + edge.max(0)) / 2
        self.n = cells + 3
        self.size = (self.n + 3)**2
        self.axis = np.arange(self.n)
        self.rim = self.polygon(self.local(edge))
        self.hole = self.circle(self.local(box.center), box.radius/self.h)

    def local(self, xy):
        return (xy - self.origin) / self.h + self.n / 2

    def polygon(self, p):
        delta = np.roll(p, -1, axis=0) - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (self.axis - p[:, :, None]) / delta[:, :, None]
        i, j, k = np.nonzero((t > 0) & (t < 1))
        cuts = np.unique(np.r_[np.arange(len(p)+1), i + t[i, j, k]])
        index = cuts[:-1].astype(int)
        u, w = gauss(7)
        span = np.diff(cuts)[:, None]
        s = (cuts[:-1] - index)[:, None] + span * u
        d = delta[index, None]
        xy = p[index, None] + s[:, :, None] * d
        step = d * (span * w)[:, :, None]
        return xy.reshape(-1, 2), step.reshape(-1, 2)

    def circle(self, p, radius):
        x = _arcs(p[0], radius, self.axis)
        y = _arcs(p[1], radius, self.axis)
        cuts = np.r_[x, -x, np.pi/2 + y, np.pi/2 - y]
        quarter = np.arange(5) * np.pi/2
        angles = np.unique(np.r_[cuts % (2*np.pi), quarter])
        u, w = gauss(16)
        span = np.diff(angles)[:, None]
        a = (angles[:-1, None] + span*u).ravel()
        r = radius * np.c_[np.cos(a), np.sin(a)]
        step = (span*w).reshape(-1, 1) * np.c_[-r[:, 1], r[:, 0]]
        return p + r, step

    def moments(self, boundary):
        """Integrate x^p y^q in cell coordinates by -int x^p Y^q dx.

        The y primitive vanishes below the cell and is constant above.
        Accumulate that constant from all higher rows of the column.
        """
        xy, step = boundary
        ix = xy.astype(int)
        x, y = (xy - ix).T
        p = np.arange(7)
        a = x[:, None]**p * (-step[:, 0, None])
        b = y[:, None]**(p+1) / (p+1)
        m = np.zeros((self.n, self.n, 7, 7))
        c = np.zeros((self.n, self.n, 7))
        np.add.at(c, tuple(ix.T), a)
        np.add.at(m, tuple(ix.T), a[:, :, None] * b[:, None, :])
        tail = c[:, ::-1].cumsum(axis=1)[:, ::-1] - c
        return (m + tail[:, :, :, None] / (p+1)) * self.h**2

    def columns(self, ix):
        x = (ix[:, 0, None] + np.arange(4)) * (self.n + 3)
        y = ix[:, 1, None] + np.arange(4)
        return (x[:, :, None] + y[:, None, :]).reshape(-1, 16)

    def rows(self, xy, dx=0, dy=0):
        i = xy.astype(int)
        x, y = (xy-i).T
        d = polyval(x, polyder(_C, dx, scl=1/self.h)).T
        e = polyval(y, polyder(_C, dy, scl=1/self.h)).T
        v = (d[:, :, None] * e[:, None, :]).ravel()
        ids = self.columns(i).ravel()
        rows = np.repeat(np.arange(len(i)), 16)
        return coo_matrix((v, (rows, ids)),
                          shape=(len(i), self.size)).tocsr()

    def strip(self, center, width, axis):
        p = (self.axis - self.n/2) * self.h + self.origin[axis]
        t = np.unique(np.clip(p, center-width/2, center+width/2))
        u, w = gauss(4)
        span = np.diff(t)[:, None]
        return (t[:-1, None] + span*u).ravel(), (span*w).ravel()

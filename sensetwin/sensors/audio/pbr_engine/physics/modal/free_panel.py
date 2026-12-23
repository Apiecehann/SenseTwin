"""Free-edge rectangular Kirchhoff plate in an orthonormal product basis."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as leg

from .convergence import refine
from .plate import _wood_axes


def _coeff(n):
    return np.diag(np.sqrt(2 * np.arange(n) + 1))


def _moments(n, span):
    nodes, w = leg.leggauss(n + 1)
    columns = _coeff(n)
    p = leg.legval(nodes, columns)
    dx = leg.legder(columns, scl=2 / span)
    a = leg.legval(nodes, dx)
    b = leg.legval(nodes, leg.legder(dx, scl=2 / span))
    return (a * w) @ a.T / 2, (b * w) @ b.T / 2, (b * w) @ p.T / 2


def stiffness(mat, dims, order):
    x, y, gauge = dims
    axes, shear = _wood_axes(mat)
    ratio = axes[2]
    plane = 1 - mat.poisson**2 * ratio
    unit = mat.youngs_pa * gauge**3 / (12 * plane)
    gx, hx, cx = _moments(order, x)
    gy, hy, cy = _moments(order, y)
    k = np.kron(hx, np.eye(order)) + ratio * np.kron(np.eye(order), hy)
    cross = np.kron(cx, cy.T)
    k += mat.poisson * ratio * (cross + cross.T)
    k += 4 * shear.lt * plane * np.kron(gx, gy)
    return unit * x * y * k


def _average(point, cell, span, n):
    centre = 2 * point / span
    if cell is None:
        return leg.legval(centre, _coeff(n))
    lo, hi = np.clip(centre + np.array([-1, 1]) * cell / span, -1, 1)
    if lo >= hi:
        raise ValueError("contact cell misses free plate")
    primitive = leg.legint(_coeff(n))
    return (leg.legval(hi, primitive) - leg.legval(lo, primitive)) / (hi - lo)


@dataclass(frozen=True, eq=False)
class Bending:
    dims: tuple
    hz: np.ndarray
    modes: np.ndarray
    order: int

    def cell(self, point, widths=None):
        a, b = widths or (None, None)
        x = _average(point[0], a, self.dims[0], self.order)
        y = _average(point[1], b, self.dims[1], self.order)
        return np.kron(x, y) @ self.modes

    def port(self, p):
        if p.kind == "area":
            return np.zeros(len(self.hz))
        return self.cell(p.position, p.cell_m)

    def sample(self, points):
        uv = 2 * points[:, :2] / np.asarray(self.dims[:2])
        x, y = leg.legval(uv.T, _coeff(self.order)).transpose(1, 2, 0)
        products = x[:, :, None] * y[:, None, :]
        return products.reshape(len(x), -1) @ self.modes


def solve(mat, dims, mass, order):
    k = stiffness(mat, dims, order)
    # Rigid heave, tilt about x and tilt about y are exact null fields.
    elastic = np.delete(np.arange(order**2), [0, 1, order])
    values, vectors = np.linalg.eigh(k[np.ix_(elastic, elastic)] / mass)
    if not np.all(values > 0):
        raise ArithmeticError("unresolved free-plate spectrum")
    modes = np.zeros((order**2, len(values)))
    modes[elastic] = vectors
    modes.setflags(write=False)
    hz = np.sqrt(values) / (2 * np.pi)
    hz.setflags(write=False)
    return Bending(dims, hz, modes, order)


def _subspace(previous, current):
    # Compare all modes through the fastest probe, including multiplets.
    limit = 4 * previous.hz[0] * (1 + 1.e-9)
    low = previous.modes[:, previous.hz <= limit]
    n = previous.order
    high = current.modes[:, :low.shape[1]]
    embedded = high.reshape(current.order, current.order, -1)[:n, :n]
    overlap = low.T @ embedded.reshape(n * n, -1)
    smallest = np.linalg.svd(overlap, compute_uv=False)[-1]
    return np.sqrt(max(0., 1 - smallest**2))


def _edges(model, rate):
    from .convergence import response

    a, b, gauge = model.dims
    cells = ((a / 2, 0), (0, b / 2), (a / 2, b / 2))
    traces = [model.cell(xy, (gauge, gauge)) for xy in cells]
    return response(model.hz, np.column_stack(traces), rate)


def _checks(previous, current):
    from .convergence import errors

    rate = 2 * np.pi * previous.hz[0]
    residual = errors(_edges(previous, rate), _edges(current, rate))
    return np.r_[residual, _subspace(previous, current)]


@lru_cache(maxsize=32)
def basis(mat, dims, mass, ports):
    def trial(order):
        model = solve(mat, dims, mass, order)
        columns = [model.port(p) for p in ports]
        traces = np.column_stack(columns or [np.zeros(len(model.hz))])
        return model, model.hz, traces / np.sqrt(mass)

    return refine(trial, range(4, 29, 2), extra=_checks)

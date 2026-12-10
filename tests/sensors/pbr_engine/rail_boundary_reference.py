"""Independent Kirchhoff condensation of a rail slab's four free edges.

The boundary lift is the first sine along an edge times a linear settlement
across the plate. Gauss quadrature supplies its bending energy and areal mass;
static elimination of the existing sine modes supplies the condensed block.
Ports read the full static field, while inertia includes its lift cross-term.
"""
from __future__ import annotations

import math

import numpy as np

EDGE_NAMES = ("rim_left", "rim_right", "rim_bottom", "rim_top")
EDGES = ((0, -1.), (0, 1.), (1, -1.), (1, 1.))


def _grid():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    axis, half = .5*(nodes+1.), .5*weights
    u, v = np.meshgrid(axis, axis, indexing="ij")
    return u, v, np.outer(half, half)


def _factor(order, coordinate):
    wave = math.pi*order
    sine, cosine = np.sin(wave*coordinate), np.cos(wave*coordinate)
    return sine, wave*cosine, -wave*wave*sine


def _coordinates(axis, side, u, v):
    along, across = (v, u) if axis == 0 else (u, v)
    normal = across if side > 0. else 1.-across
    return along, normal


def _lift(edge, u, v):
    """Boundary displacement and its normalized second derivatives."""
    axis, side = edge
    along, normal = _coordinates(axis, side, u, v)
    value, first, second = _factor(1, along)
    uu, vv = (first*0., second*normal) if axis == 0 else (
        second*normal, first*0.)
    return value*normal, uu, vv, first*side


def _mode(orders, u, v):
    first = _factor(orders[0], u)
    second = _factor(orders[1], v)
    return (first[0]*second[0], first[2]*second[0],
            first[0]*second[2], first[1]*second[1])


def _inner(left, right, form):
    return np.asarray([[form(a, b) for b in right] for a in left])


def _mass(plate, weights, first, second):
    a, b = plate.dims[:2]
    areal = plate.material["density_kg_m3"]*plate.dims[2]
    return areal*a*b*float(np.sum(weights*first[0]*second[0]))


def _energy(plate, weights, first, second):
    mat, (a, b, h) = plate.material, plate.dims
    d11 = mat["youngs_pa"]*h**3/(12*(1-mat["poisson"]**2
                                    * mat["tangential_ratio"]))
    d22 = mat["tangential_ratio"]*d11
    density = (d11*first[1]*second[1]/a**4
               + d22*first[2]*second[2]/b**4
               + mat["poisson"]*d22*(first[1]*second[2]
                                     + first[2]*second[1])/(a*a*b*b)
               + 4*mat["youngs_pa"]*mat["shear_lt"]*h**3/12
               * first[3]*second[3]/(a*a*b*b))
    return a*b*float(np.sum(weights*density))


class EdgeBoundary:
    """Four mass-normalized coordinates with full-field port traces."""

    def __init__(self, plate):
        self.plate = plate
        self.rows = plate.rows()
        u, v, weights = _grid()
        lifts = [_lift(edge, u, v) for edge in EDGES]
        modes = [_mode(row, u, v) for row in self.rows]
        self._condense(lifts, modes, weights)

    def _condense(self, lifts, modes, weights):
        mass = _inner(lifts, lifts,
                      lambda a, b: _mass(self.plate, weights, a, b))
        load = _inner(modes, lifts,
                      lambda a, b: _energy(self.plate, weights, a, b))
        load /= np.sqrt(self.plate.mass/4)
        inertia = _inner(modes, lifts,
                         lambda a, b: _mass(self.plate, weights, a, b))
        inertia /= np.sqrt(self.plate.mass/4)
        diagonal = np.diag(_inner(
            modes, modes, lambda a, b: _energy(self.plate, weights, a, b)))
        diagonal = diagonal/(self.plate.mass/4)
        correction = -load/diagonal[:, None]
        condensed = mass + inertia.T@correction + correction.T@inertia
        condensed += correction.T@correction
        self.scale = np.sqrt(np.diag(condensed))
        stiffness = _inner(lifts, lifts,
                           lambda a, b: _energy(self.plate, weights, a, b))
        self.stiffness = stiffness + load.T@correction
        self.mass = condensed/np.outer(self.scale, self.scale)
        self.coupling = (correction+inertia)/self.scale
        self.stiffness /= np.outer(self.scale, self.scale)
        self.correction = correction

    def field(self, points, column):
        """Lift plus interior correction, never the inertia cross-term."""
        uv = np.clip(.5+points[:, :2]/np.asarray(self.plate.dims[:2]),
                     0., 1.)
        value = _lift(EDGES[column], uv[:, 0], uv[:, 1])[0]
        interior = np.column_stack([
            self.plate.shape(points, m, n)*math.sqrt(4/self.plate.mass)
            for m, n in self.rows])
        return value + interior@self.correction[:, column]

    def maps(self, points):
        return np.column_stack([self.field(points, column)/self.scale[column]
                                for column in range(len(EDGES))])

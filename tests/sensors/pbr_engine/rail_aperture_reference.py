"""Independent coherent Rayleigh aperture for rail tap-mode damping.

The tap-dominance amplitude uses area-mean radiation. Decay additionally uses
the same free-field surface integral as the pressure model, projected through
the independently assembled mass-normalized mode vectors.
"""
from __future__ import annotations

import math

import numpy as np

RHO_AIR = 1.204
C_AIR = 343.
Z_AIR = RHO_AIR*C_AIR
ON_AXIS = (0., 0., 1.)
TABLE_RECEIVER = (.30, .20, math.sqrt(.87))


def _kernel(plate, frequency, receiver, offset=0.):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    a, b = plate.dims[:2]
    x, y = nodes*a/2, nodes*b/2
    xx, yy = np.meshgrid(x, y, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(),
                              np.full(xx.size, offset)))
    distance = np.sqrt((receiver[0]-points[:, 0])**2
                       + (receiver[1]-points[:, 1])**2
                       + (receiver[2]-points[:, 2])**2)
    wave = 2*math.pi*frequency/C_AIR
    kernel = np.exp(-1j*wave*(distance-1))/distance
    area_weights = np.outer(weights*a/2, weights*b/2).ravel()
    return points, area_weights*kernel


def plate_gain(plate, frequency, receiver=ON_AXIS, back=False):
    """Complex one-metre pressure per unit coordinate velocity."""
    points, weighted = _kernel(plate, frequency, receiver)
    fields = plate.coordinate_map(points)
    if back:
        _, opposite = _kernel(plate, frequency, receiver, -plate.dims[2])
        weighted = weighted-opposite
    return .5*RHO_AIR*frequency*(weighted @ fields)


def coherent_gain(built, vectors, frequencies):
    """Assembled complex pressure gain for every mass-normalized mode."""
    receivers = (ON_AXIS, ON_AXIS, TABLE_RECEIVER)
    backs = (False, False, True)
    gain = np.zeros(len(frequencies), dtype=complex)
    for index, frequency in enumerate(frequencies):
        parts = [plate_gain(plate, frequency, receivers[owner], backs[owner])
                 @ vectors[built.block(owner), index]
                 for owner, plate in enumerate(built.plates)]
        gain[index] = sum(parts)
    return gain


def radiation_gamma(built, vectors, frequencies):
    """Assembled modal radiation decay in the unit-modal-mass convention."""
    gain = coherent_gain(built, vectors, frequencies)
    return 4*math.pi*np.abs(gain)**2/(2*Z_AIR)

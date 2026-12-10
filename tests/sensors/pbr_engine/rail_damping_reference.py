"""Independent structural and fixture damping for rail tap-mode windows."""
from __future__ import annotations

import math

import numpy as np

LEG_K = 69.e9*.027**2/.737
LEG_RATIO = .02


def _leg_damping(built):
    plate = built.plates[2]
    each = 2*LEG_RATIO*math.sqrt(LEG_K*plate.mass/4)
    matrix = np.zeros((built.size, built.size))
    for x in (-.41*1.2, .41*1.2):
        for y in (-.42*.8, .42*.8):
            points = np.array([[x, y, 0.]])
            mapping = plate.coordinate_map(points)[0]
            delta = np.zeros(built.size)
            delta[built.block(2)] = mapping
            matrix += each*np.outer(delta, delta)
    return matrix


def _coordinate_eta(stiffness, material, bench):
    frequency = np.sqrt(np.maximum(np.diag(stiffness), 0.))/(2*math.pi)
    scaled = (np.maximum(frequency, 1.)/250.)**material["eta_exp"]
    eta = material["loss_eta"]*scaled
    if bench:
        eta += .019*(frequency > 0.)
    return np.where(frequency > 0., np.maximum(eta, 1.e-5), 1.e-5)


def structural_gamma(built, vectors):
    """Project material loss and four physical leg dashpots onto modes."""
    damping = _leg_damping(built)
    for index, plate in enumerate(built.plates):
        block = built.block(index)
        own, _ = plate.matrices()
        scale = np.sqrt(np.maximum(np.diag(own), 0.))
        scale = np.where(scale > 0., scale, 2*math.pi*100.)
        eta = _coordinate_eta(own, plate.material, index == 2)
        damping[block, block] += np.diag(eta*scale)
    return .5*np.einsum("ij,ij->j", vectors, damping@vectors)

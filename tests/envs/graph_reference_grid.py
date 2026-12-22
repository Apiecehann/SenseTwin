"""Passive energy for comparison with the frozen 2814d28a grid."""

import numpy as np


def passive_j(mesh, bridge):
    """Isolate B including bridge strain, excluding body modal energy."""
    m = mesh.modes
    width = mesh.ndof - m
    q = np.r_[bridge.q[:m], bridge.q[-2-width:-2], bridge.q[-1]]
    v = np.r_[np.zeros(m), bridge.v[-width:]]
    return mesh.stored_j(q, v)

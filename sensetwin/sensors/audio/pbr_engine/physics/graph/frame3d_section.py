"""Rectangular rail section properties and consistent member matrices."""
from __future__ import annotations

import numpy as np

from ...core.constants import PI


def torsion_constant(width: float, height: float) -> float:
    """Saint-Venant rectangle constant from the convergent odd series."""
    major, minor = max(width, height), min(width, height)
    orders = np.arange(1, 128, 2, dtype=float)
    terms = np.tanh(orders * PI * minor / (2 * major)) / orders ** 5
    factor = 1.0 - 192.0 / PI ** 5 * float(np.sum(terms))
    return major * minor ** 3 * factor / 3.0


def section_properties(mat, section):
    """Area, two bending inertias, torsion constant and shear modulus."""
    width, height = section
    area = width * height
    return (area, width * height ** 3 / 12, height * width ** 3 / 12,
            torsion_constant(width, height),
            mat.youngs_pa / (2 * (1 + mat.poisson)))


def _axial(size, stiffness, mass):
    matrix = np.zeros((size, size))
    pair = np.ix_((0, 6), (0, 6))
    matrix[pair] = stiffness * np.asarray([[1, -1], [-1, 1]])
    mass_matrix = np.zeros((size, size))
    mass_matrix[pair] = mass * np.asarray([[2, 1], [1, 2]]) / 6
    return matrix, mass_matrix


def _bend(indices, length, stiffness, mass, rotation_sign=1):
    matrix = np.zeros((12, 12))
    local = np.asarray([
        [12, 6 * length, -12, 6 * length],
        [6 * length, 4 * length ** 2, -6 * length, 2 * length ** 2],
        [-12, -6 * length, 12, -6 * length],
        [6 * length, 2 * length ** 2, -6 * length, 4 * length ** 2],
    ])
    inertia = np.asarray([
        [156, 22 * length, 54, -13 * length],
        [22 * length, 4 * length ** 2, 13 * length, -3 * length ** 2],
        [54, 13 * length, 156, -22 * length],
        [-13 * length, -3 * length ** 2, -22 * length, 4 * length ** 2],
    ])
    block = np.ix_(indices, indices)
    signs = np.asarray([1.0, rotation_sign, 1.0, rotation_sign])
    orientation = np.outer(signs, signs)
    matrix[block] = stiffness * local / length ** 3 * orientation
    mass_matrix = np.zeros((12, 12))
    mass_matrix[block] = mass * inertia / 420 * orientation
    return matrix, mass_matrix


def member_matrices(mat, length, section, scale):
    """One EB/torsion member with rotations scaled to length coordinates."""
    area, iy, iz, torsion, shear = section_properties(mat, section)
    stiffness, mass = _axial(12, mat.youngs_pa * area / length,
                             mat.density_kg_m3 * area * length)
    for indices, inertia, sign in (((1, 5, 7, 11), iz, 1),
                                   ((2, 4, 8, 10), iy, -1)):
        block, inertia_mass = _bend(
            indices, length, mat.youngs_pa * inertia,
            mat.density_kg_m3 * area * length, sign)
        stiffness += block
        mass += inertia_mass
    dofs = np.ix_((3, 9), (3, 9))
    stiffness[dofs] = shear * torsion / length * np.asarray(
        [[1.0, -1.0], [-1.0, 1.0]])
    mass[dofs] = mat.density_kg_m3 * torsion * length / 6 * np.asarray(
        [[2.0, 1.0], [1.0, 2.0]])
    scaling = np.ones(12)
    scaling[[3, 4, 5, 9, 10, 11]] = 1.0 / scale
    return (mass * np.outer(scaling, scaling),
            stiffness * np.outer(scaling, scaling))

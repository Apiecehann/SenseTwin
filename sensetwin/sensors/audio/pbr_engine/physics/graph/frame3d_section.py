"""Rectangular rail section properties and consistent member matrices."""
from __future__ import annotations

from .numeric import run


def section_parameters(mat, section, scale):
    return [*section, mat.youngs_pa, mat.poisson, mat.density_kg_m3, scale]


def torsion_constant(width: float, height: float) -> float:
    return float(run(806, [width, height, 0, 0, 0, 1], 5, [])[3])


def section_properties(mat, section):
    return tuple(run(806, section_parameters(mat, section, 1), 5, []))


def member_matrices(mat, length, section, scale):
    params = [*section_parameters(mat, section, scale), length]
    return tuple(run(807, params, 288, []).reshape(2, 12, 12))

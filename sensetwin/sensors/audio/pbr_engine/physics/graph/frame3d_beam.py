"""Assemble twelve three-dimensional rails and sample their joint fields."""
from __future__ import annotations

import numpy as np

from ...material.si.catalog import resolve_si_material
from .frame3d_aperture import FrameAperture
from .frame3d_geometry import beam_for_port, beams
from .frame3d_math import hermite, normalization, section_area
from .frame3d_section import member_matrices
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_DAMPING_REFERENCE_HZ = 250.0


def _rotation(tangent, first, second):
    return np.column_stack((tangent, first, second))


def assemble_members(spec, mat):
    """Consistent mass and stiffness of the cage's 48 corner coordinates."""
    size = 48
    mass = np.zeros((size, size))
    stiffness = np.zeros((size, size))
    scale = max(spec.dims_m)
    for start, end, length, tangent, first, second in beams(spec.dims_m):
        local_mass, local_stiffness = member_matrices(
            mat, length, spec.section_dims_m, scale)
        rotation = np.kron(np.eye(4), _rotation(tangent, first, second))
        dofs = np.r_[np.arange(start * 6, start * 6 + 6),
                     np.arange(end * 6, end * 6 + 6)]
        block = np.ix_(dofs, dofs)
        mass[block] += rotation @ local_mass @ rotation.T
        stiffness[block] += rotation @ local_stiffness @ rotation.T
    return mass, stiffness


def _hermite_derivative(position):
    s = np.asarray(position)
    return (6 * s ** 2 - 6 * s,
            3 * s ** 2 - 4 * s + 1,
            -6 * s ** 2 + 6 * s,
            3 * s ** 2 - 2 * s)


def _sample_positions(port, beam):
    sign = 1.0 if np.dot(port.direction, beam[3]) >= 0 else -1.0
    offsets = (np.arange(port.samples) + .5) / port.samples
    position = offsets if sign > 0 else 1 - offsets
    return sign, position


def _edge_sign(port, beam):
    offset = np.asarray(port.position, dtype=float)
    tangent = beam[3]
    normal = np.asarray(port.normal, dtype=float)
    outward = offset - (offset @ tangent) * tangent - (offset @ normal) * normal
    outward /= np.linalg.norm(outward)
    return float(outward @ np.cross(normal, tangent))


def _local_map(port, beam, scale):
    length = beam[2]
    sign, position = _sample_positions(port, beam)
    edge_sign = _edge_sign(port, beam)
    h00, h10, h01, h11 = hermite(position)
    d00, d10, d01, d11 = _hermite_derivative(position)
    normal = (_rotation(beam[3], beam[4], beam[5]).T
              @ np.asarray(port.normal, dtype=float))
    local = np.zeros((12, 3 * port.samples))
    for index in range(port.samples):
        column = 3 * index
        local[0, column] = normal[0] * (1 - position[index])
        local[6, column] = normal[0] * position[index]
        local[1, column] = normal[1] * h00[index]
        local[5, column] = normal[1] * h10[index] * length / scale
        local[7, column] = normal[1] * h01[index]
        local[11, column] = normal[1] * h11[index] * length / scale
        local[2, column] = normal[2] * h00[index]
        local[4, column] = -normal[2] * h10[index] * length / scale
        local[8, column] = normal[2] * h01[index]
        local[10, column] = -normal[2] * h11[index] * length / scale
        local[1, column + 1] = sign * normal[1] * d00[index] / length
        local[5, column + 1] = (
            sign * normal[1] * d10[index] / scale)
        local[7, column + 1] = sign * normal[1] * d01[index] / length
        local[11, column + 1] = (
            sign * normal[1] * d11[index] / scale)
        local[2, column + 1] = sign * normal[2] * d00[index] / length
        local[4, column + 1] = -sign * normal[2] * d10[index] / scale
        local[8, column + 1] = sign * normal[2] * d01[index] / length
        local[10, column + 1] = -sign * normal[2] * d11[index] / scale
        local[3, column + 2] = edge_sign * (1 - position[index]) / scale
        local[9, column + 2] = edge_sign * position[index] / scale
    return local


def _port_map(port, spec):
    beam = beam_for_port(port, spec.dims_m)
    rotation = np.kron(np.eye(4), _rotation(beam[3], beam[4], beam[5]))
    local = rotation @ _local_map(port, beam, max(spec.dims_m))
    mapping = np.zeros((48, 3 * port.samples))
    dofs = np.r_[np.arange(beam[0] * 6, beam[0] * 6 + 6),
                 np.arange(beam[1] * 6, beam[1] * 6 + 6)]
    mapping[dofs] = local
    return mapping


def build_elastic_frame(spec: ElementSpec) -> ComponentModel:
    """Compile the full axial, bending and torsional twelve-rail cage."""
    mat = resolve_si_material(spec.material)
    physical_mass, physical_stiffness = assemble_members(spec, mat)
    _, inverse, effective = normalization(physical_mass)
    stiffness = inverse @ physical_stiffness @ inverse.T
    beta = mat.loss_factor_eta / (2 * np.pi * _DAMPING_REFERENCE_HZ)
    maps = {port.id: inverse @ _port_map(port, spec) for port in spec.ports}
    mass = mat.density_kg_m3 * section_area(spec) * sum(
        beam[2] for beam in beams(spec.dims_m))
    labels = tuple(f"frame_rail_{index}" for index in range(48))
    return ComponentModel(
        element_id=spec.id,
        kind="frame3d",
        M=np.eye(48),
        K=stiffness,
        damping_eta=np.full(48, mat.loss_factor_eta),
        damping_matrix=beta * stiffness,
        port_maps=maps,
        radiation_resistance=np.zeros(48),
        labels=labels,
        material=mat,
        total_mass_kg=mass,
        aperture=FrameAperture(spec, 48, inverse),
        faces=(None,) * 48,
        modal_inertia=tuple(
            mass_inertia(value) for value in effective
        ),
    )

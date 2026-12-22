"""Assemble twelve three-dimensional rails and sample their joint fields."""
from __future__ import annotations

import numpy as np

from ...material.si.catalog import resolve_si_material
from .frame3d_aperture import FrameAperture
from .frame3d_geometry import beam_for_port, beams
from .frame3d_math import normalization, section_area
from .frame3d_section import section_parameters
from .numeric import project, run
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_DAMPING_REFERENCE_HZ = 250.0


def _member(beam):
    return [*beam[:3], *np.ravel(beam[3:])]


def assemble_members(spec, mat):
    params = section_parameters(mat, spec.section_dims_m, max(spec.dims_m))
    members = [_member(beam) for beam in beams(spec.dims_m)]
    return tuple(run(808, params, 4608, members).reshape(2, 48, 48))


def _port_map(port, spec):
    beam = beam_for_port(port, spec.dims_m)
    params = [port.samples, max(spec.dims_m)]
    return run(809, params, 144*port.samples, _member(beam), port.normal,
               port.position, port.direction).reshape(48, -1)


def build_elastic_frame(spec: ElementSpec) -> ComponentModel:
    """Compile the full axial, bending and torsional twelve-rail cage."""
    mat = resolve_si_material(spec.material)
    physical_mass, physical_stiffness = assemble_members(spec, mat)
    _, inverse, effective = normalization(physical_mass)
    base = project(inverse.T, physical_stiffness)
    stiffness = project(base.T, inverse.T)
    beta = mat.loss_factor_eta / (2 * np.pi * _DAMPING_REFERENCE_HZ)
    maps = {port.id: project(inverse.T, _port_map(port, spec))
            for port in spec.ports}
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

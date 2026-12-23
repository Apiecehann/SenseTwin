"""Porous pad element: drained-frame compression modes of a fibrous layer."""
from __future__ import annotations

import math

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...material.si.catalog import resolve_si_material
from ..faces import piston
from ..modal.families import pad_modes
from ..modal.convergence import family_order
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

def _pad(mat, dims):
    x, y, z = dims
    phi = mat.porosity_fibrous
    if phi <= 0.5:
        raise ValueError(
            "a porous pad needs a fibrous material with porosity above 0.5"
        )
    mass = x * y * z * mat.density_kg_m3
    hz, weights = pad_modes(mat, dims)
    return mass, x * y, hz, np.full(len(hz), mass / 2), weights


def _resistance(frequencies, area, weights):
    return en.radiation(frequencies, area, weight=weights)


def _frame_loss(mat, frequencies, resistance):
    params = [mat.loss_factor_eta, mat.eta_freq_exp, mat.porosity_fibrous]
    return en.run(842, params, len(frequencies), frequencies, resistance)


def build_porous(spec: ElementSpec) -> ComponentModel:
    """Compile a resting fibrous pad into compression coordinates."""
    mat = resolve_si_material(spec.material)
    mass, area, frequencies, masses, weights = _pad(mat, spec.dims_m)
    return compression_component(
        spec, mat, mass, mass, area, frequencies, masses, weights)


def compression_component(spec, mat, mass, local_mass, area, frequencies,
                          masses, weights):
    """Assemble reciprocal pad ports and mass-normalized piston losses."""
    unit = _resistance(frequencies, area, weights) / masses
    damping = _frame_loss(mat, frequencies, unit)
    order = family_order(frequencies, spec.max_modes)
    count = len(order)
    column = en.coupling(weights, local_mass, .5)[:, None]
    maps = {port.id: column[order] for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind=spec.kind,
        M=np.eye(count),
        K=en.stiffness(frequencies[order]),
        damping_eta=damping[order],
        port_maps=maps,
        radiation_resistance=unit[order],
        labels=tuple("compression" for _ in range(count)),
        material=mat,
        total_mass_kg=mass,
        faces=tuple(
            piston((math.sqrt(area), math.sqrt(area))) for _ in range(count)
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )

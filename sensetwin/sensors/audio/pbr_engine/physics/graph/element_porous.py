"""Porous pad element: drained-frame compression modes of a fibrous layer."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..faces import piston
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_ORDERS = np.arange(1, 5)
_MIN_ETA = 1.0e-5
_LOG_1000 = math.log(1000.0)


def _pad(mat, dims):
    x, y, z = dims
    phi = mat.porosity_fibrous
    if phi <= 0.5:
        raise ValueError(
            "a porous pad needs a fibrous material with porosity above 0.5"
        )
    area = x * y
    mass = mat.density_kg_m3 * area * z
    radius = math.sqrt(area / PI)
    drainage = math.sqrt(z * radius)
    slow = mat.wave_speed_m_s * math.sqrt(1.0 - phi)
    frequencies = slow * np.sqrt(_ORDERS) / (4.0 * drainage)
    weights = (1.0 / _ORDERS) / np.sum(1.0 / _ORDERS)
    masses = mass / (2.0 * _ORDERS)
    return mass, area, phi, frequencies, masses, weights


def _resistance(frequencies, area, weights):
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma * weights


def _targets(mat, frequencies, masses, weights, resistance, phi, mass):
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    eta = eta + phi + mat.loss_factor_eta + 0.004
    eta = eta + resistance / (2.0 * PI * frequencies * masses)
    eta = np.maximum(eta, 1.0 / 2.2)
    rt60 = np.minimum(_LOG_1000 / (PI * frequencies * eta), 0.018)
    eta = _LOG_1000 / (PI * frequencies * rt60)
    damping = 2.0 * masses * _LOG_1000 / rt60
    bounded = np.minimum(resistance, damping)
    pressure = max(1.0, float(np.sum(bounded / damping)))
    gain = np.sqrt(AIR_IMPEDANCE / (4.0 * PI) * bounded / pressure)
    pickup = 0.5 * np.sqrt(weights * masses / mass)
    return eta, gain, pickup


def build_porous(spec: ElementSpec) -> ComponentModel:
    """Compile a resting fibrous pad into four compression coordinates."""
    mat = resolve_si_material(spec.material)
    mass, area, phi, frequencies, masses, weights = _pad(
        mat, spec.dims_m
    )
    resistance = _resistance(frequencies, area, weights)
    eta, gain, pickup = _targets(
        mat, frequencies, masses, weights, resistance, phi, mass
    )
    unit = 4.0 * PI * gain ** 2 / (AIR_IMPEDANCE * masses)
    damping = eta - unit / (2.0 * PI * frequencies)
    if np.any(damping <= 0.0):
        raise ValueError("porous pad damping is not positive")
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    column = (pickup / np.sqrt(masses))[:, None]
    maps = {port.id: column[order] for port in spec.ports}
    return ComponentModel(
        element_id=spec.id,
        kind="porous",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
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

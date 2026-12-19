"""Thin rod element: bending and axial modes of a wire or cylinder."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..modal.shapes import cosine_shape
from .inertia import mass_inertia
from .model import ComponentModel
from .rod_vector import build_vector_rod
from .spec import ElementSpec
from ..faces import cosine_rod, disk_pair
from ..radiation import PlateAperture

_BEND_ORDERS = np.arange(1, 5)
_MIN_ETA = 1.0e-5
_FIXED_END_LOSS = 0.035


def _frequencies(mat, length: float, diameter: float) -> np.ndarray:
    wave = (_BEND_ORDERS + 0.5) * PI / length
    correction = np.sqrt(1.0 + (wave * diameter / 4.0) ** 2)
    bend = (wave ** 2 * diameter * mat.wave_speed_m_s
            / (8.0 * PI * correction))
    axial = mat.wave_speed_m_s / (2.0 * length)
    return np.concatenate((bend, [axial]))


def _damping(mat, frequencies: np.ndarray, boundary: str) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    if boundary == "clamped":
        eta = eta + _FIXED_END_LOSS
    return np.maximum(eta, _MIN_ETA)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma / masses


def build_rod(spec: ElementSpec) -> ComponentModel:
    """Compile a scalar thin rod or vector free cylinder."""
    if spec.vector_traction:
        return build_vector_rod(spec, _damping)
    mat = resolve_si_material(spec.material)
    length, diameter, _ = spec.dims_m
    mass = mat.density_kg_m3 * PI * (diameter / 2.0) ** 2 * length
    frequencies = _frequencies(mat, length, diameter)
    masses = np.full(frequencies.size, mass / 2.0)
    labels = (("rod_bend",) * _BEND_ORDERS.size + ("rod_axial",))
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    mapping = np.ones((frequencies.size, 1)) / np.sqrt(masses)[:, None]
    maps = {port.id: mapping[order] for port in spec.ports}
    rows = [
        (int(index), 0, float(frequencies[index]),
         float(masses[index]))
        for index in order
    ]

    def shape(points, mode_index, _):
        # The aperture grid is centred on the rod, so the normalized position
        # is 1/2 + x/L rather than a clipped x/L.
        x = np.clip(0.5 + points[:, 0] / length, 0.0, 1.0)
        if mode_index < _BEND_ORDERS.size:
            return cosine_shape(int(mode_index), x, 1.0)
        return np.cos(PI * x)

    aperture = PlateAperture(
        (length, diameter, diameter), rows,
        lambda points, m, n: shape(points, m, n),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="rod",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=_damping(mat, frequencies, spec.boundary)[order],
        port_maps=maps,
        radiation_resistance=_radiation(
            frequencies, masses, PI * diameter * length
        )[order],
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=tuple(
            cosine_rod(length, diameter, int(index + 1))
            if index < _BEND_ORDERS.size
            else disk_pair(diameter / 2.0, length)
            for index in order
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )

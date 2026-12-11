"""Thick plate element: tread bending and surface-wave families."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..faces import aperture as face_aperture
from ..faces import cosine_tread
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

_ORDERS = np.arange(1, 5)
_MIN_ETA = 1.0e-5


def _families(mat, length: float, thickness: float):
    wave = (_ORDERS + 0.5) * PI / length
    slenderness = (wave * thickness) ** 2 / 12.0
    correction = np.sqrt(
        1.0 + slenderness * (1.0 + 2.0 * (1.0 + mat.poisson) / (5.0 / 6.0))
    )
    bend = (wave ** 2 * thickness * mat.wave_speed_m_s
            / (math.sqrt(12.0) * 2.0 * PI * correction))
    shear = mat.wave_speed_m_s / math.sqrt(2.0 * (1.0 + mat.poisson))
    surface = 0.92 * shear * _ORDERS / (2.0 * length)
    frequencies = np.empty(2 * _ORDERS.size)
    frequencies[0::2] = bend
    frequencies[1::2] = surface
    labels = tuple(
        label for _ in _ORDERS for label in ("tread_bend", "surface_wave")
    )
    return frequencies, labels, thickness / length


def _damping(mat, frequencies: np.ndarray, ratio: float,
             boundary: str) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    parity = np.arange(frequencies.size) % 2
    eta = eta + np.where(parity == 0, ratio, min(1.0, ratio))
    if boundary == "clamped":
        eta = eta + min(0.15, ratio)
    return np.maximum(eta, _MIN_ETA)


def _radiation(frequencies: np.ndarray, masses: np.ndarray,
               area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma / masses


def build_thick_plate(spec: ElementSpec) -> ComponentModel:
    """Compile a thick plate into tread bending and surface waves."""
    mat = resolve_si_material(spec.material)
    length, width, _ = spec.dims_m
    thickness = spec.thickness_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequencies, labels, ratio = _families(mat, length, thickness)
    masses = np.full(frequencies.size, mass / 2.0)
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    mapping = np.ones((frequencies.size, 1)) / np.sqrt(masses)[:, None]
    maps = {port.id: mapping[order] for port in spec.ports}

    rows = [((int(index//2 + 1),), float(frequencies[index]),
             float(masses[index])) for index in order]
    aperture = face_aperture(cosine_tread(length, width), rows)
    return ComponentModel(
        element_id=spec.id,
        kind="thick_plate",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=_damping(
            mat, frequencies, ratio, spec.boundary
        )[order],
        port_maps=maps,
        radiation_resistance=_radiation(
            frequencies, masses, length * width
        )[order],
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
        faces=tuple(
            cosine_tread(length, width, int(index // 2 + 1))
            for index in order
        ),
        modal_inertia=tuple(mass_inertia(masses[index]) for index in order),
    )

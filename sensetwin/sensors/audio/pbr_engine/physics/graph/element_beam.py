"""Rectangular beam element: bending or axial modes of a 1-D member."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, AUDIO_BAND_HZ, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..modal.plate import _plate_scale
from .model import ComponentModel
from .spec import ElementSpec
from ..radiation import PlateAperture

_BENDING_ROOTS = {
    "clamped": np.array([4.730040744862704, 7.853204624095838,
                         10.995607838001671]),
    "free": np.array([4.730040744862704, 7.853204624095838,
                      10.995607838001671]),
    "simply_supported": np.array([PI, 2.0 * PI, 3.0 * PI]),
}
_AXIAL_FACTOR = {"clamped": 4.0, "free": 2.0, "simply_supported": 2.0}
_CLAMPED_BEND_LOSS = 0.04
_MIN_ETA = 1.0e-5


def _clamped_shape(x: float, beta: float) -> float:
    b = beta * x
    denominator = math.sinh(beta) - math.sin(beta)
    if abs(denominator) < 1.0e-12:
        return math.sin(PI * x)
    sigma = (math.cosh(beta) - math.cos(beta)) / denominator
    return (math.cosh(b) - math.cos(b)
            - sigma * (math.sinh(b) - math.sin(b)))


def _axial_shape(x: float, boundary: str) -> float:
    if boundary == "clamped":
        return math.sin(PI * x / 2.0)
    return math.cos(PI * x)


def _bending_shape(x: float, boundary: str, order: int) -> float:
    if boundary == "clamped":
        return _clamped_shape(x, _BENDING_ROOTS[boundary][order])
    return math.sin((order + 1) * PI * x)


def _mode_shape(x: float, boundary: str, basis: str,
                order: int) -> float:
    if basis == "axial":
        return _axial_shape(x, boundary)
    return _bending_shape(x, boundary, order)


def _point_map(port, length: float, boundary: str, basis: str,
               masses: np.ndarray) -> np.ndarray:
    x = min(max(port.position[0] / length, 0.0), 1.0)
    column = [_mode_shape(x, boundary, basis, index)
              / math.sqrt(masses[index]) for index in range(masses.size)]
    return np.asarray(column, dtype=float)[:, None]


def _bending_frequencies(mat, length: float,
                         height: float, boundary: str) -> np.ndarray:
    roots = _BENDING_ROOTS[boundary]
    return (_plate_scale(mat, height) * (roots / length) ** 2
            / (2.0 * PI))


def _axial_frequency(mat, length: float, boundary: str) -> float:
    return mat.wave_speed_m_s / (_AXIAL_FACTOR[boundary] * length)


def _damping(mat, frequencies: np.ndarray, basis: str,
             boundary: str) -> np.ndarray:
    eta = (mat.loss_factor_eta
           * (np.maximum(frequencies, 1.0) / 250.0) ** mat.eta_freq_exp)
    if basis == "bending" and boundary == "clamped":
        eta = eta + _CLAMPED_BEND_LOSS
    return np.maximum(eta, _MIN_ETA)


def _radiation(frequencies: np.ndarray, area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma


def build_beam(spec: ElementSpec) -> ComponentModel:
    """Compile a rectangular beam into bending or axial coordinates."""
    mat = resolve_si_material(spec.material)
    length, width, height = spec.dims_m
    mass = mat.density_kg_m3 * length * width * height
    if spec.beam_basis == "bending":
        frequencies = _bending_frequencies(
            mat, length, height, spec.boundary
        )
        labels = tuple("beam_bend" for _ in frequencies)
    else:
        frequencies = np.asarray([
            _axial_frequency(mat, length, spec.boundary)
        ])
        labels = ("beam_axial",)
    masses = np.full(frequencies.size, mass / 2.0)
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    order = order[frequencies[order] <= AUDIO_BAND_HZ]
    if not order.size:
        raise ValueError(f"beam {spec.id!r} produced no modes")
    maps = {
        port.id: _point_map(
            port, length, spec.boundary, spec.beam_basis, masses
        )[order]
        for port in spec.ports
    }
    area = 2.0 * (width + height) * length
    rows = [
        (int(index), 0, float(frequencies[index]),
         float(masses[index]))
        for index in order
    ]

    def shape(points, mode_index, _):
        x = np.clip(points[:, 0] / length, 0.0, 1.0)
        return np.asarray([
            _mode_shape(float(value), spec.boundary, spec.beam_basis,
                        mode_index)
            for value in x
        ])

    aperture = PlateAperture(
        (length, width, height), rows,
        lambda points, m, n: shape(points, m, n),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="beam",
        M=np.eye(order.size),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=_damping(
            mat, frequencies[order], spec.beam_basis, spec.boundary
        ),
        port_maps=maps,
        radiation_resistance=_radiation(frequencies[order], area),
        labels=tuple(labels[index] for index in order),
        material=mat,
        total_mass_kg=mass,
        aperture=aperture,
    )

"""Scene-calibrated plate model: loss, radiation and port normalization."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ..modal.plate import _plate_area_mean, _plate_phi
from .element_plate import (
    _material_damping,
    _port_map,
    _radiation,
    _ring_points,
)
from .model import ComponentModel
from .plate_profile import PlateProfile
from .spec import ElementSpec
from ..radiation import PlateAperture

_MIN_ETA = 1.0e-5


def _raw_weights(rows, profile: PlateProfile) -> np.ndarray:
    if not profile.legacy_weights:
        return np.ones(len(rows))
    orders = np.asarray([m * n for m, n, _, _ in rows], dtype=float)
    if profile.resolved_contact:
        return np.ones(len(rows))
    return 1.0 / orders ** 2


def _corner_weights(weights: np.ndarray, frequencies: np.ndarray,
                    mat, geom, profile: PlateProfile) -> np.ndarray:
    if not profile.corner_rolloff:
        return weights
    corner = (mat.wave_speed_m_s / (2.0 * max(geom.dims_m))
              / math.sqrt(2.0 * (1.0 + mat.poisson)))
    return weights / (1.0 + (frequencies / corner) ** 2)


def _calibrated_weights(rows, mat, geom, profile: PlateProfile) -> np.ndarray:
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    weights = _raw_weights(rows, profile)
    weights = _corner_weights(weights, frequencies, mat, geom, profile)
    total = float(np.sum(weights))
    if total <= 0.0:
        return np.ones(len(rows))
    return weights / max(total, 1.0)


def _scaled_gain(resistance: np.ndarray, damping: np.ndarray,
                 pressure_norm: bool) -> np.ndarray:
    if pressure_norm:
        norm = max(1.0, float(np.sum(np.minimum(resistance, damping)
                                    / damping)))
        return np.sqrt(AIR_IMPEDANCE / (4.0 * PI)
                       * np.minimum(resistance, damping) / norm)
    return np.sqrt(AIR_IMPEDANCE / (4.0 * PI) * resistance)


def _eta_and_radiation(eta_total: np.ndarray, gain: np.ndarray,
                       frequencies: np.ndarray,
                       modal_mass: np.ndarray):
    gain_x = gain / np.sqrt(modal_mass)
    radiation = 4.0 * PI * gain_x * gain_x / AIR_IMPEDANCE
    eta = eta_total - radiation / (2.0 * PI * frequencies)
    below = eta < _MIN_ETA
    if np.any(below):
        radiation[below] = ((eta_total[below] - _MIN_ETA)
                            * 2.0 * PI * frequencies[below])
        radiation = np.maximum(radiation, 0.0)
        eta = np.maximum(eta, _MIN_ETA)
    return eta, radiation


def _calibrated_scalars(mat, geom, rows, profile: PlateProfile):
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    modal_mass = np.asarray([mass for _, _, _, mass in rows])
    orders = np.asarray([m * n for m, n, _, _ in rows], dtype=float)
    areas = (geom.area_m2 / orders if profile.lobe_area
             else np.full(len(rows), geom.area_m2))
    ka = 2.0 * PI * frequencies * np.sqrt(areas / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    resistance = (AIR_IMPEDANCE * areas * sigma
                  * profile.velocity_fraction ** 2)
    weights = _calibrated_weights(rows, mat, geom, profile)
    if profile.weighted_resistance:
        resistance = resistance * weights
    material_eta = (mat.loss_factor_eta
                    * (np.maximum(frequencies, 1.0) / 250.0)
                    ** mat.eta_freq_exp)
    eta_struct = ((material_eta + profile.boundary_eta)
                  * profile.damping_scale)
    eta_total = eta_struct + resistance / (2.0 * PI * frequencies
                                           * modal_mass)
    damping = 2.0 * PI * frequencies * modal_mass * eta_total
    gain = _scaled_gain(resistance, damping, profile.pressure_norm)
    eta, radiation = _eta_and_radiation(
        eta_total, gain, frequencies, modal_mass
    )
    return eta, radiation, weights


def _calibrated_point(port, geom, rows, coupling: np.ndarray,
                      profile: PlateProfile):
    if profile.flat_pickup:
        return coupling[:, None]
    points = np.asarray([port.position], dtype=float)
    shape = [_plate_phi(geom, points, m, n)[0] for m, n, _, _ in rows]
    return (np.asarray(shape) * coupling)[:, None]


def _calibrated_area(port, geom, rows, coupling: np.ndarray,
                     profile: PlateProfile):
    shape = [_plate_area_mean(geom, m, n) for m, n, _, _ in rows]
    return (np.asarray(shape) * coupling)[:, None]


def _calibrated_ring(port, geom, rows, coupling: np.ndarray,
                     profile: PlateProfile):
    points = _ring_points(port, port.samples)
    columns = [_plate_phi(geom, points, m, n) * coupling[index]
               for index, (m, n, _, _) in enumerate(rows)]
    return np.asarray(columns, dtype=float)


_CALIBRATED_PORTS = {
    "point": _calibrated_point,
    "area": _calibrated_area,
    "ring": _calibrated_ring,
}


def _calibrated_port_map(port, geom, rows, coupling: np.ndarray,
                         profile: PlateProfile) -> np.ndarray:
    function = _CALIBRATED_PORTS.get(port.kind)
    if function is None:
        raise ValueError(
            f"plate port {port.id!r} does not support {port.kind!r}"
        )
    return function(port, geom, rows, coupling, profile)


def _calibrated_coupling(rows, weights: np.ndarray, profile: PlateProfile,
                         local_mass: float) -> np.ndarray:
    if profile.physical_ports:
        modal_mass = np.asarray([mass for _, _, _, mass in rows])
        return 1.0 / np.sqrt(modal_mass)
    return profile.port_factor * np.sqrt(weights / local_mass)


def _physical_calibrated_plate(mat, geom, rows, spec: ElementSpec,
                               body_mass: float) -> ComponentModel:
    profile = spec.profile
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    eta = (_material_damping(mat, frequencies)
           + profile.boundary_eta * profile.damping_scale)
    port_maps = {
        port.id: _port_map(port, geom, rows) for port in spec.ports
    }
    aperture = PlateAperture(
        geom.dims_m, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(len(rows)),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=eta,
        port_maps=port_maps,
        radiation_resistance=_radiation(geom, rows),
        labels=tuple(f"plate_{m}{n}" for m, n, _, _ in rows),
        material=mat,
        total_mass_kg=body_mass,
        aperture=aperture,
    )


def build_calibrated_plate(mat, geom, rows, spec: ElementSpec,
                           body_mass: float) -> ComponentModel:
    """Compile a plate with the scene's calibration profile."""
    profile = spec.profile
    if profile.physical_radiation:
        return _physical_calibrated_plate(
            mat, geom, rows, spec, body_mass
        )
    eta, radiation, weights = _calibrated_scalars(
        mat, geom, rows, profile
    )
    local_mass = profile.local_mass_kg or body_mass
    coupling = _calibrated_coupling(rows, weights, profile, local_mass)
    port_maps = {
        port.id: _calibrated_port_map(port, geom, rows, coupling, profile)
        for port in spec.ports
    }
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    aperture = PlateAperture(
        geom.dims_m, rows,
        lambda points, m, n: _plate_phi(geom, points, m, n),
    )
    return ComponentModel(
        element_id=spec.id,
        kind="plate",
        M=np.eye(len(rows)),
        K=np.diag((2.0 * PI * frequencies) ** 2),
        damping_eta=eta,
        port_maps=port_maps,
        radiation_resistance=radiation,
        labels=tuple(f"plate_{m}{n}" for m, n, _, _ in rows),
        material=mat,
        total_mass_kg=body_mass,
        aperture=aperture,
    )

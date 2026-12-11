"""Scene-calibrated plate model: boundary loss and port coupling."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import PI
from ..faces import aperture as face_aperture
from ..modal.plate import _plate_area_mean, _plate_phi
from .element_plate import (
    _line_points,
    _frame_line_map,
    _radiation,
    _ring_points,
    _wavenumbers,
)
from .inertia import mass_inertia
from .model import ComponentModel
from .plate_profile import PlateProfile
from .spec import ElementSpec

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


def _calibrated_eta(mat, geom, rows, profile: PlateProfile):
    """Structural loss and port weights; radiation is the aperture's.

    The plate's own radiation damping and radiated pressure are the same
    complex aperture value, so the profile has nothing left to say about
    them and the legacy pressure normalization is gone.
    """
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    weights = _calibrated_weights(rows, mat, geom, profile)
    material_eta = (mat.loss_factor_eta
                    * (np.maximum(frequencies, 1.0) / 250.0)
                    ** mat.eta_freq_exp)
    eta = ((material_eta + profile.boundary_eta)
           * profile.damping_scale)
    return np.maximum(eta, _MIN_ETA), weights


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


def _calibrated_line(port, geom, rows, coupling: np.ndarray,
                     profile: PlateProfile):
    """A line port samples its line, as the uncalibrated plate does.

    A scene states a line on a calibrated plate when another object meets it
    there (the rail fixture on the bench). The calibration is the per-mode
    coupling; the line's own sampling rule is the element's.
    """
    points = _line_points(port)
    columns = [_plate_phi(geom, points, m, n) * coupling[index]
               for index, (m, n, _, _) in enumerate(rows)]
    return np.asarray(columns, dtype=float)


def _calibrated_frame_line(port, geom, rows, coupling, profile):
    return _frame_line_map(port, geom, rows) * coupling[:, None]


_CALIBRATED_PORTS = {
    "point": _calibrated_point,
    "area": _calibrated_area,
    "ring": _calibrated_ring,
    "line": _calibrated_line,
    "frame_line": _calibrated_frame_line,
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


def build_calibrated_plate(mat, geom, rows, spec: ElementSpec,
                           body_mass: float, face, faces) -> ComponentModel:
    """Compile a plate with the scene's calibration profile."""
    profile = spec.profile
    eta, weights = _calibrated_eta(
        mat, geom, rows, profile
    )
    local_mass = profile.local_mass_kg or body_mass
    coupling = _calibrated_coupling(rows, weights, profile, local_mass)
    port_maps = {
        port.id: _calibrated_port_map(port, geom, rows, coupling, profile)
        for port in spec.ports
    }
    frequencies = np.asarray([hz for _, _, hz, _ in rows])
    aperture = face_aperture(
        face, [((m, n), hz, mass) for m, n, hz, mass in rows])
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
        faces=faces,
        wavenumbers=_wavenumbers(geom, rows),
        modal_inertia=tuple(
            mass_inertia(mass) for _, _, _, mass in rows
        ),
    )

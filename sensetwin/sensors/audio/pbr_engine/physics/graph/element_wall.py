"""Clamped-free Mindlin wall element: foot-clamped panel modes."""
from __future__ import annotations

import math

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..bodies import BodyGeometrySpec
from ..modal.rail import (
    _wall_aperture,
    _wall_basis,
    _wall_modes,
    _wall_stiffness,
)
from .model import ComponentModel
from .spec import ElementSpec
from ..radiation import PresetAperture

_MIN_ETA = 1.0e-5


def _geometry(mat, spec: ElementSpec) -> BodyGeometrySpec:
    if spec.boundary != "clamped":
        raise ValueError(
            f"wall {spec.id!r} is clamped at its foot, not {spec.boundary!r}"
        )
    width, height, thickness = spec.dims_m
    mass = mat.density_kg_m3 * width * height * thickness
    return BodyGeometrySpec(
        mat.name, "fixed_wall", mass,
        (width, height, thickness), thickness, "fixed_static",
    )


def _port_maps(spec: ElementSpec, drive: np.ndarray,
               sign: np.ndarray) -> dict[str, np.ndarray]:
    return {
        port.id: (drive[index] * sign)[:, None]
        for index, port in enumerate(spec.ports)
    }


def _radiation(frequencies: np.ndarray, area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma


def build_wall(spec: ElementSpec) -> ComponentModel:
    """Compile an upright panel clamped along its foot."""
    mat = resolve_si_material(spec.material)
    geom = _geometry(mat, spec)
    basis = _wall_basis(geom)
    stiffness, inertia, _, _ = _wall_stiffness(mat, geom, basis)
    frequencies, modes = _wall_modes(stiffness, inertia, basis.order)
    positions = (
        np.asarray([port.position for port in spec.ports])
        if spec.ports else np.zeros((1, 3))
    )
    drive, gain, _ = _wall_aperture(
        geom, basis, frequencies, modes, positions
    )
    sign = np.where(gain.real < 0.0, -1.0, 1.0)
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    damping = (mat.loss_factor_eta
               * (np.maximum(frequencies, 1.0) / 250.0)
               ** mat.eta_freq_exp)
    maps = {
        port_id: mapping[order]
        for port_id, mapping in _port_maps(
            spec, drive, np.ones_like(sign)
        ).items()
    }
    # Canonical complex gain: old p = Re(g) a/omega - Im(g) v.
    canonical = (-gain.imag + 1j * gain.real)[order]
    return ComponentModel(
        element_id=spec.id,
        kind="wall",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=np.maximum(damping, _MIN_ETA)[order],
        port_maps=maps,
        radiation_resistance=_radiation(
            frequencies, geom.area_m2
        )[order],
        labels=tuple("plate" for _ in range(count)),
        material=mat,
        total_mass_kg=geom.mass_kg,
        aperture=PresetAperture(frequencies[order], canonical),
        modal_mass_kg=(1.0,) * count,
    )

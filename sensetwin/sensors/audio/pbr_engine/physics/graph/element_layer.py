"""Compliant layer element: backed shear or loaded compression modes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..modal.shell import _shear_patch
from .element_porous import _targets
from .layer_profile import LayerProfile
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5
_LOAD_ROOTS = np.asarray([0.0, 3.831706, 7.015587])
_ORDERS = np.arange(1, 4)


def _shear_modes(mat, spec: ElementSpec) -> tuple[float, float, float]:
    if not isinstance(spec.profile, LayerProfile):
        raise ValueError(f"layer {spec.id!r} needs a LayerProfile")
    length, width, thickness = spec.dims_m
    thickness = spec.thickness_m or thickness
    area = length * width
    geometry = SimpleNamespace(
        dims_m=(length, width, thickness), area_m2=area
    )
    load = SimpleNamespace(radius_m=spec.profile.load_radius_m)
    depth, span, patch_area = _shear_patch(geometry, load)
    shear_speed = math.sqrt(
        mat.contact_modulus_pa
        / (2.0 * (1.0 + mat.poisson) * mat.density_kg_m3)
    )
    kh = PI * depth / span
    tangent = math.tanh(kh)
    share = 0.5 * (1.0 - tangent ** 2 + tangent / kh)
    inertia = mat.density_kg_m3 * patch_area * depth * share / 4.0
    return shear_speed / (2.0 * span), inertia, patch_area


def _damping(mat, frequency: float, profile: LayerProfile) -> float:
    eta = mat.loss_factor_eta * (max(frequency, 1.0) / 250.0) ** (
        mat.eta_freq_exp
    )
    eta = (eta + profile.boundary_eta) * profile.damping_scale
    return max(eta, _MIN_ETA)


def _mode_weight(mat, spec: ElementSpec, frequency: float,
                 profile: LayerProfile) -> float:
    if not profile.corner_rolloff:
        return 1.0
    length, width, _ = spec.dims_m
    corner = (mat.wave_speed_m_s / (2.0 * max(length, width))
              / math.sqrt(2.0 * (1.0 + mat.poisson)))
    return 1.0 / (1.0 + (frequency / corner) ** 2)


def _radiation(mat, frequency: float, area: float, weight: float,
               inertia: float, profile: LayerProfile) -> float:
    fraction = profile.velocity_fraction
    if fraction is None:
        fraction = 1.0 - mat.porosity_fibrous
    ka = 2.0 * PI * frequency * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    resistance = AIR_IMPEDANCE * area * sigma * fraction ** 2
    return resistance * weight / inertia


def _port_map(spec: ElementSpec, profile: LayerProfile, mass: float,
              weight: float) -> dict[str, np.ndarray]:
    local_mass = profile.local_mass_kg or mass
    value = profile.port_factor * math.sqrt(weight / local_mass)
    return {port.id: np.full((1, 1), value) for port in spec.ports}


def _compression_modes(mat, spec: ElementSpec,
                       profile: LayerProfile):
    length, width, thickness = spec.dims_m
    thickness = spec.thickness_m or thickness
    fields = (profile.load_depth_m, profile.load_mass_kg,
              profile.load_modulus_pa, profile.load_poisson)
    if any(value is None for value in fields):
        raise ValueError(
            f"layer {spec.id!r}: compression needs a full load profile"
        )
    depth = float(profile.load_depth_m)
    area = min(length * width, PI * profile.load_radius_m ** 2)
    radius = math.sqrt(area / PI)
    compliance = (
        thickness * (1.0 - mat.poisson ** 2) / mat.contact_modulus_pa
        + depth * (1.0 - float(profile.load_poisson) ** 2)
        / float(profile.load_modulus_pa)
    )
    areal_mass = (float(profile.load_mass_kg) / area
                  + mat.density_kg_m3 * thickness / 3.0)
    shear = mat.contact_modulus_pa / (2.0 * (1.0 + mat.poisson))
    stiffness = 1.0 / compliance + shear * thickness / 3.0 * (
        _LOAD_ROOTS / radius
    ) ** 2
    frequencies = np.sqrt(stiffness / areal_mass) / (2.0 * PI)
    masses = areal_mass * area / _ORDERS
    weights = (1.0 / _ORDERS) / np.sum(1.0 / _ORDERS)
    radiation_area = min(
        length * width, PI * (profile.load_radius_m + thickness) ** 2
    )
    return frequencies, masses, weights, radiation_area


def _compression_resistance(frequencies, weights,
                            area: float) -> np.ndarray:
    ka = 2.0 * PI * frequencies * math.sqrt(area / PI) / C_AIR
    sigma = ka * ka / (1.0 + ka * ka)
    return AIR_IMPEDANCE * area * sigma * weights


def _build_compression(spec: ElementSpec, mat,
                       profile: LayerProfile) -> ComponentModel:
    length, width, thickness = spec.dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequencies, masses, weights, area = _compression_modes(
        mat, spec, profile
    )
    resistance = _compression_resistance(frequencies, weights, area)
    local_mass = profile.local_mass_kg or mass
    eta, gain, pickup = _targets(
        mat, frequencies, masses, weights, resistance,
        mat.porosity_fibrous, local_mass,
    )
    unit = 4.0 * PI * gain ** 2 / (AIR_IMPEDANCE * masses)
    damping = eta - unit / (2.0 * PI * frequencies)
    if np.any(damping <= 0.0):
        raise ValueError(f"layer {spec.id!r} damping is not positive")
    count = min(spec.max_modes, frequencies.size)
    order = np.argsort(frequencies, kind="stable")[:count]
    column = (pickup / np.sqrt(masses))[:, None]
    return ComponentModel(
        element_id=spec.id,
        kind="layer",
        M=np.eye(count),
        K=np.diag((2.0 * PI * frequencies[order]) ** 2),
        damping_eta=damping[order],
        port_maps={port.id: column[order] for port in spec.ports},
        radiation_resistance=unit[order],
        labels=tuple("compression" for _ in range(count)),
        material=mat,
        total_mass_kg=mass,
    )


def _build_shear(spec: ElementSpec, mat,
                 profile: LayerProfile) -> ComponentModel:
    length, width, thickness = spec.dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequency, inertia, area = _shear_modes(mat, spec)
    weight = _mode_weight(mat, spec, frequency, profile)
    return ComponentModel(
        element_id=spec.id,
        kind="layer",
        M=np.eye(1),
        K=np.diag([(2.0 * PI * frequency) ** 2]),
        damping_eta=np.asarray([_damping(mat, frequency, profile)]),
        port_maps=_port_map(spec, profile, mass, weight),
        radiation_resistance=np.asarray([
            _radiation(mat, frequency, area, weight, inertia, profile)
        ]),
        labels=("pad_shear",),
        material=mat,
        total_mass_kg=mass,
    )


def build_layer(spec: ElementSpec) -> ComponentModel:
    """Compile a compliant layer into its shear or compression modes."""
    profile = spec.profile
    if not isinstance(profile, LayerProfile):
        raise ValueError(f"layer {spec.id!r} needs a LayerProfile")
    mat = resolve_si_material(spec.material)
    if spec.layer_basis == "shear":
        return _build_shear(spec, mat, profile)
    return _build_compression(spec, mat, profile)
    length, width, thickness = spec.dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequency, inertia, area = _shear_modes(mat, spec)
    weight = _mode_weight(mat, spec, frequency, profile)
    return ComponentModel(
        element_id=spec.id,
        kind="layer",
        M=np.eye(1),
        K=np.diag([(2.0 * PI * frequency) ** 2]),
        damping_eta=np.asarray([_damping(mat, frequency, profile)]),
        port_maps=_port_map(spec, profile, mass, weight),
        radiation_resistance=np.asarray([
            _radiation(mat, frequency, area, weight, inertia, profile)
        ]),
        labels=("pad_shear",),
        material=mat,
        total_mass_kg=mass,
    )

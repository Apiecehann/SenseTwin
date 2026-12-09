"""Compliant layer element: shear mode of a layer on a rigid backing."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import AIR_IMPEDANCE, C_AIR, PI
from ...material.si.catalog import resolve_si_material
from ..modal.shell import _shear_patch
from .layer_profile import LayerProfile
from .model import ComponentModel
from .spec import ElementSpec

_MIN_ETA = 1.0e-5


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


def build_layer(spec: ElementSpec) -> ComponentModel:
    """Compile a backed layer into its lowest shear coordinate."""
    if spec.layer_basis != "shear":
        raise ValueError(
            f"layer {spec.id!r} basis {spec.layer_basis!r} is not implemented"
        )
    profile = spec.profile
    if not isinstance(profile, LayerProfile):
        raise ValueError(f"layer {spec.id!r} needs a LayerProfile")
    mat = resolve_si_material(spec.material)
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

"""Compliant layer element: backed shear or loaded compression modes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

import sensetwin.sensors.audio.pbr_engine.physics.graph.element_numeric as en

from ...material.si.catalog import resolve_si_material
from ..faces import piston
from ..modal.shell import _shear_patch
from .element_porous import compression_component
from .layer_profile import LayerProfile
from .inertia import mass_inertia
from .model import ComponentModel
from .spec import ElementSpec

from ..modal.families import loaded_modes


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
    params = [depth, span, patch_area, mat.contact_modulus_pa,
              mat.poisson, mat.density_kg_m3]
    frequency, inertia = en.run(844, params, 2, [])
    return frequency, inertia, patch_area


def _damping(mat, frequency: float, profile: LayerProfile) -> float:
    return float(en.damping(mat, [frequency], profile.boundary_eta,
                            profile.damping_scale)[0])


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
    return en.radiation([frequency], area, inertia, weight*fraction**2)[0]


def _port_map(spec: ElementSpec, profile: LayerProfile, mass: float,
              weight: float) -> dict[str, np.ndarray]:
    local_mass = profile.local_mass_kg or mass
    value = en.coupling(weight, local_mass, profile.port_factor)[0]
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
    radius = profile.load_radius_m
    area = min(length * width, math.pi * radius**2)
    hz, mass, weights = loaded_modes(
        mat, thickness, area, fields[0], fields[2], fields[3], fields[1])
    radiating = min(length * width, math.pi * (radius + thickness)**2)
    return hz, np.full(len(hz), mass), weights, radiating


def _build_compression(spec: ElementSpec, mat,
                       profile: LayerProfile) -> ComponentModel:
    length, width, thickness = spec.dims_m
    mass = mat.density_kg_m3 * length * width * thickness
    frequencies, masses, weights, area = _compression_modes(
        mat, spec, profile
    )
    local_mass = profile.local_mass_kg or mass
    return compression_component(
        spec, mat, mass, local_mass, area, frequencies, masses, weights)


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
        K=en.stiffness([frequency]),
        damping_eta=np.asarray([_damping(mat, frequency, profile)]),
        port_maps=_port_map(spec, profile, mass, weight),
        radiation_resistance=np.asarray([
            _radiation(mat, frequency, area, weight, inertia, profile)
        ]),
        labels=("pad_shear",),
        material=mat,
        total_mass_kg=mass,
        faces=(piston((math.sqrt(area), math.sqrt(area))),),
        modal_inertia=(mass_inertia(inertia),),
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

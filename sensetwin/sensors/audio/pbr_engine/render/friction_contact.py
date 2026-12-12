"""Measured-load linearization of one slipping bilateral contact."""
from __future__ import annotations

import math

import numpy as np

from ..material.si.catalog import resolve_si_material
from .friction_geometry import tangential_force


def source_tangential_contact(obs, source) -> dict:
    """Return finite stiffness/damping for the source's canonical port pair."""
    load = float(np.max(source.normal_load_n, initial=0.0))
    magnitudes = np.linalg.norm(tangential_force(source), axis=1)
    force = float(np.median(magnitudes)) if magnitudes.size else 0.0
    if _unloaded_without_traction(source, load, force):
        return {}
    material_a = resolve_si_material(source.material_a)
    material_b = resolve_si_material(source.material_b)
    mu = _friction(obs, material_a, material_b)
    slip = max(float(np.max(source.slip_speed_m_s, initial=0.0)), 1.0e-4)
    damping = max(force, mu * load) / slip
    roughness = math.hypot(material_a.surface_roughness_m,
                           material_b.surface_roughness_m)
    stiffness = max(mu * load / max(roughness, 1.0e-9), 1.0)
    return {(source.port_a, source.port_b): (stiffness, damping)}


def _unloaded_without_traction(source, load: float, force: float) -> bool:
    if not (load <= 0.0 and force <= 0.0):
        return False
    if np.any(source.power_w > 0.0):
        raise ValueError("Friction power needs measured load or traction")
    return True


def hold_active(hold, time_s: float) -> bool:
    """Whether a sustained record covers one causal segment start."""
    return any(hold.time_s + row.start_s <= time_s
               < hold.time_s + row.start_s + row.duration_s
               for row in hold.intervals)


def _friction(obs, material_a, material_b) -> float:
    stated = float(getattr(obs, "contact_mu", 0.0))
    if stated > 0.0:
        return stated
    return math.sqrt(material_a.mu_dynamic * material_b.mu_dynamic)

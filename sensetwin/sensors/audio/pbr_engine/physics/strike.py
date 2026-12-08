"""Strike kinematics resolution."""
from __future__ import annotations

import math
from ..core.contact_law import hertz_duration, reduced_modulus
from ..material.si.catalog import resolve_si_material


def resolve_strike_kinematics(obs):
    """Complete missing event fields after body and particle evidence has been joined."""
    if not obs.events:
        return
    moving = resolve_si_material(obs.primary_material)
    surface = resolve_si_material(obs.secondary_material)
    valid_events = []
    for event in obs.events:
        if not math.isfinite(event.time_s) or event.time_s < 0.0 or event.time_s >= obs.duration_s:
            continue
        if not math.isfinite(event.energy_j) or event.energy_j < 0.0:
            continue
        particle = event.event_role in {"grain", "dry_chute_grain"} or (
            obs.mechanism_kind == "granular_flow" and event.event_role == "water_slap")
        if particle:
            radius = obs.grain_radius_m or moving.grain_radius_m or 0.004
            eff_mass = obs.grain_mass_kg or (4.0 * math.pi * moving.density_kg_m3 * (radius ** 3) / 3.0)
            if obs.target_mass_kg and obs.target_mass_kg > 0 and not obs.secondary_is_static:
                eff_mass = 1.0 / (1.0 / eff_mass + 1.0 / obs.target_mass_kg)
        else:
            inv_m = 0.0
            if obs.mass_kg and obs.mass_kg > 0 and not obs.primary_is_static:
                inv_m += 1.0 / obs.mass_kg
            if obs.target_mass_kg and obs.target_mass_kg > 0 and not obs.secondary_is_static:
                inv_m += 1.0 / obs.target_mass_kg
            if inv_m <= 0.0:
                fallback_m = obs.mass_kg or obs.target_mass_kg or 0.1
                eff_mass = max(float(fallback_m), 1.0e-9)
            else:
                eff_mass = 1.0 / inv_m
            base_m = max(float(obs.mass_kg or obs.target_mass_kg or 0.1), 1.0e-9)
            radius = obs.primary_radius_m or (
                min(obs.specimen_dims_m) / 2.0
                if obs.specimen_dims_m
                else (3.0 * base_m / (4.0 * math.pi * moving.density_kg_m3)) ** (1.0 / 3.0)
            )
        if obs.spring_moving_mass_kg and event.event_role in {"jaw_snap", "button_click", "latch_snap", "pawl_click"}:
            eff_mass = obs.spring_moving_mass_kg
            if obs.spring_face_dims_m:
                radius = min(obs.spring_face_dims_m)/2
        if event.v_impact_m_s is None or (not math.isfinite(event.v_impact_m_s)) or (event.v_impact_m_s == 0.0 and event.energy_j > 0.0):
            event.v_impact_m_s = math.sqrt(2.0 * event.energy_j / eff_mass) if event.energy_j > 0.0 else 0.0
        if event.tau_c_s is None or not math.isfinite(event.tau_c_s) or event.tau_c_s <= 0.0:
            speed = abs(float(event.v_impact_m_s))
            if speed > 0.0:
                event.tau_c_s = hertz_duration(
                    eff_mass, obs.reduced_contact_radius_m or radius,
                    reduced_modulus(moving, surface), speed,
                )
            else:
                event.tau_c_s = 0.0
        valid_events.append(event)
    obs.events = valid_events

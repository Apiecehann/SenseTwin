"""Prepare event kinematics and surface receptance."""
from dataclasses import replace
import math


def panel_radii(state):
    """Elastic contact radius at the incident work turning point."""
    from ..contact import _contact_radius, compute_two_body_contact_law

    a, b = state.geom_a, state.geom_b
    radius = state.pair_contact_radius_m or _contact_radius(a, b)

    def patch(event):
        if event.measured_load is not None:
            return 0.
        mass, speed, work, _ = _kinematics(event, state.reduced_mass)
        law = compute_two_body_contact_law(
            state.mat_a, state.mat_b, a, b, speed, mass,
            pair_contact_radius_m=radius)
        indentation = (2.5 * work / law.k_hertz)**.4
        return math.sqrt(radius * indentation)

    return tuple(map(patch, state.events))


def _stage_event_banks(state):
    from .inertia import pulse_masses

    state.contact_drives = tuple(
        bank.per_event_pickup_gains if bank.mass_normalized_drives else None
        for bank in state.banks)
    # Plastic recoil only changes the event-local excitation.
    if state.scale_bank_pickups:
        state.banks = [replace(bank, per_event_pickup_gains=(
            bank.per_event_pickup_gains.copy())) for bank in state.banks]
    state.ev_kin = [_kinematics(event, state.reduced_mass)
                    for event in state.events]
    state.pulse_masses = pulse_masses(state)
    state.u_a = _volume(state.geom_a, state.mat_a)
    state.u_b = _volume(state.geom_b, state.mat_b)


def _volume(body, material):
    from .fields import _displaced_volume_per_kg
    if body.support_boundary in {"edge_clamped", "fixed_static"}:
        return 0.
    return _displaced_volume_per_kg(body, material)


def _kinematics(event, mass):
    speed = event.v_impact_m_s
    if event.measured_load is not None:
        impulse = event.measured_load[0]
        return mass, impulse / mass, 0., impulse
    if event.energy_j is None:
        return mass, speed, .5 * mass * speed**2, mass * speed
    mass, speed = _approach(event.energy_j, speed, mass)
    return mass, speed, event.energy_j, mass * speed


def _approach(work, speed, mass):
    # Preserve the reduced mass on undersampled approaches. Faster
    # measured speeds imply that only part of that mass participates.
    work_speed = math.sqrt(2 * work / mass)
    if speed < work_speed:
        return mass, work_speed
    return 2 * work / speed**2, speed

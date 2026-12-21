"""Prepare event kinematics and surface receptance."""
from dataclasses import replace
import math


def _stage_event_banks(state):
    state.contact_drives = tuple(
        bank.per_event_pickup_gains if bank.mass_normalized_drives else None
        for bank in state.banks)
    # Plastic recoil only changes the event-local excitation.
    if state.scale_bank_pickups:
        state.banks = [replace(bank, per_event_pickup_gains=(
            bank.per_event_pickup_gains.copy())) for bank in state.banks]
    state.ev_kin = [_kinematics(event, state.reduced_mass)
                    for event in state.events]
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
    speed = max(speed, math.sqrt(2 * event.energy_j / mass))
    mass = 2 * event.energy_j / speed**2
    return mass, speed, event.energy_j, mass * speed

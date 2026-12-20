"""Prepare event kinematics and bound generated collision pickups."""
from dataclasses import replace
import math
from types import SimpleNamespace



def _stage_event_banks(state):
    state.contact_drives = tuple(
        bank.per_event_pickup_gains.copy()
        if bank.mass_normalized_drives else None
        for bank in state.banks)
    state.ev_kin = [_kinematics(event, state.reduced_mass)
                    for event in state.events]
    state.bound_pickups = lambda: _bound(state)
    if state.events and not state.rail_punch:
        state.bound_pickups()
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


def _bound(state):
    from ..group.drive import bounded_pickups

    pickups = {i: b.per_event_pickup_gains.copy()
               for i, b in enumerate(state.banks)}
    masses = {i: b.mass_kg for i, b in enumerate(state.banks)}
    rows = tuple(SimpleNamespace(
        time_s=e.time_s, measured_load=e.measured_load,
        mass_eff_kg=k[0], velocity_m_s=k[1])
        for e, k in zip(state.events, state.ev_kin))
    bounded = bounded_pickups(pickups, masses, rows)
    for i, bank in enumerate(state.banks):
        state.banks[i] = replace(bank, per_event_pickup_gains=bounded[i])

"""Impact plan stages: plan assembly."""
from __future__ import annotations
import math
from ..contact import _contact_radius
from .fields import CompiledContact, CompiledImpactPlan
from .assembly_steps import _event_law, _event_radiation


def _stage_plan_assembly(state):
    """Assemble the compiled impact plan."""
    radius = _plan_radius(state)
    hardness = min(state.mat_a.indentation_hardness_pa,
                   state.mat_b.indentation_hardness_pa)
    for state.i, state.ev in enumerate(state.events):
        state.drive_scale = 1.0
        state.contacts.append(_assemble_contact(state, radius, hardness))
    return CompiledImpactPlan(
        *state.banks, tuple(state.contacts), state.transit, state.resolved,
        _punch_mass(state), _enclosure_work(state),
    )


def _plan_radius(state):
    if state.pair_contact_radius_m is None:
        return _contact_radius(state.geom_a, state.geom_b)
    return state.pair_contact_radius_m


def _assemble_contact(state, radius, hardness):
    law, m, v, dynamic, indentation, force, patch = _event_law(
        state, radius, hardness)
    radiation = _event_radiation(
        state, law, m, v, dynamic, indentation, force, patch, radius)
    (cutoff, direct, direct_cutoff, texture, puff, radiators, skin,
     fronts) = radiation
    engaged = _engaged_radius(state, law, m, v, radius)
    incident = state.ev_kin[state.i][0]
    return CompiledContact(
        state.ev.time_s, v, incident, law, cutoff, direct, texture, puff,
        tuple(radiators), skin, tuple(fronts), state.ev.measured_load,
        state.ev.load_intervals, engaged, _slab_shape(state),
        drive_scale=state.drive_scale,
        position_m=tuple(state.ev.position_m
                         if state.ev.position_m is not None
                         else state.points_b[state.i]),
        point_a_m=tuple(state.points_a[state.i]),
        direct_cutoff_hz=direct_cutoff,
        normal=state.ev.normal,
        pulse_mass_kg=state.pulse_mass,
    )


def _engaged_radius(state, law, m, v, radius):
    if not state.rail_punch:
        return 0.
    state.ev_kin[state.i] = (m, v, .5*m*v*v, m*v)
    hertz_k = 4/3*law.e_star_pa*math.sqrt(radius)
    indentation = (1.25*m*v*v/hertz_k)**.4
    return (state.geom_a.dims_m[0]*indentation
            / (indentation+state.roughness))


def _slab_shape(state):
    if not state.rail_punch:
        return None
    return state.banks[1].per_event_pickup_gains[state.i]


def _enclosure_work(state):
    if not any(bank.encloses_air for bank in state.banks):
        return ()
    return tuple(kin[2] for kin in state.ev_kin)


def _punch_mass(state):
    return state.geom_a.mass_kg if state.rail_punch else 0.

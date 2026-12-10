"""Impact plan stages: plan assembly."""
from __future__ import annotations
import math
from ..contact import _contact_radius
from .fields import CompiledContact, CompiledImpactPlan
from .assembly_steps import _event_law, _event_radiation


def _stage_plan_assembly(state):
    """Assemble the compiled impact plan."""
    radius = _contact_radius(state.geom_a, state.geom_b) if state.pair_contact_radius_m is None else state.pair_contact_radius_m
    hardness = min(state.mat_a.indentation_hardness_pa, state.mat_b.indentation_hardness_pa)
    for state.i, state.ev in enumerate(state.events):
        law, m, v, dynamic, indentation, peak_force, patch = _event_law(state, radius, hardness)
        cutoff, direct, texture, puff, radiators, skin, fronts = _event_radiation(
            state, law, m, v, dynamic, indentation, peak_force, patch, radius)
        engaged_radius = 0.
        if state.rail_punch:
            work = .5*m*v*v
            state.ev_kin[state.i] = (m, v, work, m*v)
            hertz_k = 4/3*law.e_star_pa*math.sqrt(radius)
            ind_eng = (1.25*m*v*v/hertz_k)**.4
            engaged_radius = state.geom_a.dims_m[0]*ind_eng/(ind_eng+state.roughness)
        state.contacts.append(CompiledContact(state.ev.time_s, v, m, law, cutoff, direct, texture, puff,
                                        tuple(radiators), skin, tuple(fronts), state.ev.measured_load, state.ev.load_intervals, engaged_radius,
                                        state.banks[1].per_event_pickup_gains[state.i] if state.rail_punch else None))
    if state.events and state.rail_punch:
        state.bound_pickups()
    enclosure = (tuple(kin[2] for kin in state.ev_kin)
                 if any(bank.encloses_air for bank in state.banks) else ())
    punch = state.geom_a.mass_kg if state.rail_punch else 0.
    return CompiledImpactPlan(*state.banks, tuple(state.contacts),
                              state.transit, state.resolved, punch,
                              enclosure)

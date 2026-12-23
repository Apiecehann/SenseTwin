"""Impact plan stages: contact fields and mode banks."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI
from dataclasses import replace
from ..bank import ModalBank
from ..bodies import BodyGeometrySpec, _body_material
from ..body import compile_body_resonator
from ..contact import (
    ContactLaw,
    _contact_radius,
    _hc_b_from_restitution,
    _restitution_from_hc_b,
    compute_two_body_contact_law,
    hertz_duration,
    is_shell_contact_model,
    reduced_modulus,
)
from ..listener import combine_radiation_sources
from ..modal.plate import (
    _participating_mass,
    _wood_axes,
)
from ..modal.shell import _shear_patch

from .fields import (
    CompiledContact,
    CompiledImpactPlan,
    ImpactEvent,
    _surface_compliance,
    _volume_radiators,
    _displaced_volume_per_kg,
    _dipole_cross_integral,
)

def _stage_contact_fields(state):
    """Resolve contact masses, damping and dipole radiators."""
    state.damping_scale = _damping_scale(state)
    state.resolved = (state.pair_contact_radius_m is not None
                      or state.resolved_geometry)
    state.contacts = []
    state.raw_events = [ev for ev in state.events
                        if ev.measured_load is not None or ev.energy_j != 0]
    state.ma = _participating_mass(state.mat_a, state.geom_a, state.geom_b)
    state.mb = _participating_mass(state.mat_b, state.geom_b, state.geom_a)
    state.reduced_mass = _reduced_mass(state, state.ma, state.mb)
    if state.reduced_mass is None and state.raw_events:
        raise ValueError("Two fixed bodies have no impact degree of freedom")
    state.events = []


def _damping_scale(state):
    if state.pair_damping_scale is None:
        return 1.0
    scale = state.pair_damping_scale
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Invalid interface damping scale")
    return float(scale)


def _reduced_mass(state, ma, mb):
    inverse = _inverse_mass(state.geom_a, ma) + _inverse_mass(state.geom_b, mb)
    return 1/inverse if inverse > 0 else None


def _inverse_mass(geom, mass):
    return 0. if geom.is_static else 1/mass


def _stage_event_kinematics(state):
    """Resolve per event impact and slide kinematics."""
    _merge_events(state)
    state.roughness = math.hypot(state.mat_a.surface_roughness_m,
                                 state.mat_b.surface_roughness_m)
    state.pore = max(state.mat_a.porosity_fibrous, state.mat_b.porosity_fibrous)
    _radiative_geometry(state)
    state.points_a = [_point_a(state, ev) for ev in state.events]
    state.points_b = [ev.point_b for ev in state.events]
    state.banks = []


def _merge_events(state):
    for state.ev in state.raw_events:
        _validate_event(state.ev)
        if state.ev.measured_load is not None or not _merge_event(state):
            state.events.append(state.ev)


def _validate_event(event):
    _validate_time(event.time_s)
    _validate_energy(event.energy_j)
    if not math.isfinite(event.v_impact_m_s):
        raise ValueError("Invalid sampled impact speed")


def _validate_time(time_s):
    if not math.isfinite(time_s) or time_s < 0:
        raise ValueError("Invalid strike time")


def _validate_energy(energy):
    if energy is None or (math.isfinite(energy) and energy >= 0):
        return
    raise ValueError("Invalid impact energy")


def _merge_event(state):
    sample = int(math.floor(state.ev.time_s * 48000.0))
    for index, previous in enumerate(state.events):
        if _same_event(previous, state.ev, sample):
            _coalesce(state, index, previous)
            return True
    return False


def _same_event(previous, current, sample):
    return (int(math.floor(previous.time_s * 48000.0)) == sample
            and abs(previous.time_s-current.time_s) <= 1.0e-6
            and previous.point_a == current.point_a
            and previous.point_b == current.point_b
            and previous.a_on_support == current.a_on_support
            and previous.contact_kd == current.contact_kd
            and previous.measured_load == current.measured_load
            and previous.load_intervals == current.load_intervals)


def _coalesce(state, index, previous):
    energy = _event_energy(state, previous) + _event_energy(state, state.ev)
    speed = _coalesced_speed(state, previous, energy)
    state.events[index] = replace(previous, energy_j=energy,
                                  v_impact_m_s=speed)


def _event_energy(state, event):
    if event.energy_j is not None:
        return event.energy_j
    return 0.5*state.reduced_mass*event.v_impact_m_s**2


def _coalesced_speed(state, previous, energy):
    if state.reduced_mass and energy > 0.0:
        return math.sqrt(2.0*energy/state.reduced_mass)
    return max(previous.v_impact_m_s, state.ev.v_impact_m_s)


def _radiative_geometry(state):
    state.dipole_radii = [_dipole_radius(g)
                          for g in (state.geom_a, state.geom_b)]
    state.transit = _acoustic_transit(state)
    state.rail_punch = _rail_punch(state)
    if state.rail_punch:
        # The supported slab's velocity field is already represented by its
        # bending and bench modes. Only the free punch has rigid dipole motion.
        state.transit = state.geom_a.dims_m[1]/C_AIR


def _dipole_radius(geom):
    if geom.contact_model == "block":
        return (3*np.prod(geom.dims_m)/(4*PI))**(1/3)
    return geom.radius_m


def _acoustic_transit(state):
    radii = [radius for radius, geom in zip(
        state.dipole_radii, (state.geom_a, state.geom_b))
        if not geom.is_static]
    return 2*max(radii, default=0.)/C_AIR


def _rail_punch(state):
    return (state.resolved
            and state.geom_b.support_boundary == "rail_supported"
            and state.geom_b.contact_model == "plate"
            and state.geom_a.contact_model == "cylinder")


def _point_a(state, event):
    if event.point_a is not None:
        return event.point_a
    if is_shell_contact_model(state.geom_a.contact_model):
        return state.geom_a.radius_m, 0., state.geom_a.dims_m[1]
    return 0., 0., 0.


def _stage_modal_banks(state):
    """Build both mode banks, then fold the bench they share."""
    pair_radius = (state.pair_contact_radius_m
                   or _contact_radius(state.geom_a, state.geom_b))
    endpoints = (
        (state.mat_a, state.geom_a, state.points_a, (state.geom_b, state.mat_b)),
        (state.mat_b, state.geom_b, state.points_b, (state.geom_a, state.mat_a)),
    )
    for mat, geom, points, load in endpoints:
        strike_radii = _strike_radii(state, geom)
        bank = _compile_bank(state, mat, geom, points, load, pair_radius,
                             strike_radii)
        state.banks.append(_seated_bank(
            state, mat, geom, points, load, pair_radius, bank))


def _strike_radii(state, geom):
    if geom.contact_model == "box":
        from .events import panel_radii

        return panel_radii(state)
    if not (state.rail_punch and geom is state.geom_b and state.events):
        return None
    return _held_strike_radii(state)


def _held_strike_radii(state):
    held = [_held(event) for event in state.events]
    if not any(held):
        return None
    pair_r = (state.pair_contact_radius_m
              or _contact_radius(state.geom_a, state.geom_b))
    inverse = ((1-state.mat_a.poisson**2)/state.mat_a.contact_modulus_pa
               + (1-state.mat_b.poisson**2)
               / state.mat_b.contact_modulus_perp_pa)
    kh = 4*math.sqrt(pair_r)/(3*inverse)
    radii = np.full(len(state.events), state.geom_a.dims_m[0], dtype=float)
    for index in np.flatnonzero(held):
        radii[index] *= _engaged_fraction(state, index, kh)
    return radii


def _held(event):
    return any(start <= 0 < start+duration and force > 0
               for start, duration, force, _ in event.load_intervals)


def _engaged_fraction(state, index, kh):
    event = state.events[index]
    work = event.energy_j
    if work is None:
        work = .5*state.reduced_mass*event.v_impact_m_s**2
    depth = (2.5*max(work, 0.)/kh)**.4
    return math.sqrt(depth/(depth+state.roughness))


def _compile_bank(state, mat, geom, points, load, radius, strike_radii):
    return compile_body_resonator(
        mat, geom, state.support_table, points, contact_load=load,
        resolved_contact=state.resolved, strike_radii=strike_radii,
        structural_damping_scale=state.damping_scale,
        contact_radius_m=radius,
    )


def _seated_bank(state, mat, geom, points, load, radius, bank):
    if not _may_seat(state, geom):
        return bank
    seated = np.array([ev.a_on_support for ev in state.events], dtype=bool)
    if not np.any(seated):
        return bank
    resting = _compile_bank(
        state, mat, replace(geom, support_boundary="table_resting"),
        points, load, radius, None)
    return _choose_seated(bank, resting, seated)


def _may_seat(state, geom):
    return (not state.banks and state.support_table
            and geom.contact_model == "block"
            and geom.support_boundary == "free")


def _choose_seated(bank, resting, seated):
    if np.all(seated):
        return resting
    # Keep ringing states for both boundaries across lift-off.
    # Each row excites only the bank supported at that instant.
    return ModalBank(
        np.r_[bank.frequency_hz, resting.frequency_hz],
        np.r_[bank.rt60_s, resting.rt60_s],
        np.r_[bank.mass_kg, resting.mass_kg],
        np.r_[bank.radiation_gain, resting.radiation_gain],
        np.column_stack((bank.per_event_pickup_gains*(~seated[:, None]),
                         resting.per_event_pickup_gains*seated[:, None])),
        bank.labels + resting.labels,
        np.r_[bank.loss_eta, resting.loss_eta],
        radiation_resistance=(
            None if bank.radiation_resistance is None
            or resting.radiation_resistance is None else
            np.r_[bank.radiation_resistance, resting.radiation_resistance]),
        radiation_source=combine_radiation_sources(
            bank.radiation_source, resting.radiation_source))



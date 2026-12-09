"""Impact plan stages: contact fields and mode banks."""
from __future__ import annotations
import math
import numpy as np
from ...core.constants import C_AIR, PI
from ...core.shapes import SHELLS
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
    reduced_modulus,
)
from ..modal.plate import (
    _lid_modal_mass,
    _participating_mass,
    _plate_area_mean,
    _plate_f,
    _plate_is_clamped,
    _plate_phi,
    _plate_scale,
    _sealed_lid_modes,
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
    if state.pair_damping_scale is not None:
        if not math.isfinite(state.pair_damping_scale) or state.pair_damping_scale <= 0.0:
            raise ValueError("Invalid interface damping scale")
    state.damping_scale = 1.0 if state.pair_damping_scale is None else float(state.pair_damping_scale)
    state.resolved = state.pair_contact_radius_m is not None or state.resolved_geometry
    state.contacts = []
    state.raw_events = [ev for ev in state.events if ev.energy_j != 0]
    state.ma = _participating_mass(state.mat_a, state.geom_a, state.geom_b)
    state.mb = _participating_mass(state.mat_b, state.geom_b, state.geom_a)
    inv_mass = (0. if state.geom_a.is_static else 1/state.ma) + (0. if state.geom_b.is_static else 1/state.mb)
    if inv_mass <= 0 and state.raw_events:
        raise ValueError("Two fixed bodies have no impact degree of freedom")
    state.reduced_mass = 1/inv_mass if inv_mass else None
    state.events = []


def _stage_event_kinematics(state):
    """Resolve per event impact and slide kinematics."""
    for state.ev in state.raw_events:
        if not math.isfinite(state.ev.time_s) or state.ev.time_s < 0:
            raise ValueError("Invalid strike time")
        if state.ev.energy_j is not None and (not math.isfinite(state.ev.energy_j) or state.ev.energy_j < 0):
            raise ValueError("Invalid impact energy")
        if not math.isfinite(state.ev.v_impact_m_s):
            raise ValueError("Invalid sampled impact speed")
        merged = False
        ev_sample = int(math.floor(state.ev.time_s * 48000.0))
        for k_prev, prev in enumerate(state.events):
            if (int(math.floor(prev.time_s * 48000.0)) == ev_sample
                    and abs(state.ev.time_s - prev.time_s) <= 1.0e-6
                    and prev.point_a == state.ev.point_a and prev.point_b == state.ev.point_b
                    and prev.a_on_support == state.ev.a_on_support and prev.contact_kd == state.ev.contact_kd
                    and prev.measured_load == state.ev.measured_load and prev.load_intervals == state.ev.load_intervals):
                e_prev = prev.energy_j if prev.energy_j is not None else 0.5 * state.reduced_mass * prev.v_impact_m_s**2
                e_curr = state.ev.energy_j if state.ev.energy_j is not None else 0.5 * state.reduced_mass * state.ev.v_impact_m_s**2
                e_tot = e_prev + e_curr
                v_tot = math.sqrt(2.0 * e_tot / state.reduced_mass) if (state.reduced_mass and e_tot > 0.0) else max(prev.v_impact_m_s, state.ev.v_impact_m_s)
                state.events[k_prev] = replace(prev, energy_j=e_tot, v_impact_m_s=v_tot)
                merged = True
                break
        if not merged:
            state.events.append(state.ev)
    state.roughness = math.hypot(state.mat_a.surface_roughness_m, state.mat_b.surface_roughness_m)
    state.pore = max(state.mat_a.porosity_fibrous, state.mat_b.porosity_fibrous)
    state.dipole_radii = [(3*np.prod(g.dims_m)/(4*PI))**(1/3) if g.shape == "solid_block"
                    else g.radius_m for g in (state.geom_a, state.geom_b)]
    state.transit = 2*max((r for r, g in zip(state.dipole_radii, (state.geom_a, state.geom_b)) if not g.is_static),default=0.)/C_AIR
    state.rail_punch = (state.resolved and state.geom_b.support_boundary == "rail_supported"
                  and state.geom_b.shape in {"flat_plate", "flat_table"}
                  and state.geom_a.shape == "solid_cylinder")
    if state.rail_punch:
        # The supported slab's velocity field is already represented by its
        # bending and bench modes. Only the free punch has rigid dipole motion.
        state.transit = state.geom_a.dims_m[1]/C_AIR
    default_point_a = (state.geom_a.radius_m, 0., state.geom_a.dims_m[1]) if state.geom_a.shape in SHELLS else (0., 0., 0.)
    state.points_a = [ev.point_a if ev.point_a is not None else default_point_a for ev in state.events]
    state.points_b = [ev.point_b for ev in state.events]
    state.banks = []


def _stage_modal_banks(state):
    """Build the mode banks and the table dedupe."""
    for state.mat, geom, points, load in (
        (state.mat_a, state.geom_a, state.points_a, (state.geom_b, state.mat_b)), (state.mat_b, state.geom_b, state.points_b, (state.geom_a, state.mat_a))
    ):
        strike_radii = None
        if state.rail_punch and geom is state.geom_b and state.events:
            held = [any(start <= 0 < start + duration and force > 0
                        for start, duration, force, _ in ev.load_intervals) for ev in state.events]
            if any(held):
                pair_r = state.pair_contact_radius_m or _contact_radius(state.geom_a, state.geom_b)
                inverse = ((1-state.mat_a.poisson**2)/state.mat_a.contact_modulus_pa
                           +(1-state.mat_b.poisson**2)/state.mat_b.contact_modulus_perp_pa)
                kh = 4*math.sqrt(pair_r)/(3*inverse)
                strike_radii = np.full(len(state.events), state.geom_a.dims_m[0], dtype=float)
                for state.i in np.flatnonzero(held):
                    state.ev = state.events[state.i]
                    w_ev = state.ev.energy_j if state.ev.energy_j is not None else .5*state.reduced_mass*state.ev.v_impact_m_s**2
                    depth_ev = (2.5*max(w_ev, 0.)/kh)**.4
                    strike_radii[state.i] *= math.sqrt(depth_ev/(depth_ev+state.roughness))
        state.bank = compile_body_resonator(state.mat, geom, state.support_table, points, contact_load=load,
                                      resolved_contact=state.resolved, strike_radii=strike_radii,
                                      structural_damping_scale=state.damping_scale)
        if state.resolved and geom.shape == "closed_hollow_box":
            # Both coupled lid-cavity modes and higher symmetric/frame modes radiate via volume velocity.
            ports = ("plate_11", "cavity", "frame")
            if not _plate_is_clamped(geom):
                ports += ("plate_31", "plate_13")
            radiating = np.isin(state.bank.labels, ports)
            state.bank = replace(
                state.bank,
                radiation_gain=np.where(
                    radiating, 0j, state.bank.radiation_gain
                ),
            )
        if not state.banks and state.support_table and geom.shape == "solid_block" and geom.support_boundary == "free":
            seated = np.array([ev.a_on_support for ev in state.events], dtype=bool)
            if np.any(seated):
                resting = compile_body_resonator(state.mat, replace(geom, support_boundary="table_resting"),
                                                 state.support_table, points, contact_load=load,
                                                 resolved_contact=state.resolved,
                                                 structural_damping_scale=state.damping_scale)
                if np.all(seated):
                    state.bank = resting
                else:
                    # Keep ringing states for both boundaries across lift-off.
                    # Each row excites only the bank supported at that instant.
                    state.bank = ModalBank(
                        np.r_[state.bank.frequency_hz, resting.frequency_hz],
                        np.r_[state.bank.rt60_s, resting.rt60_s],
                        np.r_[state.bank.mass_kg, resting.mass_kg],
                        np.r_[state.bank.radiation_gain,
                              resting.radiation_gain],
                        np.column_stack(
                            (state.bank.per_event_pickup_gains
                             * (~seated[:, None]),
                             resting.per_event_pickup_gains
                             * seated[:, None])),
                        state.bank.labels + resting.labels,
                        np.r_[state.bank.loss_eta, resting.loss_eta])
        state.banks.append(state.bank)
    a_table = np.asarray(state.banks[0].labels) == "table"
    b_table = np.asarray(state.banks[1].labels) == "table"
    if a_table.any() and b_table.any() and np.sum(a_table) == np.sum(b_table):
        p_a = state.banks[0].per_event_pickup_gains.copy()
        p_b = state.banks[1].per_event_pickup_gains.copy()
        g_a = state.banks[0].radiation_magnitude[a_table]
        g_b = state.banks[1].radiation_magnitude[b_table]
        m_a = state.banks[0].mass_kg[a_table]
        m_b = state.banks[1].mass_kg[b_table]
        for state.i in range(len(state.events)):
            pa_i = p_a[state.i, a_table]
            pb_i = p_b[state.i, b_table]
            # Only combine when BOTH bodies are actually seated on the shared table on event i;
            # single-body table drives remain untouched on their own bank (strictly causal across lift-off!).
            if np.any(pa_i != 0.0) and np.any(pb_i != 0.0):
                ra = pa_i * g_a / m_a
                rb = pb_i * g_b / m_b
                rtot = np.hypot(ra, rb)
                p_a[state.i, a_table] = np.where(g_a > 0.0, 0.5 * rtot * m_a / np.maximum(g_a, 1.0e-30), 0.0)
                p_b[state.i, b_table] = np.where(g_b > 0.0, 0.5 * rtot * m_b / np.maximum(g_b, 1.0e-30), 0.0)
        state.banks[0] = replace(state.banks[0], per_event_pickup_gains=p_a)
        state.banks[1] = replace(state.banks[1], per_event_pickup_gains=p_b)

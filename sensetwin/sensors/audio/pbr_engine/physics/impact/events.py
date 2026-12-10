"""Impact plan stages: event contact and radiation fields."""
from __future__ import annotations
import math
import numpy as np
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
    _participating_mass,
    _plate_is_clamped,
    _wood_axes,
)
from ..modal.shell import _shear_patch

from .fields import CompiledContact, CompiledImpactPlan
from .fields import (
    ImpactEvent,
    _surface_compliance,
    _volume_radiators,
    _displaced_volume_per_kg,
    _dipole_cross_integral,
)

def _stage_event_banks(state):
    """Populate per event contact and radiation fields."""
    state.ev_kin = []
    # The passivity bounds below scale the excitation the plan will render.
    # They say nothing about how a body's surface yields to a force, so the
    # contact law keeps the drives exactly as each body stated them.
    state.contact_drives = tuple(
        bank.per_event_pickup_gains.copy()
        if bank.mass_normalized_drives else None
        for bank in state.banks)
    for state.ev in state.events:
        m_e = state.reduced_mass
        v_e = state.ev.v_impact_m_s
        if state.ev.energy_j is not None and m_e:
            state.work_speed = math.sqrt(2.0 * state.ev.energy_j / m_e)
            if v_e < state.work_speed:
                v_e = state.work_speed
            else:
                m_e = 2.0 * state.ev.energy_j / (v_e ** 2) if v_e > 0.0 else m_e
        e_in = state.ev.energy_j if state.ev.energy_j is not None else (0.5 * m_e * v_e * v_e if m_e else 0.0)
        imp_e = math.sqrt(2.0 * m_e * e_in) if (m_e and e_in > 0.0) else 0.0
        state.ev_kin.append((m_e, v_e, e_in, imp_e))
    def bound_pickups():
        p0 = state.banks[0].per_event_pickup_gains.copy()
        p1 = state.banks[1].per_event_pickup_gains.copy()
        m0 = state.banks[0].mass_kg
        m1 = state.banks[1].mass_kg
        for i in range(len(state.events)):
            m_e = state.ev_kin[i][0] or state.reduced_mass
            y_budget = 1.0 / (4.0 * m_e)
            y_a = float(np.sum(p0[i] ** 2 / m0)) if len(m0) else 0.0
            y_b = float(np.sum(p1[i] ** 2 / m1)) if len(m1) else 0.0
            y_tot = y_a + y_b
            if y_tot > y_budget * (1.0 + 1.0e-12):
                sc = math.sqrt(y_budget / y_tot)
                p0[i] *= sc
                p1[i] *= sc
        # Impulse-weighted coherent cluster energy bound within the same audio sample:
        # even under full elastic rebound (impulse <= 2*I_j), total modal kinetic energy
        # 2 * sum_k (sum_{j in grp} I_j * phi_{j,k})^2 / M_k never exceeds sum_{j in grp} E_j!
        visited = set()
        for i in range(len(state.events)):
            if i in visited:
                continue
            s_i = int(math.floor(state.events[i].time_s * 48000.0))
            grp = [
                j for j in range(len(state.events))
                if int(math.floor(state.events[j].time_s * 48000.0)) == s_i and abs(state.events[j].time_s - state.events[i].time_s) <= 1.0e-6
            ]
            visited.update(grp)
            if len(grp) > 1:
                imps = np.array([state.ev_kin[j][3] for j in grp], dtype=float)
                e_in_tot = sum(state.ev_kin[j][2] for j in grp)
                if e_in_tot > 0.0:
                    g0_w = (imps[:, None] * p0[grp]).sum(axis=0) if len(m0) else np.zeros(0)
                    g1_w = (imps[:, None] * p1[grp]).sum(axis=0) if len(m1) else np.zeros(0)
                    e_mod_max = 2.0 * (
                        (float(np.sum(g0_w ** 2 / m0)) if len(m0) else 0.0)
                        + (float(np.sum(g1_w ** 2 / m1)) if len(m1) else 0.0)
                    )
                    if e_mod_max > e_in_tot * (1.0 + 1.0e-12):
                        sc_c = math.sqrt(e_in_tot / e_mod_max)
                        for j in grp:
                            p0[j] *= sc_c
                            p1[j] *= sc_c
        state.banks[0] = replace(state.banks[0], per_event_pickup_gains=p0)
        state.banks[1] = replace(state.banks[1], per_event_pickup_gains=p1)
    state.bound_pickups = bound_pickups
    if state.events and not state.rail_punch:
        state.bound_pickups()
    state.u_a, state.u_b = (0. if g.support_boundary in {"edge_clamped", "fixed_static"}
                else _displaced_volume_per_kg(g, mat) for g, mat in ((state.geom_a, state.mat_a), (state.geom_b, state.mat_b)))

"""Contact evidence branch: rigid contact finalize."""
from __future__ import annotations

import math
import numpy as np

from ..context import SceneFinished
from ..regex import SR
from ..contact_meter import _partition_contact_meter, _release_contact_work
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent


def _stage_rigid_finalize(ctx):
    """Finish the rigid contact observation."""
    for ctx.i in np.flatnonzero(ctx.ee_d > 1.0e-8):
        ctx.ti = float(ctx.t_d[ctx.i])
        if 0.0 <= ctx.ti < ctx.duration_s and not any(abs(e.time_s - ctx.ti) < 0.03 for e in ctx.events):
            ctx.events.append(DiscreteStrikeEvent(time_s=ctx.ti, energy_j=float(ctx.ee_d[ctx.i]), event_role="primary"))
    if ctx.has_guide_rails and ctx.slide_sub in {"planar", "spatula", "stylus"}:
        if ctx.slide_sub == "planar":
            ctx.s_mat = ctx.table_material or "wood_medium"
        last_clank = -1.0
        for ctx.k in range(1, len(ctx.t_c)):
            ctx.tk = float(ctx.t_c[ctx.k])
            if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s or not ctx.active_s[ctx.k] or ctx.bridged[ctx.k]:
                continue
            dvx = float(ctx.vx[ctx.k] - ctx.vx[ctx.k - 1])
            dvy = float(ctx.vy[ctx.k] - ctx.vy[ctx.k - 1])
            # Project velocity change perpendicular to travel direction so pure axial rail acceleration does not clank.
            spd_prev = math.hypot(float(ctx.vx[ctx.k - 1]), float(ctx.vy[ctx.k - 1]))
            if spd_prev > 1.0e-4:
                ux, uy = float(ctx.vx[ctx.k - 1]) / spd_prev, float(ctx.vy[ctx.k - 1]) / spd_prev
                dv_lat = abs(-uy * dvx + ux * dvy)
            else:
                dv_lat = 0.0
            d_ang = abs(float(ctx.ang_w[ctx.k] - ctx.ang_w[ctx.k - 1]))
            if (dv_lat > 0.024 or (dv_lat > 0.014 and d_ang > 0.35)) and (ctx.tk - last_clank) > 0.28:
                e_rail = 0.5 * ctx.mass_kg * dv_lat**2
                ctx.events.append(
                    DiscreteStrikeEvent(
                        time_s=ctx.tk,
                        energy_j=e_rail,
                        v_impact_m_s=dv_lat,
                        event_role="rail_clank",
                    )
                )
                last_clank = ctx.tk
    has_slide_pw = bool(np.any(ctx.pw_d[(ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)] > 1.0e-8))
    if not np.any(ctx.active_s) and not ctx.events and not has_slide_pw:
        raise SceneFinished(ctx.observation(mechanism_kind="planar_guided_slide", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    ctx.load_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, ctx.deb_load * ctx.active_s, ctx.n_samples), 0.016)
    ctx.slip_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, ctx.eff_slip * ctx.active_s, ctx.n_samples), 0.016)
    direction = _causal_hold_to_48k(ctx.t_c, ctx.signed_direction, ctx.n_samples)
    ctx.slip_48k *= direction
    ctx.trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, ctx.trav_v * ctx.active_s, ctx.n_samples), 0.016)
    ctx.ang_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, ctx.ang_w * ctx.active_s, ctx.n_samples), 0.016) if ctx.spin_contact else np.zeros(0, dtype=np.float64)
    act_s_48k = _causal_hold_to_48k(ctx.t_c, ctx.active_s.astype(np.float64), ctx.n_samples) > 0.5
    ctx.load_48k[~act_s_48k] = 0.0
    ctx.slip_48k[~act_s_48k] = 0.0
    ctx.trav_48k[~act_s_48k] = 0.0
    if len(ctx.ang_48k):
        ctx.ang_48k[~act_s_48k] = 0.0
    if ctx.gap_arr is not None:
        lifted_48k = _causal_hold_to_48k(ctx.t_c, ((ctx.gap_arr > 0.0020) & (ctx.load <= 0.25)).astype(np.float64), ctx.n_samples) > 0.5
        ctx.load_48k[lifted_48k] = 0.0
        ctx.slip_48k[lifted_48k] = 0.0
        ctx.trav_48k[lifted_48k] = 0.0
        if len(ctx.ang_48k):
            ctx.ang_48k[lifted_48k] = 0.0
    seam_state_48k = np.zeros(ctx.n_samples, dtype=np.int8)
    if ctx.slide_sub == "seam_cross":
        if ctx.seam_side_c is not None:
            seam_state_48k = np.rint(
                _causal_hold_to_48k(ctx.t_c, ctx.seam_side_c.astype(np.float64), ctx.n_samples)
            ).astype(np.int8)
        else:
            seam_ev = next((e for e in ctx.events if e.event_role == "seam_tick"), None)
            if seam_ev is not None:
                k_sm = min(ctx.n_samples, max(0, int(math.ceil(seam_ev.time_s * SR))))
                seam_state_48k[k_sm:] = 1
    slide_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples) if ctx.has_pw_meter else np.zeros(0, dtype=np.float64)
    if (ctx.has_pw_meter and ctx.slide_sub in {"planar", "wood_spin"} and not ctx.has_guide_rails
            and ctx.gap_arr is not None and ctx.desc.get("sliding_work_proxy")):
        slide_pw_48k = _release_contact_work(slide_pw_48k, act_s_48k, .220)
    if ctx.has_pw_meter and (ctx.has_guide_rails or ctx.is_ridged or ctx.is_seam):
        # Independent driver impacts have their own energy meter.
        # Reconstructed lateral, ridge and seam impacts share the slide meter.
        separate = [e for e in ctx.events if e.event_role == "primary"]
        ctx.requests = [e for e in ctx.events if e.event_role != "primary"]
        slide_pw_48k, funded = _partition_contact_meter(slide_pw_48k, ctx.requests, .016)
        ctx.events = sorted(separate+funded, key=lambda e: e.time_s)
    raise SceneFinished(ctx.observation(
        mechanism_kind="planar_guided_slide",
        slide_submode=ctx.slide_sub,
        specimen_dims_m=ctx.specimen_dims,
        support_dims_m=ctx.support_dims,
        table_dims_m=ctx.table_dims,
        contact_kd=ctx.contact_kd,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=ctx.p_mat,
        secondary_material=ctx.s_mat,
        mass_kg=ctx.mass_kg,
        support_length_m=ctx.support_length_m,
        contact_mu=ctx.contact_mu,
        load_n_48k=ctx.load_48k,
        slip_speed_48k=ctx.slip_48k,
        travel_speed_48k=ctx.trav_48k,
        angular_speed_48k=ctx.ang_48k,
        power_w_48k=slide_pw_48k,
        initial_contact_load_n=float(ctx.load[0]) if ctx.t_c[0] == 0 and ctx.load[0] > 0 else None,
        seam_state_48k=seam_state_48k,
        seam_fraction_48k=(_causal_hold_to_48k(ctx.t_c, ctx.fraction, ctx.n_samples)
                           if ctx.is_seam and ctx.fraction is not None else np.empty(0)),
        rail_load_n_48k=_causal_hold_to_48k(ctx.t_c, ctx.rail_load, ctx.n_samples)
            if ctx.has_guide_rails else np.empty(0),
        events=ctx.events,
        provenance_note=f"gap_debounced_slide_{ctx.slide_sub}",
    ))


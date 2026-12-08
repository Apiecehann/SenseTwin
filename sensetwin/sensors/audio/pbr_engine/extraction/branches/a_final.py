"""Contact evidence branch: rigid contact finalize."""
from __future__ import annotations

import math

import numpy as np

from ...core.observation import DiscreteStrikeEvent
from ..contact_meter import _partition_contact_meter, _release_contact_work
from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ..regex import SR


def _primary_events(ctx):
    """Metered driver strikes not already covered by an event."""
    for ctx.i in np.flatnonzero(ctx.ee_d > 1.0e-8):
        ctx.ti = float(ctx.t_d[ctx.i])
        if not (0.0 <= ctx.ti < ctx.duration_s):
            continue
        if any(abs(e.time_s - ctx.ti) < 0.03 for e in ctx.events):
            continue
        ctx.events.append(
            DiscreteStrikeEvent(
                time_s=ctx.ti,
                energy_j=float(ctx.ee_d[ctx.i]),
                event_role="primary",
            )
        )


def _lateral_change(ctx, k):
    """Transverse velocity change, excluding pure axial acceleration."""
    dvx = float(ctx.vx[k] - ctx.vx[k - 1])
    dvy = float(ctx.vy[k] - ctx.vy[k - 1])
    previous = math.hypot(float(ctx.vx[k - 1]), float(ctx.vy[k - 1]))
    if previous <= 1.0e-4:
        return 0.0
    ux = float(ctx.vx[k - 1]) / previous
    uy = float(ctx.vy[k - 1]) / previous
    return abs(-uy * dvx + ux * dvy)


def _rail_clanks(ctx):
    """Lateral rail acceleration that exceeds the clank threshold."""
    if not ctx.has_guide_rails:
        return
    if ctx.slide_sub not in {"planar", "spatula", "stylus"}:
        return
    if ctx.slide_sub == "planar":
        ctx.s_mat = ctx.table_material or "wood_medium"
    last_clank = -1.0
    for ctx.k in range(1, len(ctx.t_c)):
        ctx.tk = float(ctx.t_c[ctx.k])
        if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
            continue
        if not ctx.active_s[ctx.k] or ctx.bridged[ctx.k]:
            continue
        dv_lat = _lateral_change(ctx, ctx.k)
        d_ang = abs(float(ctx.ang_w[ctx.k] - ctx.ang_w[ctx.k - 1]))
        loud = dv_lat > 0.024
        sharp = dv_lat > 0.014 and d_ang > 0.35
        if not (loud or sharp) or (ctx.tk - last_clank) <= 0.28:
            continue
        energy = 0.5 * ctx.mass_kg * dv_lat ** 2
        ctx.events.append(
            DiscreteStrikeEvent(
                time_s=ctx.tk,
                energy_j=energy,
                v_impact_m_s=dv_lat,
                event_role="rail_clank",
            )
        )
        last_clank = ctx.tk


def _held_lp(ctx, values, tau=0.016):
    """Zero-order hold onto the audio clock, then one-pole smoothing."""
    held = _causal_hold_to_48k(ctx.t_c, values, ctx.n_samples)
    return _causal_one_pole_lp(held, tau)


def _zero_channels(ctx, mask):
    ctx.load_48k[mask] = 0.0
    ctx.slip_48k[mask] = 0.0
    ctx.trav_48k[mask] = 0.0
    if len(ctx.ang_48k):
        ctx.ang_48k[mask] = 0.0


def _slide_envelopes(ctx):
    """Audio-rate load, slip, travel and angular envelopes."""
    ctx.load_48k = _held_lp(ctx, ctx.deb_load * ctx.active_s)
    ctx.slip_48k = _held_lp(ctx, ctx.eff_slip * ctx.active_s)
    direction = _causal_hold_to_48k(
        ctx.t_c,
        ctx.signed_direction,
        ctx.n_samples,
    )
    ctx.slip_48k *= direction
    ctx.trav_48k = _held_lp(ctx, ctx.trav_v * ctx.active_s)
    if ctx.spin_contact:
        ctx.ang_48k = _held_lp(ctx, ctx.ang_w * ctx.active_s)
    else:
        ctx.ang_48k = np.zeros(0, dtype=np.float64)
    active = ctx.active_s.astype(np.float64)
    act_s_48k = _causal_hold_to_48k(ctx.t_c, active, ctx.n_samples) > 0.5
    _zero_channels(ctx, ~act_s_48k)
    if ctx.gap_arr is not None:
        lifted = (ctx.gap_arr > 0.0020) & (ctx.load <= 0.25)
        lifted_48k = _causal_hold_to_48k(
            ctx.t_c,
            lifted.astype(np.float64),
            ctx.n_samples,
        ) > 0.5
        _zero_channels(ctx, lifted_48k)
    return act_s_48k


def _seam_state(ctx):
    """Per-sample seam side, or a step at the recorded tick."""
    state = np.zeros(ctx.n_samples, dtype=np.int8)
    if ctx.slide_sub != "seam_cross":
        return state
    if ctx.seam_side_c is not None:
        sides = ctx.seam_side_c.astype(np.float64)
        held = _causal_hold_to_48k(ctx.t_c, sides, ctx.n_samples)
        return np.rint(held).astype(np.int8)
    seam_ev = next((e for e in ctx.events if e.event_role == "seam_tick"), None)
    if seam_ev is not None:
        k_sm = min(ctx.n_samples, max(0, int(math.ceil(seam_ev.time_s * SR))))
        state[k_sm:] = 1
    return state


def _slide_power(ctx, act_s_48k):
    """Metered slide work, optionally released from contact and partitioned."""
    if ctx.has_pw_meter:
        slide_pw = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    else:
        slide_pw = np.zeros(0, dtype=np.float64)
    rebuilt = {"planar", "wood_spin"}
    if ctx.has_pw_meter and ctx.slide_sub in rebuilt:
        proxy = ctx.desc.get("sliding_work_proxy")
        if not ctx.has_guide_rails and ctx.gap_arr is not None and proxy:
            slide_pw = _release_contact_work(slide_pw, act_s_48k, 0.220)
    shared = ctx.has_guide_rails or ctx.is_ridged or ctx.is_seam
    if ctx.has_pw_meter and shared:
        # Independent driver impacts have their own energy meter.
        separate = [e for e in ctx.events if e.event_role == "primary"]
        ctx.requests = [e for e in ctx.events if e.event_role != "primary"]
        slide_pw, funded = _partition_contact_meter(
            slide_pw,
            ctx.requests,
            0.016,
        )
        ctx.events = sorted(separate + funded, key=lambda e: e.time_s)
    return slide_pw


def _slide_observation(ctx, seam_state, slide_pw):
    """Assemble the planar guided slide observation."""
    seam_fraction = np.empty(0)
    if ctx.is_seam and ctx.fraction is not None:
        seam_fraction = _causal_hold_to_48k(
            ctx.t_c,
            ctx.fraction,
            ctx.n_samples,
        )
    rail_load = np.empty(0)
    if ctx.has_guide_rails:
        rail_load = _causal_hold_to_48k(ctx.t_c, ctx.rail_load, ctx.n_samples)
    initial_load = None
    if ctx.t_c[0] == 0 and ctx.load[0] > 0:
        initial_load = float(ctx.load[0])
    return ctx.observation(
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
        power_w_48k=slide_pw,
        initial_contact_load_n=initial_load,
        seam_state_48k=seam_state,
        seam_fraction_48k=seam_fraction,
        rail_load_n_48k=rail_load,
        events=ctx.events,
        provenance_note=f"gap_debounced_slide_{ctx.slide_sub}",
    )


def _stage_rigid_finalize(ctx):
    """Finish the rigid contact observation."""
    _primary_events(ctx)
    _rail_clanks(ctx)
    in_window = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    has_slide_pw = bool(np.any(ctx.pw_d[in_window] > 1.0e-8))
    if not np.any(ctx.active_s) and not ctx.events and not has_slide_pw:
        obs = ctx.observation(
            mechanism_kind="planar_guided_slide",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            verified_non_contact=True,
        )
        raise SceneFinished(obs)
    act_s_48k = _slide_envelopes(ctx)
    seam_state = _seam_state(ctx)
    slide_pw = _slide_power(ctx, act_s_48k)
    raise SceneFinished(_slide_observation(ctx, seam_state, slide_pw))

"""Contact evidence branch: curved track, ramp and bowl rolling."""
from __future__ import annotations

import numpy as np

from ..context import SceneFinished
from ..contact_meter import _contact_streams
from ..dsp import _causal_hold_to_48k
from ..setup import _non_contact_observation
from ...core.observation import DiscreteStrikeEvent


def _ball_radius(ctx):
    """Causal ball radius from spec, primitive, dims or rotation."""
    radius = None
    if ctx.spec_radius_m is not None and ctx.spec_radius_m > 0:
        radius = ctx.spec_radius_m
    else:
        specimen = ctx.bodies.get("specimen", {})
        primitive = specimen.get("primitive_radius_m")
        if primitive:
            radius = float(primitive)
        elif ctx.specimen_dims:
            radius = min(ctx.specimen_dims) / 2.0
    if radius is None:
        # Causal fallback: first qualifying rotational observation rather
        # than the clip-wide median.
        hits = np.flatnonzero(ctx.in_win_c & (ctx.ang_w > 2.0))
        radius = 0.030
        if len(hits):
            first = hits[0]
            radius = float(ctx.rot_v[first] / ctx.ang_w[first])
    return float(np.clip(radius, 0.012, 0.080))


def _on_receiver_table(ctx, k, on_ramp, seen):
    """A slow, low ball rolling on the receiver after the ramp."""
    if not seen or on_ramp or not ctx.has_bstate:
        return False
    if abs(float(ctx.vz[k])) >= 0.14:
        return False
    motion = max(float(ctx.rot_v[k]), float(ctx.vxy[k]))
    if motion <= 0.025:
        return False
    return float(ctx.b_state[k, 2]) < 2.2 * ctx.r_ball


def _record_ramp_event(ctx, k, prev_seen, on_ramp, last_ev_t):
    """Reconcile measured and inferred contacts locally in time."""
    ctx.tk = float(ctx.t_c[k])
    if any(0 <= ctx.tk - e.time_s < 0.08 for e in ctx.drv_roll_events):
        return last_ev_t
    if not prev_seen and ctx.load[k] > 0.50 and float(ctx.vz[k - 1]) < -0.02:
        v_n = abs(float(ctx.vz[k - 1]))
        energy = 0.5 * ctx.mass_kg * v_n ** 2
        ctx.events.append(
            DiscreteStrikeEvent(
                time_s=ctx.tk,
                energy_j=energy,
                v_impact_m_s=v_n,
            )
        )
        return ctx.tk
    if not (prev_seen and not on_ramp and ctx.has_bstate):
        return last_ev_t
    if not (ctx.vz[k - 1] < 0 <= ctx.vz[k]):
        return last_ev_t
    # A bouncing ball can leave the receiver within a single frame.
    ctx.dt = ctx.tk - ctx.t_c[k - 1]
    bound = max(-ctx.vz[k - 1], ctx.vz[k])
    clearance = min(ctx.b_state[k - 1, 2], ctx.b_state[k, 2])
    if clearance > ctx.r_ball + ctx.dt * bound:
        return last_ev_t
    if ctx.tk <= last_ev_t:
        return last_ev_t
    speed_n = float(-ctx.vz[k - 1])
    ctx.events.append(
        DiscreteStrikeEvent(
            ctx.tk,
            0.5 * ctx.mass_kg * speed_n ** 2,
            speed_n,
            event_role="landing",
        )
    )
    return ctx.tk


def _ramp_contacts(ctx):
    """Per-frame ramp and receiver contacts, plus reconciled landings."""
    in_contact = np.zeros(len(ctx.t_c), dtype=bool)
    eff_load = np.zeros(len(ctx.t_c), dtype=np.float64)
    eff_roll_v = np.zeros(len(ctx.t_c), dtype=np.float64)
    eff_slip_v = np.zeros(len(ctx.t_c), dtype=np.float64)
    ctx.events = list(ctx.drv_roll_events)
    last_ev_t = -1.0
    seen = False
    for k in range(len(ctx.t_c)):
        ctx.k = k
        ctx.tk = float(ctx.t_c[k])
        if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
            continue
        on_ramp = ctx.load[k] > 0.02
        landing = _on_receiver_table(ctx, k, on_ramp, seen)
        prev_seen = seen
        if on_ramp:
            seen = True
            in_contact[k] = True
            eff_load[k] = float(ctx.load[k])
            eff_roll_v[k] = max(float(ctx.rot_v[k]), float(ctx.trav_v[k]))
            eff_slip_v[k] = float(ctx.slip_v[k])
        elif landing:
            in_contact[k] = True
            eff_load[k] = ctx.mass_kg * 9.81
            eff_roll_v[k] = max(float(ctx.rot_v[k]), float(ctx.vxy[k]))
            eff_slip_v[k] = abs(float(ctx.vxy[k]) - float(ctx.rot_v[k])) * 0.25
        if k >= 1:
            last_ev_t = _record_ramp_event(
                ctx,
                k,
                prev_seen,
                on_ramp,
                last_ev_t,
            )
    return in_contact, eff_load, eff_roll_v, eff_slip_v


def _rolling_envelopes(ctx, in_contact, eff_load, eff_roll_v, eff_slip_v):
    """Audio-rate contact envelopes and metered power."""
    ctx.load_48k, ctx.trav_48k, ctx.slip_48k = _contact_streams(
        ctx.t_c, ctx.n_samples, eff_load, eff_roll_v, eff_slip_v,
        in_contact, 0.005)
    if ctx.has_pw_meter:
        return _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    return np.zeros(0, dtype=np.float64)


def _rolling_observation(ctx, ct_pw_48k):
    """Assemble the curved track roll observation."""
    p_mat = "wood_medium" if "wood" in ctx.ch_mats_flat else "steel"
    sec_mat = ctx.hints.get("receiver") or "rigid_chute"
    return ctx.observation(
        mechanism_kind="curved_track_roll",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=p_mat,
        secondary_material=sec_mat,
        mass_kg=ctx.mass_kg,
        support_length_m=ctx.support_length_m,
        rolling_radius_m=ctx.r_ball,
        contact_kd=ctx.contact_kd,
        contact_mu=ctx.contact_mu,
        load_n_48k=ctx.load_48k,
        travel_speed_48k=ctx.trav_48k,
        slip_speed_48k=ctx.slip_48k,
        power_w_48k=ct_pw_48k,
        events=ctx.events,
        provenance_note=f"contact_evidence_Lsupp_{ctx.support_length_m:.2f}m",
    )


def _stage_rolling_motion(ctx):
    """Resolve planar ramp-target and cylinder rolling motion."""
    if not (ctx.has_curved_usda_ramp and "target" not in ctx.scene_keys):
        return
    ctx.r_ball = _ball_radius(ctx)
    arrays = _ramp_contacts(ctx)
    ctx.nz_c = np.flatnonzero(arrays[0])
    in_window = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    has_ct_pw = bool(np.any(ctx.pw_d[in_window] > 1.0e-8))
    if len(ctx.nz_c) == 0 and not ctx.events and not has_ct_pw:
        raise SceneFinished(_non_contact_observation(
            ctx, "curved_track_roll"))
    ct_pw_48k = _rolling_envelopes(ctx, *arrays)
    raise SceneFinished(_rolling_observation(ctx, ct_pw_48k))

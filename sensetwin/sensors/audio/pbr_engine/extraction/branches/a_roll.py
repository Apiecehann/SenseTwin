"""Contact evidence branch: rolling motion and slide kinematics."""
from __future__ import annotations

import json
import math
import numpy as np

from ..context import SceneFinished
from ..contact_meter import _release_contact_work
from ..debounce import causal_debounce_sliding_load
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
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
    active = in_contact.astype(np.float64)
    act_ct_48k = _causal_hold_to_48k(ctx.t_c, active, ctx.n_samples) > 0.5
    ctx.load_48k = _causal_one_pole_lp(
        _causal_hold_to_48k(ctx.t_c, eff_load, ctx.n_samples),
        0.005,
    )
    ctx.trav_48k = _causal_one_pole_lp(
        _causal_hold_to_48k(ctx.t_c, eff_roll_v, ctx.n_samples),
        0.005,
    )
    ctx.slip_48k = _causal_one_pole_lp(
        _causal_hold_to_48k(ctx.t_c, eff_slip_v, ctx.n_samples),
        0.005,
    )
    ctx.load_48k[~act_ct_48k] = 0.0
    ctx.trav_48k[~act_ct_48k] = 0.0
    ctx.slip_48k[~act_ct_48k] = 0.0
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
        obs = ctx.observation(
            mechanism_kind="curved_track_roll",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            verified_non_contact=True,
        )
        raise SceneFinished(obs)
    ct_pw_48k = _rolling_envelopes(ctx, *arrays)
    raise SceneFinished(_rolling_observation(ctx, ct_pw_48k))


def _stage_slide_kinematics(ctx):
    """Resolve rail-guided slide kinematics and slip speed."""
    if ctx.is_rolling:
        ctx.r_ball = ctx.spec_radius_m if (ctx.spec_radius_m and ctx.spec_radius_m > 0) else 0.035
        roll_spd = np.maximum(ctx.rot_v, np.maximum(ctx.trav_v, ctx.vxy * (ctx.ang_w > 0.5)))
        ctx.deb_load, ctx.bridged = causal_debounce_sliding_load(ctx.t_c, ctx.load, roll_spd, ctx.gap_arr, gap_tol_m=0.0018, liftoff_gap_m=0.0025, hold_tau_s=0.14)
        active_m = ctx.in_win_c & (ctx.deb_load > 0.03) & ((roll_spd > 0.004) | (ctx.slip_v > 0.004))
        loaded_any = ctx.in_win_c & (ctx.deb_load > 0.03)
        ctx.events = list(ctx.drv_roll_events)
        if np.any(loaded_any):
            first_idx = int(np.flatnonzero(loaded_any)[0])
            if (first_idx >= 1 and not ctx.bridged[first_idx] and ctx.has_bstate
                    and float(ctx.vz[first_idx - 1]) < -0.05):
                ctx.t0 = float(ctx.t_c[first_idx])
                if not any(abs(e.time_s - ctx.t0) < 0.05 for e in ctx.drv_roll_events):
                    vn0 = abs(float(ctx.vz[first_idx - 1]))
                    ctx.events.append(DiscreteStrikeEvent(time_s=ctx.t0, energy_j=max(0.5 * ctx.mass_kg * vn0 * vn0, 5e-5), v_impact_m_s=vn0))
        has_roll_pw = bool(np.any(ctx.pw_d[(ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)] > 1.0e-8))
        if not np.any(active_m) and not ctx.events and not has_roll_pw:
            raise SceneFinished(ctx.observation(mechanism_kind="solid_sphere_roll_collide", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))

        # Smooth heavy cylinder normal-load spikes so middle roll stays clean & grounded
        is_metal_roll = ("metal" in ctx.ch_mats_flat) or ("steel" in ctx.ch_mats_flat)
        clean_load = ctx.deb_load
        clean_slip = ctx.slip_v
        ctx.load_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, clean_load * active_m, ctx.n_samples), 0.008)
        ctx.trav_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, roll_spd * active_m, ctx.n_samples), 0.008)
        ctx.slip_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_c, clean_slip * active_m, ctx.n_samples), 0.008)
        active_roll = _causal_hold_to_48k(ctx.t_c, active_m.astype(float), ctx.n_samples) > 0.5
        for stream in (ctx.load_48k, ctx.trav_48k, ctx.slip_48k):
            stream[~active_roll] = 0.0
        rolling_power = np.empty(0)
        ctx.meter = json.loads(str(ctx.drv["events_json"].item())) if "events_json" in ctx.drv.files else {}
        if ctx.has_pw_meter and ctx.meter.get("power_source") != "none" and (
            ctx.meter.get("power_source") is not None or np.any(ctx.pw_d > 0.0)
        ):
            ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
            # A sphere retains a single Hertz patch on the supporting
            # plane. Profiled rollers can exchange contact features.
            sphere = ctx.bodies.get("specimen", {}).get("shape") == "solid_sphere" or ctx.desc.get("geometry", {}).get("radius")
            if sphere and ctx.gap_arr is not None and ctx.desc.get("sliding_work_proxy"):
                rolling_power = _release_contact_work(ctx.raw_pw_48k, active_roll, .14)
            else:
                rolling_power = ctx.raw_pw_48k * active_roll
        p_mat_s = "steel" if is_metal_roll else "wood_medium"
        rolling_fields = {"bowl_curvature_m": ctx.curved_radius}
        spawn = ctx.cfg_doc.get("scene", {}).get("specimen", {}).get("spawn", {})
        if spawn.get("radius") and spawn.get("height"):
            rolling_fields.update(primary_shape="solid_cylinder", primary_dims_m=(ctx.r_ball, spawn["height"], ctx.r_ball),
                                  primary_radius_m=ctx.r_ball)
        target = ctx.cfg_doc.get("scene", {}).get("target", {}).get("spawn", {})
        if target.get("size") and (target.get("mass_props") or {}).get("mass"):
            # The rolling surface and the struck body are independent interfaces.
            ctx.density = ctx.mass_kg / (4.0 * math.pi * (ctx.r_ball ** 3) / 3.0)
            if abs(ctx.density / 2700.0 - 1.0) < 0.15:
                p_mat_s = "aluminum"
            rolling_fields = dict(
                primary_shape="solid_sphere", primary_dims_m=(ctx.r_ball,) * 3,
                secondary_shape="solid_block", secondary_dims_m=tuple(target["size"]),
                target_mass_kg=target["mass_props"]["mass"], separate_slide_surface=True,
                slide_dims_m=ctx.support_dims, slide_surface_material="hardwood",
            )
        raise SceneFinished(ctx.observation(
            **rolling_fields,
            mechanism_kind="solid_sphere_roll_collide",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material=p_mat_s,
            secondary_material="hardwood",
            support_dims_m=ctx.support_dims,
            table_dims_m=ctx.table_dims,
            contact_mu=ctx.contact_mu,
            contact_kd=ctx.contact_kd,
            mass_kg=ctx.mass_kg,
            rolling_radius_m=ctx.r_ball,
            support_length_m=ctx.support_length_m,
            load_n_48k=ctx.load_48k,
            travel_speed_48k=ctx.trav_48k,
            slip_speed_48k=ctx.slip_48k,
            power_w_48k=rolling_power,
            events=ctx.events,
            provenance_note=f"gap_debounced_planar_roll_{p_mat_s}",
        ))

"""Granular arrival branch: water plunge, wet arrivals and bubbles."""
from __future__ import annotations

import math
import numpy as np

from ...context import SceneFinished
from ...regex import SR
from ...dsp import _causal_one_pole_lp
from ....core.observation import DiscreteStrikeEvent


def _finish_water_plunge(ctx):
    """Emit the wet-arrival plunge and bubble variant."""
    ev_times, ev_ener, ev_pw = _water_inputs(ctx)
    slap_events, plunge_bubbles = _water_events(
        ev_times, ev_ener, ev_pw, ctx.duration_s)
    pw_plunge = _causal_one_pole_lp(ctx.held_pw_e, 0.048)
    has_wet_slap = any(e.event_role == "water_slap" for e in slap_events)
    if not np.any(pw_plunge > 1.0e-5) and has_wet_slap:
        pw_plunge = _causal_one_pole_lp(_wake_power(ctx, slap_events), 0.048)
    ctx.submerged_mask = pw_plunge > 1.0e-5
    ctx.dp_dt = np.abs(np.diff(pw_plunge, prepend=0.0)) * SR
    flow = np.clip(ctx.dp_dt / 0.30, 0.0, 1.5)
    smoothed = _causal_one_pole_lp(flow, 0.04)
    ctx.flow_mod = np.clip(0.45 + 0.75 * smoothed, 0.0, 1.8)
    bubble = np.clip(42.0 * (pw_plunge / 0.08) ** 0.75, 0.0, 110.0)
    ctx.bub_rate_48k = np.where(ctx.submerged_mask, bubble, 0.0)
    p_mat_wp = ctx.resolved_particle_mat or "ceramic"
    raise SceneFinished(ctx.observation(
        mechanism_kind="granular_flow",
        granular_submode="water_plunge",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material=p_mat_wp,
        secondary_material="water_coffee",
        power_w_48k=pw_plunge,
        flow_mod_48k=ctx.flow_mod,
        bubble_rate_48k=ctx.bub_rate_48k,
        submerged_mask_48k=ctx.submerged_mask,
        events=slap_events,
        droplet_events=plunge_bubbles,
        provenance_note=(f"beads_water_{len(slap_events)}evs_"
                         f"{len(plunge_bubbles)}bubbles"),
    ))


def _water_inputs(ctx):
    """Collect strike times, energies and powers, or wet proxy arrivals."""
    ev_times = [float(ctx.t_d[i]) for i in ctx.nz_ee]
    ev_ener = [float(ctx.ee_d[i]) for i in ctx.nz_ee]
    ev_pw = [float(ctx.pw_d[i]) for i in ctx.nz_ee]
    # Also include wet proxy arrivals when driver strikes are absent.
    if ev_times or not ctx.arr_obs:
        return ev_times, ev_ener, ev_pw
    for rec in sorted(ctx.arr_obs, key=lambda x: float(x["time_s"])):
        ta = float(rec["time_s"])
        ea = float(rec.get("kinetic_arrival_j", 0.0) or 0.0)
        if 0.0 <= ta < ctx.duration_s and ea > 1.0e-8:
            ev_times.append(ta)
            ev_ener.append(ea)
            ev_pw.append(max(ea * 30.0, 1.0e-4))
    return ev_times, ev_ener, ev_pw


def _water_events(ev_times, ev_ener, ev_pw, duration_s):
    """Partition wet arrival work between splash and bubble events."""
    ref_e = 3.0e-4  # Fixed physical reference energy (strictly causal).
    slap_events: list[DiscreteStrikeEvent] = []
    plunge_bubbles: list[tuple[float, float, float]] = []
    for idx_b, (tb, eb, pwb) in enumerate(zip(ev_times, ev_ener, ev_pw)):
        if pwb <= 1.0e-5:
            if eb > 1.0e-9:
                slap_events.append(DiscreteStrikeEvent(
                    time_s=tb, energy_j=eb, event_role="dry_chute_grain"))
            continue
        dt_prev = (tb - ev_times[idx_b - 1]) if idx_b > 0 else 1.0
        entrains_air = (eb >= 0.70 * ref_e) or (dt_prev < 0.085)
        w_bub = 0.58 if entrains_air else 0.0
        w_slap = 1.0 - w_bub
        slap_events.append(DiscreteStrikeEvent(
            time_s=tb, energy_j=eb * w_slap, event_role="water_slap"))
        if not entrains_air or tb + 0.006 >= duration_s:
            continue
        jit = 0.85 + 0.32 * (((idx_b * 37) % 11) / 10.0)
        r_bub = _bubble_radius(eb, ref_e, jit)
        amp_bub = _bubble_amplitude(eb, w_bub, ref_e)
        plunge_bubbles.append((tb + 0.006, r_bub, amp_bub))
    plunge_bubbles.sort(key=lambda d: d[0])
    return slap_events, plunge_bubbles


def _bubble_radius(eb, ref_e, jit):
    """Bubble radius scales with the quarter-power of arrival energy."""
    scale = (max(eb, 1.0e-6) / ref_e) ** 0.28
    return float(np.clip(0.0020 * scale * jit, 0.0011, 0.0036))


def _bubble_amplitude(eb, w_bub, ref_e):
    """Bubble amplitude scales with the square root of bubble work."""
    work = max(eb, 1.0e-5) * w_bub
    return float(np.clip(0.072 * math.sqrt(work / ref_e), 0.024, 0.115))


def _wake_power(ctx, slap_events):
    """Synthesise a causal entry wake from wet arrival energy."""
    raw_wake = np.zeros(ctx.n_samples, dtype=np.float64)
    pkt_len = SR // 30
    for ev in slap_events:
        if ev.event_role != "water_slap":
            continue
        s0 = int(math.floor(ev.time_s * SR))
        s1 = min(ctx.n_samples, s0 + pkt_len)
        if s1 > s0:
            raw_wake[s0:s1] += ev.energy_j * float(SR) / float(pkt_len)
    return raw_wake

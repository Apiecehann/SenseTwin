"""Liquid branch: pour, fill and stir rendering."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.vessels import funnel_head
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent


def _stage_pour_and_stir(ctx):
    """Render pour, fill and stir modes."""
    ctx.pw_aux_d = np.zeros_like(ctx.pw_d, dtype=np.float64)
    if ctx.is_pour_or_fill:
        if ctx.has_rec_trace:
            ctx.pw_open_d = ctx.receiver_jet_power()
            ctx.pw_aux_d = np.where((ctx.pw_d > 1.0e-5) & (ctx.f_src_d > 0.025) & (ctx.q_in_d <= 0.0030), ctx.pw_d * ctx.f_src_d, 0.0)
            ctx.fill_d = ctx._compute_causal_cup_fill(ctx.f_rec_mono_d)
        else:
            ctx.pw_open_d = ctx.pw_d.copy()
            head = funnel_head(ctx.bodies) if ctx.is_fill else None
            if head:
                ctx.density = resolve_si_material(ctx.fluid_name).density_kg_m3
                ctx.dt = np.diff(ctx.t_d, prepend=ctx.t_d[0])
                volume = np.cumsum(np.r_[0., ctx.pw_open_d[:-1]]*ctx.dt)/(ctx.density*9.81*head)
                ctx.fill_d = np.clip(ctx.f_init_fallback + np.minimum(volume, ctx.liq_vol_m3)/ctx.v_cup_cap_m3, 0., .98)
            else:
                ctx.fill_d = ctx._causal_fallback_fill(ctx.pw_open_d, 0.72 if ctx.is_fill else 0.54)
        tau_settle = 0.022
    else:
        ctx.pw_open_d = ctx.pw_d.copy()
        ctx.fill_d = np.full_like(ctx.pw_d, ctx.f_init_fallback, dtype=np.float64)
        tau_settle = 0.075 / (max(ctx.visc_cst, 1.0) ** 0.25)
    ctx.raw_pw_48k = ctx.metered_jet_at_audio_rate(ctx.pw_open_d, ctx.pw_aux_d)
    ctx.raw_aux_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_aux_d, ctx.n_samples)
    ctx.br_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples), 0.028)
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, tau_settle)
    ctx.aux_48k = _causal_one_pole_lp(ctx.raw_aux_48k, 0.030)
    ctx.init_f0 = float(ctx.fill_d[0]) if len(ctx.fill_d) else ctx.f_init_fallback
    ctx.fill_48k = ctx._causal_lp_from_init(_causal_hold_to_48k(ctx.t_d, ctx.fill_d, ctx.n_samples, pre_val=ctx.init_f0), 0.040, ctx.init_f0)
    ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
    ctx.aux_48k[ctx.aux_48k < 1.0e-6] = 0.0
    ctx.dp_dt = np.abs(np.diff(_causal_one_pole_lp(ctx.raw_pw_48k, 0.020), prepend=0.0)) * SR
    ctx.crest_obs = _causal_one_pole_lp(np.clip(ctx.dp_dt / 0.35, 0.0, 1.5), 0.035)
    if ctx.is_fill:
        ctx.flow_mod = np.clip(0.48 + 0.88 * ctx.fill_48k + 0.45 * ctx.crest_obs, 0.0, 2.05)
    else:
        ctx.flow_mod = np.clip((0.46 if ctx.is_pour_or_fill else 0.34) + 0.82 * ctx.br_48k + 0.60 * ctx.crest_obs, 0.0, 2.0)
    ctx.flow_mod[ctx.pw_48k <= 1.0e-6] = 0.0
    ctx.submerged_mask = (ctx.pw_48k > 1.0e-5) | (ctx.aux_48k > 1.0e-5)
    ctx.visc_bub_att = (max(ctx.visc_cst, 1.0)) ** (-0.82)
    if ctx.is_pour_or_fill:
        ctx.bub_rate_48k = np.clip((135.0 * ((ctx.pw_48k / 0.11) ** 0.90) + 65.0 * ctx.crest_obs * (ctx.pw_48k > 0.010)) * ctx.visc_bub_att, 0.0, 290.0)
    else:
        ctx.bub_rate_48k = np.clip((18.0 * ((ctx.pw_48k / 0.065) ** 0.82) + 16.0 * ctx.crest_obs * (ctx.pw_48k > 0.010)) * ctx.visc_bub_att, 0.0, 68.0)
    ctx.bub_rate_48k[ctx.pw_48k <= 1.0e-5] = 0.0
    droplets = []
    if ctx.is_pour_or_fill:
        active_run = 0
        last_drip_t = -10.0
        for ctx.k in range(len(ctx.t_d)):
            ctx.tk = float(ctx.t_d[ctx.k])
            if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
                continue
            if ctx.pw_open_d[ctx.k] > 0.012:
                active_run += 1
            elif ctx.pw_open_d[ctx.k] <= 1.0e-5:
                if active_run >= 4 and (ctx.tk - last_drip_t) > 0.40:
                    for ctx.off, r_d, a_d in ((0.035, 0.0020, 0.018), (0.115, 0.0016, 0.011)):
                        if ctx.tk + ctx.off < ctx.duration_s:
                            droplets.append((ctx.tk + ctx.off, r_d, a_d))
                    last_drip_t = ctx.tk
                active_run = 0
        droplets.sort(key=lambda d: d[0])
    wall_events: list[DiscreteStrikeEvent] = []
    if ctx.is_wall_stir:
        measured_ws = [
            DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="wall_graze")
            for i in ctx.nz_ee
        ]
        wall_events.extend(measured_ws)
    if not wall_events and len(ctx.nz_ee):
        ctx.role = "set_down" if ctx.is_fill else ("basin_hit" if "object" in ctx.ch_mats_flat else "water_slap")
        wall_events = [DiscreteStrikeEvent(float(ctx.t_d[i]), float(ctx.ee_d[i]), event_role=ctx.role) for i in ctx.nz_ee]
    ctx.f_sub = "fill" if ctx.is_fill else ("pour" if ctx.is_pour_or_fill else ("wall_stir" if ctx.is_wall_stir else "stir"))
    if ctx.f_sub == "stir" and ctx.immersed_body == "spoon":
        # A hemispherical cap displaces liquid on first immersion. Use one
        # elapsed driver interval of work when the entry has no impact packet.
        driven = np.flatnonzero(ctx.in_win_d & (ctx.pw_d > 1e-6))
        if len(driven):
            ctx.i = int(driven[0])
            if ctx.ee_d[ctx.i] <= 0 and ctx.i+1 < len(ctx.t_d) and ctx.t_d[ctx.i+1] < ctx.duration_s:
                ctx.radius = min(ctx.spec_d_fl or (.018,))/2
                ctx.energy = min(ctx.pw_d[ctx.i]*(ctx.t_d[ctx.i+1]-ctx.t_d[ctx.i]), 2*math.pi*ctx.radius**2*resolve_si_material(ctx.fluid_name).surface_tension_n_m)
                wall_events.append(DiscreteStrikeEvent(float(ctx.t_d[ctx.i+1]), ctx.energy, event_role="water_slap"))
            # A short wetted stroke after sustained circulation carries a
            # capillary drop out on the spoon. Detect cessation causally.
            liquid = resolve_si_material(ctx.fluid_name)
            capillary = math.sqrt(liquid.surface_tension_n_m/(9.81*liquid.density_kg_m3))
            ctx.fall = math.sqrt(2*min(ctx.spec_d_fl or (.018,))/9.81)
            wave_period = 2*math.pi*math.sqrt(ctx.cup_r/(1.841*9.81))
            circulating, ctx.start = False, None
            for j in np.flatnonzero(ctx.in_win_d):
                if ctx.pw_d[j] > 1.e-5:
                    if ctx.start is None:
                        ctx.start = ctx.t_d[j]
                elif ctx.start is not None:
                    elapsed = ctx.t_d[j]-ctx.start
                    if circulating and ctx.fall < elapsed < 2*wave_period and ctx.t_d[j]+ctx.fall < ctx.duration_s:
                        droplets.append((ctx.t_d[j]+ctx.fall, .85*capillary, .018))
                    circulating |= elapsed >= 2*wave_period
                    ctx.start = None
    mix_coef = (0.68 if ctx.is_fill else 0.56) if ctx.is_pour_or_fill else 0.0
    raise SceneFinished(ctx._finalize_vessel_obs(ctx.observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode=ctx.f_sub,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=False,
        primary_material=ctx.fluid_name,
        secondary_material="ceramic",
        vessel_radius_m=ctx.cup_r,
        vessel_height_m=ctx.cup_h,
        viscosity_cst=ctx.visc_cst,
        power_w_48k=ctx.pw_48k,
        aux_power_w_48k=ctx.aux_48k,
        flow_mod_48k=ctx.flow_mod,
        bubble_rate_48k=ctx.bub_rate_48k,
        fill_fraction_48k=ctx.fill_48k,
        submerged_mask_48k=ctx.submerged_mask,
        events=wall_events,
        droplet_events=droplets,
        provenance_note=f"causal_observed_{ctx.f_sub}_nu_{ctx.visc_cst:.1f}cSt",
    ), mix_coef))


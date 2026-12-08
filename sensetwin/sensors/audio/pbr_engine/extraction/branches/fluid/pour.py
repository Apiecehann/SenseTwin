"""Fluid branch: pour, fill and stir rendering."""
from __future__ import annotations

import math

import numpy as np

from ....core.observation import DiscreteStrikeEvent
from ....evidence.vessels import funnel_head
from ....material.si.catalog import resolve_si_material
from ...context import SceneFinished
from ...dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...regex import SR

_DRIP_OFFSETS = ((0.035, 0.0020, 0.018), (0.115, 0.0016, 0.011))


def _traced_pour(ctx):
    ctx.pw_open_d = ctx.receiver_jet_power()
    active = ctx.pw_d > 1.0e-5
    fast = ctx.f_src_d > 0.025
    low_flow = ctx.q_in_d <= 0.0030
    auxiliary = ctx.pw_d * ctx.f_src_d
    ctx.pw_aux_d = np.where(active & fast & low_flow, auxiliary, 0.0)
    ctx.fill_d = ctx._compute_causal_cup_fill(ctx.f_rec_mono_d)


def _untraced_pour(ctx):
    ctx.pw_open_d = ctx.pw_d.copy()
    head = funnel_head(ctx.bodies) if ctx.is_fill else None
    if not head:
        gain = 0.72 if ctx.is_fill else 0.54
        ctx.fill_d = ctx._causal_fallback_fill(ctx.pw_open_d, gain)
        return
    ctx.density = resolve_si_material(ctx.fluid_name).density_kg_m3
    ctx.dt = np.diff(ctx.t_d, prepend=ctx.t_d[0])
    lifted = np.r_[0.0, ctx.pw_open_d[:-1]] * ctx.dt
    volume = np.cumsum(lifted) / (ctx.density * 9.81 * head)
    inventory = ctx.f_init_fallback + np.minimum(volume, ctx.liq_vol_m3)
    ctx.fill_d = np.clip(inventory / ctx.v_cup_cap_m3, 0.0, 0.98)


def _pour_sources(ctx):
    """Separate open jet power from enclosed swirl power and fill."""
    ctx.pw_aux_d = np.zeros_like(ctx.pw_d, dtype=np.float64)
    if not ctx.is_pour_or_fill:
        ctx.pw_open_d = ctx.pw_d.copy()
        still = np.full_like(ctx.pw_d, ctx.f_init_fallback, dtype=np.float64)
        ctx.fill_d = still
        return 0.075 / (max(ctx.visc_cst, 1.0) ** 0.25)
    if ctx.has_rec_trace:
        _traced_pour(ctx)
    else:
        _untraced_pour(ctx)
    return 0.022


def _pour_filters(ctx, tau_settle):
    """Filter the jet, swirl and fill envelopes at audio rate."""
    ctx.raw_pw_48k = ctx.metered_jet_at_audio_rate(ctx.pw_open_d, ctx.pw_aux_d)
    ctx.raw_aux_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_aux_d, ctx.n_samples)
    held_br = _causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples)
    ctx.br_48k = _causal_one_pole_lp(held_br, 0.028)
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, tau_settle)
    ctx.aux_48k = _causal_one_pole_lp(ctx.raw_aux_48k, 0.030)
    ctx.init_f0 = ctx.f_init_fallback
    if len(ctx.fill_d):
        ctx.init_f0 = float(ctx.fill_d[0])
    held_fill = _causal_hold_to_48k(
        ctx.t_d,
        ctx.fill_d,
        ctx.n_samples,
        pre_val=ctx.init_f0,
    )
    ctx.fill_48k = ctx._causal_lp_from_init(held_fill, 0.040, ctx.init_f0)
    ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
    ctx.aux_48k[ctx.aux_48k < 1.0e-6] = 0.0
    raw_crest = _causal_one_pole_lp(ctx.raw_pw_48k, 0.020)
    ctx.dp_dt = np.abs(np.diff(raw_crest, prepend=0.0)) * SR
    crest = np.clip(ctx.dp_dt / 0.35, 0.0, 1.5)
    ctx.crest_obs = _causal_one_pole_lp(crest, 0.035)


def _pour_flow_mod(ctx):
    """Flow modulation from fill level, bubbling and crest motion."""
    if ctx.is_fill:
        shape = 0.48 + 0.88 * ctx.fill_48k + 0.45 * ctx.crest_obs
        ceiling = 2.05
    else:
        base = 0.46 if ctx.is_pour_or_fill else 0.34
        shape = base + 0.82 * ctx.br_48k + 0.60 * ctx.crest_obs
        ceiling = 2.0
    ctx.flow_mod = np.clip(shape, 0.0, ceiling)
    ctx.flow_mod[ctx.pw_48k <= 1.0e-6] = 0.0
    ctx.submerged_mask = (ctx.pw_48k > 1.0e-5) | (ctx.aux_48k > 1.0e-5)


def _pour_bubbles(ctx):
    """Bubble rate from jet turbulence, damped by viscosity."""
    ctx.visc_bub_att = (max(ctx.visc_cst, 1.0)) ** (-0.82)
    crest = ctx.crest_obs * (ctx.pw_48k > 0.010)
    if ctx.is_pour_or_fill:
        rate = 135.0 * ((ctx.pw_48k / 0.11) ** 0.90) + 65.0 * crest
        ceiling = 290.0
    else:
        rate = 18.0 * ((ctx.pw_48k / 0.065) ** 0.82) + 16.0 * crest
        ceiling = 68.0
    ctx.bub_rate_48k = np.clip(rate * ctx.visc_bub_att, 0.0, ceiling)
    ctx.bub_rate_48k[ctx.pw_48k <= 1.0e-5] = 0.0


def _append_drips(ctx, droplets, tk):
    for offset, radius, amp in _DRIP_OFFSETS:
        if tk + offset < ctx.duration_s:
            droplets.append((tk + offset, radius, amp))


def _pour_droplets(ctx):
    """Drips released after a sustained pour run ends."""
    droplets = []
    if not ctx.is_pour_or_fill:
        return droplets
    active_run = 0
    last_drip_t = -10.0
    for ctx.k in range(len(ctx.t_d)):
        ctx.tk = float(ctx.t_d[ctx.k])
        if ctx.tk < 0.0 or ctx.tk >= ctx.duration_s:
            continue
        if ctx.pw_open_d[ctx.k] > 0.012:
            active_run += 1
            continue
        if ctx.pw_open_d[ctx.k] > 1.0e-5:
            continue
        if active_run >= 4 and (ctx.tk - last_drip_t) > 0.40:
            _append_drips(ctx, droplets, ctx.tk)
            last_drip_t = ctx.tk
        active_run = 0
    droplets.sort(key=lambda d: d[0])
    return droplets


def _wall_events(ctx):
    """Wall grazes, or the set-down of an object resting in the vessel."""
    events = []
    if ctx.is_wall_stir:
        events = [
            DiscreteStrikeEvent(
                time_s=float(ctx.t_d[i]),
                energy_j=float(ctx.ee_d[i]),
                event_role="wall_graze",
            )
            for i in ctx.nz_ee
        ]
    if events or not len(ctx.nz_ee):
        return events
    if ctx.is_fill:
        ctx.role = "set_down"
    elif "object" in ctx.ch_mats_flat:
        ctx.role = "basin_hit"
    else:
        ctx.role = "water_slap"
    return [
        DiscreteStrikeEvent(
            float(ctx.t_d[i]),
            float(ctx.ee_d[i]),
            event_role=ctx.role,
        )
        for i in ctx.nz_ee
    ]


def _spoon_entry(ctx, wall_events):
    """A hemispherical cap displaces liquid on first immersion."""
    driven = np.flatnonzero(ctx.in_win_d & (ctx.pw_d > 1e-6))
    if not len(driven):
        return
    ctx.i = int(driven[0])
    if not (ctx.ee_d[ctx.i] <= 0 and ctx.i + 1 < len(ctx.t_d)):
        return
    if ctx.t_d[ctx.i + 1] >= ctx.duration_s:
        return
    ctx.radius = min(ctx.spec_d_fl or (0.018,)) / 2
    entry_work = ctx.pw_d[ctx.i] * (ctx.t_d[ctx.i + 1] - ctx.t_d[ctx.i])
    tension = resolve_si_material(ctx.fluid_name).surface_tension_n_m
    cap_energy = 2 * math.pi * ctx.radius ** 2 * tension
    event = DiscreteStrikeEvent(
        float(ctx.t_d[ctx.i + 1]),
        min(entry_work, cap_energy),
        event_role="water_slap",
    )
    wall_events.append(event)


def _spoon_drop(ctx, droplets):
    """A wetted stroke after sustained circulation sheds one capillary drop."""
    liquid = resolve_si_material(ctx.fluid_name)
    inertia = 9.81 * liquid.density_kg_m3
    capillary = math.sqrt(liquid.surface_tension_n_m / inertia)
    ctx.fall = math.sqrt(2 * min(ctx.spec_d_fl or (0.018,)) / 9.81)
    wave_period = 2 * math.pi * math.sqrt(ctx.cup_r / (1.841 * 9.81))
    circulating, ctx.start = False, None
    for j in np.flatnonzero(ctx.in_win_d):
        if ctx.pw_d[j] > 1.0e-5:
            if ctx.start is None:
                ctx.start = ctx.t_d[j]
            continue
        if ctx.start is None:
            continue
        elapsed = ctx.t_d[j] - ctx.start
        landing = ctx.t_d[j] + ctx.fall < ctx.duration_s
        if circulating and ctx.fall < elapsed < 2 * wave_period and landing:
            droplets.append((ctx.t_d[j] + ctx.fall, 0.85 * capillary, 0.018))
        circulating |= elapsed >= 2 * wave_period
        ctx.start = None


def _fluid_submode(ctx):
    if ctx.is_fill:
        return "fill"
    if ctx.is_pour_or_fill:
        return "pour"
    if ctx.is_wall_stir:
        return "wall_stir"
    return "stir"


def _pour_observation(ctx, wall_events, droplets):
    """Assemble the vessel observation for every pour and stir submode."""
    mix_coef = 0.0
    if ctx.is_pour_or_fill:
        mix_coef = 0.68 if ctx.is_fill else 0.56
    obs = ctx.observation(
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
    )
    return ctx._finalize_vessel_obs(obs, mix_coef)


def _stage_pour_and_stir(ctx):
    """Render pour, fill and stir modes."""
    tau_settle = _pour_sources(ctx)
    _pour_filters(ctx, tau_settle)
    _pour_flow_mod(ctx)
    _pour_bubbles(ctx)
    droplets = _pour_droplets(ctx)
    wall_events = _wall_events(ctx)
    ctx.f_sub = _fluid_submode(ctx)
    if ctx.f_sub == "stir" and ctx.immersed_body == "spoon":
        _spoon_entry(ctx, wall_events)
        _spoon_drop(ctx, droplets)
    raise SceneFinished(_pour_observation(ctx, wall_events, droplets))

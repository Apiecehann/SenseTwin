"""Fluid branch: shake, swirl and slosh modes."""
from __future__ import annotations

import math

import numpy as np

from ....core.observation import DiscreteStrikeEvent
from ....material.si.catalog import resolve_si_material
from ...context import SceneFinished
from ...dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...regex import SR


def _sustained_pour(ctx, in_pour):
    """Require enough accumulated work to raise the inventory a cup radius."""
    ctx.step = np.diff(ctx.t_d, prepend=ctx.t_d[0])
    filled = np.r_[0.0, (ctx.pw_d * in_pour)[:-1]]
    ctx.work = np.cumsum(filled * ctx.step)
    idle = np.where(in_pour, 0.0, ctx.work)
    since_open = ctx.work - np.maximum.accumulate(idle)
    liquid = resolve_si_material(ctx.fluid_name)
    lift_work = liquid.density_kg_m3 * ctx.liq_vol_m3 * 9.81 * ctx.cup_r
    return in_pour & (since_open >= lift_work)


def _shake_pour_sources(ctx):
    """Separate open jet power from enclosed swirl power."""
    if ctx.has_rec_trace:
        ctx.pw_open_d = ctx.receiver_jet_power()
        active = ctx.pw_d > 1.0e-5
        fast = ctx.f_src_d > 0.025
        low_flow = ctx.q_in_d <= 0.0030
        ctx.pw_aux_d = np.where(
            active & fast & low_flow,
            ctx.pw_d * ctx.f_src_d,
            0.0,
        )
        ctx.fill_d = ctx._compute_causal_cup_fill(ctx.f_rec_mono_d)
        return
    in_pour = ctx.pw_d >= 0.085
    if "receiver" in ctx.ch_mats_flat:
        # A brief wave on the cup wall can exceed the jet threshold; only
        # sustained work lifts the inventory by one cup radius.
        in_pour = _sustained_pour(ctx, in_pour)
    ctx.pw_open_d = np.where(in_pour, ctx.pw_d, 0.0)
    ctx.pw_aux_d = np.where((ctx.pw_d > 1.0e-5) & (~in_pour), ctx.pw_d, 0.0)
    ctx.fill_d = ctx._causal_fallback_fill(ctx.pw_open_d, 0.54)


def _shake_pour_audio(ctx):
    """Filter the jet and swirl envelopes and their spectral modifiers."""
    raw_open_48k = ctx.metered_jet_at_audio_rate(ctx.pw_open_d, ctx.pw_aux_d)
    ctx.raw_aux_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_aux_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(raw_open_48k, 0.022)
    ctx.aux_48k = _causal_one_pole_lp(ctx.raw_aux_48k, 0.030)
    ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
    ctx.aux_48k[ctx.aux_48k < 1.0e-6] = 0.0

    ctx.init_f0 = ctx.f_init_fallback
    if len(ctx.fill_d):
        ctx.init_f0 = float(ctx.fill_d[0])
    held_fill = _causal_hold_to_48k(ctx.t_d, ctx.fill_d, ctx.n_samples)
    ctx.fill_48k = ctx._causal_lp_from_init(held_fill, 0.040, ctx.init_f0)
    held_br = _causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples)
    ctx.br_48k = _causal_one_pole_lp(held_br, 0.028)
    raw_crest = _causal_one_pole_lp(raw_open_48k, 0.020)
    ctx.dp_dt = np.abs(np.diff(raw_crest, prepend=0.0)) * SR
    crest = np.clip(ctx.dp_dt / 0.35, 0.0, 1.5)
    ctx.crest_obs = _causal_one_pole_lp(crest, 0.035)
    wet = ctx.pw_48k > 1.0e-6
    openness = 0.48 + 0.85 * ctx.br_48k + 0.55 * ctx.crest_obs
    ctx.flow_mod = np.where(wet, np.clip(openness, 0.0, 1.95), 0.0)
    ctx.submerged_mask = (ctx.pw_48k > 1.0e-5) | (ctx.aux_48k > 1.0e-5)
    ctx.visc_bub_att = (max(ctx.visc_cst, 1.0)) ** (-0.82)
    bubble = 135.0 * ((ctx.pw_48k / 0.11) ** 0.85)
    bubble = bubble + 65.0 * ctx.crest_obs * (ctx.pw_48k > 0.010)
    bubble = np.clip(bubble * ctx.visc_bub_att, 0.0, 290.0)
    ctx.bub_rate_48k = np.where(ctx.pw_48k > 1.0e-5, bubble, 0.0)


def _shake_pour_observation(ctx):
    setdown_evs = [
        DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i]),
            energy_j=float(ctx.ee_d[i]),
            event_role="set_down",
        )
        for i in ctx.nz_ee
    ]
    obs = ctx.observation(
        mechanism_kind="fluid_basin_stir",
        fluid_submode="shake_pour",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="water_coffee",
        secondary_material="glass",
        vessel_radius_m=ctx.cup_r,
        vessel_height_m=ctx.cup_h,
        viscosity_cst=ctx.visc_cst,
        power_w_48k=ctx.pw_48k,
        aux_power_w_48k=ctx.aux_48k,
        flow_mod_48k=ctx.flow_mod,
        bubble_rate_48k=ctx.bub_rate_48k,
        fill_fraction_48k=ctx.fill_48k,
        submerged_mask_48k=ctx.submerged_mask,
        events=setdown_evs,
        provenance_note="enclosed_shake_open_pour_and_setdown",
    )
    return ctx._finalize_vessel_obs(obs, 0.56)


def _stage_shake_pour(ctx):
    """Render the enclosed shake and open pour submode."""
    _shake_pour_sources(ctx)
    _shake_pour_audio(ctx)
    raise SceneFinished(_shake_pour_observation(ctx))


def _slosh_audio(ctx):
    """Filter the gentle wall-driven slosh envelopes."""
    driven = ctx.pw_d * 0.65
    ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, driven, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, 0.085)
    ctx.pw_48k[ctx.raw_pw_48k <= 0.0] = 0.0
    held_br = _causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples)
    ctx.br_48k = _causal_one_pole_lp(held_br, 0.040)
    ctx.submerged_mask = ctx.pw_48k > 1.0e-6
    ctx.dp_dt = np.abs(np.diff(ctx.pw_48k, prepend=0.0)) * SR
    wobble = 0.32 + 0.65 * ctx.br_48k + 1.8 * ctx.dp_dt
    ctx.flow_mod = np.where(ctx.submerged_mask, np.clip(wobble, 0.0, 1.4), 0.0)
    ctx.bub_rate_48k = np.where(
        ctx.submerged_mask,
        np.clip(5.5 * (ctx.pw_48k / 0.018), 0.0, 10.0),
        0.0,
    )


def _slosh_fill(ctx):
    """Fill fraction of the carried source vessel."""
    source_dims = ctx.bodies.get("specimen", {}).get("dims_m")
    if not source_dims:
        return np.empty(0)
    capacity = math.pi * ((min(source_dims[:2]) / 2.0) ** 2) * source_dims[2]
    return np.full(ctx.n_samples, np.clip(ctx.liq_vol_m3 / capacity, 0.0, 1.0))


def _stage_slosh(ctx):
    """Render the gentle cup wall slosh submode."""
    slosh_visc = ctx.visc_cst
    if not (ctx.has_explicit_visc or ctx.hints.get("liquid")):
        slosh_visc = 2.1
    _slosh_audio(ctx)
    fill = _slosh_fill(ctx)
    slosh_evs = [
        DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i]),
            energy_j=float(ctx.ee_d[i]),
            event_role="basin_hit",
        )
        for i in ctx.nz_ee
    ]
    raise SceneFinished(
        ctx.observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="slosh",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="milk_liquid",
            secondary_material="ceramic",
            viscosity_cst=slosh_visc,
            power_w_48k=ctx.pw_48k,
            flow_mod_48k=ctx.flow_mod,
            bubble_rate_48k=ctx.bub_rate_48k,
            submerged_mask_48k=ctx.submerged_mask,
            fill_fraction_48k=fill,
            events=slosh_evs,
            provenance_note="gentle_cup_wall_slosh",
        )
    )


def _stage_shake_and_slosh(ctx):
    """Render shake, swirl and slosh modes."""
    if ctx.is_shake_pour:
        _stage_shake_pour(ctx)
    if ctx.is_slosh:
        _stage_slosh(ctx)

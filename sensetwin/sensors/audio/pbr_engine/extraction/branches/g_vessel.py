"""Liquid branch: vessel geometry, shake and slosh."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.vessels import funnel_head
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import CausalSceneObservation, DiscreteStrikeEvent


def _stage_vessel_geometry(ctx):
    """Resolve the receiver vessel geometry and fill."""
    ctx.is_shake_pour = (not (ctx.is_fill or ctx.is_horizontal_stir or ctx.is_wall_stir or ctx.immersed_body) and
                     (ctx.hints.get("cup_receiver") is True or "container" in ctx.ch_mats_flat))
    ctx.is_pour_or_fill = ctx.is_fill or ctx.is_vessel_pour or ctx.is_shake_pour
    ctx.cup_r = 0.026 if ctx.is_fill else (0.036 if ctx.is_pour_or_fill else 0.048)
    ctx.cup_h = 0.135 if ctx.is_fill else (0.108 if ctx.is_pour_or_fill else 0.120)
    ctx.explicit_vessel_dims = False
    receiver_dims = ctx.bodies.get("support", {}).get("dims_m")
    if receiver_dims:
        ctx.cup_r, ctx.cup_h = min(receiver_dims[:2]) / 2.0, receiver_dims[2]
    ctx.explicit_init_fill: float | None = None
    ctx.prefill_vol_m3: float = 0.0
    explicit_cap_m3: float | None = None
    bq_meta = ctx.rc_fluid_meta.get("basin_quadrature", {}) if isinstance(ctx.rc_fluid_meta.get("basin_quadrature"), dict) else {}
    fn_panels = (bq_meta.get("funnel", {}) if isinstance(bq_meta.get("funnel"), dict) else {}).get("solid_panels")
    if ctx.is_fill and isinstance(fn_panels, list) and len(fn_panels) >= 8:
        try:
            z_tops = [float(p[0][2]) + float(p[1][2]) for p in fn_panels[-4:] if isinstance(p, list) and len(p) >= 2]
            if z_tops:
                ctx.cup_h = float(np.clip(max(z_tops) - 0.044, 0.06, 0.25))
        except Exception:
            pass
    for gen_gs in (
        ctx.mj_doc.get("condition_geometry") if isinstance(ctx.mj_doc, dict) else None,
        ctx.fl_trace if isinstance(ctx.fl_trace, dict) else None,
        ctx.drv_extra_meta,
        ctx.row,
    ):
        if not isinstance(gen_gs, dict):
            continue
        for rk in ("receiver_radius_m", "receiver_radius"):
            rv = ctx._finite_num(gen_gs.get(rk))
            if rv is not None and rv > 0.005:
                ctx.cup_r = rv
                ctx.explicit_vessel_dims = True
        for hk in ("receiver_height_m", "receiver_height"):
            hv = ctx._finite_num(gen_gs.get(hk))
            if hv is not None and hv > 0.015:
                ctx.cup_h = hv
                ctx.explicit_vessel_dims = True
        iv = ctx._finite_num(gen_gs.get("receiver_initial_fill_fraction"))
        if iv is not None and 0.0 <= iv <= 1.0:
            ctx.explicit_init_fill = iv
        pv = ctx._finite_num(gen_gs.get("receiver_prefill_volume_m3"))
        if pv is not None and pv >= 0.0:
            ctx.prefill_vol_m3 = pv
        cv = ctx._finite_num(gen_gs.get("receiver_capacity_m3"))
        if cv is not None and cv > 1.0e-6:
            explicit_cap_m3 = cv
    for rec_gs in (
        ctx.mj_doc.get("receiver_geometry") if isinstance(ctx.mj_doc, dict) else None,
        ctx.fl_trace.get("receiver_geometry") if isinstance(ctx.fl_trace, dict) else None,
        ctx.drv_extra_meta.get("receiver_geometry"),
        ctx.row.get("receiver_geometry"),
    ):
        if not isinstance(rec_gs, dict):
            continue
        for rk in ("receiver_radius_m", "radius_m", "receiver_radius"):
            rv = ctx._finite_num(rec_gs.get(rk))
            if rv is not None and rv > 0.005:
                ctx.cup_r = rv
                ctx.explicit_vessel_dims = True
        for hk in ("receiver_height_m", "height_m", "receiver_height"):
            hv = ctx._finite_num(rec_gs.get(hk))
            if hv is not None and hv > 0.015:
                ctx.cup_h = hv
                ctx.explicit_vessel_dims = True
        for ik in ("initial_fill_fraction", "receiver_initial_fill_fraction"):
            iv = ctx._finite_num(rec_gs.get(ik))
            if iv is not None and 0.0 <= iv <= 1.0:
                ctx.explicit_init_fill = iv
        for pk in ("prefill_volume_m3", "receiver_prefill_volume_m3"):
            pv = ctx._finite_num(rec_gs.get(pk))
            if pv is not None and pv >= 0.0:
                ctx.prefill_vol_m3 = pv
        for ck in ("capacity_m3", "receiver_capacity_m3"):
            cv = ctx._finite_num(rec_gs.get(ck))
            if cv is not None and cv > 1.0e-6:
                explicit_cap_m3 = cv
    ctx.v_cup_cap_m3 = max(explicit_cap_m3 if explicit_cap_m3 is not None else (math.pi * (ctx.cup_r ** 2) * ctx.cup_h), 1.0e-6)
    ctx.f_init_fallback = ctx.explicit_init_fill if ctx.explicit_init_fill is not None else float(np.clip(ctx.prefill_vol_m3 / ctx.v_cup_cap_m3, 0.0, 0.98))
    def _compute_causal_cup_fill(f_rec_m: np.ndarray) -> np.ndarray:
        if ctx.explicit_init_fill is not None:
            return np.clip(ctx.explicit_init_fill + (ctx.liq_vol_m3 / ctx.v_cup_cap_m3) * np.maximum(f_rec_m - f_rec_m[0], 0.0), 0.0, 0.98)
        return np.clip((ctx.prefill_vol_m3 + ctx.liq_vol_m3 * f_rec_m) / ctx.v_cup_cap_m3, 0.0, 0.98)
    ctx._compute_causal_cup_fill = _compute_causal_cup_fill
    def _causal_fallback_fill(pw_series: np.ndarray, scale: float) -> np.ndarray:
        # Integrate PREVIOUS held power over elapsed interval so idle prefixes never credit future onset power!
        dt_fb = np.maximum(np.diff(ctx.t_d, prepend=float(ctx.t_d[0])), 0.0)
        prev_pw = np.r_[0.0, pw_series[:-1]] if len(pw_series) else np.zeros(0, dtype=np.float64)
        work_j = np.cumsum(prev_pw * dt_fb)
        # Scale by resolved cup capacity relative to nominal 0.25 L cup.
        cap_factor = 2.5e-4 / max(ctx.v_cup_cap_m3, 1.0e-6)
        return np.clip(ctx.f_init_fallback + (work_j / 0.85) * scale * min(cap_factor, 10.0), 0.0, 0.98)
    ctx._causal_fallback_fill = _causal_fallback_fill
    def receiver_jet_power():
        flow = ctx.liq_vol_m3 * ctx.q_in_d
        head = funnel_head(ctx.bodies) if ctx.is_fill else None
        if head is not None:
            liquid = resolve_si_material(ctx.hints.get("liquid") or "water")
            return liquid.density_kg_m3 * 9.81 * head * np.maximum(flow, 0.0)
        return np.where(ctx.q_in_d > 0.003, np.clip(0.095 * ((flow / 4.5e-5) ** 0.85), 0.0, 0.38), 0.0)
    ctx.receiver_jet_power = receiver_jet_power
    def metered_jet_at_audio_rate(open_w, enclosed_w):
        requested = _causal_hold_to_48k(ctx.t_d, open_w, ctx.n_samples)
        if ctx.has_rec_trace and ctx.has_pw_meter:
            # Arrival fractions can lead the force meter by a driver frame.
            # Spend earlier mechanical work on delayed impingement, reserving
            # the enclosed-motion share. New deficits cannot borrow future work.
            supply = _causal_hold_to_48k(ctx.t_d, np.maximum(ctx.pw_d-enclosed_w, 0.), ctx.n_samples)
            deficit = np.maximum.accumulate(np.maximum(0., np.cumsum(requested-supply)))
            requested = np.maximum(0., requested-np.diff(deficit, prepend=0.))
        return requested
    ctx.metered_jet_at_audio_rate = metered_jet_at_audio_rate
    def _finalize_vessel_obs(obs: CausalSceneObservation, mix_coef: float) -> CausalSceneObservation:
        # Ensure rendered vessel radius/height and vessel_cup_mix describe the EXACT SAME vessel!
        if ctx.explicit_vessel_dims:
            obs.vessel_radius_m = ctx.cup_r
            obs.vessel_height_m = ctx.cup_h
        eff_r = max(obs.vessel_radius_m, 0.008)
        eff_h = obs.vessel_height_m
        asp = float(np.clip((eff_h / eff_r - 0.35) / 1.35, 0.15, 1.0))
        obs.vessel_cup_mix = round(mix_coef * asp, 4) if mix_coef > 0.0 else 0.0
        return obs
    ctx._finalize_vessel_obs = _finalize_vessel_obs


def _stage_shake_and_slosh(ctx):
    """Render shake, swirl and slosh modes."""
    if ctx.is_shake_pour:
        if ctx.has_rec_trace:
            ctx.pw_open_d = ctx.receiver_jet_power()
            ctx.pw_aux_d = np.where((ctx.pw_d > 1.0e-5) & (ctx.f_src_d > 0.025) & (ctx.q_in_d <= 0.0030), ctx.pw_d * ctx.f_src_d, 0.0)
            ctx.fill_d = ctx._compute_causal_cup_fill(ctx.f_rec_mono_d)
        else:
            in_pour = ctx.pw_d >= 0.085
            if "receiver" in ctx.ch_mats_flat:
                # With only a single work meter, a brief wave hitting the cup
                # wall can exceed the jet threshold. Establish sustained flow
                # only after enough work to raise the inventory by a cup radius.
                ctx.step = np.diff(ctx.t_d, prepend=ctx.t_d[0])
                ctx.work = np.cumsum(np.r_[0., (ctx.pw_d*in_pour)[:-1]]*ctx.step)
                since_open = ctx.work-np.maximum.accumulate(np.where(in_pour, 0., ctx.work))
                lift_work = resolve_si_material(ctx.fluid_name).density_kg_m3*ctx.liq_vol_m3*9.81*ctx.cup_r
                in_pour &= since_open >= lift_work
            ctx.pw_open_d = np.where(in_pour, ctx.pw_d, 0.0)
            ctx.pw_aux_d = np.where((ctx.pw_d > 1.0e-5) & (~in_pour), ctx.pw_d, 0.0)
            ctx.fill_d = ctx._causal_fallback_fill(ctx.pw_open_d, 0.54)

        raw_open_48k = ctx.metered_jet_at_audio_rate(ctx.pw_open_d, ctx.pw_aux_d)
        ctx.raw_aux_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_aux_d, ctx.n_samples)
        ctx.pw_48k = _causal_one_pole_lp(raw_open_48k, 0.022)
        ctx.aux_48k = _causal_one_pole_lp(ctx.raw_aux_48k, 0.030)
        ctx.pw_48k[ctx.pw_48k < 1.0e-6] = 0.0
        ctx.aux_48k[ctx.aux_48k < 1.0e-6] = 0.0

        ctx.init_f0 = float(ctx.fill_d[0]) if len(ctx.fill_d) else ctx.f_init_fallback
        ctx.fill_48k = ctx._causal_lp_from_init(_causal_hold_to_48k(ctx.t_d, ctx.fill_d, ctx.n_samples), 0.040, ctx.init_f0)
        ctx.br_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples), 0.028)
        ctx.dp_dt = np.abs(np.diff(_causal_one_pole_lp(raw_open_48k, 0.020), prepend=0.0)) * SR
        ctx.crest_obs = _causal_one_pole_lp(np.clip(ctx.dp_dt / 0.35, 0.0, 1.5), 0.035)
        ctx.flow_mod = np.where(ctx.pw_48k > 1.0e-6, np.clip(0.48 + 0.85 * ctx.br_48k + 0.55 * ctx.crest_obs, 0.0, 1.95), 0.0)
        ctx.submerged_mask = (ctx.pw_48k > 1.0e-5) | (ctx.aux_48k > 1.0e-5)
        ctx.visc_bub_att = (max(ctx.visc_cst, 1.0)) ** (-0.82)
        ctx.bub_rate_48k = np.where(
            ctx.pw_48k > 1.0e-5,
            np.clip((135.0 * ((ctx.pw_48k / 0.11) ** 0.85) + 65.0 * ctx.crest_obs * (ctx.pw_48k > 0.010)) * ctx.visc_bub_att, 0.0, 290.0),
            0.0,
        )
        setdown_evs = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="set_down") for i in ctx.nz_ee]
        raise SceneFinished(ctx._finalize_vessel_obs(ctx.observation(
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
        ), 0.56))
    if ctx.is_slosh:
        slosh_visc = ctx.visc_cst if ctx.has_explicit_visc or ctx.hints.get("liquid") else 2.1
        ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, ctx.pw_d * 0.65, ctx.n_samples)
        ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, 0.085)
        ctx.pw_48k[ctx.raw_pw_48k <= 0.0] = 0.0
        ctx.br_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_d, ctx.br_d, ctx.n_samples), 0.040)
        ctx.submerged_mask = ctx.pw_48k > 1.0e-6
        ctx.dp_dt = np.abs(np.diff(ctx.pw_48k, prepend=0.0)) * SR
        ctx.flow_mod = np.where(ctx.submerged_mask, np.clip(0.32 + 0.65 * ctx.br_48k + 1.8 * ctx.dp_dt, 0.0, 1.4), 0.0)
        ctx.bub_rate_48k = np.where(ctx.submerged_mask, np.clip(5.5 * (ctx.pw_48k / 0.018), 0.0, 10.0), 0.0)
        source_dims = ctx.bodies.get("specimen", {}).get("dims_m")
        fill = np.empty(0)
        if source_dims:
            capacity = math.pi * ((min(source_dims[:2]) / 2.0) ** 2) * source_dims[2]
            fill = np.full(ctx.n_samples, np.clip(ctx.liq_vol_m3 / capacity, 0.0, 1.0))
        slosh_evs = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="basin_hit") for i in ctx.nz_ee]
        raise SceneFinished(ctx.observation(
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
        ))


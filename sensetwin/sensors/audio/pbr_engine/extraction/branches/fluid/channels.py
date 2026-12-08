"""Fluid branch: channels, identity and volume resolution."""
from __future__ import annotations

import numpy as np

from ....material.si.catalog import resolve_si_material
from ...dsp import _causal_lp_from_init, _causal_zoh_at
from .trace import (
    _fluid_af_trace,
    _fluid_metadata,
    _fluid_received_trace,
    _fluid_reference_records,
    _fluid_trace,
    _fluid_viscosity,
)


def _stage_fluid_channels(ctx):
    """Resolve the liquid trace, meta and arrival flow."""
    ctx.seed = ctx.continuum_seed
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx._causal_zoh_fl = _causal_zoh_at
    ctx._causal_lp_from_init = _causal_lp_from_init
    _fluid_identity(ctx)
    _fluid_trace(ctx)
    cg = _fluid_metadata(ctx)
    _fluid_volume(ctx)
    _fluid_viscosity(ctx, cg)
    _fluid_received_trace(ctx)
    _fluid_window_flags(ctx)


def _fluid_identity(ctx):
    ctx.fluid_name = ctx.hints.get("liquid") or "clear_water"
    if ctx.fluid_name == "water_coffee":
        ctx.fluid_name = "clear_water"
    if ctx.hints.get("liquid"):
        ctx.hints = dict(ctx.hints, liquid=ctx.fluid_name)
    ctx.visc_cst = resolve_si_material(ctx.fluid_name).viscosity_cst
    ctx.has_explicit_visc = False


def _fluid_volume(ctx):
    ctx.has_rec_trace = False
    ctx.f_rec_mono_d = np.zeros_like(ctx.t_d, dtype=np.float64)
    ctx.q_in_d = np.zeros_like(ctx.t_d, dtype=np.float64)
    ctx.f_src_d = np.ones_like(ctx.t_d, dtype=np.float64)
    ctx.liq_vol_m3 = 2.2e-4
    if (isinstance(ctx.fl_trace, dict)
            and ctx._finite_num(ctx.fl_trace.get("mass_kg")) is not None
            and float(ctx.fl_trace["mass_kg"]) > 0.0):
        ctx.liq_vol_m3 = (float(ctx.fl_trace["mass_kg"])
                          / resolve_si_material(
                              ctx.hints.get("liquid") or "water").density_kg_m3)
    elif (isinstance(ctx.fl_trace, dict)
            and ctx._finite_num(ctx.fl_trace.get("volume_m3")) is not None
            and float(ctx.fl_trace["volume_m3"]) > 0.0):
        ctx.liq_vol_m3 = float(ctx.fl_trace["volume_m3"])
    elif (len(ctx.mj_recs) > 0
            and ctx._finite_num(ctx.mj_recs[0].get("volume_m3")) is not None
            and float(ctx.mj_recs[0]["volume_m3"]) > 0.0):
        ctx.liq_vol_m3 = float(ctx.mj_recs[0]["volume_m3"])
    ctx.rc_fluid_meta: dict[str, Any] = {}
    _reference_check_volume(ctx)


def _reference_check_volume(ctx):
    if not (isinstance(ctx.src_json_doc, dict)
            and isinstance(ctx.src_json_doc.get("fixture_water_surface"), dict)):
        return
    rc_tmp = ctx.src_json_doc["fixture_water_surface"].get(
        "reference_check", {})
    if not isinstance(rc_tmp, dict):
        return
    if isinstance(rc_tmp.get("fluid"), dict):
        ctx.rc_fluid_meta = rc_tmp["fluid"]
        if (ctx._finite_num(ctx.rc_fluid_meta.get("volume_m3")) is not None
                and float(ctx.rc_fluid_meta["volume_m3"]) > 0.0):
            ctx.liq_vol_m3 = float(ctx.rc_fluid_meta["volume_m3"])
    elif rc_tmp.get("particles") and rc_tmp.get("spacing_m"):
        ctx.liq_vol_m3 = (float(rc_tmp["particles"])
                          * (float(rc_tmp["spacing_m"]) ** 3))


def _fluid_window_flags(ctx):
    in_win = bool(np.any(ctx.in_win_d))
    ctx.has_win_pw = (in_win
                      and float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8)
    ctx.has_win_ee = (in_win
                      and float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-8)
    ctx.has_win_q = (ctx.has_rec_trace and in_win
                     and float(np.max(ctx.q_in_d[ctx.in_win_d])) > 1.0e-5)

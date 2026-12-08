"""Liquid branch: trace, meta and arrival flow resolution."""
from __future__ import annotations

import json
import math
import numpy as np
from pathlib import Path
from scipy.signal import lfilter
from typing import Any

from ...core.calibration import fluid_viscosity_from_metadata
from ...evidence.vessels import funnel_head
from ...material.si.catalog import resolve_si_material
from ..dsp import _causal_lp_from_init, _causal_zoh_at
from ..evidence_index import _lookup_fluid_sim_trace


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


def _fluid_trace(ctx):
    vid_sha_fl = (str(ctx.drv["video_sha256"].item())
                  if "video_sha256" in ctx.drv.files else ctx.vid_sha)
    aud_sha = (str(ctx.drv["audit_source_sha256"].item())
               if "audit_source_sha256" in ctx.drv.files else "")
    ctx.drv_prov = (str(ctx.drv["provenance"].item())
                    if "provenance" in ctx.drv.files else "")
    sf_idx = (int(ctx.drv["source_start_frame"].item())
              if "source_start_frame" in ctx.drv.files else -1)
    ef_idx = (int(ctx.drv["source_end_frame"].item())
              if "source_end_frame" in ctx.drv.files else -1)
    ctx.fl_trace = _lookup_fluid_sim_trace(
        ctx.canonical_root, vid_sha_fl, ctx.src_sha, aud_sha,
        ctx.drv_extra_meta)
    ctx.af_used: list[dict[str, Any]] = []
    ctx.mf_used: list[dict[str, Any]] = []
    ctx.fl_strict: dict[str, Any] = {}
    ctx.fl_poses: dict[str, Any] = {}
    ctx.cropped_trace = False
    if not isinstance(ctx.fl_trace, dict):
        return
    _slice_fluid_frames(ctx, sf_idx, ef_idx)
    cf_d = (ctx.fl_trace.get("cf_design", {})
            if isinstance(ctx.fl_trace.get("cf_design"), dict) else {})
    kv_tr = ctx._finite_num(cf_d.get("kinematic_viscosity_m2_s"))
    if kv_tr is not None and kv_tr > 0.0:
        visc_val = kv_tr * 1.0e6
        if not math.isfinite(visc_val):
            raise ValueError(
                "Overflow converting kinematic_viscosity_m2_s="
                f"{kv_tr!r} to cSt")
        ctx.visc_cst = visc_val
        ctx.has_explicit_visc = True


def _slice_fluid_frames(ctx, sf_idx, ef_idx):
    af_all = (ctx.fl_trace.get("audit_frames")
              if isinstance(ctx.fl_trace.get("audit_frames"), list) else [])
    if af_all:
        if 0 <= sf_idx < ef_idx <= len(af_all):
            ctx.af_used = af_all[sf_idx:ef_idx]
            ctx.cropped_trace = sf_idx > 0
        else:
            ctx.af_used = af_all
        if isinstance(ctx.af_used[0].get("strict"), dict):
            ctx.fl_strict = ctx.af_used[0]["strict"]
    mf_all = (ctx.fl_trace.get("motion_frames")
              if isinstance(ctx.fl_trace.get("motion_frames"), list) else [])
    if mf_all:
        if 0 <= sf_idx < ef_idx <= len(mf_all):
            ctx.mf_used = mf_all[sf_idx:ef_idx]
        else:
            ctx.mf_used = mf_all
        if ctx.mf_used and isinstance(ctx.mf_used[0].get("poses"), dict):
            ctx.fl_poses = ctx.mf_used[0]["poses"]


def _fluid_metadata(ctx):
    vid_p = Path(ctx.row.get("paired_mp4_path") or ctx.row.get("video", ""))
    meta_p = (vid_p.parent / "Meta.json"
              if str(vid_p) else Path("/nonexistent_meta.json"))
    ctx.mj_doc: dict[str, Any] = {}
    ctx.mj_recs: list[dict[str, Any]] = []
    if (isinstance(ctx.row.get("audit_frames"), list)
            and ctx.row["audit_frames"] and not ctx.af_used):
        ctx.af_used = ctx.row["audit_frames"]
        if isinstance(ctx.af_used[0].get("strict"), dict):
            ctx.fl_strict = ctx.af_used[0]["strict"]
    ctx.is_liquid_lift = ("carried_saucer" in ctx.fl_strict
                         or ctx.immersed_body == "dish"
                         or ctx.cfg_doc.get("surface_interaction") == "lift")
    ctx.is_fill = (ctx.hints.get("funnel", False)
                   or ("funnel" in ctx.fl_strict)
                   or (funnel_head(ctx.bodies) is not None))
    cg: dict[str, Any] = {}
    if not meta_p.is_file():
        return cg
    ctx.mj_doc = json.loads(meta_p.read_text(encoding="utf-8"))
    if isinstance(ctx.mj_doc.get("records"), list):
        ctx.mj_recs = ctx.mj_doc["records"]
    cg = (ctx.mj_doc.get("condition_geometry", {})
          if isinstance(ctx.mj_doc.get("condition_geometry"), dict) else {})
    cd = (ctx.mj_doc.get("condition_design", {})
          if isinstance(ctx.mj_doc.get("condition_design"), dict) else {})
    if not ctx.has_explicit_visc:
        _viscosity_from_meta(ctx, cg, cd)
    _task_hints_from_meta(ctx, cg)
    return cg


def _viscosity_from_meta(ctx, cg, cd):
    design = cg.get("design", {}) if isinstance(cg.get("design"), dict) else {}
    for cand_kv in (cg.get("kinematic_viscosity_m2_s"),
                    design.get("kinematic_viscosity_m2_s"),
                    cd.get("kinematic_viscosity_m2_s")):
        kv = ctx._finite_num(cand_kv)
        if kv is not None and kv > 0.0:
            visc_val = kv * 1.0e6
            if not math.isfinite(visc_val):
                raise ValueError(
                    "Overflow converting kinematic_viscosity_m2_s="
                    f"{kv!r} to cSt")
            ctx.visc_cst = visc_val
            ctx.has_explicit_visc = True
            return


def _task_hints_from_meta(ctx, cg):
    if ctx.fl_strict:
        return
    task_tag = (str(cg.get("task", "")) + " "
                + str(ctx.mj_doc.get("task", ""))).lower()
    if "lift" in task_tag:
        ctx.is_liquid_lift = True
    if "fill" in task_tag:
        ctx.is_fill = True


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


def _fluid_viscosity(ctx, cg):
    if not ctx.has_explicit_visc:
        sources = [ctx.rc_fluid_meta, ctx.drv_extra_meta, ctx.row,
                   ctx.fl_trace, ctx.src_json_doc, ctx.mj_doc, ctx.cfg_doc]
        for src in list(sources):
            if isinstance(src, dict):
                sources.extend(src.get(k) for k in
                               ("simulation", "fluid", "cf_design",
                                "condition_design"))
        if ctx.mj_doc:
            sources.extend((cg, cg.get("design")))
        calibrated = fluid_viscosity_from_metadata(*sources)
        if calibrated is not None and math.isfinite(calibrated) and calibrated > 0.0:
            ctx.visc_cst, ctx.has_explicit_visc = float(calibrated), True
    for lv_cand in (ctx.drv_extra_meta.get("liquid_volume_m3"),
                    ctx.row.get("liquid_volume_m3")):
        lv_f = ctx._finite_num(lv_cand)
        if lv_f is not None and lv_f > 0.0:
            ctx.liq_vol_m3 = lv_f


def _fluid_received_trace(ctx):
    if (ctx.af_used and "source" in ctx.fl_strict
            and "receiver" in ctx.fl_strict):
        _fluid_af_trace(ctx)
    elif (isinstance(ctx.src_json_doc, dict)
            and isinstance(ctx.src_json_doc.get("fixture_water_surface"), dict)):
        _fluid_reference_records(ctx)


def _fluid_af_trace(ctx):
    decl_rec0, decl_src0 = _initial_fractions(ctx)
    ctx.tf_af = np.array([
        float(f.get("time_s")) if ctx._finite_num(f.get("time_s")) is not None
        else i * (1.0 / 30.0)
        for i, f in enumerate(ctx.af_used)
    ], dtype=np.float64)
    if (ctx.cropped_trace and len(ctx.tf_af) > 0
            and float(ctx.tf_af[0]) > float(ctx.t_d[0]) + 1.0e-3):
        ctx.tf_af = ctx.tf_af - float(ctx.tf_af[0]) + float(ctx.t_d[0])
    f_rec_af = _strict_channel(ctx.af_used, "receiver")
    f_src_af = _strict_channel(ctx.af_used, "source")
    oc_af = _strict_channel(ctx.af_used, "outside_containers_fraction")
    q_in_af, f_rec_mono_af = _causal_fractions(ctx, f_rec_af, decl_rec0)
    ctx.f_rec_mono_d = ctx._causal_zoh_fl(
        ctx.tf_af, f_rec_mono_af, ctx.t_d, pre_val=decl_rec0)
    ctx.f_src_d = ctx._causal_zoh_fl(
        ctx.tf_af, f_src_af, ctx.t_d, pre_val=decl_src0)
    ctx.q_in_d = ctx._causal_zoh_fl(
        ctx.tf_af, q_in_af, ctx.t_d, pre_val=0.0)
    ctx.has_rec_trace = True


def _initial_fractions(ctx):
    decl_rec0 = 0.0
    for dr_cand in (ctx.drv_extra_meta.get("initial_received_fraction"),
                    ctx.row.get("initial_received_fraction")):
        dr_f = ctx._finite_num(dr_cand)
        if dr_f is not None and 0.0 <= dr_f <= 1.0:
            decl_rec0 = dr_f
    decl_src0 = float(np.clip(1.0 - decl_rec0, 0.0, 1.0))
    for ds_cand in (ctx.drv_extra_meta.get("source_initial_fraction"),
                    ctx.row.get("source_initial_fraction")):
        ds_f = ctx._finite_num(ds_cand)
        if ds_f is not None and 0.0 <= ds_f <= 1.0:
            decl_src0 = ds_f
    return decl_rec0, decl_src0


def _strict_channel(frames, key):
    values = [float(f.get("strict", {}).get(key, 0.0) or 0.0)
              for f in frames]
    return np.clip(np.nan_to_num(np.array(values, dtype=np.float64), nan=0.0),
                   0.0, 1.0)


def _causal_fractions(ctx, f_rec_af, decl_rec0):
    q_in_af = np.zeros(len(ctx.tf_af), dtype=np.float64)
    f_rec_mono_af = np.zeros(len(ctx.tf_af), dtype=np.float64)
    cur_max_r = decl_rec0
    cur_q = 0.0
    for k_a in range(len(ctx.tf_af)):
        cur_max_r = max(cur_max_r, float(f_rec_af[k_a]))
        f_rec_mono_af[k_a] = cur_max_r
        if k_a == 0:
            ctx.dt_k = max(float(ctx.tf_af[0] - ctx.t_d[0]), 1.0 / 30.0)
            df_k = (max(float(f_rec_mono_af[0]) - decl_rec0, 0.0)
                    if float(ctx.tf_af[0]) > float(ctx.t_d[0]) + 1.0e-5
                    else 0.0)
        else:
            ctx.dt_k = max(float(ctx.tf_af[k_a] - ctx.tf_af[k_a - 1]),
                           1.0e-3)
            df_k = max(float(f_rec_mono_af[k_a] - f_rec_mono_af[k_a - 1]),
                       0.0)
        dq_k = df_k / ctx.dt_k
        alpha_k = float(np.clip(ctx.dt_k / (ctx.dt_k + 0.0272727), 0.25, 0.92))
        cur_q = (1.0 - alpha_k) * cur_q + alpha_k * dq_k
        q_in_af[k_a] = cur_q
    return q_in_af, f_rec_mono_af


def _fluid_reference_records(ctx):
    rc_doc = ctx.src_json_doc["fixture_water_surface"].get(
        "reference_check", {})
    recs = rc_doc.get("records", []) if isinstance(rc_doc, dict) else []
    if not (isinstance(recs, list) and len(recs) >= 2):
        return
    fr0 = int(ctx.src_json_doc.get("first_row", 0) or 0)
    if len(recs) >= len(ctx.t_d):
        if len(recs) == len(ctx.t_d):
            recs_clip = recs
        elif fr0 + len(ctx.t_d) <= len(recs):
            recs_clip = recs[fr0:fr0 + len(ctx.t_d)]
        else:
            recs_clip = recs[-len(ctx.t_d):]
        t_rc = ctx.t_d
    else:
        recs_clip = recs
        t_rc = np.array([
            float(r["time_s"]) if ctx._finite_num(r.get("time_s")) is not None
            else i * (1.0 / 30.0)
            for i, r in enumerate(recs_clip)
        ], dtype=np.float64)
    f_rec_raw = np.clip(np.nan_to_num(np.array(
        [float(r.get("received_fraction", 0.0) or 0.0)
         for r in recs_clip], dtype=np.float64), nan=0.0), 0.0, 1.0)
    f_src_rc = np.clip(np.nan_to_num(np.array(
        [float(r.get("retained_fraction", 1.0) or 0.0)
         for r in recs_clip], dtype=np.float64), nan=0.0), 0.0, 1.0)
    oc_rc = np.clip(1.0 - f_rec_raw - f_src_rc, 0.0, 1.0)
    f_rec_mono_rc = np.maximum.accumulate(f_rec_raw)
    dt_rc = np.maximum(np.diff(t_rc, prepend=float(t_rc[0]) - 1.0 / 30.0),
                       1.0e-3)
    q_in_rc = lfilter([0.55], [1.0, -0.45], np.maximum(
        np.diff(f_rec_mono_rc, prepend=f_rec_mono_rc[0]), 0.0) / dt_rc)
    if len(t_rc) == len(ctx.t_d) and np.allclose(t_rc, ctx.t_d):
        ctx.f_rec_mono_d, ctx.f_src_d = f_rec_mono_rc, f_src_rc
        ctx.q_in_d = q_in_rc
    else:
        ctx.f_rec_mono_d = ctx._causal_zoh_fl(
            t_rc, f_rec_mono_rc, ctx.t_d, pre_val=0.0)
        ctx.f_src_d = ctx._causal_zoh_fl(
            t_rc, f_src_rc, ctx.t_d, pre_val=1.0)
        ctx.q_in_d = ctx._causal_zoh_fl(
            t_rc, q_in_rc, ctx.t_d, pre_val=0.0)
    ctx.has_rec_trace = True


def _fluid_window_flags(ctx):
    in_win = bool(np.any(ctx.in_win_d))
    ctx.has_win_pw = (in_win
                      and float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8)
    ctx.has_win_ee = (in_win
                      and float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-8)
    ctx.has_win_q = (ctx.has_rec_trace and in_win
                     and float(np.max(ctx.q_in_d[ctx.in_win_d])) > 1.0e-5)

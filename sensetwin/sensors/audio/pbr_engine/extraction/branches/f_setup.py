"""Deformation branch prelude and trajectory gating."""
from __future__ import annotations

import numpy as np
from ...evidence.materials import config_document

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp, _causal_zoh_at
from ...core.observation import DiscreteStrikeEvent


def _stage_deform_prelude(ctx):
    """Read trajectory samples and contact gating."""
    ctx.seed = ctx.continuum_seed
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-9))
    raw_traj = ctx.src_json_doc.get("samples") if isinstance(ctx.src_json_doc, dict) and isinstance(ctx.src_json_doc.get("samples"), list) else None
    ctx.valid_traj = [
        s for s in (raw_traj or ())
        if isinstance(s, dict) and isinstance(s.get("state"), dict) and ctx._finite_num(s.get("time_s")) is not None
    ]
    ctx.has_traj = len(ctx.valid_traj) >= 1
    ctx.t_tr = np.asarray([float(s["time_s"]) for s in ctx.valid_traj], dtype=np.float64) if ctx.has_traj else np.zeros(0, dtype=np.float64)
    ctx.st_tr = [s["state"] for s in ctx.valid_traj] if ctx.has_traj else []
    ctx.s0_tr = ctx.st_tr[0] if ctx.has_traj else {}
    ctx.no_c = np.asarray([bool(x.get("no_contact", False)) for x in ctx.st_tr], dtype=bool) if ctx.has_traj else np.zeros(0, dtype=bool)
    ctx.no_cut_tr = np.asarray([bool(x.get("no_cut", False)) for x in ctx.st_tr], dtype=bool) if ctx.has_traj else np.zeros(0, dtype=bool)
    def _advancing(vals: np.ndarray) -> np.ndarray:
        return np.diff(np.maximum.accumulate(vals), prepend=vals[0])
    ctx._advancing = _advancing
    has_traj_activity = False
    if ctx.has_traj:
        in_win_tr = (ctx.t_tr >= 0.0) & (ctx.t_tr < ctx.duration_s) & (~ctx.no_c)
        for k_coord in ("crack_front_m", "fracture", "split_angle_rad", "cut1", "cut2", "cut", "front_m", "opening", "compression", "rolled_front", "travel"):
            if k_coord in ctx.s0_tr and np.any(in_win_tr):
                mask_coord = in_win_tr & (~ctx.no_cut_tr) if k_coord in ("cut1", "cut2", "cut") else in_win_tr
                if np.any(mask_coord):
                    vals_c = np.asarray([float(x.get(k_coord, 0.0) or 0.0) for x in ctx.st_tr], dtype=np.float64)
                    if np.any(np.abs(np.diff(vals_c, prepend=vals_c[0]))[mask_coord] > 1.0e-7):
                        has_traj_activity = True
                        break
        if not has_traj_activity and "broken" in ctx.s0_tr:
            ctx.br_arr = np.asarray([bool(x.get("broken", False)) for x in ctx.st_tr], dtype=bool)
            if np.any(ctx.br_arr & np.r_[False, ~ctx.br_arr[:-1]]):
                has_traj_activity = True
    has_drv_soft = bool(np.any(ctx.in_win_d)) and (
        float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8 or float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-9
    )
    if not has_drv_soft and not has_traj_activity:
        raise SceneFinished(ctx.observation(mechanism_kind="soft_deform_fracture", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    held_pw_f = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(held_pw_f, 0.010)
    ctx.pw_48k[held_pw_f <= 0.0] = 0.0
    ctx.soft_slip_48k = np.zeros(0, dtype=np.float64)
    if ctx.has_traj and np.any(ctx.no_c):
        ctx.pw_d_contact = ctx.pw_d * (_causal_zoh_at(ctx.t_tr, (~ctx.no_c).astype(np.float64), ctx.t_d) > 0.5)
    else:
        ctx.pw_d_contact = ctx.pw_d
    def release_work(stamp, previous):
        right = np.minimum(np.r_[ctx.t_d[1:], ctx.duration_s], stamp)
        left = np.maximum(ctx.t_d, previous)
        return float(ctx.pw_d_contact @ np.maximum(right - left, 0.0))
    ctx.release_work = release_work
    def _meter_events(role: str) -> list[DiscreteStrikeEvent]:
        return [
            DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role=role)
            for i in ctx.nz_ee
        ]
    ctx._meter_events = _meter_events
    if ctx.has_traj:
        if np.any(ctx.no_c):
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, (~ctx.no_c).astype(np.float64), ctx.n_samples)
        if "upper_cloth_x_m" in ctx.s0_tr and "lower_cloth_x_m" in ctx.s0_tr:
            up = np.asarray([float(x.get("upper_cloth_x_m", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            lo = np.asarray([float(x.get("lower_cloth_x_m", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            tl = np.asarray([float(x.get("tool_x_m", up[i])) for i, x in enumerate(ctx.st_tr)], dtype=np.float64)
            pr = np.clip(np.asarray([float(x.get("pressure_fraction", 1.0)) for x in ctx.st_tr], dtype=np.float64), 0.0, 1.0)
            rel_ul = up - lo
            rel_tu = tl - up
            # Prepend initial offset so stationary cloth produces exact zero first-frame rub!
            distance = np.maximum(np.abs(np.diff(rel_ul, prepend=rel_ul[0])),
                                  np.abs(np.diff(rel_tu, prepend=rel_tu[0])))
            ctx.dt = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0]), 1./SR)
            act_tr = (distance*pr > 1.e-7) & ~ctx.no_c
            ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, distance/ctx.dt, ctx.n_samples)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, act_tr.astype(np.float64), ctx.n_samples)
        elif "rolled_front" in ctx.s0_tr or "travel" in ctx.s0_tr:
            coord_k = "travel" if "travel" in ctx.s0_tr else "rolled_front"
            tv = np.asarray([float(x.get(coord_k, 0.0)) for x in ctx.st_tr], dtype=np.float64)
            lf = np.asarray([float(x.get("lift", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            pr = np.asarray([float(x.get("pressure", 1.0)) for x in ctx.st_tr], dtype=np.float64)
            act_tr = (np.abs(np.diff(tv, prepend=tv[0])) > 1.0e-7) & (lf <= 1.0e-5) & (pr > 0.0) & (~ctx.no_c)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, act_tr.astype(np.float64), ctx.n_samples)
        elif "front_m" in ctx.s0_tr:
            fm = np.asarray([float(x.get("front_m", 0.0)) for x in ctx.st_tr], dtype=np.float64)
            dfm = ctx._advancing(fm)
            dt_tr = np.maximum(np.diff(ctx.t_tr, prepend=ctx.t_tr[0] - 1.0 / 30.0), 1.0e-4)
            peel_v = np.where((dfm > 1.0e-7) & (~ctx.no_c), dfm / dt_tr, 0.0)
            ctx.soft_slip_48k = _causal_hold_to_48k(ctx.t_tr, peel_v, ctx.n_samples)
            ctx.pw_48k *= _causal_hold_to_48k(ctx.t_tr, ((dfm > 1.0e-7) & (~ctx.no_c)).astype(np.float64), ctx.n_samples)
    from ...evidence.deformation import (
        cutting_contact,
        stock_scene,
        surface_properties,
    )
    ctx.setup = ctx.cfg_doc or (config_document(ctx.ev_files["scene_template_config"])
                        if ctx.ev_files.get("scene_template_config") else {})
    ctx.surface = surface_properties(ctx.row, stock_scene(ctx.canonical_root, ctx.row, ctx.src_json_doc), ctx.setup, ctx.s0_tr)
    def soft_observation(**fields):
        obs = ctx.observation(**fields)
        obs.scene_bodies = dict(obs.scene_bodies, deforming_surface=ctx.surface)
        return obs
    ctx.soft_observation = soft_observation


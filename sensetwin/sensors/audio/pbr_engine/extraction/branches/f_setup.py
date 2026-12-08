"""Deformation branch prelude and trajectory gating."""
from __future__ import annotations

import numpy as np

from ...evidence.materials import config_document
from ..context import SceneFinished
from .f_motion import (
    _install_meter_events,
    _install_release_work,
    _soft_motion_gating,
    _soft_power,
)

_TRAJ_KEYS = (
    "crack_front_m",
    "fracture",
    "split_angle_rad",
    "cut1",
    "cut2",
    "cut",
    "front_m",
    "opening",
    "compression",
    "rolled_front",
    "travel",
)
_CUT_KEYS = {"cut1", "cut2", "cut"}


def _trajectory_samples(ctx):
    """Valid trajectory state samples and the advancing-front helper."""
    ctx.seed = ctx.continuum_seed
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-9))
    doc = ctx.src_json_doc
    raw_traj = None
    if isinstance(doc, dict) and isinstance(doc.get("samples"), list):
        raw_traj = doc["samples"]
    ctx.valid_traj = [
        s
        for s in (raw_traj or ())
        if isinstance(s, dict)
        and isinstance(s.get("state"), dict)
        and ctx._finite_num(s.get("time_s")) is not None
    ]
    ctx.has_traj = len(ctx.valid_traj) >= 1
    if ctx.has_traj:
        ctx.t_tr = np.asarray(
            [float(s["time_s"]) for s in ctx.valid_traj],
            dtype=np.float64,
        )
        ctx.st_tr = [s["state"] for s in ctx.valid_traj]
        ctx.no_c = np.asarray(
            [bool(x.get("no_contact", False)) for x in ctx.st_tr],
            dtype=bool,
        )
        ctx.no_cut_tr = np.asarray(
            [bool(x.get("no_cut", False)) for x in ctx.st_tr],
            dtype=bool,
        )
    else:
        ctx.t_tr = np.zeros(0, dtype=np.float64)
        ctx.st_tr = []
        ctx.no_c = np.zeros(0, dtype=bool)
        ctx.no_cut_tr = np.zeros(0, dtype=bool)
    ctx.s0_tr = ctx.st_tr[0] if ctx.has_traj else {}

    def advancing(vals):
        return np.diff(np.maximum.accumulate(vals), prepend=vals[0])

    ctx._advancing = advancing


def _traj_activity(ctx):
    """Whether the trajectory records a coordinated cut or break."""
    if not ctx.has_traj:
        return False
    in_win = (ctx.t_tr >= 0.0) & (ctx.t_tr < ctx.duration_s) & (~ctx.no_c)
    for key in _TRAJ_KEYS:
        if key not in ctx.s0_tr or not np.any(in_win):
            continue
        mask = in_win
        if key in _CUT_KEYS:
            mask = in_win & (~ctx.no_cut_tr)
        if not np.any(mask):
            continue
        vals = np.asarray(
            [float(x.get(key, 0.0) or 0.0) for x in ctx.st_tr],
            dtype=np.float64,
        )
        delta = np.abs(np.diff(vals, prepend=vals[0]))
        if np.any(delta[mask] > 1.0e-7):
            return True
    if "broken" not in ctx.s0_tr:
        return False
    ctx.br_arr = np.asarray(
        [bool(x.get("broken", False)) for x in ctx.st_tr],
        dtype=bool,
    )
    return bool(np.any(ctx.br_arr & np.r_[False, ~ctx.br_arr[:-1]]))


def _driver_soft(ctx):
    if not np.any(ctx.in_win_d):
        return False
    peak = float(np.max(ctx.pw_d[ctx.in_win_d]))
    energy = float(np.sum(ctx.ee_d[ctx.in_win_d]))
    return peak > 1.0e-8 or energy > 1.0e-9


def _gate_soft_scene(ctx, traj_activity):
    """Reject a scene with neither driver work nor trajectory activity."""
    if traj_activity or _driver_soft(ctx):
        return
    obs = ctx.observation(
        mechanism_kind="soft_deform_fracture",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=True,
    )
    raise SceneFinished(obs)

def _install_soft_observation(ctx):
    """Attach the deforming surface to every soft observation."""
    from ...evidence.deformation import stock_scene, surface_properties

    ctx.setup = ctx.cfg_doc
    if not ctx.setup and ctx.ev_files.get("scene_template_config"):
        ctx.setup = config_document(ctx.ev_files["scene_template_config"])
    template = stock_scene(ctx.canonical_root, ctx.row, ctx.src_json_doc)
    ctx.surface = surface_properties(
        ctx.row,
        template,
        ctx.setup,
        ctx.s0_tr,
    )

    def soft_observation(**fields):
        obs = ctx.observation(**fields)
        obs.scene_bodies = dict(
            obs.scene_bodies,
            deforming_surface=ctx.surface,
        )
        return obs

    ctx.soft_observation = soft_observation


def _stage_deform_prelude(ctx):
    """Read trajectory samples and contact gating."""
    _trajectory_samples(ctx)
    activity = _traj_activity(ctx)
    _gate_soft_scene(ctx, activity)
    _soft_power(ctx)
    _install_release_work(ctx)
    _install_meter_events(ctx)
    _soft_motion_gating(ctx)
    _install_soft_observation(ctx)

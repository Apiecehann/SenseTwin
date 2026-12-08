"""Joint evidence branch: archive, kinematics and mechanism dispatch."""
from __future__ import annotations

import math
import numpy as np

from ..context import SceneFinished
from ..channels import _sidecar_metadata
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp, _causal_zoh_at
from ..kinematics import _drawer_stops
from .c_joint_families import _finish_hinge, _finish_keyway, _finish_thread


def _stage_joint_prelude(ctx):
    """Mask driver activity before joint mechanisms."""
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx.has_drv_activity = bool(np.any(ctx.in_win_d)) and (
        float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8 or float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-8
    )
    def _local_dt(ts: np.ndarray, k: int, default_dt: float = 1.0 / 60.0) -> float:
        if k > 0 and k < len(ts):
            d = float(ts[k] - ts[k - 1])
            if math.isfinite(d) and d > 0.0:
                return d
        return default_dt
    ctx._local_dt = _local_dt
    ctx.held_pw_j = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.held_pw_j, 0.008)
    ctx.pw_48k[ctx.held_pw_j <= 0.0] = 0.0


def _stage_joint_archive(ctx):
    """Open the joint evidence archive."""
    ctx.jz = ctx.files.enter_context(np.load(ctx.joint_npz_path, allow_pickle=True))


def _stage_joint_channels(ctx):
    """Read signed velocity channels from the archive."""
    ctx.sv_signed = np.nan_to_num(np.asarray(ctx.jz["signed_velocity"], dtype=np.float64), nan=0.0)
    ctx.sv = np.abs(ctx.sv_signed)


def _stage_joint_mechanisms(ctx):
    """Resolve the joint kinematics per mechanism family."""
    ctx.t_j = ctx._sidecar_times(ctx.jz, len(ctx.sv), 30.0, "Joint")
    jm = _sidecar_metadata(ctx.jz)
    in_win_j = (ctx.t_j >= 0.0) & (ctx.t_j < ctx.duration_s)
    def normal_from_work(speed, active):
        if "recorded_load_n" in ctx.jz.files:
            measured = np.maximum(np.nan_to_num(np.asarray(ctx.jz["recorded_load_n"], dtype=np.float64), nan=0.0), 0.0)
            if len(measured) == len(ctx.t_j):
                return np.where(active, _causal_hold_to_48k(ctx.t_j, measured, ctx.n_samples), 0.0)
        traction = np.abs(speed) * ctx.contact_mu
        inferred = np.divide(ctx.pw_48k, traction, out=np.zeros_like(traction), where=active & (traction > 0.0))
        # In absence of a measured clamp force, gravity supplies the preload.
        return np.minimum(inferred, ctx.mass_kg*9.81)
    ctx.normal_from_work = normal_from_work
    if "drawer" in ctx.ch_mats_flat or "runner" in ctx.ch_mats_flat:
        _finish_drawer(ctx, in_win_j)
    if "thread" in ctx.ch_mats_flat or "screw" in ctx.ch_mats_flat:
        _finish_thread(ctx, in_win_j, jm)
    if "key" in ctx.ch_mats_flat or "mortise" in ctx.ch_mats_flat:
        _finish_keyway(ctx, in_win_j, jm)
    if "hinge" in ctx.scene_keys or "hinge" in ctx.ch_mats_flat:
        _finish_hinge(ctx, in_win_j, jm)


def _finish_drawer(ctx, in_win_j):
    """Emit the wood drawer stop observation."""
    act_dr = in_win_j & (ctx.sv > 0.0012)
    if not np.any(act_dr) and not ctx.has_drv_activity:
        raise SceneFinished(ctx.observation(mechanism_kind="joint_lugre_and_seal", joint_submode="wood_drawer", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    vs_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_j, ctx.sv_signed * act_dr, ctx.n_samples), 0.012)
    act_dr_48k = _causal_hold_to_48k(ctx.t_j, act_dr.astype(np.float64), ctx.n_samples) > 0.5
    vs_48k[~act_dr_48k] = 0.0
    fn_48k = ctx.normal_from_work(vs_48k, act_dr_48k)
    limits = ctx.jz.get("joint_limits_m", ctx.bodies.get("drawer", {}).get("joint_limits_m"))
    if limits is None and ctx.cfg_doc.get("open_distance"):
        limits = (-float(ctx.cfg_doc["open_distance"]), 0.)
    if limits is None and ctx.bodies.get("drawer"):
        # The authored closed position remains a known limit even
        # when a partial asset inventory omits the open stop.
        limits = (-math.inf, 0.)
    ctx.pos = ctx.jz.get("joint_position_m", ctx.jz.get("joint_position"))
    ctx.events = _drawer_stops(ctx.t_j[in_win_j], ctx.sv_signed[in_win_j], ctx.mass_kg, limits,
                          ctx.pos[in_win_j] if ctx.pos is not None else None,
                          tolerance=ctx.cfg_doc.get("closed_tolerance", 0.))
    raise SceneFinished(ctx.observation(
        mechanism_kind="joint_lugre_and_seal",
        joint_submode="wood_drawer",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        primary_material="wood_drawer_runner",
        secondary_material="wood_medium",
        load_n_48k=fn_48k,
        slip_speed_48k=vs_48k,
        power_w_48k=ctx.pw_48k,
        events=ctx.events,
        provenance_note="close_miked_wood_drawer_lugre",
    ))

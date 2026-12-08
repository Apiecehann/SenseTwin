"""Granular arrival branch: scene setup and the continuum seed."""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np

from ....evidence.materials import config_document
from ...context import SceneFinished
from ...dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...evidence_index import _lookup_arrival_proxy_by_sha


def _stage_continuum_seed(ctx):
    """Share the continuum seed."""
    materials = tuple(sorted(set(ctx.gen_chs)))
    ctx.continuum_seed = zlib.crc32(repr(materials).encode("utf-8"))


def _stage_granular_scene(ctx):
    """Resolve the granular scene setup."""
    from ...granular.solver import solver_contacts
    ctx.seed = ctx.continuum_seed
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    ctx.arr_obs = _arrival_records(ctx)
    scene = ctx.src_json_doc or {}
    motion = ctx.ev_files.get("motion_json")
    if not _has_source_geometry(scene):
        anchor = {"_resolved_path": str(motion)} if motion else ctx.src_json_doc
        scene = stock_scene_for(ctx, anchor)
    motion = _resolve_motion(ctx, scene, motion)
    if _has_source_geometry(scene) and motion:
        ctx.obs = ctx.observation(
            mechanism_kind="granular_flow", duration_s=ctx.duration_s,
            n_samples=ctx.n_samples, seed=ctx.seed)
        samples = config_document(motion).get("samples", [])
        solved = solver_contacts(
            ctx.obs, scene, samples, ctx.row, ctx.drv_extra_meta, ctx.gen_chs,
            ctx.t_d, ctx.pw_d, ctx.ee_d, ctx.arr_obs)
        if solved is not None:
            raise SceneFinished(solved)
    has_pos_arrival = _has_positive_arrival(ctx)
    has_win_drv = _has_driver_work(ctx)
    if not has_win_drv and not has_pos_arrival:
        raise SceneFinished(ctx.observation(
            mechanism_kind="granular_flow", duration_s=ctx.duration_s,
            n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-9))
    ctx.held_pw_e = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.held_pw_e, 0.015)
    ctx.sim_doc = _simulation_doc(ctx.src_json_doc)
    ctx.sim_bed_count = -1
    if "bed_count" in ctx.sim_doc:
        ctx.sim_bed_count = int(ctx.sim_doc["bed_count"])
    ctx.has_water_coupling = _water_coupling(ctx)


def _arrival_records(ctx):
    """Load and validate authored arrival proxies."""
    raw = _lookup_arrival_proxy_by_sha(
        ctx.vid_sha, src_json_doc=ctx.src_json_doc,
        extra_meta=ctx.drv_extra_meta, row=ctx.row,
        arrival_root=ctx.resources.get("arrivals"))
    if not isinstance(raw, list):
        return None
    valid = [rec for rec in raw
             if isinstance(rec, dict)
             and ctx._finite_num(rec.get("time_s")) is not None]
    return valid or None


def stock_scene_for(ctx, anchor):
    """Build the stock scene for a manifest without resolved source geometry."""
    from ....evidence.deformation import stock_scene
    row = dict(ctx.row, video_sha256=ctx.vid_sha)
    return stock_scene(ctx.canonical_root, row, anchor)


def _has_source_geometry(scene):
    """Check the resolved simulation source geometry."""
    simulation = scene.get("simulation")
    return (isinstance(simulation, dict)
            and bool(simulation.get("source_geometry")))


def _resolve_motion(ctx, scene, motion):
    """Resolve the authored motion document from manifest fallbacks."""
    src = ctx.src_json_doc
    if not motion and src and src.get("samples") and src.get("_resolved_path"):
        motion = Path(src["_resolved_path"])
    if not motion and scene.get("_resolved_path"):
        manifest = Path(scene["_resolved_path"])
        motion_name = manifest.stem + "_authored_robot_motion.json"
        candidate = manifest.parent/"evidence"/motion_name
        if candidate.is_file():
            motion = candidate
    return motion


def _has_positive_arrival(ctx):
    """Check for a positive kinetic arrival inside the duration."""
    for rec in ctx.arr_obs or ():
        time_s = float(rec["time_s"])
        energy_j = float(rec.get("kinetic_arrival_j", 0.0) or 0.0)
        if 0.0 <= time_s < ctx.duration_s and energy_j > 1.0e-8:
            return True
    return False


def _has_driver_work(ctx):
    """Check for driver power or event work inside the window."""
    if not bool(np.any(ctx.in_win_d)):
        return False
    peak_power = float(np.max(ctx.pw_d[ctx.in_win_d]))
    total_energy = float(np.sum(ctx.ee_d[ctx.in_win_d]))
    return peak_power > 1.0e-8 or total_energy > 1.0e-8


def _simulation_doc(src):
    """Return the simulation mapping when the source document carries one."""
    simulation = src.get("simulation", {}) if isinstance(src, dict) else {}
    return simulation if isinstance(simulation, dict) else {}


def _water_coupling(ctx):
    """Resolve explicit water coupling or fall back to the fluid channel."""
    for source in (ctx.drv_extra_meta, ctx.row, ctx.src_json_doc):
        if isinstance(source, dict):
            if source.get("water_coupling") is not None:
                return bool(source["water_coupling"])
    return "fluid" in ctx.ch_kinds

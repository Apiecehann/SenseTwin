"""Granular branch: scene setup and arrival budget."""
from __future__ import annotations

import math
import numpy as np
import re
import zlib
from ...evidence.materials import config_document
from ...material.si.catalog import resolve_si_material
from ...core.calibration import infer_coarse_dem_rate_scale
from pathlib import Path
from typing import Any

from ..context import SceneFinished
from ..regex import SR
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ..evidence_index import _lookup_arrival_proxy_by_sha
from ...core.observation import CausalSceneObservation, DiscreteStrikeEvent


def _stage_continuum_seed(ctx):
    """Share the continuum seed."""
    ctx.continuum_seed = zlib.crc32(repr(tuple(sorted(set(ctx.gen_chs)))).encode("utf-8"))


def _stage_granular_scene(ctx):
    """Resolve the granular scene setup."""
    ctx.seed = ctx.continuum_seed
    ctx.in_win_d = (ctx.t_d >= 0.0) & (ctx.t_d < ctx.duration_s)
    arr_obs_raw = _lookup_arrival_proxy_by_sha(ctx.vid_sha, src_json_doc=ctx.src_json_doc, extra_meta=ctx.drv_extra_meta,
                                              row=ctx.row, arrival_root=ctx.resources.get("arrivals"))
    ctx.arr_obs: list[dict[str, Any]] | None = None
    if isinstance(arr_obs_raw, list):
        valid_arr = []
        for ctx.rec in arr_obs_raw:
            if isinstance(ctx.rec, dict) and ctx._finite_num(ctx.rec.get("time_s")) is not None:
                valid_arr.append(ctx.rec)
        ctx.arr_obs = valid_arr if valid_arr else None
    from ...evidence.deformation import stock_scene
    from ..granular.solver import solver_contacts
    scene = ctx.src_json_doc or {}
    motion = ctx.ev_files.get("motion_json")
    if not isinstance(scene.get("simulation"), dict) or not scene["simulation"].get("source_geometry"):
        anchor = {"_resolved_path": str(motion)} if motion else ctx.src_json_doc
        scene = stock_scene(ctx.canonical_root, dict(ctx.row, video_sha256=ctx.vid_sha), anchor)
    if not motion and ctx.src_json_doc and ctx.src_json_doc.get("samples") and ctx.src_json_doc.get("_resolved_path"):
        motion = Path(ctx.src_json_doc["_resolved_path"])
    if not motion and scene.get("_resolved_path"):
        manifest = Path(scene["_resolved_path"])
        candidate = manifest.parent/"evidence"/(manifest.stem+"_authored_robot_motion.json")
        if candidate.is_file():
            motion = candidate
    if isinstance(scene.get("simulation"), dict) and scene["simulation"].get("source_geometry") and motion:
        ctx.obs = ctx.observation(mechanism_kind="granular_flow", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed)
        solved = solver_contacts(ctx.obs, scene, config_document(motion).get("samples", []), ctx.row,
                                 ctx.drv_extra_meta, ctx.gen_chs, ctx.t_d, ctx.pw_d, ctx.ee_d, ctx.arr_obs)
        if solved is not None:
            raise SceneFinished(solved)
    has_pos_arrival = bool(
        ctx.arr_obs and any(
            0.0 <= float(x["time_s"]) < ctx.duration_s and float(x.get("kinetic_arrival_j", 0.0) or 0.0) > 1.0e-8
            for x in ctx.arr_obs
        )
    )
    has_win_drv = bool(np.any(ctx.in_win_d)) and (
        float(np.max(ctx.pw_d[ctx.in_win_d])) > 1.0e-8 or float(np.sum(ctx.ee_d[ctx.in_win_d])) > 1.0e-8
    )
    if not has_win_drv and not has_pos_arrival:
        raise SceneFinished(ctx.observation(mechanism_kind="granular_flow", duration_s=ctx.duration_s, n_samples=ctx.n_samples, seed=ctx.seed, verified_non_contact=True))
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-9))
    ctx.held_pw_e = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.held_pw_e, 0.015)
    ctx.sim_doc = ctx.src_json_doc.get("simulation", {}) if isinstance(ctx.src_json_doc, dict) and isinstance(ctx.src_json_doc.get("simulation"), dict) else {}
    ctx.sim_bed_count = int(ctx.sim_doc["bed_count"]) if "bed_count" in ctx.sim_doc else -1
    wc_explicit = None
    for wc_src in (ctx.drv_extra_meta, ctx.row, ctx.src_json_doc):
        if isinstance(wc_src, dict) and "water_coupling" in wc_src and wc_src["water_coupling"] is not None:
            wc_explicit = bool(wc_src["water_coupling"])
            break
    ctx.has_water_coupling = wc_explicit if wc_explicit is not None else ("fluid" in ctx.ch_kinds)


def _stage_arrival_budget(ctx):
    """Allocate arrival packets to strikes."""
    resolved_particles = [
        body for name, body in sorted(ctx.bodies.items())
        if re.fullmatch(r"(?:bead|heap|scoop|rake)_\d+", name) and body.get("dims_m")
    ]
    ctx.resolved_particle_mat = resolved_particles[0].get("material") if resolved_particles else None
    ctx.src_geom_r = None
    if isinstance(ctx.sim_doc.get("source_geometry"), dict):
        ctx.src_geom_r = ctx._finite_num(ctx.sim_doc["source_geometry"].get("radius"))
    def _apply_arrival_budget(base_obs: CausalSceneObservation) -> CausalSceneObservation:
        """Apply coarse DEM scaling & strictly causal arrival reconciliation without erasing independent work."""
        if ctx.resolved_particle_mat:
            base_obs.primary_material = ctx.resolved_particle_mat
        if base_obs.grain_radius_m is None and ctx.src_geom_r is not None and ctx.src_geom_r > 0.0:
            base_obs.grain_radius_m = ctx.src_geom_r
        sources = (ctx.sim_doc, ctx.drv_extra_meta.get("simulation"), ctx.drv_extra_meta,
                   ctx.row.get("simulation"), ctx.row, ctx.src_json_doc)
        radius = next((ctx._finite_num(src.get("sim_grain_radius_m")) for src in sources
                       if isinstance(src, dict) and ctx._finite_num(src.get("sim_grain_radius_m")) is not None), None)
        if radius is not None and radius > 0.0:
            grain = resolve_si_material(base_obs.primary_material)
            # Never divide sim_grain_radius_m by itself when obs.grain_radius_m came from the DEM collider;
            # scale coarse particle mass down consistently by 1 / grain_rate_scale so physical density is preserved!
            converted_from_coarse = (
                base_obs.sim_grain_radius_m is not None
                and math.isclose(radius, base_obs.sim_grain_radius_m, rel_tol=1.0e-3)
                and grain.grain_radius_m > 0.0
            )
            if converted_from_coarse:
                true_r = grain.grain_radius_m
                base_obs.grain_radius_m = true_r
            else:
                true_r = base_obs.grain_radius_m or grain.grain_radius_m or 0.004
            base_obs.grain_rate_scale = infer_coarse_dem_rate_scale(radius, true_r)
            if base_obs.grain_rate_scale > 1.0 and base_obs.grain_mass_kg is not None:
                if (
                    converted_from_coarse
                    or (base_obs.sim_grain_mass_kg is not None
                        and math.isclose(base_obs.grain_mass_kg, base_obs.sim_grain_mass_kg, rel_tol=1.0e-3))
                ):
                    base_obs.grain_mass_kg = float(base_obs.grain_mass_kg) / float(base_obs.grain_rate_scale)
            if not len(base_obs.grain_rate_hz_48k):
                arrivals = np.zeros(ctx.n_samples, dtype=np.float64)
                if len(ctx.nz_ee):
                    for i in ctx.nz_ee:
                        sample = int(math.floor(float(ctx.t_d[i]) * SR))
                        if 0 <= sample < ctx.n_samples:
                            arrivals[sample] += SR
                elif ctx.arr_obs:
                    for x in ctx.arr_obs:
                        if float(x.get("kinetic_arrival_j", 0.0) or 0.0) > 1.0e-8:
                            sample = int(math.floor(float(x["time_s"]) * SR))
                            if 0 <= sample < ctx.n_samples:
                                arrivals[sample] += SR
                base_obs.grain_rate_hz_48k = _causal_one_pole_lp(arrivals, 0.018)
        if not ctx.arr_obs:
            return base_obs

        # Sort arrivals chronologically and reconcile strikes causally without retroactively debiting past bed power.
        sorted_ar = sorted(ctx.arr_obs, key=lambda x: float(x["time_s"]))
        t_ar = np.asarray([float(x["time_s"]) for x in sorted_ar], dtype=np.float64)
        e_ar_orig = np.maximum(np.asarray([float(x.get("kinetic_arrival_j", 0.0) or 0.0) for x in sorted_ar], dtype=np.float64), 0.0)
        has_any_proxy_j = bool(np.any(e_ar_orig > 1.0e-9))
        if not has_any_proxy_j:
            return base_obs

        pkt_len = SR // 30
        pkt_dur = float(pkt_len) / float(SR)
        # Build causal arrival timeline incrementally so a strike at `te` can ONLY debit
        # packets that have ALREADY arrived (`tk_a <= te`) — never future arrival packets!
        raw_bed_pw_48k = np.zeros(ctx.n_samples, dtype=np.float64)
        covered = np.zeros(ctx.n_samples, dtype=bool)
        valid_pkts = [
            (float(tk_a), float(ek_a))
            for tk_a, ek_a in zip(t_ar, e_ar_orig)
            if 0.0 <= float(tk_a) < ctx.duration_s and float(ek_a) > 0.0
        ]
        pkt_cursor = 0

        def _deposit_up_to(t_limit: float) -> None:
            while pkt_cursor < len(valid_pkts) and valid_pkts[pkt_cursor][0] <= t_limit + 1.0e-12:
                tk_a, ek_a = valid_pkts[pkt_cursor]
                pkt_cursor += 1
                s0 = int(math.floor(tk_a * SR))
                s1 = min(ctx.n_samples, s0 + pkt_len)
                if s1 > s0:
                    covered[s0:s1] = True
                    raw_bed_pw_48k[s0:s1] += ek_a * float(SR) / float(pkt_len)

        def _debit_unemitted_bed(te: float, desired_j: float) -> float:
            """Debit up to desired_j strictly from unemitted work of ALREADY-arrived packets (tk_a <= te)."""
            _deposit_up_to(te)
            s_te = int(math.floor(te * SR))
            s_hi = min(ctx.n_samples, s_te + pkt_len)
            if s_te < 0 or s_te >= s_hi:
                return 0.0
            avail_j = float(np.sum(raw_bed_pw_48k[s_te:s_hi]) / SR)
            if avail_j <= 1.0e-12:
                return 0.0
            take_j = min(desired_j, avail_j)
            keep_frac = max(0.0, 1.0 - take_j / avail_j)
            raw_bed_pw_48k[s_te:s_hi] *= keep_frac
            return take_j

        arr_events: list[DiscreteStrikeEvent] = [
            ev for ev in base_obs.events if ev.event_role in {"set_down", "water_slap", "dry_chute_grain"}
        ]
        keep_existing = base_obs.granular_submode in {"block_drop", "cup_shake"} and len(base_obs.events) > len(ctx.nz_ee)
        if keep_existing:
            arr_events = sorted(base_obs.events, key=lambda e: e.time_s)
            for ev in arr_events:
                if ev.event_role == "grain" and ev.energy_j > 0.0:
                    _debit_unemitted_bed(ev.time_s, float(ev.energy_j))
        else:
            for i in ctx.nz_ee:
                te = float(ctx.t_d[i])
                if te < 0.0 or te >= ctx.duration_s or any(abs(ev.time_s - te) < 1.0e-4 for ev in arr_events):
                    continue
                desired_j = float(ctx.ee_d[i])
                alloc_j = _debit_unemitted_bed(te, desired_j)
                if alloc_j > 1.0e-9:
                    arr_events.append(DiscreteStrikeEvent(time_s=te, energy_j=alloc_j, event_role="grain"))
                    continue
                if float(ctx.pw_d[i]) > 1.0e-5 and (pkt_cursor == 0 or te > valid_pkts[pkt_cursor - 1][0] + pkt_dur + 0.05):
                    arr_events.append(DiscreteStrikeEvent(time_s=te, energy_j=desired_j, event_role="grain"))
        # Deposit all remaining arrival packets after the last strike.
        _deposit_up_to(ctx.duration_s + 1.0)
        arr_events.sort(key=lambda x: x.time_s)

        bed_pw_48k = _causal_one_pole_lp(raw_bed_pw_48k, 0.010)
        # Preserve the full low-pass tail energy (never truncating at covered end!) while keeping
        # independent driver continuous power outside covered arrival packets.
        if len(base_obs.power_w_48k) == ctx.n_samples:
            has_indep = (base_obs.power_w_48k > 1.0e-9) & (~covered)
            base_obs.power_w_48k = np.where(has_indep, base_obs.power_w_48k, bed_pw_48k)
        else:
            base_obs.power_w_48k = bed_pw_48k
        base_obs.events = arr_events
        base_obs.provenance_note = f"{base_obs.primary_material}_arrival_{len(arr_events)}impacts"
        return base_obs
    ctx._apply_arrival_budget = _apply_arrival_budget


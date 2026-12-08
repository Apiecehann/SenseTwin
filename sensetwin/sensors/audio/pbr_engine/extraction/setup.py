"""Extraction prelude: driver clock, meters and observation factories."""
from __future__ import annotations

import json
import math
import numpy as np
from ..evidence.apply import apply_scene_geometry
from ..material.si.catalog import resolve_si_material
from numbers import Real
from pathlib import Path
from typing import Any

from .channels import (
    _matching_window,
    _resolve_sidecar_paths,
    _sidecar_metadata,
    compile_generic_channels,
)
from .regex import SR
from .contact_meter import _deterministic_physical_seed
from .evidence_index import _lookup_source_json_by_sha
from .evidence_paths import _find_evidence_files
from ..core.observation import CausalSceneObservation


def _stage_prelude(ctx):
    """Validate the request and load the driver clock."""
    if not isinstance(ctx.duration_s, (int, float)) or isinstance(ctx.duration_s, bool) or not math.isfinite(ctx.duration_s) or ctx.duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and positive, got {ctx.duration_s!r}")
    ctx.n_samples = max(1, int(round(float(ctx.duration_s) * SR)))
    ctx.canonical_root = Path(ctx.resources["canonical"])
    ctx.contacts_root = Path(ctx.resources["contacts"])
    ctx.ev_variant = str(ctx.row.get("evidence_variant") or ctx.row.get("variant") or "")
    ctx.ev_files = _find_evidence_files(ctx.canonical_root, ctx.row)
    ctx.gen_chs = compile_generic_channels(ctx.row, ctx.resources)
    ctx.ch_kinds = [k for k, _ in ctx.gen_chs]
    ctx.ch_mats_flat = " ".join(" ".join(ms) for _, ms in ctx.gen_chs).lower()
    ctx.t_d = np.asarray(ctx.drv["times"], dtype=np.float64)
    if ctx.t_d.ndim != 1 or len(ctx.t_d) == 0 or not np.all(np.isfinite(ctx.t_d)):
        raise ValueError("Driver 'times' must be a non-empty 1D array of finite timestamps")
    if len(ctx.t_d) > 1 and np.any(np.diff(ctx.t_d) < 0.0):
        raise ValueError("Driver 'times' must be monotonically non-decreasing")


def _stage_driver(ctx):
    """Align driver meters onto the audio clock."""
    def _aligned_driver_channel(name: str, clip_hi: float | None = None) -> tuple[np.ndarray, bool]:
        if name not in ctx.drv.files:
            return np.zeros_like(ctx.t_d), False
        arr = np.asarray(ctx.drv[name], dtype=np.float64)
        if arr.shape != ctx.t_d.shape:
            raise ValueError(f"Driver channel {name!r} shape {arr.shape} does not match times {ctx.t_d.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Driver channel {name!r} contains non-finite values")
        out = np.maximum(arr, 0.0)
        if clip_hi is not None:
            out = np.minimum(out, clip_hi)
        return out, True
    ctx.pw_d, ctx.has_pw_meter = _aligned_driver_channel("power_w")
    ctx.ee_d, ctx.has_ee_meter = _aligned_driver_channel("event_energy_j")
    ctx.br_d, ctx._ = _aligned_driver_channel("brightness", clip_hi=1.0)
    ctx.vid_sha = str(ctx.drv["video_sha256"].item()) if "video_sha256" in ctx.drv.files else str(ctx.row.get("video_sha256") or "")
    ctx.src_sha = str(ctx.drv["physical_source_sha256"].item()) if "physical_source_sha256" in ctx.drv.files else str(ctx.row.get("source_sha256") or "")
    ctx.drv_extra_meta: dict[str, Any] = {}
    for em_key in ("extra_meta_json", "extra_metadata_json"):
        if em_key in ctx.drv.files:
            try:
                parsed_em = json.loads(str(ctx.drv[em_key].item()))
                if isinstance(parsed_em, dict):
                    ctx.drv_extra_meta.update(parsed_em)
            except Exception:
                pass
    if isinstance(ctx.row.get("extra_meta"), dict):
        ctx.drv_extra_meta.update(ctx.row["extra_meta"])
    ctx.src_json_doc = _lookup_source_json_by_sha(ctx.canonical_root, ctx.src_sha)
    if "config_json" not in ctx.ev_files and isinstance(ctx.src_json_doc, dict) and ctx.src_json_doc.get("_resolved_path"):
        rp = Path(str(ctx.src_json_doc["_resolved_path"]))
        cand_cfgs = [
            rp.parent / f"{rp.stem.split('_')[0]}_config.json",
            rp.parent / "evidence" / f"{rp.stem}_config.json",
        ]
        for cc in cand_cfgs:
            if ctx.ev_variant and cc.name.split("_")[0] != ctx.ev_variant:
                continue
            if cc.is_file():
                ctx.ev_files["config_json"] = cc
                break
    drv_duration = float(ctx.drv["duration_s"].item()) if "duration_s" in ctx.drv else None
    def _finite_num(val) -> float | None:
        if not isinstance(val, bool) and isinstance(val, Real) and math.isfinite(val):
            return float(val)
        return None
    ctx._finite_num = _finite_num
    def _sidecar_times(z, n_len: int, default_fps: float, label: str) -> np.ndarray:
        if "times" in z.files:
            ts = np.asarray(z["times"], dtype=np.float64)
            if ts.ndim != 1 or len(ts) != n_len or not np.all(np.isfinite(ts)):
                raise ValueError(f"{label} sidecar 'times' must be 1D, finite, and match signal length")
            if n_len >= 2 and np.any(np.diff(ts) <= 0.0):
                raise ValueError(f"{label} sidecar 'times' must be strictly increasing")
            return ts
        fps = float(_sidecar_metadata(z).get("fps", default_fps))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid {label} capture cadence")
        return np.arange(n_len, dtype=np.float64) / fps
    ctx._sidecar_times = _sidecar_times
    first_row = ctx.drv["first_row"].item() if "first_row" in ctx.drv else ctx.row.get("first_row")
    if first_row is None and ctx.ev_files.get("recording_window"):
        window = json.loads(ctx.ev_files["recording_window"].read_text(encoding="utf8"))
        if ctx.vid_sha and ctx.vid_sha == window.get("video_sha256") and ctx.src_sha in {
                window.get("source_sha256"), window.get("trace_sha256"), window.get("selected_state_sha256")}:
            first_row = window.get("first_row", first_row)
    def matches(path, field):
        with np.load(path, allow_pickle=True) as side:
            signal = "signed_velocity" if field == "joint_npz_path" else "support_load_n"
            if signal not in side:
                return False
            meta = _sidecar_metadata(side)
            if not isinstance(meta.get("description", {}), dict):
                return False
            if not isinstance(meta.get("description", {}).get("geometry", {}), dict):
                return False
            if "fps" in meta:
                meta["fps"] = float(meta["fps"])
                if not math.isfinite(meta["fps"]) or meta["fps"] <= 0.:
                    return False
            required = [signal] if signal=="signed_velocity" else [signal, "slip_speed_m_s"]
            optional = ("signed_slip_velocity_m_s", "traversal_speed_m_s", "rotational_surface_speed_m_s",
                        "joint_position_m", "joint_position", "recorded_torque_nm", "torque_nm",
                        "angular_speed_rad_s")
            channels = required + [k for k in side.files if k in optional or k.endswith("_load_n")
                                   or k == "clamp_force_n"]
            size = len(side[signal])
            for name in set(channels):
                data = np.asarray(side[name], dtype=float)
                if data.shape != (size,) or not np.isfinite(data).all():
                    return False
            if signal=="signed_velocity":
                if meta.get("unit","m/s") not in {"rad/s", "m/s"}:
                    return False
                if meta.get("radius_m") is not None and (
                        not isinstance(meta["radius_m"], Real) or not math.isfinite(meta["radius_m"]) or meta["radius_m"] <= 0):
                    return False
            default_fps = 30. if signal=="signed_velocity" else 60.
            times = ctx._sidecar_times(side, size, default_fps, signal)
            if "times" not in side:
                meta.setdefault("fps", default_fps)
            duration = drv_duration or ctx.row.get("duration_s")
            return _matching_window(meta, times, duration, ctx.vid_sha, ctx.src_sha, first_row,
                                    timestamped="times" in side, render_duration=ctx.duration_s)
    ctx.contact_npz_path, ctx.joint_npz_path = _resolve_sidecar_paths(ctx.contacts_root, ctx.row, matches)
    if not ctx.ch_kinds and ctx.joint_npz_path.is_file():
        ctx.ch_kinds = ["joint"]


def _stage_observation_factories(ctx):
    """Build the observation factories shared by every branch."""
    ctx.seed = _deterministic_physical_seed((
        tuple(sorted(set(ctx.gen_chs))),
        round(float(ctx.mass_kg or 0.0), 5),
        round(float(ctx.contact_mu), 4),
        round(float(ctx.contact_kd), 2) if ctx.contact_kd is not None else None,
        tuple(sorted(ctx.scene_keys)),
    ))
    def _finalize_joint_observation(obs: CausalSceneObservation) -> CausalSceneObservation:
        if obs.mechanism_kind == "joint_lugre_and_seal" and obs.joint_submode == "cork_bottle":
            gauge = obs.vessel_floor_thickness_m
            for data in (ctx.src_json_doc, ctx.proto, ctx.cfg_doc, ctx.drv_extra_meta, ctx.row):
                if isinstance(data, dict):
                    vessel = data.get("bottle_geometry") or data.get("vessel_geometry") or data
                    if isinstance(vessel, dict):
                        measured_gauge = ctx._finite_num(vessel.get("wall_thickness_m"))
                        if measured_gauge and measured_gauge > 0:
                            gauge = measured_gauge
                    for prop in ("neck_radius_m", "neck_length_m", "cavity_volume_m3", "vessel_height_m"):
                        value = vessel.get(prop) if isinstance(vessel, dict) else None
                        val_f = ctx._finite_num(value)
                        if val_f is not None and val_f > 0.0:
                            setattr(obs, prop, val_f)
            # Cylindrical cavity equivalent, with the glass gauge supplied by
            # vessel evidence (the floor gauge is the fallback shell gauge).
            h = obs.vessel_height_m
            r = math.sqrt(obs.cavity_volume_m3/(math.pi*h))
            diameter = 2*(r+gauge)
            obs.vessel_radius_m = r
            obs.support_dims_m = (h, diameter, gauge)
            obs.target_mass_kg = resolve_si_material("glass").density_kg_m3*(
                math.pi*(r+gauge)**2*(h+gauge)-obs.cavity_volume_m3)
            obs.joint_radius_m = obs.neck_radius_m
        if (obs.mechanism_kind == "joint_lugre_and_seal" and not len(obs.slip_speed_48k)
                and len(obs.power_w_48k) and obs.joint_submode not in {"cantilever_pluck", "tape_measure", "screw_thread", "spring_latch"}):
            # Without a measured reaction/speed pair, take gravitational
            # preload as the normal force and infer slip from metered work.
            obs.load_n_48k = np.where(obs.power_w_48k > 0.0, obs.mass_kg * 9.81, 0.0)
            traction = obs.contact_mu * obs.load_n_48k
            obs.slip_speed_48k = np.divide(obs.power_w_48k, traction, out=np.zeros_like(traction), where=traction > 0.0)
        return obs
    ctx._finalize_joint_observation = _finalize_joint_observation
    def observation(*args, **fields):
        fields.setdefault("contact_mu", ctx.contact_mu)
        fields.setdefault("contact_kd", ctx.contact_kd)
        fields.update(ctx.geometry)
        if ctx.has_body_geometry:
            fields["mount_damping_override"] = ctx.mount_damping_ns_m
            if not fields.get("support_table_material") and not fields.get("separate_slide_surface"):
                fields["support_table_material"] = ctx.table_material
            if fields.get("secondary_shape") == "fixed_wall" and fields.get("support_table_material"):
                fields["slide_surface_material"] = fields["support_table_material"]
            obs = CausalSceneObservation(*args, **fields,
                                        scene_bodies=ctx.bodies,
                                        contact_materials=ctx.entries)
            obs.primary_shape_source = ('declared' if obs.primary_shape
                                        else '')
            obs.secondary_shape_source = ('declared' if obs.secondary_shape
                                          else '')
            return ctx._finalize_joint_observation(obs)
        obs = CausalSceneObservation(*args, **fields)
        obs.audit_geometry = bool(ctx.audit_geometry)
        apply_scene_geometry(obs, ctx.bodies, ctx.entries, ctx.hints)
        if obs.contact_kd is None and ctx.contact_kd is not None:
            obs.contact_kd = ctx.contact_kd
        if ctx.curved_arc_m is not None:
            obs.support_length_m = ctx.curved_arc_m
        return ctx._finalize_joint_observation(obs)
    ctx.observation = observation


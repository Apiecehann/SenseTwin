"""Impact branch: entry gates and the event document."""
from __future__ import annotations

import json
import numpy as np
from typing import Any

from ...context import SceneFinished
from ...evidence_paths import _measured_contact_loads
from ....core.observation import DiscreteStrikeEvent


def _stage_branch_gates(ctx):
    """Decide joint and deform eligibility from immutable setup."""
    ctx.is_mech_joint = (
        ctx.joint_npz_path.is_file()
        or ("joint" in ctx.ch_kinds)
        or ("hinge" in ctx.scene_keys)
        or ("plug" in ctx.scene_keys)
        or any(tok in ctx.ch_mats_flat for tok in ("retractable strip", "ratchet", "pawl", "spring steel", "steel beam", "cork", "screw", "thread", "mortise", "drawer", "hinge"))
    )
    ctx.is_deform_or_fracture = (
        ("deform" in ctx.ch_kinds)
        or ("fracture" in ctx.ch_kinds)
        or ("fabric" in ctx.ch_mats_flat)
        or ("woven" in ctx.ch_mats_flat and "elastic_rubber" not in ctx.ch_mats_flat)
        or ("knife" in ctx.scene_keys)
        or ("ceramic" in ctx.ch_mats_flat and "press" in ctx.ch_mats_flat)
    )
    ctx.ev_doc: dict[str, Any] | None = None
    if "events_json" in ctx.drv.files:
        try:
            parsed_ev_doc = json.loads(str(ctx.drv["events_json"].item()))
            if isinstance(parsed_ev_doc, dict):
                ctx.ev_doc = parsed_ev_doc
        except Exception:
            ctx.ev_doc = {}
    has_authored_ev_doc = bool(ctx.ev_doc is not None and (bool(ctx.ev_doc.get("events")) or "power_source" in ctx.ev_doc))
    is_non_rigid_ch = any(k in ctx.ch_kinds for k in ("granular", "deform", "fracture", "fluid", "liquid"))
    is_bare_rigid_impact = (
        not ctx.is_mech_joint
        and not ctx.is_deform_or_fracture
        and "impact" in ctx.ch_kinds
        and not is_non_rigid_ch
        and "bare basin" not in ctx.ch_mats_flat
    )
    ctx.immersed_body = ctx.hints.get("immersed_body")
    ctx.basin_impact = any(kind == "impact" and "basin" in pair for kind, pair in ctx.gen_chs)
    if ctx.basin_impact and not is_non_rigid_ch and ctx.immersed_body == "egg":
        # A filled calcite shell strikes the floor of an empty vessel. Generic
        # collision boxes carry the dimensions and inertia of the specimen.
        floor = ctx.bodies.get("support", {}).get("floor_dims_m")
        dry = ctx.observation("solid_block_slide_impact", ctx.duration_s, ctx.n_samples, ctx.seed,
                          events=[DiscreteStrikeEvent(float(t), float(e)) for t, e in zip(ctx.t_d, ctx.ee_d)
                                  if 0 <= t < ctx.duration_s and e > 0],
                          primary_material="eggshell", secondary_material="ceramic",
                          provenance_note="shell_on_empty_basin")
        dry.primary_shape = "solid_sphere"
        dry.primary_radius_m = min(dry.specimen_dims_m or (.043,)) / 2
        dry.primary_material = "eggshell"
        dry.secondary_material = ctx.hints.get("receiver") or "ceramic"
        dry.secondary_shape = "flat_plate"
        dry.secondary_dims_m = floor or (2*ctx.vessel_r_m, 2*ctx.vessel_r_m, ctx.vessel_floor_h_m)
        dry.secondary_is_static = True
        dry.support_boundary_b = "fixed_static"
        raise SceneFinished(dry)
    ctx.enter_branch_b = has_authored_ev_doc or is_bare_rigid_impact


def _stage_event_document(ctx):
    """Parse the authored event document and poses."""
    ctx.ev_doc = ctx.ev_doc or {}
    ctx.raw_evs = list(ctx.ev_doc.get("events", []))
    if not ctx.raw_evs and np.any(ctx.ee_d > 1.0e-8):
        ctx.raw_evs = [
            {"time_s": float(ctx.t_d[i]), "energy_j": float(ctx.ee_d[i])}
            for i in np.flatnonzero(ctx.ee_d > 1.0e-8)
            if 0.0 <= float(ctx.t_d[i]) < ctx.duration_s
        ]
    ctx.power_src = str(ctx.ev_doc.get("power_source", "none"))
    ctx.poses = None
    ctx.pose_names = []
    ctx.fps_states = 30.0
    if "states_npz" in ctx.ev_files:
        sz = ctx.files.enter_context(np.load(ctx.ev_files["states_npz"], allow_pickle=True))
        if "poses_xyzw" in sz.files:
            cand_poses = np.asarray(sz["poses_xyzw"], dtype=np.float64)
            if cand_poses.ndim == 3 and cand_poses.shape[0] > 0 and cand_poses.shape[1] >= 2 and cand_poses.shape[2] >= 7:
                ctx.poses = cand_poses
        if "object_order" in sz.files:
            ctx.pose_names = [str(n).lower() for n in sz["object_order"].astype(str)]
        ctx.fps_states = float(sz["fps"].item()) if "fps" in sz.files and float(sz["fps"].item()) > 0 else 30.0
        if isinstance(ctx.proto, dict) and ctx._finite_num(ctx.proto.get("cup_height_m")) is not None and float(ctx.proto["cup_height_m"]) > 0:
            ctx.vessel_h_m = float(ctx.proto["cup_height_m"])
        elif ctx.poses is not None and ctx.poses.shape[0] > 0 and ctx.is_open_vessel:
            ctx.vessel_h_m = float(np.clip(abs(ctx.poses[0, 0, 2] - 0.060), 0.075, 0.180))
    ctx.loads = {}
    if ctx.geometry.get("support_boundary_b") == "rail_supported":
        ctx.loads = _measured_contact_loads(ctx.sdoc.get("variants", {}).get(ctx.ev_variant, {}), ctx.ev_files)
    if ctx.geometry.get("support_boundary_b") == "rail_supported" and ctx.poses is not None and len(ctx.poses):
        # The fixture is centered under the slab. Positions in a state
        # capture are in scene coordinates. Use the simulator's standard
        # tabletop center unless the config specifies another location.
        if "support" in ctx.pose_names:
            table_cfg = ctx.cfg_doc.get("scene", {}).get("table", {})
            center = table_cfg.get("init_state", {}).get("pos") or (0.5, 0.0, -0.025)
            offset = ctx.poses[0, ctx.pose_names.index("support"), :2] - center[:2]
            ctx.geometry["fixture_offset_m"] = tuple(offset)
    ctx.event_bins = {e.get("bin_120hz") for e in ctx.raw_evs if e.get("bin_120hz") is not None}
    ctx.claimed_bins: set[int] = set()
    ctx.parsed_events: list[DiscreteStrikeEvent] = []


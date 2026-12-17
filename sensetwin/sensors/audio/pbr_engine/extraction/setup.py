"""Extraction prelude: driver clock, meters and observation factories."""
from __future__ import annotations

import math
import numpy as np
from ..evidence.apply import apply_scene_geometry
from ..material.si.catalog import resolve_si_material
from pathlib import Path

from .channels import (
    compile_generic_channels,
)
from .regex import SR
from .contact_meter import _deterministic_physical_seed
from .evidence_paths import _find_evidence_files
from ..core.observation import CausalSceneObservation
from ..evidence.friction_validation import resolve_observation_contact


def _seal_observation(ctx, submode, **fields):
    """Observation of a joint seal family with the clip bookkeeping fields."""
    return ctx.observation(
        mechanism_kind="joint_lugre_and_seal",
        joint_submode=submode,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        **fields)


def _non_contact_observation(ctx, mechanism_kind, **fields):
    """Observation of a clip whose declared mechanism never made contact."""
    return ctx.observation(
        mechanism_kind=mechanism_kind,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=True,
        **fields)


def _stage_prelude(ctx):
    """Validate the request and load the driver clock."""
    duration = ctx.duration_s
    message = f"duration_s must be finite and positive, got {duration!r}"
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError(message)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(message)
    ctx.n_samples = max(1, int(round(float(duration) * SR)))
    ctx.canonical_root = Path(ctx.resources["canonical"])
    ctx.contacts_root = Path(ctx.resources["contacts"])
    variant = ctx.row.get("evidence_variant") or ctx.row.get("variant")
    ctx.ev_variant = str(variant or "")
    ctx.ev_files = _find_evidence_files(ctx.canonical_root, ctx.row)
    ctx.gen_chs = compile_generic_channels(ctx.row, ctx.resources)
    ctx.ch_kinds = [k for k, _ in ctx.gen_chs]
    ctx.ch_mats_flat = " ".join(" ".join(ms) for _, ms in ctx.gen_chs).lower()
    ctx.t_d = np.asarray(ctx.drv["times"], dtype=np.float64)
    valid = ctx.t_d.ndim == 1 and len(ctx.t_d) > 0
    if not valid or not np.all(np.isfinite(ctx.t_d)):
        raise ValueError(
            "Driver 'times' must be a non-empty 1D array of finite "
            "timestamps"
        )
    if len(ctx.t_d) > 1 and np.any(np.diff(ctx.t_d) < 0.0):
        raise ValueError("Driver 'times' must be monotonically non-decreasing")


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
            resolve_observation_contact(obs)
            obs.primary_shape_source = ('declared' if obs.primary_shape
                                        else '')
            obs.secondary_shape_source = ('declared' if obs.secondary_shape
                                          else '')
            return ctx._finalize_joint_observation(obs)
        obs = CausalSceneObservation(*args, **fields)
        resolve_observation_contact(obs)
        obs.audit_geometry = bool(ctx.audit_geometry)
        apply_scene_geometry(obs, ctx.bodies, ctx.entries, ctx.hints)
        if obs.contact_kd is None and ctx.contact_kd is not None:
            obs.contact_kd = ctx.contact_kd
        if ctx.curved_arc_m is not None:
            obs.support_length_m = ctx.curved_arc_m
        return ctx._finalize_joint_observation(obs)
    ctx.observation = observation

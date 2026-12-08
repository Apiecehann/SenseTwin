"""Liquid branch: sub mode gates."""
from __future__ import annotations

import numpy as np
from ...evidence_geometry import receiver_floor_dims

from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp
from ...core.observation import DiscreteStrikeEvent


def _stage_fluid_gates(ctx):
    """Decide the liquid sub mode from immutable setup."""
    if not ctx.ch_kinds and not ctx.has_win_pw and not ctx.has_win_ee and not ctx.has_rec_trace:
        kind = "soft_deform_fracture" if any(k.startswith("piece_") for k in ctx.scene_keys) else "silent_contact"
        raise SceneFinished(ctx.observation(kind, ctx.duration_s, ctx.n_samples, ctx.seed, verified_non_contact=True))
    if not ctx.has_win_pw and not ctx.has_win_ee and not ctx.has_win_q:
        raise SceneFinished(ctx.observation(
            mechanism_kind="fluid_basin_stir",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            verified_non_contact=True,
            primary_material="water_coffee",
            secondary_material="ceramic",
            provenance_note="verified_aerial_non_contact",
        ))
    ctx.is_wall_stir = "wall_stir_cycles" in ctx.cfg_doc
    ctx.is_vessel_pour = (
        (("source" in ctx.fl_strict and "receiver" in ctx.fl_strict) and not ctx.is_fill)
        or (ctx.has_rec_trace and not ctx.is_fill)
        or ("pour_angle_sign" in ctx.cfg_doc and ctx.fl_trace is None)
        or ("pbf_records:" in ctx.drv_prov)
        or ("receiver cavity" in ctx.ch_mats_flat)
    )
    ctx.is_slosh = ("source" in ctx.fl_strict and "receiver" not in ctx.fl_strict and "SourceMotion" in ctx.fl_poses) or (
        "source" in ctx.fl_strict and "receiver" not in ctx.fl_strict and "carried_saucer" not in ctx.fl_strict and not ctx.has_win_ee
    )
    if ctx.immersed_body or ctx.basin_impact or ctx.is_wall_stir:
        ctx.is_vessel_pour = ctx.is_slosh = False
    elif "cup_receiver" in ctx.hints and not ctx.fl_strict and not ctx.has_rec_trace:
        ctx.is_slosh = not ctx.hints["cup_receiver"]
        ctx.is_vessel_pour = ctx.hints["cup_receiver"]
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-8))
    if ctx.is_liquid_lift:
        lift_visc = ctx.visc_cst
        emerge_d = np.ones_like(ctx.pw_d, dtype=np.float64)
        lift_evs = [
            DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="water_slap")
            for i in ctx.nz_ee
        ]
        if ctx.af_used and "carried_saucer" in ctx.fl_strict:
            oc_lift = np.nan_to_num(np.array([float(f.get("strict", {}).get("outside_containers_fraction", 0.0) or 0.0) for f in ctx.af_used], dtype=np.float64), nan=0.0)
            cs_lift = np.nan_to_num(np.array([float(f.get("strict", {}).get("carried_saucer", 0.0) or 0.0) for f in ctx.af_used], dtype=np.float64), nan=0.0)
            ctx.tf_af = np.array([
                float(f.get("time_s")) if ctx._finite_num(f.get("time_s")) is not None else i * (1.0 / 30.0)
                for i, f in enumerate(ctx.af_used)
            ], dtype=np.float64)
            if ctx.cropped_trace and len(ctx.tf_af) > 0 and float(ctx.tf_af[0]) > float(ctx.t_d[0]) + 1.0e-3:
                ctx.tf_af = ctx.tf_af - float(ctx.tf_af[0]) + float(ctx.t_d[0])
            # Unified breach criterion matching emergence ramp (0.0005 / 0.015).
            breach_sig = np.maximum(np.clip((oc_lift - 0.0005) / 0.0025, 0.0, 1.0), np.clip((cs_lift - 0.015) / 0.045, 0.0, 1.0))
            if float(np.max(breach_sig)) <= 0.0 and not lift_evs:
                raise SceneFinished(ctx.observation(
                    mechanism_kind="fluid_basin_stir",
                    fluid_submode="viscous_lift",
                    duration_s=ctx.duration_s,
                    n_samples=ctx.n_samples,
                    seed=ctx.seed,
                    verified_non_contact=True,
                    primary_material="water_coffee",
                    secondary_material="ceramic",
                    viscosity_cst=ctx.visc_cst,
                    provenance_note="submerged_non_breach_silent",
                ))
            emerge_d = ctx._causal_zoh_fl(ctx.tf_af, breach_sig, ctx.t_d, pre_val=0.0)
        elif len(ctx.mj_recs) >= 2 and isinstance(ctx.mj_recs[0].get("bounds_m"), list):
            z_top = np.array([float(r["bounds_m"][1][2]) for r in ctx.mj_recs], dtype=np.float64)
            t_mr = np.array([
                float(r["time_s"]) if ctx._finite_num(r.get("time_s")) is not None else i * (1.0 / 30.0)
                for i, r in enumerate(ctx.mj_recs)
            ], dtype=np.float64)
            z_bath0 = float(z_top[0])
            emerge_d = ctx._causal_zoh_fl(t_mr, np.clip((z_top - (z_bath0 + 0.008)) / 0.012, 0.0, 1.0), ctx.t_d, pre_val=0.0)

        pw_lift_d = np.minimum(ctx.pw_d, 0.22) * emerge_d
        ctx.raw_pw_48k = _causal_hold_to_48k(ctx.t_d, pw_lift_d, ctx.n_samples)
        ctx.pw_48k = _causal_one_pole_lp(ctx.raw_pw_48k, 0.055 if lift_visc < 25.0 else 0.095)
        ctx.pw_48k[ctx.raw_pw_48k <= 0.0] = 0.0
        ctx.submerged_mask = ctx.pw_48k > 1.0e-5
        ctx.flow_mod = np.where(ctx.submerged_mask, 0.65 if lift_visc < 25.0 else 0.42, 0.0)
        ctx.bub_rate_48k = np.where(ctx.submerged_mask & (lift_visc < 25.0), np.clip(18.0 * (ctx.pw_48k / 0.12), 0.0, 28.0), 0.0)
        raise SceneFinished(ctx.observation(
            mechanism_kind="fluid_basin_stir",
            fluid_submode="viscous_lift",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="heavy_oil" if lift_visc >= 50.0 else ("viscous_liquid" if lift_visc >= 12.0 else "water_coffee"),
            secondary_material="ceramic",
            viscosity_cst=lift_visc,
            power_w_48k=ctx.pw_48k,
            flow_mod_48k=ctx.flow_mod,
            bubble_rate_48k=ctx.bub_rate_48k,
            submerged_mask_48k=ctx.submerged_mask,
            events=lift_evs,
            provenance_note=f"viscous_film_lift_drain_{lift_visc:.0f}cSt",
        ))
    has_wet_surface = bool("fluid" in ctx.ch_kinds or "liquid" in ctx.ch_mats_flat or ctx.fl_strict)
    if (not has_wet_surface) and len(ctx.nz_ee) > 0 and not ctx.has_win_q:
        dry_evs = [DiscreteStrikeEvent(time_s=float(ctx.t_d[i]), energy_j=float(ctx.ee_d[i]), event_role="set_down") for i in ctx.nz_ee]
        floor_dims = ctx.bodies.get("support", {}).get("floor_dims_m") or receiver_floor_dims(
            ctx.cfg_doc.get("scene", {}).get("support", {}).get("spawn", {})
        )
        raise SceneFinished(ctx.observation(
            mechanism_kind="solid_block_slide_impact",
            primary_shape="solid_block",
            secondary_shape="flat_plate" if floor_dims else "thin_bowl_shell",
            secondary_dims_m=floor_dims,
            secondary_geometry_basis="collider_floor" if floor_dims else "inferred_basin",
            target_mass_kg=None,
            primary_dims_m=ctx.specimen_dims,
            mass_kg=ctx.mass_kg,
            secondary_is_static=True,
            support_boundary_b="fixed_static",
            secondary_radius_m=ctx.vessel_r_m,
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            primary_material="steel",
            secondary_material="steel" if "steel basin" in ctx.ch_mats_flat else "ceramic",
            power_w_48k=np.zeros(ctx.n_samples, dtype=np.float64),
            flow_mod_48k=np.zeros(ctx.n_samples, dtype=np.float64),
            bubble_rate_48k=np.zeros(ctx.n_samples, dtype=np.float64),
            submerged_mask_48k=np.zeros(ctx.n_samples, dtype=bool),
            events=dry_evs,
            provenance_note="dry_empty_vessel_impact_only",
        ))


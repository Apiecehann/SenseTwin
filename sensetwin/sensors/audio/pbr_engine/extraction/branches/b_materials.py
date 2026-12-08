"""Causal rigid impact variants and plan compilation."""
from __future__ import annotations

import math
import numpy as np
from ...evidence.materials import material_name
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k, _causal_one_pole_lp


def _stage_impact_variants(ctx):
    """Apply the rolling impact variant."""
    if "roll" in ctx.ch_kinds or "phenolic" in ctx.ch_mats_flat:
        roll_mats = next((ms for kind, ms in ctx.gen_chs if kind == "roll" and ms), ())
        striker = resolve_si_material(roll_mats[0] if roll_mats else "phenolic_sphere")
        surf_cand = resolve_si_material(roll_mats[1]) if len(roll_mats) > 1 else None
        # A sphere-on-sphere pair rolls on the supporting tabletop, never on the struck sphere.
        sec_is_sphere = (
            ctx.geometry.get("secondary_shape") == "solid_sphere"
            or ctx.bodies.get("support", {}).get("shape") == "solid_sphere"
        )
        if surf_cand is not None and not sec_is_sphere:
            ctx.surface = surf_cand
        else:
            ctx.surface = resolve_si_material(ctx.table_material or "hardwood")
        if sec_is_sphere:
            ctx.geometry.setdefault("support_table_material", ctx.surface.name)
        ctx.held_power = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
        ctx.pw_48k = _causal_one_pole_lp(ctx.held_power, 0.005)
        ctx.pw_48k[ctx.held_power <= 0.0] = 0.0
        if ctx.poses is not None and ctx.poses.shape[1] >= 2:
            ctx.t_p = np.arange(len(ctx.poses), dtype=np.float64) / ctx.fps_states
            ctx.ia = ctx.pose_names.index("specimen") if "specimen" in ctx.pose_names else 0
            ctx.ib = ctx.pose_names.index("support") if "support" in ctx.pose_names else (1 if ctx.ia == 0 else 0)
            ctx.dp0 = np.diff(ctx.poses[:, ctx.ia, :2], axis=0, prepend=ctx.poses[:1, ctx.ia, :2]) * ctx.fps_states
            ctx.dp1 = np.diff(ctx.poses[:, ctx.ib, :2], axis=0, prepend=ctx.poses[:1, ctx.ib, :2]) * ctx.fps_states
            if sec_is_sphere:
                # Both spheres roll over the stationary tabletop; measure rolling speed relative to table!
                ctx.v_tot = np.maximum(np.hypot(ctx.dp0[:, 0], ctx.dp0[:, 1]), np.hypot(ctx.dp1[:, 0], ctx.dp1[:, 1]))
            else:
                # Relative translational slip velocity against the supporting surface.
                rel_dp = ctx.dp0 - ctx.dp1
                ctx.v_tot = np.hypot(rel_dp[:, 0], rel_dp[:, 1])
            ctx.v_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_p, ctx.v_tot, ctx.n_samples), 0.005)
            ctx.v_48k = np.where(ctx.pw_48k > 1.0e-6, ctx.v_48k, 0.0)
        else:
            ctx.v_48k = ctx.pw_48k / max(ctx.contact_mu * ctx.mass_kg * 9.81, 1.0e-12)
        active_r = ctx.pw_48k > 1.0e-6
        ctx.load_48k = np.where(active_r, ctx.mass_kg * 9.81, 0.0)
        r_sph = ctx.spec_radius_m or (3.0 * ctx.mass_kg / (4.0 * math.pi * striker.density_kg_m3)) ** (1.0 / 3.0)
        raise SceneFinished(ctx.observation(
            mechanism_kind="solid_sphere_roll_collide",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            verified_non_contact=(not bool(np.any(active_r)) and len(ctx.parsed_events) == 0),
            primary_material=striker.name,
            secondary_material=ctx.surface.name,
            slide_surface_material=ctx.surface.name,
            support_length_m=ctx.table_length_m,
            table_dims_m=ctx.table_dims,
            contact_mu=ctx.contact_mu,
            contact_kd=ctx.contact_kd,
            mass_kg=ctx.mass_kg,
            rolling_radius_m=r_sph,
            load_n_48k=ctx.load_48k,
            travel_speed_48k=ctx.v_48k,
            power_w_48k=ctx.pw_48k,
            events=ctx.parsed_events,
            provenance_note="solid_sphere_roll_collision",
        ))


def _stage_impact_plan(ctx):
    """Compile the two body impact plan."""
    def _resolve_rigid_mat(raw_m: str, default_m: str) -> str:
        try:
            return resolve_si_material(raw_m).name
        except KeyError:
            return material_name(raw_m) or default_m
    ctx._resolve_rigid_mat = _resolve_rigid_mat
    ctx.p_mat_b = "hardwood"
    ctx.s_mat_b = "wood_medium"
    ctx.slide_surf_mat = ""
    pairs = [(k, ms) for k, ms in ctx.gen_chs if len(ms) >= 2]
    if pairs:
        impact_pair = next((ms for k, ms in pairs if k == "impact"), pairs[0][1])
        ctx.p_mat_b = ctx._resolve_rigid_mat(str(impact_pair[0]), "hardwood")
        ctx.s_mat_b = ctx._resolve_rigid_mat(str(impact_pair[1]), "wood_medium")
    for ck_i, cm_i in ctx.gen_chs:
        if ck_i == "slide" and len(cm_i) >= 2:
            ctx.slide_surf_mat = ctx._resolve_rigid_mat(str(cm_i[1]), ctx.s_mat_b)
            break
    if not ctx.slide_surf_mat:
        ctx.slide_surf_mat = ctx.s_mat_b
    def stock_length(name, mass, measured_density):
        mat = resolve_si_material(name)
        density = measured_density or (650.0 if mat.category == "wood" else mat.density_kg_m3)
        return (max(float(mass or 0.1), 1.0e-9) / density) ** (1.0 / 3.0)
    ctx.stock_length = stock_length
    ctx.len_a_m = ctx.stock_length(ctx.p_mat_b, ctx.mass_kg, ctx.source_density_kg_m3)
    ctx.len_b_m = ctx.stock_length(ctx.s_mat_b, ctx.target_mass_kg, ctx.source_density_kg_m3 if ctx.s_mat_b == ctx.p_mat_b else None)
    ctx.held_power = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    ctx.pw_48k = _causal_one_pole_lp(ctx.held_power, 0.004)
    ctx.pw_48k[ctx.held_power <= 0.0] = 0.0
    if ctx.poses is not None and ctx.geometry.get("slide_body_is_secondary") and "support" in ctx.pose_names:
        ctx.t_p = np.arange(len(ctx.poses), dtype=np.float64) / ctx.fps_states
        xy = ctx.poses[:, ctx.pose_names.index("support"), :2]
        ctx.v_tot = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=1) * ctx.fps_states
        ctx.v_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_p, ctx.v_tot, ctx.n_samples), 0.005)
        ctx.v_48k = np.where(ctx.pw_48k > 1.0e-6, ctx.v_48k, 0.0)
    elif ctx.poses is not None and ctx.poses.shape[1] >= 2:
        ctx.t_p = np.arange(len(ctx.poses), dtype=np.float64) / ctx.fps_states
        ctx.ia = ctx.pose_names.index("specimen") if "specimen" in ctx.pose_names else 0
        ctx.ib = ctx.pose_names.index("support") if "support" in ctx.pose_names else (1 if ctx.ia == 0 else 0)
        ctx.dp0 = np.diff(ctx.poses[:, ctx.ia, :2], axis=0, prepend=ctx.poses[:1, ctx.ia, :2]) * ctx.fps_states
        ctx.dp1 = np.diff(ctx.poses[:, ctx.ib, :2], axis=0, prepend=ctx.poses[:1, ctx.ib, :2]) * ctx.fps_states
        if (ctx.geometry.get("primary_shape") == ctx.geometry.get("secondary_shape") == "solid_block"
                and not ctx.geometry.get("secondary_is_static") and ctx.geometry.get("support_table_material")):
            ctx.v_tot = np.maximum(np.linalg.norm(ctx.dp0, axis=1), np.linalg.norm(ctx.dp1, axis=1))
        else:
            ctx.v_tot = np.linalg.norm(ctx.dp0 - ctx.dp1, axis=1)
        ctx.v_48k = _causal_one_pole_lp(_causal_hold_to_48k(ctx.t_p, ctx.v_tot, ctx.n_samples), 0.005)
        ctx.v_48k = np.where(ctx.pw_48k > 1.0e-6, ctx.v_48k, 0.0)
    else:
        ctx.v_48k = ctx.pw_48k / max(ctx.contact_mu * ctx.mass_kg * 9.81, 1.0e-12)
    ctx.active_slide = ctx.pw_48k > 1.0e-6
    ctx.pw_48k[~ctx.active_slide] = 0.0
    ctx.v_48k[~ctx.active_slide] = 0.0
    ctx.load_48k = np.where(ctx.active_slide, ctx.mass_kg * 9.81, 0.0)
    ctx.mech_b = (
        "hollow_vessel_nesting"
        if ("stainless" in ctx.p_mat_b.lower() and "stainless" in ctx.s_mat_b.lower())
        else "solid_block_slide_impact"
    )


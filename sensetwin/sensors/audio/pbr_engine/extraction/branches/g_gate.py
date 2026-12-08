"""Liquid branch: sub mode gates."""
from __future__ import annotations

import numpy as np

from ...core.observation import DiscreteStrikeEvent
from ...evidence.vessels import receiver_floor_dims
from ..context import SceneFinished
from .g_lift import _stage_liquid_lift


def _is_empty_contact(ctx):
    quiet = not ctx.ch_kinds and not ctx.has_win_pw and not ctx.has_win_ee
    return quiet and not ctx.has_rec_trace


def _empty_contact_kind(ctx):
    if any(k.startswith("piece_") for k in ctx.scene_keys):
        return "soft_deform_fracture"
    return "silent_contact"


def _is_aerial(ctx):
    return not ctx.has_win_pw and not ctx.has_win_ee and not ctx.has_win_q


def _aerial_observation(ctx):
    return ctx.observation(
        mechanism_kind="fluid_basin_stir",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=True,
        primary_material="water_coffee",
        secondary_material="ceramic",
        provenance_note="verified_aerial_non_contact",
    )


def _classify_fluid_mode(ctx):
    """Assign the wall-stir, pour and slosh submode flags."""
    ctx.is_wall_stir = "wall_stir_cycles" in ctx.cfg_doc
    source = "source" in ctx.fl_strict
    receiver = "receiver" in ctx.fl_strict
    ctx.is_vessel_pour = (
        ((source and receiver) and not ctx.is_fill)
        or (ctx.has_rec_trace and not ctx.is_fill)
        or ("pour_angle_sign" in ctx.cfg_doc and ctx.fl_trace is None)
        or ("pbf_records:" in ctx.drv_prov)
        or ("receiver cavity" in ctx.ch_mats_flat)
    )
    carried = "carried_saucer" in ctx.fl_strict
    ctx.is_slosh = (
        source and not receiver and "SourceMotion" in ctx.fl_poses
    ) or (
        source and not receiver and not carried and not ctx.has_win_ee
    )
    if ctx.immersed_body or ctx.basin_impact or ctx.is_wall_stir:
        ctx.is_vessel_pour = ctx.is_slosh = False
    elif _hinted_cup(ctx):
        ctx.is_slosh = not ctx.hints["cup_receiver"]
        ctx.is_vessel_pour = ctx.hints["cup_receiver"]


def _hinted_cup(ctx):
    if "cup_receiver" not in ctx.hints or ctx.fl_strict:
        return False
    return not ctx.has_rec_trace


def _has_wet_surface(ctx):
    wet = "fluid" in ctx.ch_kinds or "liquid" in ctx.ch_mats_flat
    return bool(wet or ctx.fl_strict)


def _is_dry_setdown(ctx):
    """A dry vessel struck by a solid block, with no liquid to displace."""
    if _has_wet_surface(ctx):
        return False
    return len(ctx.nz_ee) > 0 and not ctx.has_win_q


def _dry_setdown_observation(ctx):
    dry_evs = [
        DiscreteStrikeEvent(
            time_s=float(ctx.t_d[i]),
            energy_j=float(ctx.ee_d[i]),
            event_role="set_down",
        )
        for i in ctx.nz_ee
    ]
    scene = ctx.cfg_doc.get("scene", {})
    support_spawn = scene.get("support", {}).get("spawn", {})
    floor_dims = ctx.bodies.get("support", {}).get("floor_dims_m")
    if not floor_dims:
        floor_dims = receiver_floor_dims(support_spawn)
    basis = "collider_floor" if floor_dims else "inferred_basin"
    secondary_material = "ceramic"
    if "steel basin" in ctx.ch_mats_flat:
        secondary_material = "steel"
    empty = np.zeros(ctx.n_samples, dtype=np.float64)
    return ctx.observation(
        mechanism_kind="solid_block_slide_impact",
        primary_shape="solid_block",
        secondary_shape="flat_plate" if floor_dims else "thin_bowl_shell",
        secondary_dims_m=floor_dims,
        secondary_geometry_basis=basis,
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
        secondary_material=secondary_material,
        power_w_48k=empty.copy(),
        flow_mod_48k=empty.copy(),
        bubble_rate_48k=empty.copy(),
        submerged_mask_48k=np.zeros(ctx.n_samples, dtype=bool),
        events=dry_evs,
        provenance_note="dry_empty_vessel_impact_only",
    )


def _stage_fluid_gates(ctx):
    """Decide the liquid sub mode from immutable setup."""
    if _is_empty_contact(ctx):
        kind = _empty_contact_kind(ctx)
        observation = ctx.observation(
            kind,
            ctx.duration_s,
            ctx.n_samples,
            ctx.seed,
            verified_non_contact=True,
        )
        raise SceneFinished(observation)
    if _is_aerial(ctx):
        raise SceneFinished(_aerial_observation(ctx))
    _classify_fluid_mode(ctx)
    ctx.nz_ee = np.flatnonzero(ctx.in_win_d & (ctx.ee_d > 1.0e-8))
    if ctx.is_liquid_lift:
        _stage_liquid_lift(ctx)
    if _is_dry_setdown(ctx):
        raise SceneFinished(_dry_setdown_observation(ctx))

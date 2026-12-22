"""Impact branch: event packet parsing."""
from __future__ import annotations

import math
import re

import numpy as np

from ....evidence.vessels import tread_at_point
from ....material.si.catalog import resolve_si_material

from ...context import SceneFinished
from ...dsp import _causal_hold_to_48k
from ....core.contact_record import ContactRecord
from ....core.numeric import numeric
from ....core.observation import DiscreteStrikeEvent
from .loads import read_load_holds


def _stage_event_packets(ctx):
    """Read the driver event packets into strike events."""
    for event in ctx.raw_evs:
        _parse_event_packet(ctx, event)
    _finish_event_scene(ctx)


def _contact_summary(load_rec, time):
    return load_rec[:3] if load_rec and load_rec[3] <= time else ()


def _parse_event_packet(ctx, event):
    """Parse one raw event packet into a discrete strike event."""
    ctx.te = float(event["time_s"])
    if not math.isfinite(ctx.te) or ctx.te < 0.0 or ctx.te >= ctx.duration_s:
        return
    ej_raw = float(event.get("energy_j", 0.0))
    if not math.isfinite(ej_raw) or ej_raw < 0.0:
        return
    _record_strike(ctx, event, ej_raw)


def _record_strike(ctx, event, ej_raw):
    event_kd = event.get("contact_kd")
    step_index = _tread_index(event)
    offset = _pose_offset(ctx, event, step_index)
    dx_rel, dy_rel, r_xy, dz_rel, step_index = offset
    if event_kd is None and step_index is not None:
        event_kd = _tread_contact_kd(ctx, step_index)
    load_rec, holds = read_load_holds(ctx, event)
    summary = _contact_summary(load_rec, ctx.te)
    contact = ContactRecord.measured(ctx.te, summary, holds)
    ctx.parsed_events.append(
        DiscreteStrikeEvent(
            time_s=ctx.te,
            energy_j=ej_raw,
            v_impact_m_s=event.get("v_impact_m_s"),
            tau_c_s=event.get("contact_tau_s"),
            rel_r_xy_m=r_xy,
            event_role=event.get("kind", "primary"),
            contact_kd=event_kd,
            contact=contact,
            rel_dz_m=dz_rel,
            rel_dx_m=dx_rel,
            rel_dy_m=dy_rel,
        )
    )


def _tread_index(event):
    """Extract a stair-tread index from the event kind."""
    match = re.search(r"(?:^|[^a-z0-9])tread_?(\d+)(?:_|\b)",
                      str(event.get("kind", "")).lower())
    return int(match[1]) if match else None


def _tread_contact_kd(ctx, step_index):
    """Look up the contact dashpot authored on a tread collider."""
    for collider, props in ctx.entries.items():
        if re.search(rf"(?:^|/)tread_?{step_index}$", collider, re.I):
            return props.get("kd")
    return None


def _pose_offset(ctx, event, step_index):
    """Resolve the strike offset in the receiver frame and its tread index."""
    if ctx.poses is None or ctx.poses.shape[1] < 2:
        if ctx.is_open_vessel:
            return 0., 0., ctx.vessel_r_m, ctx.vessel_h_m, step_index
        return 0., 0., 0., 0., step_index
    return _local_offset(ctx, step_index)


def _local_offset(ctx, step_index):
    # Causal pose lookup: latest frame at or before strike time `te`.
    raw_frame = int(math.floor(ctx.te * ctx.fps_states + 1.0e-9))
    frame = min(max(raw_frame, 0), len(ctx.poses) - 1)
    ctx.ia, ctx.ib = _pose_pair_indices(ctx)
    receiver = ctx.poses[frame, ctx.ib, :7]
    striker = ctx.poses[frame, ctx.ia, :7]
    result = numeric(1001, receiver, striker, 4)
    rel = result[:3]
    if ctx.geometry:
        step_index = _geometry_offset(ctx, rel, result[3], step_index, frame)
    dx_rel = float(rel[0])
    dy_rel = float(rel[1])
    r_xy = float(math.hypot(dx_rel, dy_rel))
    dz_rel = float(rel[2])
    return dx_rel, dy_rel, r_xy, dz_rel, step_index


def _pose_pair_indices(ctx):
    """Resolve the specimen and support indices for the legacy pose array."""
    named = "specimen" in ctx.pose_names or "support" in ctx.pose_names
    if not (named or ctx.geometry):
        # Legacy unnamed 2-body pose array: index 0 receiver, index 1 striker.
        return 1, 0
    ia = _pose_index(ctx, "specimen", 0)
    return ia, _receiver_index(ctx, ia)


def _pose_index(ctx, name, default):
    return ctx.pose_names.index(name) if name in ctx.pose_names else default


def _receiver_index(ctx, ia):
    ib = _pose_index(ctx, "support", 1 if ia == 0 else 0)
    separate = ctx.geometry and ctx.geometry.get("separate_slide_surface")
    if separate and "catchplate" in ctx.pose_names:
        ib = ctx.pose_names.index("catchplate")
    return ib


def _geometry_offset(ctx, rel, oriented, step_index, frame):
    """Apply rail-punch, stair-tread and vessel-floor geometry offsets."""
    if oriented and _is_rail_punch(ctx):
        quat = ctx.poses[frame, ctx.ib, 3:7]
        _apply_rail_punch(ctx, rel, quat, frame)
    step_index = _geometry_step(ctx, rel, step_index)
    vessel_floor = "floor_z" in ctx.proto and "tool_half_height" in ctx.proto
    if ctx.is_open_vessel and vessel_floor:
        rel[2] -= ctx.proto["tool_half_height"] + ctx.proto["floor_z"]
    return step_index


def _geometry_step(ctx, rel, step_index):
    stair = ctx.geometry.get("secondary_shape") == "stair_tread"
    if stair and step_index is None:
        bounds = ctx.proto.get("step_bounds_m", ())
        support_dims = ctx.bodies.get("support", {}).get("dims_m")
        step_index = tread_at_point(bounds, rel, support_dims)
    return step_index


def _is_rail_punch(ctx):
    """Check the rail-supported flat-punch pose condition."""
    return (ctx.geometry.get("support_boundary_b") == "rail_supported"
            and ctx.geometry.get("primary_shape") == "solid_cylinder")


def _apply_rail_punch(ctx, rel, quat, frame):
    """Shift punch contact toward the loaded low edge of the rough face."""
    punch_quat = ctx.poses[frame, ctx.ia, 3:7]
    ctx.radius, ctx.height, ctx._ = ctx.geometry["primary_dims_m"]
    secondary = resolve_si_material(ctx.geometry["secondary_material"])
    params = (ctx.radius, ctx.height, secondary.surface_roughness_m)
    pose = np.concatenate((quat, punch_quat, rel[:2]))
    rel[:2] = numeric(667, params, pose, 2)


def _finish_event_scene(ctx):
    """Emit the open-vessel, thin-shell or elastic-bounce observation."""
    if ctx.is_open_vessel and ctx.power_src == "none":
        _finish_open_vessel(ctx)
    if "thin_wood_shell" in ctx.ch_mats_flat:
        _finish_thin_wood_shell(ctx)
    _check_elastic_bounce(ctx)


def _check_elastic_bounce(ctx):
    elastic = "elastic_rubber" in ctx.ch_mats_flat
    textile = "woven_textile_mat" in ctx.ch_mats_flat
    if elastic or textile:
        _finish_elastic_bounce(ctx)


def _finish_open_vessel(ctx):
    """Emit the measured open-vessel chime observation."""

    eff_kd = ctx.contact_kd
    if ctx.geometry:
        eff_kd = ctx.geometry.get("contact_kd", ctx.contact_kd)
    if ctx.mount_damping_ns_m is None:
        _apply_support_damping(ctx, eff_kd)
    _emit_chime(ctx, eff_kd)


def _apply_support_damping(ctx, eff_kd):
    # The support meter includes the baseline cup contact dashpot.
    # Only excess support damping persists after striker separation.
    scale = ctx.geometry.get("source_damping_scale") or 1.0
    excess = (eff_kd or 0.0) - 320.0
    ctx.mount_damping_ns_m = 0.0
    if scale <= 1.0 and excess > 30.0:
        ctx.mount_damping_ns_m = excess


def _emit_chime(ctx, eff_kd):
    chime_pairs = [ms for _, ms in ctx.gen_chs if len(ms) >= 2]
    chime_p = str(chime_pairs[0][0]) if chime_pairs else "aluminum"
    chime_s = str(chime_pairs[0][1]) if chime_pairs else "steel"
    raise SceneFinished(ctx.observation(
        mechanism_kind="open_vessel_chime",
        mount_damping_ns_m=ctx.mount_damping_ns_m,
        table_material=ctx.table_material,
        table_dims_m=ctx.table_dims,
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=(len(ctx.parsed_events) == 0),
        primary_material=chime_p,
        secondary_material=chime_s,
        mass_kg=ctx.mass_kg,
        target_mass_kg=ctx.target_mass_kg,
        vessel_radius_m=ctx.vessel_r_m,
        vessel_height_m=ctx.vessel_h_m,
        vessel_floor_thickness_m=ctx.vessel_floor_h_m,
        contact_kd=eff_kd,
        events=ctx.parsed_events,
        provenance_note="3d_pose_strike_zone_causal",
    ))


def _finish_thin_wood_shell(ctx):
    """Emit the thin wooden shell lid-tap observation."""
    striker_mat = next((m for _, pair in ctx.gen_chs for m in pair
                        if m != "thin_wood_shell"), "vulcanized_rubber")
    raise SceneFinished(ctx.observation(
        mechanism_kind="hollow_box_lid_tap",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=(len(ctx.parsed_events) == 0),
        primary_material="thin_wood_shell",
        secondary_material=striker_mat,
        mass_kg=ctx.mass_kg,
        box_dims_m=ctx.box_dims_m,
        target_mass_kg=ctx.target_mass_kg,
        lid_thickness_m=ctx.lid_thickness,
        contact_kd=ctx.contact_kd,
        events=ctx.parsed_events,
        provenance_note=f"hollow_box_lid_striker={striker_mat}",
    ))


def _finish_elastic_bounce(ctx):
    """Emit the viscoelastic rubber or textile bounce observation."""
    volume = 3.0 * ctx.mass_kg / (4.0 * math.pi * 1150.0)
    radius = float(np.clip(volume ** (1.0 / 3.0), 0.020, 0.055))
    bounce_pw = np.zeros(0, dtype=np.float64)
    if ctx.power_src != "none" and ctx.has_pw_meter:
        bounce_pw = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples)
    has_bounce_pw = bool(len(bounce_pw) and np.any(bounce_pw > 1.0e-8))
    pair_materials = [
        m for _, pair in ctx.gen_chs for m in pair if m != "elastic_rubber"]
    secondary = pair_materials[0] if pair_materials else "woven_textile_mat"
    raise SceneFinished(ctx.observation(
        mechanism_kind="elastic_bounce",
        duration_s=ctx.duration_s,
        n_samples=ctx.n_samples,
        seed=ctx.seed,
        verified_non_contact=(len(ctx.parsed_events) == 0
                              and not has_bounce_pw),
        primary_material="elastic_rubber",
        secondary_material=secondary,
        support_dims_m=ctx.support_dims,
        mass_kg=ctx.mass_kg,
        rolling_radius_m=radius,
        contact_kd=ctx.contact_kd,
        power_w_48k=bounce_pw,
        events=ctx.parsed_events,
        provenance_note="viscoelastic_rubber_bounce",
    ))

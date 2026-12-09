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
from ....core.observation import DiscreteStrikeEvent


def _stage_event_packets(ctx):
    """Read the driver event packets into strike events."""
    for event in ctx.raw_evs:
        _parse_event_packet(ctx, event)
    _finish_event_scene(ctx)


def _parse_event_packet(ctx, event):
    """Parse one raw event packet into a discrete strike event."""
    ctx.te = float(event["time_s"])
    if not math.isfinite(ctx.te) or ctx.te < 0.0 or ctx.te >= ctx.duration_s:
        return
    ej_raw = float(event.get("energy_j", 0.0))
    if not math.isfinite(ej_raw) or ej_raw < 0.0:
        return
    event_kd = event.get("contact_kd")
    step_index = _tread_index(event)
    offset = _pose_offset(ctx, event, step_index)
    dx_rel, dy_rel, r_xy, dz_rel, step_index = offset
    if event_kd is None and step_index is not None:
        event_kd = _tread_contact_kd(ctx, step_index)
    load_rec, intervals = _event_load_intervals(ctx, event)
    summary = load_rec[:3] if load_rec and load_rec[3] <= ctx.te else ()
    contact = ContactRecord.measured(ctx.te, summary, tuple(intervals))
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
    r_xy = ctx.vessel_r_m if ctx.is_open_vessel else 0.0
    dz_rel = ctx.vessel_h_m if ctx.is_open_vessel else 0.0
    dx_rel = 0.0
    dy_rel = 0.0
    if ctx.poses is None or ctx.poses.shape[1] < 2:
        return dx_rel, dy_rel, r_xy, dz_rel, step_index
    # Causal pose lookup: latest frame at or before strike time `te`.
    raw_frame = int(math.floor(ctx.te * ctx.fps_states + 1.0e-9))
    frame = min(max(raw_frame, 0), len(ctx.poses) - 1)
    ctx.ia, ctx.ib = _pose_pair_indices(ctx)
    receiver = ctx.poses[frame, ctx.ib]
    rel = ctx.poses[frame, ctx.ia, :3] - receiver[:3]
    # Express the contact consistently in the receiver frame using its inverse XYZW quaternion.
    quat = receiver[3:7]
    norm = float(np.linalg.norm(quat))
    if norm > 0.0:
        xyz = -quat[:3] / norm
        delta = 2.0 * np.cross(xyz, rel)
        rel = rel + (quat[3] / norm) * delta + np.cross(xyz, delta)
    if ctx.geometry:
        step_index = _geometry_offset(ctx, rel, quat, norm, step_index, frame)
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
    ia = 0
    if "specimen" in ctx.pose_names:
        ia = ctx.pose_names.index("specimen")
    ib = 1 if ia == 0 else 0
    if "support" in ctx.pose_names:
        ib = ctx.pose_names.index("support")
    separate = ctx.geometry and ctx.geometry.get("separate_slide_surface")
    if separate and "catchplate" in ctx.pose_names:
        ib = ctx.pose_names.index("catchplate")
    return ia, ib


def _geometry_offset(ctx, rel, quat, norm, step_index, frame):
    """Apply rail-punch, stair-tread and vessel-floor geometry offsets."""
    geometry = ctx.geometry
    if _is_rail_punch(ctx, norm, frame):
        _apply_rail_punch(ctx, rel, quat, frame)
    if geometry.get("secondary_shape") == "stair_tread" and step_index is None:
        bounds = ctx.proto.get("step_bounds_m", ())
        support_dims = ctx.bodies.get("support", {}).get("dims_m")
        step_index = tread_at_point(bounds, rel, support_dims)
    vessel_floor = "floor_z" in ctx.proto and "tool_half_height" in ctx.proto
    if ctx.is_open_vessel and vessel_floor:
        rel[2] -= ctx.proto["tool_half_height"] + ctx.proto["floor_z"]
    return step_index


def _is_rail_punch(ctx, norm, frame):
    """Check the rail-supported flat-punch pose condition."""
    return (ctx.geometry.get("support_boundary_b") == "rail_supported"
            and ctx.geometry.get("primary_shape") == "solid_cylinder"
            and norm > 0.0
            and np.linalg.norm(ctx.poses[frame, ctx.ia, 3:7]) > 0.0)


def _apply_rail_punch(ctx, rel, quat, frame):
    """Shift the punch contact toward the loaded low edge of the rough face."""
    from scipy.spatial.transform import Rotation
    punch_quat = ctx.poses[frame, ctx.ia, 3:7]
    face = Rotation.from_quat(punch_quat).apply([0.0, 0.0, 1.0])
    face = Rotation.from_quat(quat).inv().apply(face)
    ctx.radius, ctx.height, ctx._ = ctx.geometry["primary_dims_m"]
    rel[:2] -= face[:2] * ctx.height / 2.0
    # Pressure over rough asperities is biased toward the low edge.
    # A flat punch has <x^2> = a^2/3.
    secondary = resolve_si_material(ctx.geometry["secondary_material"])
    roughness = secondary.surface_roughness_m
    tilt = face[:2] * ctx.radius / max(roughness, 1e-12)
    rel[:2] += ctx.radius * tilt / (3.0 + np.linalg.norm(tilt))


def _event_load_intervals(ctx, event):
    """Read the measured load packet and its causal hold intervals."""
    ctx.intervals = []
    index = event.get("bin_120hz")
    load_rec = None
    if index is None or index not in ctx.loads or index in ctx.claimed_bins:
        return load_rec, ctx.intervals
    load_rec = ctx.loads[index]
    seat_compliance = 0.0
    cur_idx = index
    while _is_load_bin(ctx, cur_idx):
        ctx.impulse, duration, peak, ctx.stamp, ctx.depth = ctx.loads[cur_idx]
        ctx.claimed_bins.add(cur_idx)
        if ctx.depth > 0.0 and ctx.impulse > 0.0:
            seat_compliance = ctx.depth * duration / ctx.impulse
        # Intersect measured interval with [te, stamp + duration] so end time never shifts forward.
        end_t = ctx.stamp + duration
        rel_start = max(0.0, ctx.stamp - ctx.te)
        eff_dur = max(0.0, end_t - max(ctx.stamp, ctx.te))
        if eff_dur > 0.0:
            force = ctx.impulse / duration
            ctx.intervals.append((rel_start, eff_dur, force, seat_compliance))
        cur_idx += 1
    return load_rec, ctx.intervals


def _is_load_bin(ctx, cur_idx):
    """Check whether a load bin is available and not already consumed."""
    if cur_idx not in ctx.loads or cur_idx in ctx.claimed_bins:
        return False
    return not ctx.intervals or cur_idx not in ctx.event_bins


def _finish_event_scene(ctx):
    """Emit the open-vessel, thin-shell or elastic-bounce observation."""
    if ctx.is_open_vessel and ctx.power_src == "none":
        _finish_open_vessel(ctx)
    if "thin_wood_shell" in ctx.ch_mats_flat:
        _finish_thin_wood_shell(ctx)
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
        # The support meter includes the baseline cup contact dashpot.
        # Only excess support damping persists after striker separation.
        scale = ctx.geometry.get("source_damping_scale") or 1.0
        excess = (eff_kd or 0.0) - 320.0
        ctx.mount_damping_ns_m = 0.0
        if scale <= 1.0 and excess > 30.0:
            ctx.mount_damping_ns_m = excess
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

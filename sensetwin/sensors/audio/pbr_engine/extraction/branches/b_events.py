"""Causal rigid impact event packet parsing."""
from __future__ import annotations

import math
import numpy as np
import re
from ...evidence.vessels import tread_at_point
from ...material.si.catalog import resolve_si_material

from ..context import SceneFinished
from ..dsp import _causal_hold_to_48k
from ...core.observation import DiscreteStrikeEvent


def _stage_event_packets(ctx):
    """Read the driver event packets into strike events."""
    for e in ctx.raw_evs:
        ctx.te = float(e["time_s"])
        if not math.isfinite(ctx.te) or ctx.te < 0.0 or ctx.te >= ctx.duration_s:
            continue
        ej_raw = float(e.get("energy_j", 0.0))
        if not math.isfinite(ej_raw) or ej_raw < 0.0:
            continue
        r_xy = ctx.vessel_r_m if ctx.is_open_vessel else 0.0
        dz_rel = ctx.vessel_h_m if ctx.is_open_vessel else 0.0
        dx_rel = 0.0
        dy_rel = 0.0
        event_kd = e.get("contact_kd")
        tread = re.search(r"(?:^|[^a-z0-9])tread_?(\d+)(?:_|\b)", str(e.get("kind", "")).lower())
        step_index = int(tread[1]) if tread else None
        if ctx.poses is not None and ctx.poses.shape[1] >= 2:
            # Causal pose lookup: latest frame at or before strike time `te`.
            f_i = min(max(int(math.floor(ctx.te * ctx.fps_states + 1.0e-9)), 0), len(ctx.poses) - 1)
            if "specimen" in ctx.pose_names or "support" in ctx.pose_names or ctx.geometry:
                ctx.ia = ctx.pose_names.index("specimen") if "specimen" in ctx.pose_names else 0
                ctx.ib = ctx.pose_names.index("support") if "support" in ctx.pose_names else (1 if ctx.ia == 0 else 0)
                if ctx.geometry and ctx.geometry.get("separate_slide_surface") and "catchplate" in ctx.pose_names:
                    ctx.ib = ctx.pose_names.index("catchplate")
            else:
                # Legacy unnamed 2-body pose array convention: index 0 is receiver, index 1 is striker.
                ctx.ia, ctx.ib = 1, 0
            receiver = ctx.poses[f_i, ctx.ib]
            rel = ctx.poses[f_i, ctx.ia, :3] - receiver[:3]
            # Express the contact consistently in the receiver frame using its inverse XYZW quaternion.
            quat = receiver[3:7]
            norm = float(np.linalg.norm(quat))
            if norm > 0.0:
                xyz = -quat[:3] / norm
                delta = 2.0 * np.cross(xyz, rel)
                rel = rel + (quat[3] / norm) * delta + np.cross(xyz, delta)
            if ctx.geometry:
                if (ctx.geometry.get("support_boundary_b") == "rail_supported" and
                        ctx.geometry.get("primary_shape") == "solid_cylinder" and norm > 0.0 and
                        np.linalg.norm(ctx.poses[f_i, ctx.ia, 3:7]) > 0.0):
                    from scipy.spatial.transform import Rotation
                    face = Rotation.from_quat(ctx.poses[f_i, ctx.ia, 3:7]).apply([0.0, 0.0, 1.0])
                    face = Rotation.from_quat(quat).inv().apply(face)
                    ctx.radius, ctx.height, ctx._ = ctx.geometry["primary_dims_m"]
                    rel[:2] -= face[:2] * ctx.height / 2.0
                    # Pressure over rough asperities is biased toward the
                    # low edge. A flat punch has <x^2> = a^2/3.
                    roughness = resolve_si_material(ctx.geometry["secondary_material"]).surface_roughness_m
                    tilt = face[:2] * ctx.radius / max(roughness, 1e-12)
                    rel[:2] += ctx.radius * tilt / (3.0 + np.linalg.norm(tilt))
                if ctx.geometry.get("secondary_shape") == "stair_tread" and step_index is None:
                    step_index = tread_at_point(ctx.proto.get("step_bounds_m", ()), rel,
                                                ctx.bodies.get("support", {}).get("dims_m"))
                if ctx.is_open_vessel and "floor_z" in ctx.proto and "tool_half_height" in ctx.proto:
                    rel[2] -= ctx.proto["tool_half_height"] + ctx.proto["floor_z"]
            dx_rel = float(rel[0])
            dy_rel = float(rel[1])
            r_xy = float(math.hypot(dx_rel, dy_rel))
            dz_rel = float(rel[2])
        if event_kd is None and step_index is not None:
            for collider, ctx.props in ctx.entries.items():
                if re.search(rf"(?:^|/)tread_?{step_index}$", collider, re.I):
                    event_kd = ctx.props.get("kd")
                    break
        ctx.intervals = []
        ctx.index = e.get("bin_120hz")
        load_rec = None
        if ctx.index is not None and ctx.index in ctx.loads and ctx.index not in ctx.claimed_bins:
            load_rec = ctx.loads[ctx.index]
            seat_compliance = 0.0
            cur_idx = ctx.index
            while cur_idx in ctx.loads and cur_idx not in ctx.claimed_bins and (not ctx.intervals or cur_idx not in ctx.event_bins):
                ctx.impulse, duration, peak, ctx.stamp, ctx.depth = ctx.loads[cur_idx]
                ctx.claimed_bins.add(cur_idx)
                if ctx.depth > 0.0:
                    seat_compliance = ctx.depth * duration / ctx.impulse if ctx.impulse > 0.0 else 0.0
                # Intersect measured interval with [te, stamp + duration] so end time never shifts forward.
                end_t = ctx.stamp + duration
                rel_start = max(0.0, ctx.stamp - ctx.te)
                eff_dur = max(0.0, end_t - max(ctx.stamp, ctx.te))
                if eff_dur > 0.0:
                    ctx.intervals.append((rel_start, eff_dur, ctx.impulse / duration, seat_compliance))
                cur_idx += 1
        ctx.parsed_events.append(
            DiscreteStrikeEvent(
                time_s=ctx.te,
                energy_j=ej_raw,
                v_impact_m_s=e.get("v_impact_m_s"),
                tau_c_s=e.get("contact_tau_s"),
                rel_r_xy_m=r_xy,
                event_role=e.get("kind", "primary"),
                contact_kd=event_kd,
                measured_load=load_rec[:3] if load_rec and load_rec[3] <= ctx.te else None,
                load_intervals=tuple(ctx.intervals),
                rel_dz_m=dz_rel,
                rel_dx_m=dx_rel,
                rel_dy_m=dy_rel,
            )
        )
    if ctx.is_open_vessel and ctx.power_src == "none":
        eff_kd = ctx.geometry.get("contact_kd", ctx.contact_kd) if ctx.geometry else ctx.contact_kd
        if ctx.mount_damping_ns_m is None:
            # The support meter includes the baseline cup contact dashpot.
            # Only excess support damping persists after striker separation.
            scale = ctx.geometry.get("source_damping_scale") or 1.0
            ctx.mount_damping_ns_m = eff_kd - 320.0 if scale <= 1.0 and (eff_kd or 0.0) > 350.0 else 0.0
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
    if "thin_wood_shell" in ctx.ch_mats_flat:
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
    if "elastic_rubber" in ctx.ch_mats_flat or "woven_textile_mat" in ctx.ch_mats_flat:
        r_b = float(np.clip(((3.0 * ctx.mass_kg) / (4.0 * math.pi * 1150.0)) ** (1.0 / 3.0), 0.020, 0.055))
        bounce_pw = _causal_hold_to_48k(ctx.t_d, ctx.pw_d, ctx.n_samples) if (ctx.power_src != "none" and ctx.has_pw_meter) else np.zeros(0, dtype=np.float64)
        has_bounce_pw = bool(len(bounce_pw) and np.any(bounce_pw > 1.0e-8))
        raise SceneFinished(ctx.observation(
            mechanism_kind="elastic_bounce",
            duration_s=ctx.duration_s,
            n_samples=ctx.n_samples,
            seed=ctx.seed,
            verified_non_contact=(len(ctx.parsed_events) == 0 and not has_bounce_pw),
            primary_material="elastic_rubber",
            secondary_material=next((m for _, pair in ctx.gen_chs for m in pair
                                     if m != "elastic_rubber"), "woven_textile_mat"),
            support_dims_m=ctx.support_dims,
            mass_kg=ctx.mass_kg,
            rolling_radius_m=r_b,
            contact_kd=ctx.contact_kd,
            power_w_48k=bounce_pw,
            events=ctx.parsed_events,
            provenance_note="viscoelastic_rubber_bounce",
        ))


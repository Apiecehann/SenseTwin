"""Evaluate the A02 dosing result and report physical evidence."""

import numpy as np
from scipy.spatial.transform import Rotation

from .task_kit import obj_pos, obj_quat_xyzw, quat_up_z


def _inside_cup(position):
    return 0.001 < position[2] < 0.116 and np.linalg.norm(position[:2]) < 0.036


def _retained_count(ctx, origin, remaining):
    inverse = Rotation.from_quat(obj_quat_xyzw(ctx, "pill_bottle")).inv()
    return sum(
        bool(_inside_bottle(inverse.apply(obj_pos(ctx, f"pill_{i}") - origin)))
        for i in remaining
    )


def _inside_bottle(position):
    return 0.0 <= position[2] <= 0.082 and np.linalg.norm(position[:2]) < 0.026


def check(s, count):
    receiver = obj_pos(s, "steel_cup")
    local = [obj_pos(s, f"pill_{i}") - receiver for i in range(count)]
    inside = {i for i, pos in enumerate(local) if _inside_cup(pos)}
    b = obj_pos(s, "pill_bottle")
    up = quat_up_z(obj_quat_xyzw(s, "pill_bottle"))
    remaining = set(range(count)) - s.unpacked
    retained = _retained_count(s, b, remaining)
    joint_history = np.asarray(s.dosing_joints)
    lower, upper = s.hardware_limits.T
    joint_margin = np.rad2deg(
        np.minimum(joint_history - lower, upper - joint_history).min(axis=0)
    )
    success = all(
        (
            inside == s.counted,
            len(inside) == s.target == len(s.unpacked),
            up > 0.92,
            b[2] < 0.012,
            retained == len(remaining),
            min(s.clearance.values()) >= 0.18,
            min(joint_margin) >= 12,
            s.tracking_error[0] < 0.02,
            s.tracking_error[1] < 0.005,
        )
    )
    return success, {
        "arm_shell_min_z_m_by_phase": {
            k: round(v, 5) for k, v in s.clearance.items()
        },
        "dose_joint_ranges_deg": np.rad2deg(np.ptp(s.dosing_joints, axis=0))
        .round(2)
        .tolist(),
        "bilateral_pinch_n": round(s.bilateral_load, 4),
        "dose_joint_margin_deg": joint_margin.round(2).tolist(),
        "usd_link_error_m": round(s.chain_pos_error, 6),
        "usd_link_error_rad": round(s.chain_angle_error, 6),
        "maximum_up_error": round(float(s.tracking_error[0]), 5),
        "maximum_lip_error_m": round(float(s.tracking_error[1]), 6),
        "wrist_tracking": s.wrist_diagnostics,
        "planned_rock_up_z": s.planned_up,
        "planned_lip_relative_m": s.planned_lip,
        "release_lips_relative_m": s.release_lips,
        "minimum_jar_up_z": round(s.min_jar_up, 3),
        "n_target": s.target,
        "measured_release_up_z": s.achieved_tips,
        "cup_root_xyz_m": receiver.round(6).tolist(),
        "released_centres_in_cup_frame_m": {
            str(i): local[i].round(6).tolist() for i in sorted(s.unpacked)
        },
        "loaded": count,
        "retained_in_jar": retained,
        "heard_impacts": len(s.counted),
        "pills_in_cup": len(inside),
        "impact_times_s": s.impact_times,
        "packing_model": (
            "static packing constraints release one capsule per measured "
            "rocking stroke, followed by free rigid motion"
        ),
        "released": len(s.unpacked),
        "release_times_s": s.release_times,
        "bottle_up_z": round(up, 3),
    }

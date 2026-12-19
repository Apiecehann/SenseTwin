"""Command and measure the A02 dosing stroke."""

import numpy as np
import torch

from .aud02_wrist import jar_lip, plan_wrist_stroke
from .task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
    quat_up_z,
)


def track(s, q):
    arm = s.servo
    target = torch.as_tensor(
        q, device=s.device, dtype=torch.float32
    ).unsqueeze(0)
    arm.robot.set_joint_position_target(target, joint_ids=arm.arm_ids)


def blend(a, b, t):
    t = float(np.clip(t, 0, 1))
    return a + (b - a) * (t * t * (3 - 2 * t))


def low_lip(s):
    axis = quat_rotate_vec(obj_quat_xyzw(s, "pill_bottle"), (0, 0, 1))
    return jar_lip(obj_pos(s, "pill_bottle"), axis)


def _next_stroke(s):
    if len(s.counted) >= s.target:
        return max(0.0, s.stroke - 0.025)
    _update_rock_direction(s)
    return _stroke_step(s)


def _update_rock_direction(s):
    if _ready_to_rock_back(s):
        s.rock_back = True
    if _ready_to_tip_again(s):
        s.rock_back = False


def _ready_to_rock_back(s):
    return (
        s.stroke >= 1.0
        and not s.pack_ready
        and len(s.counted) == len(s.unpacked)
    )


def _ready_to_tip_again(s):
    return s.stroke == 0.0 and s.pack_ready


def _stroke_step(s):
    increment = -0.027 if s.rock_back else 0.022
    return float(np.clip(s.stroke + increment, 0, 1))


def dose(s, step):
    s.stroke = _next_stroke(s)
    command = blend(s.ready_q, s.tip_q, s.stroke)
    track(s, command)
    if step in (0, 48, 110):
        _record_wrist(s, step, command)


def _record_wrist(s, step, command):
    robot = s.servo.robot
    obs = robot.data.joint_pos.torch[0, s.servo.arm_ids].cpu().numpy()
    axis, lip, low = s.kinematics(obs)
    s.wrist_diagnostics[str(step)] = {
        "joint_error_deg": np.rad2deg(obs - command).round(2).tolist(),
        "q_command_deg": np.rad2deg(command).round(1).tolist(),
        "expected_up": round(float(axis[2]), 3),
        "measured_up": round(quat_up_z(obj_quat_xyzw(s, "pill_bottle")), 3),
        "lip_error_m": np.round(low_lip(s) - lip, 4).tolist(),
        "measured_lip_relative_m": np.round(
            low_lip(s) - obj_pos(s, "steel_cup"), 4
        ).tolist(),
        "expected_shell_min_z_m": round(float(low), 4),
    }


def waypoints(b, flat, shells):
    def prepare(s):
        s.lift_q, s.ready_q, s.tip_q = plan_wrist_stroke(s, shells)

    def align(s, step):
        track(s, blend(s.lift_q, s.ready_q, step / 75))

    def return_to_lift(s, step):
        track(s, blend(s.ready_q, s.lift_q, step / 56))

    def current(s):
        return s.servo.tool_pos()[0]

    w = (
        _grasp_waypoints(b, flat)
        + [
            FrankaWaypoint(
                "align_jar",
                current,
                flat,
                lambda s: s.locked_grip,
                on_enter=prepare,
                on_step=align,
                dwell=101,
                max_steps=101,
            ),
            FrankaWaypoint(
                "dose_by_impacts",
                current,
                flat,
                lambda s: s.locked_grip,
                dwell=397,
                max_steps=397,
                on_step=dose,
            ),
            FrankaWaypoint(
                "lift_clear",
                current,
                flat,
                lambda s: s.locked_grip,
                on_step=return_to_lift,
                dwell=68,
                max_steps=68,
            ),
        ]
        + _place_waypoints(b, flat)
    )
    for wp in w:
        wp.symmetric_jaws = False
        wp.ori_weight = 0.65
    return FrankaWaypointController(w)


def _grasp_waypoints(b, flat):
    return [
        FrankaWaypoint(
            "hover_jar", (*b, 0.155), flat, 0.039, speed=0.007, max_steps=40
        ),
        FrankaWaypoint(
            "descend_jar",
            (*b, 0.094),
            flat,
            0.039,
            tol=0.003,
            ori_tol=0.05,
            speed=0.005,
            dwell=5,
            max_steps=56,
        ),
        FrankaWaypoint(
            "grasp_jar",
            (*b, 0.094),
            flat,
            lambda s: s.locked_grip,
            dwell=20,
            max_steps=36,
        ),
        FrankaWaypoint(
            "lift_jar",
            (*b, 0.180),
            flat,
            lambda s: s.locked_grip,
            dwell=23,
            max_steps=65,
        ),
    ]


def _place_waypoints(b, flat):
    return [
        FrankaWaypoint(
            "return_over",
            (*b, 0.172),
            flat,
            lambda s: s.locked_grip,
            speed=0.007,
            max_steps=42,
        ),
        FrankaWaypoint(
            "place_jar",
            (*b, 0.095),
            flat,
            lambda s: s.locked_grip,
            dwell=10,
            max_steps=45,
        ),
        FrankaWaypoint(
            "release", (*b, 0.097), flat, 0.039, dwell=10, max_steps=20
        ),
        FrankaWaypoint("retract", (*b, 0.145), flat, 0.039, speed=0.006),
    ]

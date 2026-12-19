"""Wrist motion and measured grasp of the pouring expert."""

import math

import numpy as np

from sensetwin.robots.robotiq import width_for_angle
from sensetwin.sim.backends.newton_welds import relative_pose

from .servos import top_down_franka
from .task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    obj_pos,
    obj_quat_xyzw,
    poise_ready,
    quat_rotate_vec,
    quat_up_z,
)

TARGET = 21.60


def outlet(c):
    q = obj_quat_xyzw(c, "kettle")
    return obj_pos(c, "kettle") + quat_rotate_vec(q, (0, 0.048, 0.095))


def grasp(c, bank):
    c.pinch_loads.append(
        [
            round(c.pair_forces.get(k, 0.0), 3)
            for k in ("left_handle", "right_handle")
        ]
    )
    f_l = c.pair_forces.get("left_handle", 0.0)
    f_r = c.pair_forces.get("right_handle", 0.0)

    cur_g = float(c.servo._cmd_grip or 0.032)
    pinched = min(f_l, f_r) > 0.025
    touching = max(f_l, f_r) > 0.025 and cur_g <= 0.0075
    closed = len(c.pinch_loads) >= 12 and cur_g <= 0.0045
    if any((pinched, touching, closed)):
        hand = c.servo.robot.data.body_link_pose_w.torch[:, c.servo.hand_id]
        bank.set_enabled(
            "handle_grasp",
            True,
            relative_poses=relative_pose(
                hand, c.scene["kettle"].data.root_link_pose_w.torch
            ),
        )
        c.handle_locked = True
        meas_ang = float(
            c.servo.robot.data.joint_pos.torch[
                0, c.servo.driver_ids[0]
            ].item()
        )
        c.locked_grip = float(width_for_angle(meas_ang)) + 0.0004
        c.servo._cmd_grip = c.locked_grip


def measure(c, bank):
    c.phase_frames.setdefault(c.phase, c.step_idx)
    lip_delta = outlet(c) - obj_pos(c, "mug")
    if np.linalg.norm(lip_delta[:2]) <= 0.036:
        c.rim_clearance = min(c.rim_clearance, lip_delta[2] - 0.118)

    maintain_grasp(c, bank)


def maintain_grasp(c, bank):
    if c.phase == "grasp_handle" and not c.handle_locked:
        grasp(c, bank)
    if c.phase == "release_handle" and c.handle_locked:
        c.release_up = quat_up_z(obj_quat_xyzw(c, "kettle"))
        bank.set_enabled("handle_grasp", False)
        c.handle_locked = False


def tilt(c, k):
    water = c.continuum_water.latest
    if c.turn is None and water.cup_ml >= TARGET - 2.5:
        c.turn = water
    # Ease into rotation, then meter slowly near the lip.
    step = np.clip((56.0 - c.current_angle) * 0.12, 0.13, 1.15)
    step = min(step, (k + 1) * 0.08)
    if c.turn is not None:
        step = -1.8
    c.current_angle = float(np.clip(c.current_angle + step, 0, 95))


def setup(ctx, bank):
    import warp as wp

    eq_m = ctx.sim.physics_manager.get_model().mujoco
    h_row = bank.rows["handle_grasp"][0]
    for arr_eq, vals_eq in (
        (eq_m.eq_solimp, [0.996, 0.999, 0.0015, 0.5, 2.0]),
        (eq_m.eq_solref, [0.008, 1.0]),
    ):
        t_eq = wp.to_torch(arr_eq)
        t_eq[h_row] = t_eq.new_tensor(vals_eq)
    bank.reset()
    ctx.handle_locked = False
    ctx.locked_grip = 0.0038
    ctx.pinch_loads = []
    ctx.current_angle = 0.0
    ctx.measured_lever = None
    ctx.rim_clearance = math.inf
    ctx.release_up = None
    ctx.phase_frames = {}

    ctx.turn = None
    ctx.on_post_physics = lambda c: measure(c, bank)


def approach(pivot):
    origin = None
    start = 0

    def align(c):
        nonlocal origin, start
        if origin is None:
            origin = c.servo.tool_pos()[0].detach().cpu().numpy().copy()
            start = c.step_idx
        u = min(1.0, (c.step_idx - start) / 90.0)
        return origin + (pivot(c) - origin) * u * u * (3.0 - 2.0 * u)

    return align


def controller(ctx, p, cup):
    handle = np.array([0, -0.064, 0.050])

    def angle(c):
        return math.radians(c.current_angle)

    def orientation(c):
        return top_down_franka(
            yaw=math.pi / 2, roll=-angle(c), device=c.device
        )

    def pivot(c):
        # Derive the rigid lever arm from the loaded handle after the lift.
        # Command the TCP that places the real V-spout at the desired outlet.
        rot = c.servo.hand_rot()[0].detach().cpu().numpy()
        tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
        lip = outlet(c)
        if c.measured_lever is None:
            c.measured_lever = rot.T @ (lip - tcp)
        else:
            c.measured_lever += 0.12 * (
                rot.T @ (lip - tcp) - c.measured_lever
            )
        desired_rot = orientation(c).detach().cpu().numpy()
        receiver = obj_pos(c, "mug")
        height = 0.166 + 0.078 * max(0.0, 1 - c.current_angle / 70)
        target = receiver + np.array([0, -0.002, height])
        return (
            target
            - desired_rot @ c.measured_lever
            + np.clip(0.24 * (target - lip), -0.012, 0.012)
        )

    flat = top_down_franka(yaw=math.pi / 2, device=ctx.device)

    poise_ready(
        ctx,
        [(ctx.servo, (0.45, -0.14, 0.165), flat, 0.032)],
        symmetric_jaws=False,
    )

    return waypoints(p, cup, handle, flat, pivot, orientation)


def waypoints(p, cup, handle, flat, pivot, orientation):
    w = pick_up(p, handle, flat, pivot, orientation) + put_down(
        p, cup, handle, flat
    )
    for wp in w:
        wp.symmetric_jaws = False
        wp.ori_weight = 0.65

    return FrankaWaypointController(w)


def pick_up(p, handle, flat, pivot, orientation):
    return [
        FrankaWaypoint(
            "hover_handle",
            (p[0], p[1] + handle[1], 0.145),
            flat,
            0.032,
            dwell=5,
            ori_tol=0.07,
            speed=0.007,
            max_steps=95,
        ),
        FrankaWaypoint(
            "descend_handle",
            lambda c: obj_pos(c, "kettle") + handle,
            flat,
            0.031,
            tol=0.006,
            ori_tol=0.08,
            speed=0.010,
            max_steps=68,
        ),
        FrankaWaypoint(
            "grasp_handle",
            lambda c: obj_pos(c, "kettle") + handle,
            flat,
            lambda c: c.locked_grip,
            dwell=15,
            max_steps=26,
        ),
        FrankaWaypoint(
            "lift_pitcher",
            (p[0], p[1] + handle[1], 0.172),
            flat,
            lambda c: c.locked_grip,
            speed=0.007,
            dwell=4,
            max_steps=40,
        ),
        FrankaWaypoint(
            "align_spout",
            approach(pivot),
            flat,
            lambda c: c.locked_grip,
            speed=0.0055,
            dwell=103,
            max_steps=115,
        ),
        FrankaWaypoint(
            "tip_and_listen",
            pivot,
            orientation,
            lambda c: c.locked_grip,
            on_step=tilt,
            finish_on=lambda c: c.turn is not None and c.current_angle <= 0,
            dwell=265,
            max_steps=265,
        ),
    ]


def put_down(p, cup, handle, flat):
    return [
        FrankaWaypoint(
            "untilt_clear",
            (cup[0], cup[1] - 0.11, 0.203),
            flat,
            lambda c: c.locked_grip,
            speed=0.007,
            ori_tol=0.09,
            dwell=8,
            max_steps=60,
        ),
        FrankaWaypoint(
            "return_over",
            (p[0], p[1] + handle[1], 0.155),
            flat,
            lambda c: c.locked_grip,
            speed=0.007,
            dwell=4,
            max_steps=55,
        ),
        FrankaWaypoint(
            "place_pitcher",
            (p[0], p[1] + handle[1], 0.052),
            flat,
            lambda c: c.locked_grip,
            speed=0.004,
            tol=0.004,
            dwell=14,
            max_steps=65,
        ),
        FrankaWaypoint(
            "release_handle",
            (p[0], p[1] + handle[1], 0.052),
            flat,
            0.032,
            dwell=16,
            max_steps=24,
        ),
        FrankaWaypoint(
            "retract",
            (p[0], p[1] + handle[1] - 0.015, 0.135),
            flat,
            0.032,
            speed=0.006,
        ),
    ]

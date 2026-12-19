"""Execute the A02 grasp, capsule release, and contact-driven dosing."""

import math
from functools import partial

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sensetwin.robots.robotiq import width_for_angle
from sensetwin.sim.backends.newton_welds import relative_pose

from .aud01_props import visual_hulls
from .aud02_motion import low_lip, waypoints
from .aud02_wrist import jar_lip
from .servos import top_down_franka
from .task_kit import (
    obj_pos,
    obj_quat_xyzw,
    poise_ready,
    quat_up_z,
)


def factory(ctx, *, bank, jar, count):
    import warp as wp

    # The oblique pinch leaves the wrist above the rim at breakaway.
    flat = top_down_franka(
        yaw=math.radians(-59),
        pitch=math.radians(18),
        roll=math.radians(34),
        device=ctx.device,
    )
    par = ctx.ep_spec.params
    b = par.get("jar_xy", jar)
    # A loaded bilateral pinch locks the jar against roll in the soft pads.
    equality = ctx.sim.physics_manager.get_model().mujoco
    row = bank.rows["jar_pinch"][0]
    for array, values in (
        (equality.eq_solimp, [0.996, 0.999, 0.0015, 0.5, 2.0]),
        (equality.eq_solref, [0.008, 1.0]),
    ):
        tensor = wp.to_torch(array)
        tensor[row] = tensor.new_tensor(values)
    bank.reset()
    ctx.jar_gripped = False
    ctx.bilateral_load = 0.0
    ctx.min_jar_up = 1.0
    robot = ctx.servo.robot
    names = tuple(f"fr3_link{i}" for i in (4, 5, 6, 7))
    hulls = visual_hulls(robot.cfg.spawn.usd_path, names)
    shells = [(robot.body_names.index(name), hulls[name]) for name in names]
    ctx.clearance = {}
    ctx.dosing_joints = []
    ctx.target = par.get("n_target", 3)
    ctx.counted = set()
    ctx.impact_times = []
    ctx.release_lips = []
    ctx.unpacked = set()
    ctx.pack_ready = True
    ctx.rock_back = False
    ctx.stroke = 0.0
    ctx.achieved_tips = []
    ctx.release_times = []
    _pack_capsules(ctx, bank, count)
    ctx.locked_grip = 0.025
    poise_ready(
        ctx,
        [(ctx.servo, (0.45, -0.11, 0.185), flat, 0.039)],
        steps=180,
        symmetric_jaws=False,
    )

    ctx.on_post_physics = partial(_sense, bank, count)
    ctx.on_contact_substep = partial(_measure_substep, robot, shells)

    return waypoints(b, flat, shells)


def _pack_capsules(ctx, bank, count):
    # Hold the measured packed poses with solver constraints. A freed
    # capsule can contact the remaining pack without extra pose writes.
    bottle_pose = ctx.scene["pill_bottle"].data.root_link_pose_w.torch
    bp_np = bottle_pose[0].detach().cpu().numpy()
    b_rot = Rotation.from_quat(bp_np[3:7])
    zero_vel = torch.zeros((1, 6), device=ctx.device, dtype=torch.float32)
    for i in range(count):
        ang_i = i * 2.0 * math.pi / count
        loc_p = (
            b_rot.apply(
                [0.0124 * math.cos(ang_i), 0.0124 * math.sin(ang_i), 0.0745]
            )
            + bp_np[:3]
        )
        clean_p = torch.tensor(
            [
                [
                    float(loc_p[0]),
                    float(loc_p[1]),
                    float(loc_p[2]),
                    float(bp_np[3]),
                    float(bp_np[4]),
                    float(bp_np[5]),
                    float(bp_np[6]),
                ]
            ],
            device=ctx.device,
            dtype=torch.float32,
        )
        ctx.scene[f"pill_{i}"].write_root_pose_to_sim(clean_p)
        ctx.scene[f"pill_{i}"].write_root_velocity_to_sim(zero_vel)
        bank.set_enabled(
            f"packed_{i}",
            True,
            relative_poses=relative_pose(bottle_pose, clean_p),
        )
    ctx.sim.forward()


def _measure_substep(robot, shells, s, t):
    poses = (
        robot.data.body_link_pose_w.torch[0, [i for i, _ in shells]]
        .cpu()
        .numpy()
    )
    if not _valid_poses(poses):
        raise RuntimeError(f"Invalid FR3 link pose in {s.phase} at {t:.3f} s")
    vertical = Rotation.from_quat(poses[:, 3:]).as_matrix()[:, 2, :]
    low = min(
        float((points @ axis).min() + pose[2])
        for (_, points), axis, pose in zip(shells, vertical, poses)
    )
    s.clearance[s.phase] = min(low, s.clearance.get(s.phase, math.inf))
    rot = Rotation.from_quat(obj_quat_xyzw(s, "pill_bottle"))
    jar_pos = obj_pos(s, "pill_bottle")
    if s.phase == "dose_by_impacts":
        measured_q = (
            robot.data.joint_pos.torch[0, s.servo.arm_ids].cpu().numpy()
        )
        s.dosing_joints.append(measured_q.copy())
        predicted_axis, predicted_lip, _ = s.kinematics(measured_q)
        axis = rot.as_matrix()[:, 2]
        observed_lip = jar_lip(jar_pos, axis)
        s.tracking_error = np.maximum(
            s.tracking_error,
            [
                abs(predicted_axis[2] - axis[2]),
                np.linalg.norm(observed_lip - predicted_lip),
            ],
        )


def _valid_poses(poses):
    lengths = np.linalg.norm(poses[:, 3:], axis=1)
    return np.isfinite(poses).all() and np.min(lengths) >= 0.5


def _unjam(s, bank, count):
    # A measured outward rocking stroke breaks one packing arch.
    # The freed capsule keeps its pose and velocity and follows the solver.
    up = quat_up_z(obj_quat_xyzw(s, "pill_bottle"))
    if up > 0.20:
        s.pack_ready = True
    if not _can_release(s, up, count):
        return
    lip = low_lip(s)
    s.release_lips.append(np.round(lip - obj_pos(s, "steel_cup"), 4).tolist())
    i = min(
        sorted(set(range(count)) - s.unpacked),
        key=lambda j: np.linalg.norm(obj_pos(s, f"pill_{j}") - lip),
    )
    s.pack_ready = False
    s.achieved_tips.append(round(float(up), 3))
    bank.set_enabled(f"packed_{i}", False)
    s.unpacked.add(i)
    s.release_times.append(round(s.time_s, 4))


def _can_release(s, up, count):
    return s.pack_ready and up <= -0.37 and len(s.unpacked) < count


def _sense(bank, count, s):
    _check_grasp(s, bank)
    s.min_jar_up = min(
        s.min_jar_up, quat_up_z(obj_quat_xyzw(s, "pill_bottle"))
    )
    if s.phase == "dose_by_impacts":
        _unjam(s, bank, count)
    _count_contacts(s)


def _check_grasp(s, bank):
    if _waiting_for_grasp(s):
        _lock_grasp(s, bank)
    elif _releasing_grasp(s):
        bank.set_enabled("jar_pinch", False)
        s.jar_gripped = False


def _waiting_for_grasp(s):
    return s.phase == "grasp_jar" and not s.jar_gripped


def _releasing_grasp(s):
    return s.phase == "release" and s.jar_gripped


def _lock_grasp(s, bank):
    pinch = min(
        s.pair_forces.get(side + "_jar", 0.0) for side in ("left", "right")
    )
    s.bilateral_load = max(s.bilateral_load, pinch)
    if pinch <= 0.025:
        return
    robot = s.servo.robot
    palm = robot.data.body_link_pose_w.torch[:, s.servo.hand_id]
    bottle = s.scene["pill_bottle"].data.root_link_pose_w.torch
    bank.set_enabled(
        "jar_pinch", True, relative_poses=relative_pose(palm, bottle)
    )
    s.jar_gripped = True
    angles = robot.data.joint_pos.torch
    meas_ang = float(angles[0, s.servo.driver_ids[0]].item())
    s.locked_grip = float(width_for_angle(meas_ang)) + 0.0012
    s.servo._cmd_grip = s.locked_grip


def _count_contacts(s):
    receiver = obj_pos(s, "steel_cup")
    for i in sorted(s.unpacked - s.counted):
        offset = obj_pos(s, f"pill_{i}") - receiver
        if _cup_contact(s, i, offset):
            s.counted.add(i)
            s.impact_times.append(round(s.time_s, 4))


def _cup_contact(s, i, offset):
    return (
        np.linalg.norm(offset[:2]) < 0.034
        and 0.002 < offset[2] < 0.115
        and s.pair_forces.get(f"impact_{i}", 0) > 0.001
    )

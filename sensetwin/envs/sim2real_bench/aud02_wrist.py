"""Fit and predict the A02 jar's wrist-driven dosing poses."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .task_kit import obj_pos, obj_quat_xyzw, quat_rotate_vec


def jar_lip(origin, axis):
    """Lowest point of the open rim, using the jar's measured dimensions."""
    radial = np.array([0.0, 0.0, -1.0]) + axis * axis[2]
    return (
        origin
        + 0.082 * axis
        + 0.0245 * radial / max(0.01, np.linalg.norm(radial))
    )


def _link_poses(ctx, indices):
    links = ctx.servo.robot.data.body_link_pose_w.torch
    index = getattr(ctx, "env_id", 0)
    poses = links[index, indices].cpu().numpy()
    if not ctx.scripted:
        poses[:, :3] -= ctx.scene.env_origins[index].cpu().numpy()
    return poses


def _read_chain(ctx):
    """Read the FR3 chain and current hardware joint limits."""
    from pxr import Usd, UsdPhysics

    robot = ctx.servo.robot
    ids = ctx.servo.arm_ids
    index = getattr(ctx, "env_id", 0)
    q0 = robot.data.joint_pos.torch[index, ids].cpu().numpy().astype(float)
    stage = Usd.Stage.Open(robot.cfg.spawn.usd_path)
    joint_prims = {
        p.GetName(): UsdPhysics.RevoluteJoint(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.RevoluteJoint)
    }
    names = [f"fr3_link{i}" for i in range(8)]
    indices = [robot.body_names.index(n) for n in names]
    poses = _link_poses(ctx, indices)
    world = np.tile(np.eye(4), (8, 1, 1))
    world[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    world[:, :3, 3] = poses[:, :3]

    def anchor(pos, rot):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(
            [*rot.GetImaginary(), rot.GetReal()]
        ).as_matrix()
        matrix[:3, 3] = pos
        return matrix

    parents, children, axes, limits = [], [], [], []
    for i, joint_id in enumerate(ids):
        joint = joint_prims[robot.joint_names[joint_id]]
        bodies = [
            rel.GetTargets()[0].name
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())
        ]
        if bodies != names[i : i + 2]:
            raise ValueError(
                f"Unexpected joint bodies {bodies} for {joint.GetPath()}"
            )
        parents.append(
            anchor(
                joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()
            )
        )
        children.append(
            np.linalg.inv(
                anchor(
                    joint.GetLocalPos1Attr().Get(),
                    joint.GetLocalRot1Attr().Get(),
                )
            )
        )
        axes.append(np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())])
        limits.append(
            (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
        )
    parents, children, axes = map(np.asarray, (parents, children, axes))
    hardware = np.deg2rad(limits)
    hardware[-1] = np.clip(hardware[-1], *np.deg2rad([-166.0, 166.0]))
    ctx.hardware_limits = hardware

    return q0, world, hardware, parents, children, axes


def _forward_model(ctx, shells):
    q0, world, hardware, parents, children, axes = _read_chain(ctx)

    def frames(q):
        turn = np.tile(np.eye(4), (7, 1, 1))
        turn[:, :3, :3] = Rotation.from_rotvec(axes * q[:, None]).as_matrix()
        result = [world[0]]
        for transform in parents @ turn @ children:
            result.append(result[-1] @ transform)
        return np.stack(result)

    observed = frames(q0)
    ctx.chain_pos_error = float(
        np.linalg.norm(observed[:, :3, 3] - world[:, :3, 3], axis=1).max()
    )
    ctx.chain_angle_error = float(
        Rotation.from_matrix(
            observed[:, :3, :3].transpose(0, 2, 1) @ world[:, :3, :3]
        )
        .magnitude()
        .max()
    )
    jar_local = world[-1, :3, :3].T @ (
        obj_pos(ctx, "pill_bottle") - world[-1, :3, 3]
    )
    axis_local = world[-1, :3, :3].T @ quat_rotate_vec(
        obj_quat_xyzw(ctx, "pill_bottle"), (0, 0, 1)
    )
    cup = obj_pos(ctx, "steel_cup")

    def forward(q):
        chain = frames(q)
        last = chain[-1]
        axis = last[:3, :3] @ axis_local
        lip = jar_lip(last[:3, 3] + last[:3, :3] @ jar_local, axis)
        low = min(
            float(np.min(points @ frame[2, :3]) + frame[2, 3])
            for (_, points), frame in zip(shells, chain[4:])
        )
        return axis, lip, low

    return q0, hardware, forward, cup


def wrist_model(ctx, shells):
    """Measure the loaded jar and FR3 chain for policy scoring."""
    q0, _, forward, _ = _forward_model(ctx, shells)
    return forward, q0


def _pose_fitter(forward, hardware, cup):
    from scipy.optimize import least_squares

    # Aim slightly upstream within the bore to allow for the capsule's
    # horizontal velocity after it clears the lip.
    lo, hi = (
        hardware[:, 0] + math.radians(14),
        hardware[:, 1] - math.radians(14),
    )

    def fit_pose(start, up, height, heading):
        target_axis = np.r_[np.sqrt(1 - up**2) * heading, up]
        aim = cup + [0, 0, height] - 0.025 * np.r_[heading, 0.0]

        def residual(q):
            axis, lip, clearance = forward(q)
            return np.r_[
                100 * (lip[:2] - aim[:2]),
                12 * (lip[2] - aim[2]),
                35 * (axis - target_axis),
                230 * min(0.0, clearance - 0.195),
                (q - start) * [0.23, 0.23, 0.23, 0.23, 0.16, 0.16, 0.16],
            ]

        return least_squares(
            residual, np.clip(start, lo, hi), bounds=(lo, hi), max_nfev=85
        ).x

    return fit_pose


def plan_wrist_stroke(ctx, shells):
    """Solve a matched pair of dosing poses for the loaded grasp."""
    q0, hardware, forward, cup = _forward_model(ctx, shells)
    fit_pose = _pose_fitter(forward, hardware, cup)
    trials = []
    for angle in (50, 65, 80, 95, 110):
        heading = np.array(
            [math.cos(math.radians(angle)), math.sin(math.radians(angle))]
        )
        ready = fit_pose(q0, 0.35, 0.18, heading)
        tip = fit_pose(ready, -0.46, 0.168, heading)
        ready = fit_pose(tip, 0.35, 0.184, heading)
        axis, lip, _ = forward(tip)
        path_low = min(
            forward(ready + f * (tip - ready))[2] for f in np.linspace(0, 1, 9)
        )
        score = (
            100 * abs(axis[2] + 0.46)
            + 300 * max(0.0, 0.19 - path_low)
            + 55 * abs(lip[2] - cup[2] - 0.168)
            + 0.5 * np.linalg.norm(tip - ready)
            + 0.25 * np.linalg.norm(ready - q0)
        )
        trials.append((score, ready, tip))
    _, ready, tip = min(trials, key=lambda candidate: candidate[0])
    ctx.planned_up = [round(float(forward(q)[0][2]), 4) for q in (ready, tip)]
    ctx.planned_lip = np.round(forward(tip)[1] - cup, 4).tolist()
    ctx.kinematics = forward
    ctx.wrist_diagnostics = {}
    ctx.tracking_error = np.zeros(2)
    return q0, ready, tip

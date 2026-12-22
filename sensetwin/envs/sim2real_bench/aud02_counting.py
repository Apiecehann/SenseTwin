"""Dose size-00 capsules using measured steel-cup contacts."""

import math

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sensetwin.sim.backends.newton_materials import bind_materials
from sensetwin.sim.backends.newton_welds import Weld, WeldBank, relative_pose

from .aud01_props import capsule, receiving_cup, tea_jar, visual_hulls
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from sensetwin.robots.robotiq import width_for_angle
from .servos import top_down_franka
from .task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    poise_ready,
    obj_pos,
    obj_quat_xyzw,
    quat_up_z,
    quat_rotate_vec,
    rigid_cfg,
)


def jar_lip(origin, axis):
    """Lowest point of the open rim, using the jar's measured dimensions."""
    radial = np.array([0., 0., -1.]) + axis * axis[2]
    return origin + .082 * axis + .0245 * radial / max(.01, np.linalg.norm(radial))


def _link_poses(ctx, indices):
    robot = ctx.servo.robot
    links = robot.data.body_link_pose_w.torch
    poses = links[ctx.env_id, indices].cpu().numpy()
    if not ctx.scripted:
        poses[:, :3] -= ctx.scene.env_origins[ctx.env_id].cpu().numpy()
    return poses


def wrist_model(ctx, shells):
    """Measure the jar transform and USD chain without planning a motion."""
    from pxr import Usd, UsdPhysics

    robot = ctx.servo.robot
    ids = ctx.servo.arm_ids
    joints = robot.data.joint_pos.torch[ctx.env_id, ids]
    q0 = joints.cpu().numpy().astype(float)
    stage = Usd.Stage.Open(robot.cfg.spawn.usd_path)
    joint_prims = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse()
                   if p.IsA(UsdPhysics.RevoluteJoint)}
    names = [f"fr3_link{i}" for i in range(8)]
    indices = [robot.body_names.index(n) for n in names]
    poses = _link_poses(ctx, indices)
    world = np.tile(np.eye(4), (8, 1, 1))
    world[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    world[:, :3, 3] = poses[:, :3]

    def anchor(pos, rot):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([*rot.GetImaginary(), rot.GetReal()]).as_matrix()
        matrix[:3, 3] = pos
        return matrix

    parents, children, axes, limits = [], [], [], []
    for i, joint_id in enumerate(ids):
        joint = joint_prims[robot.joint_names[joint_id]]
        bodies = [rel.GetTargets()[0].name for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
        if bodies != names[i:i+2]:
            raise ValueError(f"Unexpected joint bodies {bodies} for {joint.GetPath()}")
        parents.append(anchor(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()))
        children.append(np.linalg.inv(anchor(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())))
        axes.append(np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())])
        limits.append((joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()))
    parents, children, axes = map(np.asarray, (parents, children, axes))
    hardware = np.deg2rad(limits)
    hardware[-1] = np.clip(hardware[-1], *np.deg2rad([-166., 166.]))
    ctx.hardware_limits = hardware

    def frames(q):
        turn = np.tile(np.eye(4), (7, 1, 1))
        turn[:, :3, :3] = Rotation.from_rotvec(axes * q[:, None]).as_matrix()
        result = [world[0]]
        for transform in parents @ turn @ children:
            result.append(result[-1] @ transform)
        return np.stack(result)

    observed = frames(q0)
    ctx.chain_pos_error = float(np.linalg.norm(observed[:, :3, 3] - world[:, :3, 3], axis=1).max())
    ctx.chain_angle_error = float(Rotation.from_matrix(
        observed[:, :3, :3].transpose(0, 2, 1) @ world[:, :3, :3]).magnitude().max())
    jar_local = world[-1, :3, :3].T @ (obj_pos(ctx, "pill_bottle") - world[-1, :3, 3])
    axis_local = world[-1, :3, :3].T @ quat_rotate_vec(obj_quat_xyzw(ctx, "pill_bottle"), (0, 0, 1))

    def forward(q):
        chain = frames(q)
        last = chain[-1]
        axis = last[:3, :3] @ axis_local
        lip = jar_lip(last[:3, 3] + last[:3, :3] @ jar_local, axis)
        low = min(float(np.min(points @ frame[2, :3]) + frame[2, 3])
                  for (_, points), frame in zip(shells, chain[4:]))
        return axis, lip, low

    return forward, q0


def plan_wrist_stroke(ctx, shells):
    """Solve a pair of dosing poses after the loaded grasp has settled."""
    from scipy.optimize import least_squares

    forward, q0 = wrist_model(ctx, shells)
    hardware = ctx.hardware_limits
    cup = obj_pos(ctx, "steel_cup")

    # Aim slightly upstream within the bore to allow for the capsule's
    # horizontal velocity after it clears the lip.
    lo, hi = hardware[:, 0] + math.radians(14), hardware[:, 1] - math.radians(14)
    def fit_pose(start, up, height, heading):
        target_axis = np.r_[np.sqrt(1 - up**2) * heading, up]
        aim = cup + [0, 0, height] - .025 * np.r_[heading, 0.]
        def residual(q):
            axis, lip, clearance = forward(q)
            return np.r_[100 * (lip[:2] - aim[:2]), 12 * (lip[2] - aim[2]),
                         35 * (axis - target_axis), 230 * min(0., clearance - .195),
                         (q - start) * [.23, .23, .23, .23, .16, .16, .16]]
        return least_squares(residual, np.clip(start, lo, hi), bounds=(lo, hi), max_nfev=85).x

    trials = []
    for angle in (50, 65, 80, 95, 110):
        heading = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
        ready = fit_pose(q0, .35, .18, heading)
        tip = fit_pose(ready, -.46, .168, heading)
        ready = fit_pose(tip, .35, .184, heading)
        axis, lip, _ = forward(tip)
        path_low = min(forward(ready + f*(tip-ready))[2] for f in np.linspace(0,1,9))
        score = (100 * abs(axis[2] + .46) + 300 * max(0., .19 - path_low)
                 + 55 * abs(lip[2] - cup[2] - .168) + .5*np.linalg.norm(tip-ready) + .25*np.linalg.norm(ready-q0))
        trials.append((score, ready, tip))
    _, ready, tip = min(trials, key=lambda candidate: candidate[0])
    ctx.planned_up = [round(float(forward(q)[0][2]), 4) for q in (ready, tip)]
    ctx.planned_lip = np.round(forward(tip)[1] - cup, 4).tolist()
    ctx.kinematics = forward
    ctx.wrist_diagnostics = {}
    return q0, ready, tip


def pill_counting():
    jar = (0.46, -0.12)
    cup = (0.47, 0.085)
    count = 6
    pack_welds = [Weld(f"packed_{i}", "PillBottle", f"CapsulePill_{i}", False) for i in range(count)]
    bank = WeldBank([Weld("jar_pinch", "Robot/gripper/Geometry/base_mount/base", "PillBottle", False),
                     *pack_welds], 1)

    def initial(b, c, yaw):
        poses = {"pill_bottle": pose7_from_xyzyaw(*b, 0.001, yaw), "steel_cup": pose7_from_xyzyaw(*c, 0, 0)}
        # Start with six separate rigid capsules inside the open jar.
        for i in range(count):
            t = i * 2 * math.pi / count + yaw
            poses[f"pill_{i}"] = pose7_from_xyzyaw(
                b[0] + 0.015 * math.cos(t), b[1] + 0.015 * math.sin(t), 0.020, 0
            )
        return poses

    def entities():
        bank.bind()
        bind_materials(
            {
                "*/CapsulePill_*/Collision/capsule": {
                    # Resolve the first contact with the thin steel floor before
                    # a falling capsule can traverse its own radius.
                    "ke": 18000.0,
                    "kd": 450.0,
                    "condim": 3,
                    "mu": 0.16,
                    "priority": 2,
                }
            }
        )
        out = {
            "pill_bottle": rigid_cfg("PillBottle", tea_jar(False), (*jar, 0.001)),
            "steel_cup": rigid_cfg("SteelCup", receiving_cup(), (*cup, 0), kinematic=True),
        }
        poses = initial(jar, cup, 0)
        for i in range(count):
            out[f"pill_{i}"] = rigid_cfg(
                f"CapsulePill_{i}",
                capsule(),
                poses[f"pill_{i}"][:3],
                linear_damping=0.025,
                angular_damping=0.18,
            )
        return out

    def sample(rng, variant_id, seed):
        b = np.array(jar) + rng.uniform(-0.014, 0.014, 2)
        c = np.array(cup) + rng.uniform(-0.014, 0.014, 2)
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses=initial(b, c, rng.uniform(-math.pi, math.pi)),
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.016),
            params={"n_target": int(rng.integers(1, 5)), "jar_xy": b.tolist(), "cup_xy": c.tolist()},
        )

    def factory(ctx):
        import warp as wp

        # The oblique pinch leaves the wrist above the rim at breakaway.
        flat = top_down_franka(yaw=math.radians(-59), pitch=math.radians(18),
                               roll=math.radians(34), device=ctx.device)
        par = ctx.ep_spec.params
        b = par.get("jar_xy", jar)
        # A loaded bilateral pinch locks the jar against roll in the soft pads.
        equality = ctx.sim.physics_manager.get_model().mujoco
        row = bank.rows["jar_pinch"][0]
        for array, values in ((equality.eq_solimp, [.996, .999, .0015, .5, 2.]),
                              (equality.eq_solref, [.008, 1.])):
            tensor = wp.to_torch(array)
            tensor[row] = tensor.new_tensor(values)
        bank.reset()
        ctx.jar_gripped = False
        ctx.bilateral_load = 0.0
        ctx.min_jar_up = 1.0
        robot = ctx.servo.robot
        names = tuple(f"fr3_link{i}" for i in (4,5,6,7))
        hulls = visual_hulls(robot.cfg.spawn.usd_path, names)
        shells = [(robot.body_names.index(name), hulls[name]) for name in names]
        from .score_counting import pack, low_lip
        pack(ctx)
        ctx.rock_back = False
        ctx.stroke = 0.
        ctx.sim.forward()
        ctx.locked_grip = 0.025
        poise_ready(ctx, [(ctx.servo, (0.45, -0.11, 0.185), flat, 0.039)], steps=180, symmetric_jaws=False)

        def sense(s):
            if s.phase == "grasp_jar" and not s.jar_gripped:
                pinch = min(s.pair_forces.get(side + "_jar", 0.) for side in ("left","right"))
                s.bilateral_load = max(s.bilateral_load, pinch)
                if pinch > 0.025:
                    palm = robot.data.body_link_pose_w.torch[:,s.servo.hand_id]
                    bank.set_enabled("jar_pinch", True,
                                     relative_poses=relative_pose(palm,s.scene["pill_bottle"].data.root_link_pose_w.torch))
                    s.jar_gripped = True
                    meas_ang = float(robot.data.joint_pos.torch[0, s.servo.driver_ids[0]].item())
                    s.locked_grip = float(width_for_angle(meas_ang)) + 0.0012
                    s.servo._cmd_grip = s.locked_grip
            if s.phase == "release" and s.jar_gripped:
                bank.set_enabled("jar_pinch", False)
                s.jar_gripped = False

        ctx.on_post_physics = sense

        def prepare(s):
            s.lift_q, s.ready_q, s.tip_q = plan_wrist_stroke(s, shells)

        def track(s, q):
            arm = s.servo
            target = torch.as_tensor(q, device=s.device, dtype=torch.float32).unsqueeze(0)
            arm.robot.set_joint_position_target(target, joint_ids=arm.arm_ids)

        def blend(a,b,t):
            t = float(np.clip(t,0,1))
            return a + (b-a)*(t*t*(3-2*t))

        def align(s, step):
            track(s, blend(s.lift_q, s.ready_q, step / 75))

        def dose(s, step):
            if len(s.heard) >= s.target:
                s.stroke = max(0., s.stroke - .025)
            else:
                if s.stroke >= 1. and not s.pack_ready and len(s.heard) == len(s.unpacked):
                    s.rock_back = True
                if s.stroke == 0. and s.pack_ready:
                    s.rock_back = False
                s.stroke = float(np.clip(s.stroke + (-.027 if s.rock_back else .022), 0, 1))
            command = blend(s.ready_q, s.tip_q, s.stroke)
            track(s, command)
            if step in (0, 48, 110):
                obs = robot.data.joint_pos.torch[0, s.servo.arm_ids].cpu().numpy()
                axis, lip, low = s.kinematics(obs)
                s.wrist_diagnostics[str(step)] = dict(
                    joint_error_deg=np.rad2deg(obs-command).round(2).tolist(),
                    q_command_deg=np.rad2deg(command).round(1).tolist(),
                    expected_up=round(float(axis[2]),3),
                    measured_up=round(quat_up_z(obj_quat_xyzw(s,"pill_bottle")),3),
                    lip_error_m=np.round(low_lip(s)-lip,4).tolist(),
                    measured_lip_relative_m=np.round(low_lip(s)-obj_pos(s,"steel_cup"),4).tolist(),
                    expected_shell_min_z_m=round(float(low),4))

        def return_to_lift(s, step):
            track(s, blend(s.ready_q, s.lift_q, step/56))

        current = lambda s: s.servo.tool_pos()[0]
        w = [
            FrankaWaypoint("hover_jar", (*b, 0.155), flat, 0.039, speed=0.007, max_steps=40),
            FrankaWaypoint("descend_jar", (*b, 0.094), flat, 0.039, tol=0.003, ori_tol=0.05, speed=0.005, dwell=5, max_steps=56),
            FrankaWaypoint("grasp_jar", (*b, 0.094), flat, lambda s: s.locked_grip, dwell=20, max_steps=36),
            FrankaWaypoint("lift_jar", (*b, 0.180), flat, lambda s: s.locked_grip, dwell=23, max_steps=65),
            FrankaWaypoint("align_jar", current, flat, lambda s: s.locked_grip, on_enter=prepare, on_step=align, dwell=101, max_steps=101),
            FrankaWaypoint("dose_by_impacts", current, flat, lambda s: s.locked_grip, dwell=397, max_steps=397, on_step=dose),
            FrankaWaypoint("lift_clear", current, flat, lambda s: s.locked_grip, on_step=return_to_lift, dwell=68, max_steps=68),
            FrankaWaypoint("return_over", (*b, 0.172), flat, lambda s: s.locked_grip, speed=0.007, max_steps=42),
            FrankaWaypoint("place_jar", (*b, 0.095), flat, lambda s: s.locked_grip, dwell=10, max_steps=45),
            FrankaWaypoint("release", (*b, 0.097), flat, 0.039, dwell=10, max_steps=20),
            FrankaWaypoint("retract", (*b, 0.145), flat, 0.039, speed=0.006),
        ]
        for wp in w:
            wp.symmetric_jaws = False
            wp.ori_weight = 0.65
        return FrankaWaypointController(w)

    def check(s):
        receiver = obj_pos(s, "steel_cup")
        local = [obj_pos(s, f"pill_{i}") - receiver for i in range(count)]
        inside = {
            i for i, pos in enumerate(local) if 0.001 < pos[2] < 0.116 and np.linalg.norm(pos[:2]) < 0.036
        }
        b = obj_pos(s, "pill_bottle")
        up = quat_up_z(obj_quat_xyzw(s, "pill_bottle"))
        remaining = set(range(count)) - s.unpacked
        jar_rot = Rotation.from_quat(obj_quat_xyzw(s, "pill_bottle"))
        retained = 0
        for i in remaining:
            position = jar_rot.inv().apply(obj_pos(s, f"pill_{i}") - b)
            if 0. <= position[2] <= .082 and np.linalg.norm(position[:2]) < .026:
                retained += 1
        joint_history = np.asarray(s.dosing_joints)
        lower, upper = s.hardware_limits.T
        joint_margin = np.rad2deg(np.minimum(joint_history - lower, upper - joint_history).min(axis=0))
        return bool(
            inside == s.heard and len(inside) == s.target == len(s.unpacked) and up > 0.92 and b[2] < 0.012
            and retained == len(remaining)
            and min(s.clearance.values()) >= 0.18 and min(joint_margin) >= 12
            and s.dose_error[0] < .02 and s.dose_error[1] < .005
        ), {
            "arm_shell_min_z_m_by_phase": {k: round(v, 5) for k, v in s.clearance.items()},
            "dose_joint_ranges_deg": np.rad2deg(np.ptp(s.dosing_joints, axis=0)).round(2).tolist(),
            "bilateral_pinch_n": round(s.bilateral_load,4),
            "dose_joint_margin_deg": joint_margin.round(2).tolist(),
            "usd_link_error_m": round(s.chain_pos_error, 6),
            "usd_link_error_rad": round(s.chain_angle_error, 6),
            "maximum_up_error": round(float(s.dose_error[0]), 5),
            "maximum_lip_error_m": round(float(s.dose_error[1]), 6),
            "wrist_tracking": s.wrist_diagnostics,
            "planned_rock_up_z": s.planned_up,
            "planned_lip_relative_m": s.planned_lip,
            "release_lips_relative_m": s.release_lips,
            "minimum_jar_up_z": round(s.min_jar_up,3),
            "n_target": s.target,
            "measured_release_up_z": s.achieved_tips,
            "cup_root_xyz_m": receiver.round(6).tolist(),
            "released_centres_in_cup_frame_m": {
                str(i): local[i].round(6).tolist() for i in sorted(s.unpacked)
            },
            "loaded": count,
            "retained_in_jar": retained,
            "heard_impacts": len(s.heard),
            "pills_in_cup": len(inside),
            "impact_times_s": s.impact_times,
            "packing_model": "static packing constraints release one capsule per measured rocking stroke, followed by free rigid motion",
            "released": len(s.unpacked),
            "release_times_s": s.release_times,
            "bottle_up_z": round(up, 3),
        }

    def light_cup(stage):
        from pxr import UsdLux

        studio = "/World/envs/env_0/LabStudio/Light_"
        for name, power in (("OverheadKey", 1150.0), ("RimSpec", 860.0)):
            light = UsdLux.RectLight.Get(stage, studio + name)
            if light:
                light.GetIntensityAttr().Set(power)

    from .score_counting import Counting

    task = BenchTaskDef(
        task_id="aud_02_pill_counting",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Acoustic capsule counting into a 304 steel cup",
        title_zh="听钢杯撞击声定量倒胶囊",
        duration_s=29.0,
        physics_substeps=12,
        build_entities=entities,
        post_scene_hook=light_cup,
        sample_episode=sample,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            mass_kg=0.060,
            prompt="Discrete salt-weighted hard capsules click against thin stainless steel as the robot tips an open aluminium jar.",
        ),
        contact_pairs=[(f"impact_{i}", (f"CapsulePill_{i}",), ("SteelCup",)) for i in range(count)]
        + [(side+"_jar", ("/"+side+"_pad/",), ("/PillBottle/Collision/wall_",)) for side in ("left","right")],
        camera_eye=(1.09, -0.25, 0.51),
        camera_lookat=(0.51, -0.001, 0.105),
        camera_fov=44.0,
        video_width=640,
        video_height=640,
    )
    task.weld_bank = bank
    task._audio_tracker = Counting
    return task

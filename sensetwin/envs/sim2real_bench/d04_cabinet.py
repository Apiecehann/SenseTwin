"""Pull a passive oak door by its aluminium arch, then carry a cube inside."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from sensetwin.sim.backends import ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg
from .d01_motion import LimitedArm, Observation, placed_tcp, pose, tcp
from .d01_wood import HERE
from .d04_assets import PIVOT, BAR
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw
from .task_kit import FrankaWaypoint as W, FrankaWaypointController, poise_ready_joints, rigid_cfg

CASE = (0.455, -0.235, 0.0)
CASE_ROT = tuple(R.from_euler("z", -94, degrees=True).as_quat())
BLOCK = (0.475, 0.195, 0.0)


def light_cabinet(stage):
    from pxr import Gf, UsdGeom, UsdLux, Vt

    # A vertical strip to camera-right gives the strap and plate different reflections.
    fill = UsdLux.RectLight.Get(stage, "/World/envs/env_0/LabStudio/Light_FrontFill")
    fill.GetWidthAttr().Set(0.32)
    fill.GetHeightAttr().Set(0.72)
    fill.GetIntensityAttr().Set(3200)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.58, -0.52, 0.15),
                                    Gf.Vec3d(0.31, 0.16, 0.15), Gf.Vec3d(0, 0, 1))
    fill.GetOrderedXformOps()[0].Set(view.GetInverse())

    curtain = UsdGeom.Mesh.Get(stage, "/World/envs/env_0/LabStudio/CurtainRight")
    if curtain:
        points = np.array(curtain.GetPointsAttr().Get(), dtype=np.float32)
        left = points[:, 0].min()
        points[:, 0] = left + 2.0 * (points[:, 0] - left)
        verts = Vt.Vec3fArray.FromNumpy(points)
        curtain.GetPointsAttr().Set(verts)
        curtain.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(verts))


def task():
    def entities():
        art = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/OakCabinet",
            spawn=UsdFileCfg(usd_path=str(HERE / "d04_cabinet.usdc")),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=CASE, rot=CASE_ROT, joint_pos={"SideHinge": 0.0}
            ),
            actuators={
                "passive": ImplicitActuatorCfg(
                    joint_names_expr=["SideHinge"], stiffness=0.0, damping=0.035, friction=0.025
                )
            },
        )
        return {
            "cabinet": art,
            "block": rigid_cfg("BlockBase", str(HERE / "d01_cube_green.usdc"), BLOCK),
        }

    def sample(rng, v, seed):
        return EpisodeSpec(
            seed,
            v,
            entity_poses={
                "block": pose7_from_xyzyaw(
                    BLOCK[0] + rng.uniform(-0.009, 0.009),
                    BLOCK[1] + rng.uniform(-0.009, 0.009),
                    0,
                    rng.uniform(-0.085, 0.085),
                )
            },
        )

    return BenchTaskDef(
        "3d_04_cabinet_door_place",
        "3d",
        "franka_robotiq",
        "Open the oak cabinet and place a painted cube",
        "开木柜门并放入积木",
        31.0,
        entities,
        factory,
        check,
        TaskAudioMeta(
            "wood_solid_1", "impact", "Aluminium pull turns a cabinet door on its hinge.", mass_kg=0.045
        ),
        sample_episode=sample,
        post_scene_hook=light_cabinet,
        camera_eye=(0.045, -0.610, 0.42),
        camera_lookat=(0.435, 0.104, 0.142),
        camera_fov=43.0,
        video_width=640,
        video_height=640,
    )


def factory(c):
    c.servo = LimitedArm(c)
    # This elbow posture faces the handle from (0.36, 0.04, 0.185) m and leaves
    # wrist travel for the far end of the passive hinge arc.
    # Dorsal-Up positive-q7 elbow-up posture poised cleanly in free space back from the closed door (0 ready contacts)
    ready_q = (0.480, -0.180, -0.450, -2.280, -0.220, 2.120, 2.150)
    poise_ready_joints(c, [("robot", c.servo, ready_q, 0.034)])
    art = c.scene["cabinet"]
    art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
    c.hinge = list(art.joint_names).index("SideHinge")
    case_link = list(art.body_names).index("Case")
    data = art.data.body_link_pose_w.torch[0, case_link].cpu().numpy()
    origin = data[:3].copy()
    base = R.from_quat(data[3:])
    pivot = origin + base.apply(PIVOT)
    o = Observation(
        c,
        ["block"],
        dict(
            robot="/Robot/",
            door="/Leaf/Collision/",
            bar="/Leaf/Collision/grip_col",
            roof="/Case/Collision/roof_col",
            left_wall="/Case/Collision/left_col",
            right_wall="/Case/Collision/right_col",
            back_wall="/Case/Collision/back_col",
            wrist_cam="/WristD405Rig/",
            floor="/Case/Collision/floor_col",
            block="/BlockBase/Collision/",
            left="/left_pad/",
            right="/right_pad/",
        ),
    )
    c.peak_angle = 0.0
    c.clear_frames = 0

    def angle():
        return float(art.data.joint_pos.torch[0, c.hinge])

    o.debug = lambda c: {"hinge_deg": round(np.rad2deg(angle()), 2)}

    def watch(c):
        is_scripted = bool(getattr(c, "scripted", True))
        if c.phase.startswith("pull") or c.phase in ("pinch_bar", "ungrip", "clear_handle") or not is_scripted:
            o.hits["pull_cam_door"] += int(o.touching("wrist_cam", "door") or o.touching("wrist_cam", "roof"))
        if c.phase.startswith("pull") or c.phase == "pinch_bar" or not is_scripted:
            if all(o.touching(k, "bar") for k in ("left", "right")):
                o.hits["bilateral_bar"] += 1
                c.peak_angle = max(c.peak_angle, np.rad2deg(angle()))
        if c.phase in (
            "glide_to_cube",
            "cross_to_cube",
            "above_cube",
            "lift_cube",
            "align_cube",
            "insert",
            "lower",
            "release_cube",
            "withdraw",
            "clear",
        ) or (not is_scripted and not all(o.touching(k, "bar") for k in ("left", "right"))):
            if is_scripted or all(o.touching(k, "block") for k in ("left", "right")) or c.peak_angle >= 30.0:
                strikes = [(i, j) for i in ("robot", "wrist_cam", "block") for j in ("door", "roof", "left_wall", "right_wall", "back_wall") if o.touching(i, j)]
                o.hits["routing_collisions"] += int(bool(strikes))
                for i, j in strikes:
                    o.hits[i + "_" + j] += 1
                    if o.hits[i + "_" + j] == 1:
                        pair = next(
                            (a, b)
                            for a, b in o.pairs
                            if (a in o.groups[i] and b in o.groups[j])
                            or (b in o.groups[i] and a in o.groups[j])
                        )
                        print("First routing contact", c.phase, [o.names[k] for k in pair], flush=True)
            if all(o.touching(k, "block") for k in ("left", "right")):
                o.hits["bilateral_cube"] += 1
        if c.phase == "clear" or not is_scripted:
            c.clear_frames = (
                c.clear_frames + 1
                if o.touching("block", "floor") and not o.touching("block", "robot")
                else 0
            )

    o.extra = watch

    def hand(q):
        u = float(np.clip(q / np.deg2rad(104.0), 0.0, 1.0))
        u_yaw = float(np.clip(u / 0.54, 0.0, 1.0))
        u_yaw = u_yaw * u_yaw * (3.0 - 2.0 * u_yaw)
        yaw_lag = np.deg2rad(90.0 * u_yaw)
        u_pit = float(np.clip((u - 0.46) / 0.54, 0.0, 1.0))
        u_pit = u_pit * u_pit * (3.0 - 2.0 * u_pit)
        pitch = 124.0 + 4.0 * min(1.0, u / 0.46) + 31.0 * u_pit
        return base * R.from_euler("z", q - yaw_lag) * R.from_euler("y", pitch, degrees=True) * R.from_euler("z", 180.0, degrees=True)

    def mat(r):
        return torch.as_tensor(r.as_matrix(), device=c.device, dtype=torch.float32)

    bar_mid = np.array([-0.033, BAR[1], 0.154], dtype=np.float64)
    def handle(q):
        return pivot + (base * R.from_euler("z", q)).apply(bar_mid)

    def freeze(c):
        c.release_tcp = tcp(c)
        c.release_rot = R.from_matrix(c.servo.hand_rot()[0].cpu().numpy())
        c.release_door_rot = base * R.from_euler("z", angle())

    def cube_freeze(c):
        c.placed = tcp(c)

    p, rb = pose(c, "block")
    grasp = p + rb.apply([0, 0, 0.032])
    upright = base * R.from_euler("y", 138.0, degrees=True) * R.from_euler("z", 180.0, degrees=True)
    insrot = base * R.from_euler("z", -12.0, degrees=True) * R.from_euler("y", 138.0, degrees=True) * R.from_euler("z", 180.0, degrees=True)
    pickrot = rb * base * R.from_euler("y", 135, degrees=True) * R.from_euler("z", 180.0, degrees=True)

    def carry(x, y, z):
        return lambda c: placed_tcp(c, "block", origin + base.apply([x, y, z]), rb)

    def joint_transit(target, frames):
        def drive(c, step):
            arm = c.servo
            q = arm.robot.data.joint_pos.torch
            if step == 0:
                c.transit_start = q[:, arm.arm_ids].clone()
            u = min(1., (step + 1) / frames)
            u = u*u*(3-2*u)
            ref = c.transit_start + u * (q.new_tensor(target) - c.transit_start)
            goal = arm.robot.data.joint_pos_target.torch.clone()
            goal[:, arm.arm_ids] = ref
            arm.robot.set_joint_position_target(goal)
        return drive

    q0 = angle()
    wps = [
        W(
            "approach_bar",
            handle(q0) - hand(q0).as_matrix()[:, 2] * 0.093,
            mat(hand(q0)),
            0.034,
            ori_tol=0.07,
            speed=0.007,
            max_steps=90,
        ),
        W(
            "reach_bar",
            handle(q0),
            mat(hand(q0)),
            0.027,
            tol=0.0025,
            dwell=8,
            max_steps=55,
            speed=0.005,
        ),
        W("pinch_bar", handle(q0), mat(hand(q0)), 0.0002, dwell=20, max_steps=32),
    ]
    for deg in (12, 24, 36, 48, 60, 73, 86, 96, 103):
        q = np.deg2rad(deg)
        wps.append(
            W(
                f"pull_{deg}",
                handle(q),
                mat(hand(q)),
                0.0002,
                tol=0.004,
                ori_tol=0.10,
                dwell=4,
                max_steps=46,
                speed=0.0030,
            )
        )
    wps.extend(
        [
            W(
                "ungrip",
                lambda c: c.release_tcp,
                lambda c: mat(c.release_rot),
                0.020,
                dwell=16,
                max_steps=24,
                on_enter=freeze,
            ),
            W(
                "clear_handle",
                lambda c: c.release_tcp + c.release_door_rot.apply([-0.007, 0.122, 0.032]),
                lambda c: mat(c.release_rot),
                0.020,
                tol=0.008,
                ori_tol=0.15,
                max_steps=58,
                speed=0.0058,
            ),
            # Direct straight-line Cartesian glide from handle exit straight over the cube (0 detour loop!)
            # while exact orthogonal P_null tucks the redundant elbow into the verified door-clearing posture:
            W("glide_to_cube", grasp + [-0.035, 0.018, 0.125], mat(pickrot), 0.036,
              tol=0.010, ori_tol=0.12, dwell=4, max_steps=62, speed=0.0065,
              on_enter=lambda c: setattr(c.servo, "nullspace_q", (1.220, 0.400, -1.180, -2.080, -0.045, 2.230, 2.310))),
            W("above_cube", grasp + [0, 0, 0.075], mat(pickrot), 0.037, tol=0.003, ori_tol=0.04, dwell=12, speed=0.0068, max_steps=95),
            W("reach_cube", grasp, mat(pickrot), 0.035, tol=0.003, dwell=6, max_steps=55, speed=0.006,
              on_enter=lambda c: setattr(c.servo, "nullspace_q", None)),
            W("pinch_cube", grasp, mat(pickrot), 0.012, dwell=20, max_steps=28),
            W(
                "lift_cube",
                grasp + [0, 0, 0.060],
                mat(pickrot),
                0.012,
                tol=0.005,
                dwell=5,
                max_steps=55,
                speed=0.006,
            ),
            W(
                "align_cube",
                carry(-0.210, 0.054, 0.060),
                mat(upright),
                0.012,
                tol=0.005,
                dwell=5,
                max_steps=82,
                speed=0.007,
            ),
            W(
                "insert",
                carry(-0.091, 0.054, 0.044),
                mat(upright),
                0.012,
                tol=0.004,
                dwell=5,
                max_steps=85,
                speed=0.006,
            ),
            W(
                "lower",
                carry(-0.091, 0.054, 0.0165),
                mat(upright),
                0.012,
                tol=0.0025,
                dwell=8,
                max_steps=65,
                speed=0.004,
            ),
            W(
                "release_cube",
                lambda c: c.placed,
                mat(upright),
                0.0245,
                dwell=14,
                max_steps=24,
                on_enter=cube_freeze,
            ),
            W(
                "withdraw",
                lambda c: c.placed + base.apply([-0.175, 0.000, 0.016]),
                mat(upright),
                0.0245,
                tol=0.008,
                max_steps=60,
                speed=0.007,
            ),
            W("clear", lambda c: c.placed + base.apply([-0.225, 0.000, 0.018]), mat(upright),
              0.026, speed=0.006, dwell=38, max_steps=68),
        ]
    )
    for wp in wps:
        wp.symmetric_jaws = False
    return FrankaWaypointController(wps)


def check(c):
    cbase, rot = pose(c, "cabinet")
    p, r = pose(c, "block")
    local = rot.inv().apply(p - cbase)
    a = np.rad2deg(float(c.scene["cabinet"].data.joint_pos.torch[0, c.hinge]))
    error = np.rad2deg(np.arccos(np.clip((rot.inv() * r).as_matrix()[2, 2], -1, 1)))
    o = c.observation
    m = dict(
        final_hinge_deg=round(a, 2),
        peak_hinge_deg=round(c.peak_angle, 2),
        block_bottom_local_mm=(local * 1000).round(2).tolist(),
        cube_tilt_deg=round(error, 2),
        supported_frames=c.clear_frames,
        contacts=dict(o.hits),
        phase_frames=o.frames,
    )
    return (
        bool(
            a >= 78
            and c.peak_angle >= 78
            and -0.118 < local[0] < 0.120
            and abs(local[1]) < 0.109
            and abs(local[2] - 0.016) < 0.003
            and error < 5
            and c.clear_frames >= 30
            and o.hits["routing_collisions"] == 0
            and o.hits["pull_cam_door"] == 0
            and min(o.hits["bilateral_bar"], o.hits["bilateral_cube"]) >= 4
        ),
        m,
    )

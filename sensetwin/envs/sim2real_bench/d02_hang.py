"""Rim pinch, gentle 28-deg zero-pretzel transport and physical suspension on a wooden peg."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from .d01_motion import LimitedArm, Observation, pose, tcp
from .d01_wood import HERE
from .d02_assets import APERTURE, PEG_LENGTH, PEG_Z, SLOPE, body_radius, ear_path
from sensetwin.sim.backends.newton_materials import bind_materials
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw
from .task_kit import FrankaWaypoint as W, FrankaWaypointController, poise_ready, poise_ready_joints, rigid_cfg

START = (0.455, 0.130, 0.0)
RACK = (0.515, -0.080, 0.0)
RACK_YAW_RAD = np.pi  # Target upper peg points toward +Y (open toward mug & front-right camera!)
GRIP = 0.000
OPEN = 0.021


def factory(c):
    c.servo = LimitedArm(c)
    # Explicit Rz(-58 deg) * Rx(180 deg) (symmetric_jaws=False, q7 ~ +2.05 rad):
    #   +X_base (D405 wrist camera) points forward-right (+0.53 X, -0.85 Y) straight toward the wooden mug tree
    #   (and +24 deg Dorsal-Up during -28 deg carry tilt — zero upside-down wrist, zero forearm self-clipping!),
    #   while +/-Y_base pinches the mug rim radially at [-0.0354, -0.0222, 0.084]!
    grasp_yaw_deg = -58.0
    vertical = R.from_euler("z", grasp_yaw_deg, degrees=True) * R.from_euler("x", 180.0, degrees=True)
    poise_ready_joints(c, [("robot", c.servo, (0.26, -0.24, 0.02, -2.42, 0.08, 2.18, 2.06), OPEN)])
    poise_ready(c, [(c.servo, (0.418, 0.108, 0.215), vertical.as_matrix(), OPEN)], symmetric_jaws=False)
    o = Observation(
        c,
        ["mug", "rack"],
        dict(
            ear="/CeramicMug/Collision/ear_",
            wall="/CeramicMug/Collision/wall_w",
            mug="/CeramicMug/Collision/",
            peg="/MugRack/Collision/target",
            robot="/Robot/",
            table="/Table",
            left="/left_pad/",
            right="/right_pad/",
            post="/MugRack/Collision/post",
            foot="/MugRack/Collision/base",
            neighbors="/MugRack/Collision/neighbor_",
        ),
    )
    p0, r0 = pose(c, "mug")
    rack, rr = pose(c, "rack")
    pickrot = r0 * vertical
    rim = p0 + r0.apply([-0.0418 * np.sin(np.deg2rad(58.0)), -0.0418 * np.cos(np.deg2rad(58.0)), 0.084])
    high = rim + [0, 0, 0.155]
    c.peak_flip = 0.0
    c.pre_release_depth = 0.0
    c.hanging_frames = 0
    c.max_rack_tilt = 0.0

    def mat(rot):
        return torch.as_tensor(rot.as_matrix(), device=c.device, dtype=torch.float32)

    def watch(c):
        is_scripted = bool(getattr(c, "scripted", True))
        p, r = pose(c, "mug")
        if not o.touching("mug", "table") and p[2] > 0.06:
            c.peak_flip = max(c.peak_flip, np.rad2deg(np.arccos(np.clip(r.as_matrix()[2, 2], -1, 1))))
        if c.phase in ("lift", "align") or (not is_scripted and o.touching("mug", "robot") and thread_depth(c) < 0.002):
            o.hits["turn_peg_contacts"] += int(o.touching("mug", "neighbors") or o.touching("mug", "peg"))
        if (c.phase in ("pinch", "lift", "align", "thread") or not is_scripted) and all(
            o.touching(k, "wall") for k in ("left", "right")
        ):
            o.hits["bilateral_rim"] += 1
        if not is_scripted and o.touching("mug", "robot"):
            c.pre_release_depth = max(c.pre_release_depth, float(thread_depth(c)))
        if c.phase in ("align", "thread", "seat", "withdraw", "clear") or not is_scripted:
            for k in ("robot", "wall", "ear"):
                for l in ("peg", "post", "foot", "neighbors"):
                    if o.touching(k, l):
                        o.hits[k + "_" + l] += 1
        if c.phase == "clear" or not is_scripted:
            other_support = any(
                o.touching("mug", k) for k in ("robot", "table", "post", "foot", "neighbors")
            ) or o.touching("wall", "peg")
            c.final_contacts = {
                k: o.touching("mug", k) for k in ("robot", "table", "post", "foot", "neighbors")
            }
            c.final_contacts.update(
                ear_peg=o.touching("ear", "peg"), wall_peg=o.touching("wall", "peg")
            )
            stable = o.touching("ear", "peg") and not other_support
            c.hanging_frames = c.hanging_frames + 1 if stable else 0
        c.max_rack_tilt = max(
            c.max_rack_tilt, np.rad2deg(np.arccos(np.clip(pose(c, "rack")[1].as_matrix()[2, 2], -1, 1)))
        )

    o.extra = watch
    o.debug = lambda c: {
        "support": getattr(c, "final_contacts", {}),
        "depth_mm": round(1000 * thread_depth(c), 1),
        "mug_tilt_deg": round(float(np.rad2deg(np.arccos(np.clip(pose(c, "mug")[1].as_matrix()[2, 2], -1, 1)))), 1),
        "rack_tilt_deg": round(c.max_rack_tilt, 2),
    }

    # Gentle -28 deg tilt (instead of 108 deg flip!): soft settling (<2 deg rack tilt) with minimal wrist motion!
    carry_mug_rot = rr * R.from_euler("z", 180, degrees=True) * R.from_euler("y", -28, degrees=True)
    carry_hand_rot = carry_mug_rot * vertical

    def capture(c):
        pm, rm = pose(c, "mug")
        c.ap_start = pm + rm.apply(APERTURE)
        c.offset = tcp(c) - c.ap_start
        c.path_start = c.step_idx
        c.seat_tcp = None

    def glide(s, dz, travel):
        def target(c):
            if c.phase == "seat" and (c.seat_tcp is not None or o.touching("ear", "peg")):
                if c.seat_tcp is None:
                    c.seat_tcp = tcp(c)
                return c.seat_tcp
            pm, rm = pose(c, "mug")
            aperture = pm + rm.apply(APERTURE)
            c.offset = 0.975 * c.offset + 0.025 * (tcp(c) - aperture)
            u = np.clip((c.step_idx - c.path_start) / travel, 0, 1)
            u = u * u * (3 - 2 * u)
            dest = rack + rr.apply([0, -s, PEG_Z + SLOPE * s + dz])
            return (1 - u) * c.ap_start + u * dest + c.offset

        return target

    def freeze(c):
        c.free_tcp = tcp(c)
        c.free_rot = mat(R.from_matrix(c.servo.hand_rot()[0].cpu().numpy()))
        c.pre_release_depth = thread_depth(c)

    def clearance(c):
        c.clear_tcp = tcp(c) + np.array([-0.045, 0.065, 0.015])

    wps = [
            W(
                "above",
                rim + [0, 0, 0.060],
                mat(pickrot),
                OPEN,
                speed=0.007,
                ori_tol=0.045,
                max_steps=70,
                ori_weight=0.80,
            ),
            W("rim", rim, mat(pickrot), OPEN, tol=0.002, dwell=6, max_steps=48),
            W("pinch", rim, mat(pickrot), GRIP, dwell=22, max_steps=35),
            W("lift", high, mat(pickrot), GRIP, tol=0.006, dwell=6, max_steps=60, speed=0.007),
            W(
                "align",
                glide(0.125, 0.0, 105),
                mat(carry_hand_rot),
                GRIP,
                dwell=125,
                max_steps=125,
                on_enter=capture,
                speed=0.0035,
            ),
            W(
                "thread",
                glide(0.0685, 0.0, 70),
                mat(carry_hand_rot),
                GRIP,
                dwell=85,
                max_steps=85,
                on_enter=capture,
                speed=0.0018,
            ),
            W(
                "seat",
                glide(0.0685, -0.018, 36),
                mat(carry_hand_rot),
                GRIP,
                dwell=44,
                max_steps=44,
                on_enter=capture,
                speed=0.0013,
            ),
            W(
                "release",
                lambda c: c.free_tcp,
                lambda c: c.free_rot,
                0.012,
                dwell=14,
                max_steps=22,
                on_enter=freeze,
            ),
            W(
                "withdraw",
                lambda c: c.free_tcp - c.free_rot.cpu().numpy()[:, 2] * 0.065,
                lambda c: c.free_rot,
                0.016,
                dwell=10,
                max_steps=48,
                speed=0.005,
            ),
            W("clear", lambda c: c.clear_tcp, lambda c: c.free_rot, OPEN,
              dwell=45, max_steps=70, speed=0.005, on_enter=clearance),
    ]
    for wp in wps:
        wp.symmetric_jaws = False
    return FrankaWaypointController(wps)


def thread_depth(c):
    p, r = pose(c, "mug")
    po, ro = pose(c, "rack")
    b = r.inv().apply(po + ro.apply([0, 0, PEG_Z]) - p)
    d = r.inv().apply(ro.apply([0, -1, SLOPE]))
    if abs(d[1]) < 0.1:
        return 0.0
    s = -b[1] / d[1]
    x, _, z = b + s * d
    path = ear_path(np.linspace(np.pi, 0, 97))
    outer = np.interp(z, path[:, 2], path[:, 0])
    wall = body_radius(z)
    if s < 0.006 or abs(z - 0.05) > 0.0325 or not wall - 0.0005 < x < outer + 0.0005:
        return 0.0
    return max(0.0, (PEG_LENGTH - s) * np.hypot(1, SLOPE))


def check(c):
    o = c.observation
    d = thread_depth(c)
    robot_rack_hits = sum(o.hits.get(f"robot_{l}", 0) for l in ("peg", "post", "foot", "neighbors"))
    metrics = dict(
        peg_depth_mm=round(1000 * d, 2),
        release_depth_mm=round(1000 * c.pre_release_depth, 2),
        free_hanging_frames=c.hanging_frames,
        turn_peg_contacts=o.hits["turn_peg_contacts"],
        robot_rack_contacts=robot_rack_hits,
        bilateral_rim_frames=o.hits["bilateral_rim"],
        settled_hang_tilt_deg=round(c.peak_flip, 2),
        max_stand_tilt_deg=round(c.max_rack_tilt, 2),
        final_contacts=getattr(c, "final_contacts", {}),
        phase_frames=o.frames,
    )
    return (
        bool(
            d >= 0.018
            and c.pre_release_depth >= 0.018
            and c.hanging_frames >= 30
            and o.hits["bilateral_rim"] >= 4
            and o.hits["turn_peg_contacts"] == 0
            and robot_rack_hits == 0
            and c.max_rack_tilt < 5
        ),
        metrics,
    )


def task():
    def entities():
        bind_materials(
            {
                "*/CeramicMug/Collision/wall_w*": {"condim": 4, "mu_torsional": 0.0045},
                "*/CeramicMug/Collision/ear_*": {
                    "condim": 6,
                    "mu_torsional": 0.0008,
                    "mu_rolling": 0.00065,
                },
            }
        )
        rack_cfg = rigid_cfg("MugRack", str(HERE / "d02_tree.usdc"), RACK)
        rack_cfg.init_state.rot = tuple(R.from_euler("z", 180, degrees=True).as_quat())
        return {
            "rack": rack_cfg,
            "mug": rigid_cfg("CeramicMug", str(HERE / "d02_mug.usdc"), START),
        }

    def sample(rng, vid, seed):
        poses = {
            "mug": pose7_from_xyzyaw(
                START[0] + rng.uniform(-0.007, 0.007),
                START[1] + rng.uniform(-0.007, 0.007),
                START[2],
                rng.uniform(-0.06, 0.06),
            ),
            "rack": pose7_from_xyzyaw(
                RACK[0] + rng.uniform(-0.007, 0.007),
                RACK[1] + rng.uniform(-0.007, 0.007),
                RACK[2],
                RACK_YAW_RAD + rng.uniform(-0.06, 0.06),
            ),
        }
        return EpisodeSpec(seed, vid, entity_poses=poses)

    return BenchTaskDef(
        "3d_02_hang_mug",
        "3d",
        "franka_robotiq",
        "PINYU ceramic mug on beech mug tree",
        "白瓷杯穿挂榉木杯架",
        21.5,
        entities,
        factory,
        check,
        TaskAudioMeta("ceramic_2", "impact", "Ceramic ear settles on beech peg.", mass_kg=0.30),
        contact_pairs=[("tree", ("CeramicMug",), ("MugRack",))],
        sample_episode=sample,
        camera_eye=(0.92, -0.51, 0.37),
        camera_lookat=(0.480, 0.000, 0.160),
        camera_fov=45.0,
        video_width=640,
        video_height=640,
    )

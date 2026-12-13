"""Physical hardcover insertion into either tier of the full-height ash shelf."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from .d01_motion import LimitedArm, Observation, pose, tcp
from .d01_wood import HERE
from .d03_assets import FLOOR, SLOTS, VARIANTS, HEIGHTS, WIDTHS
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw
from sensetwin.sim.backends.newton_materials import bind_materials
from .task_kit import FrankaWaypoint as W, FrankaWaypointController, poise_ready, poise_ready_joints, rigid_cfg

SHELF = (0.465, -0.025, 0.0)
SHELF_YAW = np.deg2rad(-72)
SHELF_ROT = R.from_euler("z", SHELF_YAW)


def start_book(v):
    _, slot = VARIANTS[v % len(VARIANTS)]
    return np.array(SHELF) + SHELF_ROT.apply([-0.304, SLOTS[slot] - 0.016, 0.0])


GRIP = 0.006


def task():
    def entities(v=0):
        v %= len(VARIANTS)
        bind_materials(
            {
                "*/TargetBook/Collision/book_target": {"mu": 1.05, "condim": 4, "mu_torsional": 0.005},
                "*/RoofedBookshelf/Collision/*": {"mu": 0.38, "priority": 1},
            }
        )
        return {
            "bookshelf": rigid_cfg(
                "RoofedBookshelf",
                str(HERE / f"d03_shelf_{v}.usdc"),
                SHELF,
                rot=tuple(SHELF_ROT.as_quat()),
                kinematic=True,
            ),
            "target_book": rigid_cfg(
                "TargetBook",
                str(HERE / f"d03_book_{v}.usdc"),
                tuple(start_book(v)),
                rot=tuple(SHELF_ROT.as_quat()),
            ),
        }

    def sample(rng, v, seed):
        poses = {
            k: pose7_from_xyzyaw(
                p[0] + rng.uniform(-0.008, 0.008),
                p[1] + rng.uniform(-0.008, 0.008),
                0,
                SHELF_YAW + rng.uniform(-0.028, 0.028),
            )
            for k, p in (("bookshelf", SHELF), ("target_book", start_book(v)))
        }
        return EpisodeSpec(seed, v, entity_poses=poses)

    return BenchTaskDef(
        "3d_03_roofed_bookshelf",
        "3d",
        "franka_robotiq",
        "TLXT hardcover insertion into a two-tier ash cubby",
        "双层水曲柳书柜插书",
        30.0,
        entities,
        factory,
        check,
        TaskAudioMeta(
            "wood_solid_1", "scrape", "Rigid hardcover slides into a fitted row.", mass_kg=0.165
        ),
        num_variants=len(VARIANTS),
        build_entities_variant=entities,
        sample_episode=sample,
        camera_eye=(0.99, -0.68, 0.43),
        camera_lookat=(0.515, 0.045, 0.282),
        camera_fov=49.0,
        video_width=640,
        video_height=640,
    )


def factory(c):
    c.servo = LimitedArm(c)
    palm = R.from_euler("y", -0.78) * R.from_euler("x", np.pi)
    # Seed Dorsal-Up branch (+X_base D405 camera strictly on top of wrist, clear above standing book)
    poise_ready_joints(c, [("robot", c.servo, (-0.52, -0.50, 1.38, -2.22, -0.06, 1.84, 2.72), 0.040)])
    poise_ready(c, [(c.servo, (0.318, 0.318, 0.282), (SHELF_ROT * palm).as_matrix(), 0.040)], symmetric_jaws=False)
    tier, slot = VARIANTS[c.ep_spec.variant_id % len(VARIANTS)]
    o = Observation(
        c,
        ["target_book"],
        dict(
            target="/TargetBook/Collision/",
            fixed="/RoofedBookshelf/Collision/book_fixed",
            support="/RoofedBookshelf/Collision/" + ("middle_col" if tier else "bottom_col"),
            roof="/RoofedBookshelf/Collision/" + ("roof_col" if tier else "middle_col"),
            shelf_any="/RoofedBookshelf/Collision/",
            wrist_cam="/WristD405Rig/",
            robot="/Robot/",
            left="/left_pad/",
            right="/right_pad/",
        ),
    )
    s, rs = pose(c, "bookshelf")
    p, r = pose(c, "target_book")

    def mat(rot):
        return torch.as_tensor(rot.as_matrix(), device=c.device, dtype=torch.float32)

    rp = mat(r * palm)
    ri = mat(rs * palm)
    pushrot = mat(rs * R.from_euler("y", -1.10) * R.from_euler("x", np.pi))
    f = FLOOR[tier]
    y = SLOTS[slot]
    h = HEIGHTS[(tier * 4 + slot + 2 * (c.ep_spec.variant_id % len(VARIANTS))) % len(HEIGHTS)]
    pick = p + r.apply([-0.034, 0, h - 0.044])

    def cache(c):
        c.offset = tcp(c) - pose(c, "target_book")[0]
        c.initial_offset = c.offset.copy()

    def begin(c):
        c.from_p = pose(c, "target_book")[0]
        c.begin = c.step_idx

    def path(x, h, steps):
        def command(c):
            pos, _ = pose(c, "target_book")
            u = np.clip((c.step_idx - c.begin) / steps, 0, 1)
            u = u * u * (3 - 2 * u)
            desired = (1 - u) * c.from_p + u * (s + rs.apply([x, y, f + h]))
            offset = np.clip(tcp(c) - pos, c.initial_offset - 0.012, c.initial_offset + 0.012)
            c.offset = 0.97 * c.offset + 0.03 * offset
            return desired + c.offset

        return command

    def freeze(c):
        c.seated_tcp = tcp(c)

    def plank(x, h):
        return s + rs.apply([x, y, f + h])

    def push(c):
        pos, _ = pose(c, "target_book")
        if rs.inv().apply(pos - s)[0] >= -0.013 or c.stop_push is not None:
            if c.stop_push is None:
                c.stop_push = tcp(c)
            return c.stop_push
        return plank(-0.079, 0.104)

    c.stop_push = None
    c.stable = 0

    def watch(c):
        is_scripted = bool(getattr(c, "scripted", True))
        if all(o.touching(k, "target") for k in ("left", "right")) and (
            c.phase in ("pinch", "lift", "align", "insert") or not is_scripted
        ):
            o.hits["bilateral_book"] += 1
        if c.phase in (
            "align",
            "insert",
            "lower",
            "release",
            "withdraw",
            "behind_spine",
            "push_spine",
            "back_out",
        ) or not is_scripted:
            o.hits["roof_contacts"] += int(o.touching("roof", "target") or o.touching("roof", "robot"))
            o.hits["shelf_robot_contacts"] += int(o.touching("shelf_any", "robot"))
            o.hits["wrist_cam_contacts"] += int(o.touching("shelf_any", "wrist_cam"))
            o.hits["neighbor_contacts"] += int(o.touching("target", "fixed"))
        if c.phase == "clear" or not is_scripted:
            c.stable = (
                c.stable + 1
                if o.touching("target", "support") and not o.touching("target", "robot")
                else 0
            )

    o.extra = watch
    wps = [
            W(
                "over_front",
                pick + r.apply([-0.068, 0, 0.078]),
                rp,
                0.040,
                ori_tol=0.06,
                dwell=8,
                max_steps=85,
                speed=0.007,
            ),
            W("reach", pick, rp, 0.039, tol=0.003, dwell=7, max_steps=52, speed=0.004),
            W("pinch", pick, rp, GRIP, dwell=22, max_steps=30),
            W(
                "lift",
                pick + [0, 0, f + 0.054],
                rp,
                GRIP,
                tol=0.004,
                dwell=12,
                max_steps=120,
                speed=0.004,
                on_exit=cache,
            ),
            W(
                "align",
                path(-0.199, 0.021, 65),
                ri,
                GRIP,
                dwell=80,
                max_steps=80,
                on_enter=begin,
                speed=0.003,
            ),
            W(
                "insert",
                path(-0.083, 0.009, 76),
                ri,
                GRIP,
                dwell=92,
                max_steps=92,
                on_enter=begin,
                speed=0.0025,
            ),
            W(
                "lower",
                path(-0.083, 0.001, 18),
                ri,
                GRIP,
                dwell=27,
                max_steps=27,
                on_enter=begin,
                speed=0.0015,
            ),
            W("release", lambda c: c.seated_tcp, ri, 0.034, dwell=16, max_steps=25, on_enter=freeze),
            W(
                "withdraw",
                lambda c: c.seated_tcp + rs.apply([-0.132, 0, 0.006]),
                ri,
                0.036,
                tol=0.005,
                max_steps=60,
                speed=0.005,
            ),
            W(
                "behind_spine",
                plank(-0.236, 0.104),
                pushrot,
                0.006,
                tol=0.004,
                ori_tol=0.09,
                dwell=10,
                max_steps=90,
                speed=0.005,
            ),
            W("push_spine", push, pushrot, 0.006, tol=0.0025, dwell=12, max_steps=160, speed=0.0032),
            W("back_out", plank(-0.236, 0.106), pushrot, 0.006, tol=0.007, max_steps=75, speed=0.006),
            W("clear", plank(-0.286, 0.106), pushrot, 0.034, speed=0.005, dwell=20, max_steps=65),
    ]
    for wp in wps:
        wp.symmetric_jaws = False
    return FrankaWaypointController(wps)


def check(c):
    tier, slot = VARIANTS[c.ep_spec.variant_id % len(VARIANTS)]
    p, r = pose(c, "target_book")
    s, rs = pose(c, "bookshelf")
    xyz = rs.inv().apply(p - s)
    in_shelf = rs.inv() * r
    orient = np.rad2deg(in_shelf.magnitude())
    variant = c.ep_spec.variant_id % len(VARIANTS)
    index = (tier * 4 + slot + 2 * variant) % len(HEIGHTS)
    half_extents = np.array([0.158, WIDTHS[index], HEIGHTS[index]]) / 2
    center = xyz + in_shelf.apply([0, 0, half_extents[2]])
    projected = np.abs(in_shelf.as_matrix()) @ half_extents
    left_edge = SLOTS[slot - 1] + WIDTHS[(index - 1) % len(WIDTHS)] / 2
    right_edge = SLOTS[slot + 1] - WIDTHS[(index + 1) % len(WIDTHS)] / 2
    clearances = [center[1] - projected[1] - left_edge, right_edge - center[1] - projected[1]]
    roof_clearance = FLOOR[tier] + 0.276 - center[2] - projected[2]
    o = c.observation
    m = dict(
        tier=tier,
        slot=slot,
        book_local_mm=(xyz * 1000).round(2).tolist(),
        floor_mm=1000 * FLOOR[tier],
        adjacent_clearances_mm=(1000 * np.array(clearances)).round(2).tolist(),
        roof_clearance_mm=round(1000 * roof_clearance, 2),
        centerline_error_mm=round(1000 * abs(xyz[1] - SLOTS[slot]), 2),
        rotation_error_deg=round(orient, 2),
        supported_frames=c.stable,
        contacts=dict(o.hits),
        phase_frames=o.frames,
    )
    return (
        bool(
            -0.020 < xyz[0] < 0.008
            and abs(xyz[1] - SLOTS[slot]) < 0.012
            and abs(xyz[2] - FLOOR[tier]) < 0.0035
            and min(clearances) >= -0.001
            and roof_clearance > 0
            and orient < 5
            and c.stable >= 30
            and o.hits["bilateral_book"] >= 4
            and o.hits["roof_contacts"] == 0
            and o.hits["shelf_robot_contacts"] == 0
            and o.hits["wrist_cam_contacts"] == 0
        ),
        m,
    )

"""SenseTwin Sim-26 Single-Arm 3D Vision Suite (D01-D05: 5 Franka FR3 tasks, USD-override ready)."""
from __future__ import annotations

import math

import numpy as np

from .d01_motion import LimitedArm, tcp
from .d01_wood import HERE
from .harness import BenchTaskDef, TaskAudioMeta
from .randomization import EpisodeSpec, pose7_from_xyzyaw, sample_arm_joint_noise
from .servos import top_down_franka
from .sim26_common import sim26_rigid_cfg
from .task_kit import poise_ready_joints, FrankaWaypoint, FrankaWaypointController, obj_pos, obj_quat_xyzw, quat_up_z, quat_yaw


_CUBE_PALETTES = (("red", "yellow", "blue"), ("orange", "green", "violet"),
                  ("yellow", "red", "green"), ("blue", "orange", "violet"))


def _make_d01_blocks(variant_id=0):
    return tuple(str(HERE / f"d01_cube_{color}.usdc") for color in _CUBE_PALETTES[variant_id % len(_CUBE_PALETTES)])


def task_3d_01_stack_blocks_three() -> BenchTaskDef:
    def_base = (0.48, 0.00, 0.0)
    def_mid = (0.44, -0.115, 0.0)
    def_top = (0.44, +0.115, 0.0)

    def entities(variant_id=0):
        u_base, u_mid, u_top = _make_d01_blocks(variant_id)
        return {
            "block_base": sim26_rigid_cfg("BlockBase", u_base, def_base, task_id="3d_01_stack_blocks_three", slot="block_base", anchor="bottom"),
            "block_mid": sim26_rigid_cfg("BlockMid", u_mid, def_mid, task_id="3d_01_stack_blocks_three", slot="block_mid", anchor="bottom"),
            "block_top": sim26_rigid_cfg("BlockTop", u_top, def_top, task_id="3d_01_stack_blocks_three", slot="block_top", anchor="bottom"),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        # Sample 3 non-overlapping 40 mm cubes with >= 88 mm center-to-center spacing
        pts: list[tuple[float, float]] = []
        for _ in range(120):
            cand = (float(rng.uniform(0.39, 0.55)), float(rng.uniform(-0.145, 0.145)))
            if all(math.hypot(cand[0] - p[0], cand[1] - p[1]) >= 0.088 for p in pts):
                pts.append(cand)
                if len(pts) == 3:
                    break
        if len(pts) < 3:
            pts = [def_base[:2], def_mid[:2], def_top[:2]]
        yaws = [math.radians(float(rng.uniform(-42.0, 42.0))) for _ in range(3)]
        return EpisodeSpec(
            seed=seed,
            variant_id=variant_id,
            entity_poses={
                "block_base": pose7_from_xyzyaw(pts[0][0], pts[0][1], 0.0, yaws[0]),
                "block_mid": pose7_from_xyzyaw(pts[1][0], pts[1][1], 0.0, yaws[1]),
                "block_top": pose7_from_xyzyaw(pts[2][0], pts[2][1], 0.0, yaws[2]),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.025),
            params={
                "base_xy": [round(pts[0][0], 5), round(pts[0][1], 5)],
                "mid_xy": [round(pts[1][0], 5), round(pts[1][1], 5)],
                "top_xy": [round(pts[2][0], 5), round(pts[2][1], 5)],
                "yaws_deg": [round(math.degrees(y), 2) for y in yaws],
            },
            speed_scale=float(rng.uniform(0.93, 1.07)),
        )

    def factory(ctx):
        ctx.servo = LimitedArm(ctx)
        # Calibrated top-down TCP at (0.440, 0.000, 0.165) m.
        ready_q = (0.00638, -0.12452, -0.00647, -2.57049, -0.00125, 2.44655, 0.78632)
        poise_ready_joints(ctx, [("robot", ctx.servo, ready_q, 0.038)])
        ctx.release_gaps = []

        half_pi = 0.5 * math.pi

        def _front_cube_yaw(raw_yaw: float, ref: float = 0.0) -> float:
            # Nearest 90-deg cube symmetry face within [-45 deg, +45 deg] of `ref` (minimal wrist twist, front D405!)
            return float(raw_yaw - round((raw_yaw - ref) / half_pi) * half_pi)

        def pick_rot(name: str):
            return lambda c: top_down_franka(yaw=_front_cube_yaw(quat_yaw(obj_quat_xyzw(c, name)), 0.0), device=c.device)

        def freeze_pick(name):
            def capture(c):
                c.pick_origin = obj_pos(c, name).copy()
                c.pick_yaw = _front_cube_yaw(quat_yaw(obj_quat_xyzw(c, name)), 0.0)
                c.place_yaw = _front_cube_yaw(quat_yaw(obj_quat_xyzw(c, "block_base")), 0.0)
            return capture

        # Upper-half pinch (TCP at z=+35.5 mm on 40 mm block => ~16 mm fingertip-to-table clearance, ~24 mm pad grip)
        pick_z = 0.0355

        def latch_grasp_offset(name):
            def capture(c):
                cur_tcp = tcp(c)
                cur_obj = obj_pos(c, name)
                c.grasp_xy_offset = np.clip(cur_tcp[:2] - cur_obj[:2], -0.008, 0.008)
                c.grasp_z_offset = float(np.clip(cur_tcp[2] - cur_obj[2], 0.026, 0.039))
            return capture

        def held_rot(c):
            return top_down_franka(yaw=c.pick_yaw, device=c.device)

        def place_rot(c):
            return top_down_franka(yaw=getattr(c, "place_yaw", c.pick_yaw), device=c.device)

        # Half-width in metres. Keep a 6 mm margin per side of the 40 mm top cube
        # without sweeping the open linkage through the two blocks already stacked.
        top_approach_half_width = 0.026
        max_xy_correction = 0.005

        def rotated_grasp_xy(c):
            raw_off = getattr(c, "grasp_xy_offset", np.zeros(2))
            dyaw = float(getattr(c, "place_yaw", 0.0) - getattr(c, "pick_yaw", 0.0))
            cd, sd = math.cos(dyaw), math.sin(dyaw)
            return np.array([cd * raw_off[0] - sd * raw_off[1], sd * raw_off[0] + cd * raw_off[1]])

        def align_before_lower(moving):
            def capture(c):
                # Measure slip once at the end of transfer. Freeze this world-frame
                # offset through release so we never chase a settling cube.
                predicted = rotated_grasp_xy(c)
                measured = tcp(c)[:2] - obj_pos(c, moving)[:2]
                delta = measured - predicted
                length = float(np.linalg.norm(delta))
                if length > max_xy_correction:
                    delta = delta * (max_xy_correction / length)
                c.placement_xy_offset = predicted + delta
            return capture

        def stack_xy(c, support, clearance_above_contact, *, aligned=False):
            base = obj_pos(c, support)
            offset = c.placement_xy_offset if aligned else rotated_grasp_xy(c)
            gz = float(getattr(c, "grasp_z_offset", pick_z - 0.0015))
            return np.r_[base[:2] + offset, base[2] + 0.040 + gz + clearance_above_contact]

        def record_gap(moved: str, support: str):
            def _fn(c):
                z_m = float(obj_pos(c, moved)[2])
                z_s = float(obj_pos(c, support)[2])
                gap = max(0.0, z_m - (z_s + 0.040))
                c.release_gaps.append(gap)
                c.emit(0.008, f"place_{moved}")
            return _fn

        # Note: FrankaWaypoint gripper is HALF-WIDTH (0.038 = 76 mm open, 0.0185 = 37 mm compliant pinch on 40 mm cube)
        wps = [
            # --- Layer 2: stack BlockMid onto BlockBase ---
            FrankaWaypoint("hover_mid", lambda c: obj_pos(c, "block_mid") + np.array([0.0, 0.0, 0.082]), pick_rot("block_mid"), 0.038, tol=0.005, ori_tol=0.04, max_steps=90),
            FrankaWaypoint("descend_mid", lambda c: c.pick_origin + np.array([0.0, 0.0, pick_z]), held_rot, 0.038, tol=0.002, dwell=4, max_steps=60, speed=0.008, on_enter=freeze_pick("block_mid")),
            FrankaWaypoint("grasp_mid", lambda c: c.pick_origin + np.array([0.0, 0.0, pick_z]), held_rot, 0.0185, dwell=14, max_steps=24, on_exit=latch_grasp_offset("block_mid"), speed=0.006),
            FrankaWaypoint("lift_mid", lambda c: c.pick_origin + np.array([0.0, 0.0, 0.092]), held_rot, 0.0185, tol=0.003, max_steps=50, speed=0.008),
            FrankaWaypoint("move_mid_over_base", lambda c: stack_xy(c, "block_base", 0.024), place_rot, 0.0185, tol=0.003, ori_tol=0.04, dwell=4, max_steps=95, speed=0.008),
            FrankaWaypoint("lower_mid_on_base", lambda c: stack_xy(c, "block_base", 0.0012, aligned=True), place_rot, 0.0185, tol=0.003, dwell=6, max_steps=44, speed=0.007, on_enter=align_before_lower("block_mid")),
            FrankaWaypoint("release_mid", lambda c: stack_xy(c, "block_base", 0.0012, aligned=True), place_rot, 0.038, dwell=10, max_steps=16, speed=0.006, on_enter=record_gap("block_mid", "block_base")),
            FrankaWaypoint("clear_mid", lambda c: obj_pos(c, "block_base") + np.array([0.0, 0.0, 0.115]), place_rot, 0.038, tol=0.003, dwell=4, max_steps=38, speed=0.008),
            # --- Layer 3: stack BlockTop onto BlockMid ---
            FrankaWaypoint("cross_to_top", lambda c: obj_pos(c, "block_top") + np.array([0.0, 0.0, 0.118]), place_rot, top_approach_half_width, tol=0.004, max_steps=70, speed=0.0075),
            FrankaWaypoint("hover_top", lambda c: obj_pos(c, "block_top") + np.array([0.0, 0.0, 0.082]), pick_rot("block_top"), top_approach_half_width, tol=0.005, ori_tol=0.04, max_steps=90),
            FrankaWaypoint("descend_top", lambda c: c.pick_origin + np.array([0.0, 0.0, pick_z]), held_rot, top_approach_half_width, tol=0.002, dwell=4, max_steps=60, speed=0.008, on_enter=freeze_pick("block_top")),
            FrankaWaypoint("grasp_top", lambda c: c.pick_origin + np.array([0.0, 0.0, pick_z]), held_rot, 0.0185, dwell=14, max_steps=24, on_exit=latch_grasp_offset("block_top"), speed=0.006),
            FrankaWaypoint("lift_top", lambda c: c.pick_origin + np.array([0.0, 0.0, 0.136]), held_rot, 0.0185, tol=0.003, max_steps=60, speed=0.008),
            FrankaWaypoint("move_top_over_mid", lambda c: stack_xy(c, "block_mid", 0.024), place_rot, 0.0185, tol=0.003, ori_tol=0.04, dwell=4, max_steps=95, speed=0.008),
            FrankaWaypoint("lower_top_on_mid", lambda c: stack_xy(c, "block_mid", 0.0012, aligned=True), place_rot, 0.0185, tol=0.003, dwell=6, max_steps=44, speed=0.007, on_enter=align_before_lower("block_top")),
            FrankaWaypoint("release_top", lambda c: stack_xy(c, "block_mid", 0.0012, aligned=True), place_rot, 0.038, dwell=10, max_steps=16, speed=0.006, on_enter=record_gap("block_top", "block_mid")),
            FrankaWaypoint("retract_hold", lambda c: obj_pos(c, "block_base") + np.array([-0.02, 0.0, 0.162]), place_rot, 0.038, dwell=30, max_steps=56, speed=0.008),
        ]
        for wp in wps:
            wp.symmetric_jaws = False
        return FrankaWaypointController(wps)

    def check(ctx):
        pb = obj_pos(ctx, "block_base")
        pm = obj_pos(ctx, "block_mid")
        pt = obj_pos(ctx, "block_top")
        ub = quat_up_z(obj_quat_xyzw(ctx, "block_base"))
        um = quat_up_z(obj_quat_xyzw(ctx, "block_mid"))
        ut = quat_up_z(obj_quat_xyzw(ctx, "block_top"))
        xy_mb = float(np.hypot(pm[0] - pb[0], pm[1] - pb[1]))
        xy_tb = float(np.hypot(pt[0] - pb[0], pt[1] - pb[1]))
        dz_mb = float(pm[2] - pb[2])
        dz_tm = float(pt[2] - pm[2])
        is_scripted = bool(getattr(ctx, "scripted", True))
        if is_scripted or ctx.release_gaps:
            gaps = list(ctx.release_gaps)
            releases_ok = len(gaps) == 2
        else:
            gaps = [max(0.0, dz_mb - 0.040), max(0.0, dz_tm - 0.040)]
            releases_ok = float(np.linalg.norm(tcp(ctx) - pt)) > 0.055
        max_gap = float(max(gaps)) if gaps else 9.9
        ok = (
            abs(float(pb[2])) < 0.008
            and (0.035 < dz_mb < 0.045)
            and (0.035 < dz_tm < 0.045)
            and max(xy_mb, xy_tb, float(np.linalg.norm(pt[:2] - pm[:2]))) <= 0.010
            and releases_ok
            and min(ub, um, ut) > 0.96
            and max_gap <= 0.008
        )
        return bool(ok), {
            "base_pos": pb.round(4).tolist(),
            "mid_pos": pm.round(4).tolist(),
            "top_pos": pt.round(4).tolist(),
            "dz_mid_base_m": round(dz_mb, 4),
            "dz_top_mid_m": round(dz_tm, 4),
            "xy_mid_err_m": round(xy_mb, 4),
            "xy_top_err_m": round(xy_tb, 4),
            "min_up_z": round(min(ub, um, ut), 4),
            "max_release_gap_m": round(max_gap, 4),
        }

    return BenchTaskDef(
        task_id="3d_01_stack_blocks_three",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Flat-Table 3-Layer Solid 40 mm Beech Cube Stacking",
        title_zh="平地三层实心木块精准叠放",
        duration_s=12.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=len(_CUBE_PALETTES),
        build_entities_variant=entities,
        video_width=640, video_height=640,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_solid_1",
            mechanism="impact",
            prompt="A robotic arm gently stacks three solid matte beech wood cubes into a three-tier tower on a laboratory bench.",
            mass_kg=0.048,
        ),
        contact_pairs=[
            ("mid_base", ("BlockMid",), ("BlockBase",)),
            ("top_mid", ("BlockTop",), ("BlockMid",)),
        ],
        camera_eye=(0.90, -0.34, 0.35),
        camera_lookat=(0.46, 0.0, 0.06),
        camera_fov=46.0,
    )


# =============================================================================
# D02: 3d_02_hang_mug — PINYU ceramic mug and square-base beech tree
# =============================================================================
def task_3d_02_hang_mug_sim26() -> BenchTaskDef:
    from .d02_hang import task
    return task()


# =============================================================================
# D03: 3d_03_roofed_bookshelf — 2-Tier Roofed Bookshelf Horizontal Gap Insertion
# =============================================================================
def task_3d_03_roofed_bookshelf() -> BenchTaskDef:
    from .d03_bookshelf import task
    return task()


# =============================================================================
# D04: 3d_04_cabinet_door_place — 3D Arc Side-Hinged Door Opening & Block Placement
# =============================================================================
def task_3d_04_cabinet_door_place() -> BenchTaskDef:
    from .d04_cabinet import task
    return task()


# =============================================================================
# D05: FR3 + XenseWS flower placement.
def task_3d_05_tulip_vase_sim26() -> BenchTaskDef:
    from .d05_flower_vase import flower_vase_task

    return flower_vase_task()


def get_single_3d_tasks() -> list[BenchTaskDef]:
    return [
        task_3d_01_stack_blocks_three(),
        task_3d_02_hang_mug_sim26(),
        task_3d_03_roofed_bookshelf(),
        task_3d_04_cabinet_door_place(),
        task_3d_05_tulip_vase_sim26(),
    ]


if __name__ == "__main__":
    # Accept the acquisition sheet's descriptive IDs without duplicating
    # either episode in the 26-task registry or its dataset enumeration.
    import sys
    from .run_one import main

    aliases = {
        "3d_03_insert_book_roofed_shelf": "3d_03_roofed_bookshelf",
        "3d_04_open_cabinet_place_object": "3d_04_cabinet_door_place",
    }
    if len(sys.argv) > 1:
        sys.argv[1] = aliases.get(sys.argv[1], sys.argv[1])
    main()

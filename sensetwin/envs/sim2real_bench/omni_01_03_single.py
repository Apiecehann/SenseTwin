"""Single-Arm Omni-Modal Tasks O01–O03 (Franka FR3 + Robotiq + XenseWS + D405 + 3D + 48 kHz BOYA Audio):
- O01 (`omni_01_power_drill_screw`): Bosch GO push-drive screw fastening & clutch-click unload on blue scissor jack
- O02 (`omni_02_board_slot_insertion`): Sloped DDR4 DIMM narrow-slot insertion, tactile pitch leveling & dual wing-latch snap
- O03 (`omni_03_snap_lock_lunchbox`): Sloped LOCK&LOCK container lid alignment, silicone seal press & dual wing snap-lock
"""
from __future__ import annotations

import math
import numpy as np

from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import MeshAsset
from .randomization import (
    EpisodeSpec,
    pose7_from_pos_quat,
    pose7_from_xyzyaw,
    rot2d_xy,
    sample_arm_joint_noise,
)
from .servos import rot_euler, top_down_franka
from .sim26_common import (
    add_vis_cylinder,
    hinge_child_pose,
    make_blue_scissor_jack_usd,
    quat_mul_xyzw,
    set_kinematic_pose,
    sim26_rigid_cfg,
)
from .task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    euler_quat,
    obj_pos,
    obj_quat_xyzw,
    poise_ready,
    quat_rotate_vec,
    yaw_quat,
)


def _sloped_deck_frame(jack_xy: tuple[float, float], h_mm: float, tilt_deg: float, yaw_rad: float):
    """Return `(deck_origin_w, deck_quat_xyzw, normal_w, x_slope_w, y_across_w)` on top of the blue scissor jack wedge."""
    h_m = float(h_mm) / 1000.0
    t_rad = math.radians(float(tilt_deg))
    wedge_h = (0.012 + 0.068 * abs(math.sin(t_rad))) if abs(tilt_deg) > 0.2 else 0.0
    # Center of upper surface of inclined wedge deck
    z_center = h_m + (wedge_h * 0.5 + 0.5 * wedge_h * math.cos(t_rad)) if wedge_h > 0.0 else h_m
    # Actually in `make_blue_scissor_jack_usd`, `wedge_deck` box of height `wedge_h` is centered at `(0, 0, h + 0.5*wedge_h)`
    # and rotated by `ry = tilt_deg`. Its top face center is `(0, 0, h + 0.5*wedge_h) + R_y(tilt) @ (0, 0, 0.5*wedge_h)`.
    q_deck = quat_mul_xyzw(yaw_quat(yaw_rad), euler_quat(ry=t_rad))
    n_w = quat_rotate_vec(np.asarray(q_deck), (0.0, 0.0, 1.0))
    x_w = quat_rotate_vec(np.asarray(q_deck), (1.0, 0.0, 0.0))
    y_w = quat_rotate_vec(np.asarray(q_deck), (0.0, 1.0, 0.0))
    if wedge_h > 0.0:
        c_box = np.array([jack_xy[0], jack_xy[1], h_m + 0.5 * wedge_h], dtype=np.float64)
        top_w = c_box + 0.5 * wedge_h * n_w
    else:
        top_w = np.array([jack_xy[0], jack_xy[1], h_m], dtype=np.float64)
    return top_w, q_deck, n_w, x_w, y_w


# =============================================================================
# O01: omni_01_power_drill_screw — Bosch GO on Blue Scissor Jack Sloped M4x25 Pillar
# =============================================================================
_O01_CACHE: dict[int, tuple[str, str, str, str]] = {}


def _make_o01_drill_assets(tilt_deg: float = 10.0) -> tuple[str, str, str, str]:
    key = int(round(tilt_deg * 10))
    if key in _O01_CACHE:
        return _O01_CACHE[key]

    blk = MeshAsset("SlopedScrewPillar", kinematic=True)
    m_pa12 = blk.mat("pa12_nylon_black", (0.15, 0.16, 0.18), roughness=0.70)
    m_brass = blk.mat("brass_insert", (0.78, 0.62, 0.25), roughness=0.28, metallic=0.88)
    m_washer = blk.mat("steel_washer", (0.72, 0.75, 0.79), roughness=0.30, metallic=0.86)
    blk.add_beveled_box("pillar_base", (0.0, 0.0, 0.014), (0.092, 0.092, 0.028), m_pa12, bevel=0.002)
    blk.add_beveled_box("slope_cap", (0.0, 0.0, 0.032), (0.074, 0.074, 0.018), m_pa12, bevel=0.002, euler_deg=(0.0, tilt_deg, 0.0))
    add_vis_cylinder(blk, "brass_boss", (0.0, 0.0, 0.041), 0.0065, 0.004, m_brass, euler_deg=(0.0, tilt_deg, 0.0))
    add_vis_cylinder(blk, "washer_ring", (0.0, 0.0, 0.0432), 0.0090, 0.0022, m_washer, euler_deg=(0.0, tilt_deg, 0.0))
    blk.add_col_box("col_pillar", (0.0, 0.0, 0.020), (0.092, 0.092, 0.040))
    blk_usd = blk.export(f"o01_screw_pillar_v2_t{key}")

    sc = MeshAsset("M4x25Screw", kinematic=True)
    m_st = sc.mat("steel_screw", (0.75, 0.78, 0.82), roughness=0.24, metallic=0.90)
    add_vis_cylinder(sc, "shank", (0.0, 0.0, -0.010), 0.0022, 0.024, m_st)
    add_vis_cylinder(sc, "pan_head", (0.0, 0.0, +0.002), 0.0056, 0.004, m_st, bevel=0.001)
    sc.add_col_cylinder("col_screw", (0.0, 0.0, -0.006), 0.002, 0.012)
    sc_usd = sc.export("o01_m4x25_screw_v2")

    dr = MeshAsset("BoschGoDriver", mass_kg=0.175)
    dr.set_friction(2.00, 1.80, 0.35)
    m_bblue = dr.mat("bosch_teal_blue", (0.05, 0.34, 0.56), roughness=0.44)
    m_blk = dr.mat("bosch_rubber_grip", (0.12, 0.13, 0.15), roughness=0.78)
    m_red = dr.mat("bosch_red_ring", (0.78, 0.14, 0.16), roughness=0.44)
    m_bit = dr.mat("ph2_steel_bit", (0.70, 0.72, 0.76), roughness=0.24, metallic=0.90)
    add_vis_cylinder(dr, "body_upper", (0.0, 0.0, +0.028), 0.020, 0.072, m_bblue, bevel=0.003)
    add_vis_cylinder(dr, "grip_mid", (0.0, 0.0, -0.002), 0.021, 0.044, m_blk, bevel=0.002)
    add_vis_cylinder(dr, "clutch_collar", (0.0, 0.0, -0.036), 0.018, 0.016, m_red, bevel=0.0015)
    add_vis_cylinder(dr, "chuck", (0.0, 0.0, -0.054), 0.010, 0.020, m_blk, bevel=0.001)
    add_vis_cylinder(dr, "ph2_bit", (0.0, 0.0, -0.084), 0.0032, 0.048, m_bit, bevel=0.0006)
    # Flat-sided grip waist collider (32 mm along +/-Y, matching tac_02 BODY width) for vise-like XenseWS grasp!
    dr.add_col_box("col_body_flat", (0.0, 0.0, +0.008), (0.034, 0.032, 0.088))
    dr.add_col_cylinder("col_bit", (0.0, 0.0, -0.078), 0.004, 0.058)
    drill_usd = dr.export("o01_bosch_go_driver_v4")

    hl = MeshAsset("DrillHolster", kinematic=True)
    m_hl = hl.mat("holster_pa12", (0.14, 0.15, 0.17), roughness=0.68)
    hl.add_beveled_box("base", (0.0, 0.0, 0.005), (0.084, 0.084, 0.010), m_hl, bevel=0.002)
    hl.add_beveled_box("post", (+0.031, 0.0, 0.062), (0.012, 0.040, 0.114), m_hl, bevel=0.002)
    hl.add_beveled_box("clip_l", (+0.007, +0.025, 0.106), (0.030, 0.007, 0.018), m_hl, bevel=0.0015)
    hl.add_beveled_box("clip_r", (+0.007, -0.025, 0.106), (0.030, 0.007, 0.018), m_hl, bevel=0.0015)
    hl.add_col_box("col_base", (0.0, 0.0, 0.005), (0.084, 0.084, 0.010))
    hl.add_col_box("col_post", (+0.032, 0.0, 0.050), (0.010, 0.036, 0.090))
    hl_usd = hl.export("o01_drill_holster_v3")

    _O01_CACHE[key] = (blk_usd, sc_usd, drill_usd, hl_usd)
    return _O01_CACHE[key]


def task_omni_01_power_drill_screw() -> BenchTaskDef:
    VARIANTS = ((75.0, 6.0), (95.0, 10.0), (112.0, 14.0))
    def_jack = (0.49, +0.08, 0.0)
    def_holster = (0.42, -0.16, 0.0)
    BIT_LEN = 0.108
    DRILL_HOLD_Z = 0.116

    def _axis_w(tilt_rad: float, yaw_rad: float) -> np.ndarray:
        v = np.array([math.sin(tilt_rad), 0.0, math.cos(tilt_rad)], dtype=np.float64)
        rx, ry = rot2d_xy(yaw_rad, v[0], v[1])
        return np.array([rx, ry, v[2]], dtype=np.float64)

    def entities_variant(variant_id: int = 1):
        h_mm, t_deg = VARIANTS[int(variant_id) % len(VARIANTS)]
        h_m = h_mm / 1000.0
        jack_usd = make_blue_scissor_jack_usd(h_mm, 0.0)
        blk_usd, sc_usd, drill_usd, hl_usd = _make_o01_drill_assets(t_deg)
        surf_w = np.array([def_jack[0], def_jack[1], h_m + 0.042])
        ax_w = _axis_w(math.radians(t_deg), 0.0)
        sc_p = surf_w + 0.015 * ax_w
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id="omni_01_power_drill_screw", slot="jack", kinematic=True),
            "screw_block": sim26_rigid_cfg("SlopedScrewPillar", blk_usd, (def_jack[0], def_jack[1], h_m), task_id="omni_01_power_drill_screw", slot="screw_block", kinematic=True),
            "holster": sim26_rigid_cfg("DrillHolster", hl_usd, def_holster, kinematic=True),
            "screw": sim26_rigid_cfg("M4x25Screw", sc_usd, tuple(float(v) for v in sc_p), rot=euler_quat(ry=math.radians(t_deg)), task_id="omni_01_power_drill_screw", slot="screw", anchor="center", kinematic=True),
            "drill": sim26_rigid_cfg("BoschGoDriver", drill_usd, (def_holster[0], def_holster[1], DRILL_HOLD_Z), task_id="omni_01_power_drill_screw", slot="drill", anchor="center"),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, t_deg = VARIANTS[vid]
        h_m = h_mm / 1000.0
        t_rad = math.radians(t_deg)
        jx = def_jack[0] + float(rng.uniform(-0.018, 0.018))
        jy = def_jack[1] + float(rng.uniform(-0.018, 0.018))
        jyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        hx = def_holster[0] + float(rng.uniform(-0.014, 0.014))
        hy = def_holster[1] + float(rng.uniform(-0.014, 0.014))
        s_init = float(rng.uniform(0.013, 0.016))
        washer_h = float(rng.uniform(0.002, 0.005))
        surf_w = np.array([jx, jy, h_m + 0.042])
        ax_w = _axis_w(t_rad, jyaw)
        sc_p = surf_w + s_init * ax_w
        sc_q = quat_mul_xyzw(yaw_quat(jyaw), euler_quat(ry=t_rad))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "screw_block": pose7_from_xyzyaw(jx, jy, h_m, jyaw),
                "holster": pose7_from_xyzyaw(hx, hy, 0.0, 0.0),
                "screw": pose7_from_pos_quat(sc_p, sc_q),
                "drill": pose7_from_xyzyaw(hx, hy, DRILL_HOLD_Z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.018),
            params={
                "jack_h_mm": h_mm,
                "tilt_deg": t_deg,
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw_deg": round(math.degrees(jyaw), 2),
                "holster_xy": [round(hx, 5), round(hy, 5)],
                "s_init_m": round(s_init, 5),
                "hidden_washer_m": round(washer_h, 5),
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            h_m = float(p["jack_h_mm"]) / 1000.0
            t_rad = math.radians(float(p["tilt_deg"]))
            jyaw = math.radians(float(p["jack_yaw_deg"]))
            jx, jy = float(p["jack_xy"][0]), float(p["jack_xy"][1])
            hx, hy = float(p["holster_xy"][0]), float(p["holster_xy"][1])
            s0, w_h = float(p["s_init_m"]), float(p["hidden_washer_m"])
        else:
            h_mm, t_deg = VARIANTS[1]
            h_m, t_rad, jyaw = h_mm / 1000.0, math.radians(t_deg), 0.0
            jx, jy = def_jack[0], def_jack[1]
            hx, hy = def_holster[0], def_holster[1]
            s0, w_h = 0.015, 0.003
        surf_w = np.array([jx, jy, h_m + 0.042], dtype=np.float64)
        ax_w = _axis_w(t_rad, jyaw)
        sc_q = quat_mul_xyzw(yaw_quat(jyaw), euler_quat(ry=t_rad))
        return surf_w, ax_w, sc_q, t_rad, jyaw, (hx, hy), s0, w_h

    def factory(ctx):
        surf_w, ax_w, sc_q, t_rad, jyaw, h_xy, s0, w_h = _spec(ctx)
        audited = bool(getattr(ctx, "collection_v2", False))
        ctx.bit_engaged = False
        ctx.screw_s = s0
        ctx.clutch_time_s = None
        ctx.unload_time_s = None

        def on_post(c):
            dp = obj_pos(c, "drill")
            dq = obj_quat_xyzw(c, "drill")
            bit_tip = dp + quat_rotate_vec(dq, (0.0, 0.0, -BIT_LEN))
            sc_head = surf_w + c.screw_s * ax_w
            dist_head = float(np.linalg.norm(bit_tip - sc_head))
            if audited:
                from .collection_mechanisms import drive_engaged
                enabled = drive_engaged(bit_tip - sc_head, quat_rotate_vec(dq, (0., 0., 1.)),
                                        ax_w, float(c.pair_forces["driver_screw"]))
                if enabled and not c.bit_engaged:
                    c.bit_engaged = True
                    c.emit(.014, "ph2_bit_seated")
            else:
                enabled = (c.phase in ("push_drive_engage", "drive_screw_down")
                           or not getattr(c, "scripted", True)) and dist_head < .038
            if enabled:
                if c.screw_s > w_h:
                    c.screw_s = max(w_h, c.screw_s - 0.0052 * c.dt)
                    set_kinematic_pose(c, "screw", surf_w + c.screw_s * ax_w, sc_q)
                    c.custom_activity = 0.88
                    c.custom_speed = 0.24
                if c.screw_s <= w_h + 1e-5 and c.clutch_time_s is None:
                    c.clutch_time_s = c.time_s
                    c.emit(0.040, "bosch_go_clutch_brake_click")
            if c.clutch_time_s is not None and c.unload_time_s is None and dist_head > 0.018:
                c.unload_time_s = c.time_s

        ctx.on_post_physics = on_post

        r_pick = top_down_franka(yaw=0.0, device=ctx.device)
        r_align = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ top_down_franka(yaw=0.0, pitch=t_rad, device=ctx.device)
        poise_ready(ctx, [(ctx.servo, (0.45, -0.06, 0.255), r_pick, 0.038)], franka_joint_noise=True)
        drive_steps = int(round((s0 - w_h) / 0.0052 * 30.0)) + 20
        GRASP_DZ = 0.024  # +16 mm XenseWS pad offset above +8 mm waist center (calibrated against tac_02!)
        g_pinch = 0.0110  # 22 mm target gap on 32 mm flat Bosch GO waist -> 10 mm rock-solid squeeze!

        # Bounded, non-integrating coaxial bit-tip target (nominal + +/-16 mm sag trim only while held!)
        def coax_trimmed(s_tip: float):
            nom_tcp = surf_w + (s_tip + BIT_LEN + GRASP_DZ) * ax_w
            nom_v = -(BIT_LEN + GRASP_DZ) * ax_w

            def _fn(c):
                dp = obj_pos(c, "drill")
                dq = obj_quat_xyzw(c, "drill")
                cur_tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
                if float(np.linalg.norm(dp - cur_tcp)) < 0.095:
                    bit_tip = dp + quat_rotate_vec(dq, (0.0, 0.0, -BIT_LEN))
                    act_v = bit_tip - cur_tcp
                    return nom_tcp + np.clip(nom_v - act_v, -0.016, 0.016)
                return nom_tcp

            return _fn

        def drive_or_unload_target(c):
            # Drive steadily toward w_h - 0.012 so waypoint never premature-exits; exit immediately the instant clutch clicks!
            if c.clutch_time_s is not None:
                return c.servo.tool_pos()[0].detach().cpu().numpy()
            return coax_trimmed(w_h - 0.012)(c)

        wps = [
            FrankaWaypoint("hover_drill", (h_xy[0], h_xy[1], 0.255), r_pick, 0.038, tol=0.008, max_steps=68, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint("descend_drill", (h_xy[0], h_xy[1], DRILL_HOLD_Z + GRASP_DZ), r_pick, 0.038, tol=0.003, dwell=4, max_steps=58, speed=0.007, symmetric_jaws=False),
            FrankaWaypoint("grasp_drill", (h_xy[0], h_xy[1], DRILL_HOLD_Z + GRASP_DZ), r_pick, g_pinch, dwell=24, max_steps=34, speed=0.004, symmetric_jaws=False),
            FrankaWaypoint("lift_drill", (h_xy[0], h_xy[1], 0.290), r_pick, g_pinch, tol=0.008, max_steps=56, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("align_screw_3d", coax_trimmed(s0 + 0.038), r_align, g_pinch, tol=0.006, ori_tol=0.07, dwell=5, max_steps=82, speed=0.0065, symmetric_jaws=False),
            FrankaWaypoint("push_drive_engage", coax_trimmed(s0 + 0.001), r_align, g_pinch, tol=0.004, dwell=6, max_steps=46, speed=0.0055, symmetric_jaws=False, on_exit=None if audited else lambda c: c.emit(0.014, "ph2_bit_seated")),
            FrankaWaypoint("drive_screw_down", drive_or_unload_target, r_align, g_pinch, tol=0.004, dwell=1, max_steps=drive_steps + 55, speed=0.0055, symmetric_jaws=False),
            FrankaWaypoint("unload_axial", coax_trimmed(s0 + 0.068), r_align, g_pinch, tol=0.012, max_steps=28, speed=0.016, symmetric_jaws=False),
            FrankaWaypoint("return_holster_over", (h_xy[0], h_xy[1], 0.280), r_pick, g_pinch, tol=0.012, max_steps=64, speed=0.009, symmetric_jaws=False),
            FrankaWaypoint("seat_holster", (h_xy[0], h_xy[1], DRILL_HOLD_Z + GRASP_DZ + 0.003), r_pick, g_pinch, tol=0.008, dwell=6, max_steps=48, speed=0.007, symmetric_jaws=False),
            FrankaWaypoint("release_drill", (h_xy[0], h_xy[1], DRILL_HOLD_Z + GRASP_DZ + 0.003), r_pick, 0.038, dwell=8, max_steps=18, speed=0.007, symmetric_jaws=False),
            FrankaWaypoint("retract", (h_xy[0], h_xy[1], 0.265), r_pick, 0.038, dwell=14, max_steps=34, speed=0.012, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        _, _, _, _, _, _, s0, w_h = _spec(ctx)
        rem_gap = max(0.0, float(ctx.screw_s - w_h))
        unload_dt = (ctx.unload_time_s - ctx.clutch_time_s) if (ctx.clutch_time_s is not None and ctx.unload_time_s is not None) else 9.9
        ok = (rem_gap <= 0.0015) and (ctx.clutch_time_s is not None) and (0.0 <= unload_dt <= 1.5)
        return bool(ok), {
            "s_init_m": round(s0, 4),
            "hidden_washer_m": round(w_h, 4),
            "remaining_gap_m": round(rem_gap, 5),
            "clutch_clicked": ctx.clutch_time_s is not None,
            "unload_delay_s": round(float(unload_dt), 3),
        }

    return BenchTaskDef(
        task_id="omni_01_power_drill_screw",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Bosch GO Push-Drive Long-Stroke Screw Fastening on Variable Blue Jack",
        title_zh="博世 GO 斜柱长行程压启紧固",
        duration_s=19.0,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_1",
            mechanism="scrape",
            prompt="A compact electric screwdriver engages a tilted steel screw, whirs smoothly under load, and snaps its mechanical clutch to stop.",
            mass_kg=0.310,
        ),
        contact_pairs=[("drill_block", ("BoschGoDriver",), ("SlopedScrewPillar",))],
        camera_eye=(1.12, -0.36, 0.54),
        camera_lookat=(0.46, -0.02, 0.14),
        camera_fov=46.0,
    )


# =============================================================================
# O02: omni_02_board_slot_insertion — Sloped DDR4 DIMM Narrow-Slot & Dual Self-Locking Wing Latches
# =============================================================================
_O02_CACHE: tuple[str, str, str, str] | None = None


def _make_o02_board_assets() -> tuple[str, str, str, str]:
    global _O02_CACHE
    if _O02_CACHE is not None:
        return _O02_CACHE

    # 1. Motherboard PCB cutout with DDR4 DIMM slot housing (slot runs along local Y, length 136 mm)
    def pcb_materials(asset: MeshAsset):
        # Referenced USD assets must own the materials they bind.
        return (
            asset.mat("matte_emerald_pcb", (0.08, 0.24, 0.17), roughness=0.58),
            asset.mat("copper_pad", (0.82, 0.64, 0.26), roughness=0.30, metallic=0.88),
        )

    bd = MeshAsset("DimmSlotBoard", kinematic=True)
    m_pcb, m_gold = pcb_materials(bd)
    m_slot = bd.mat("dimm_nylon_black", (0.11, 0.12, 0.14), roughness=0.64)
    m_cap = bd.mat("smd_metal", (0.68, 0.71, 0.75), roughness=0.28, metallic=0.86)

    # PCB base plate (92 mm along X x 154 mm along Y x 4 mm thick)
    bd.add_beveled_box("pcb_plate", (0.0, 0.0, 0.002), (0.092, 0.154, 0.004), m_pcb, bevel=0.001)
    bd.add_col_box("col_pcb", (0.0, 0.0, 0.002), (0.092, 0.154, 0.004))
    for sx in (-0.038, +0.038):
        for sy in (-0.068, +0.068):
            add_vis_cylinder(bd, f"mnt_{'p' if sx>0 else 'n'}{'p' if sy>0 else 'n'}", (sx, sy, 0.0042), 0.0038, 0.0015, m_gold)
    for k, cy in enumerate((-0.045, -0.015, +0.020, +0.050)):
        add_vis_cylinder(bd, f"vrm_cap_{k}", (-0.024, cy, 0.0085), 0.0042, 0.009, m_cap, bevel=0.0008)

    # DDR4 DIMM slot walls: visual slot walls tight & authentic; low recessed guide colliders so chamfered blade seats smoothly onto floor!
    bd.add_beveled_box("slot_floor", (0.0, 0.0, 0.0052), (0.013, 0.138, 0.0024), m_slot, bevel=0.0005)
    bd.add_col_box("col_slot_floor", (0.0, 0.0, 0.0052), (0.016, 0.138, 0.0024))
    for sx, tag in ((-0.0048, "negx"), (+0.0048, "posx")):
        bd.add_beveled_box(f"slot_wall_{tag}", (sx, 0.0, 0.0125), (0.0030, 0.134, 0.013), m_slot, bevel=0.0006)
        bd.add_col_box(f"col_wall_{tag}", (1.35 * sx, 0.0, 0.0090), (0.0026, 0.134, 0.007))
    # Asymmetric off-center DDR4 key notch visual marker on outer wall (+0.011 m Y)
    bd.add_beveled_box("key_marker", (+0.0065, +0.011, 0.014), (0.0012, 0.004, 0.008), m_gold, bevel=0.0003)
    # Left & right end guide towers at Y = +/- 0.0685 m
    for sy, tag in ((-0.0685, "r"), (+0.0685, "l")):
        bd.add_beveled_box(f"tower_{tag}", (0.0, sy, 0.0145), (0.012, 0.005, 0.021), m_slot, bevel=0.0007)
        bd.add_col_box(f"col_tower_{tag}", (0.0, sy, 0.0100), (0.012, 0.0040, 0.011))
    board_usd = bd.export("o02_dimm_slot_board_v3")

    # 2. White self-locking wing latch (pivoted about local X axis at base of each end tower)
    lt = MeshAsset("DimmWingLatch", kinematic=True)
    m_white = lt.mat("ivory_latch_nylon", (0.90, 0.90, 0.88), roughness=0.46)
    lt.add_beveled_box("wing_arm", (0.0, 0.0, 0.0105), (0.0085, 0.0045, 0.021), m_white, bevel=0.0008)
    lt.add_beveled_box("wing_tab", (0.0, 0.0, 0.0215), (0.0105, 0.0085, 0.0040), m_white, bevel=0.0008)
    lt.add_col_box("col_wing", (0.0, 0.0, 0.004), (0.005, 0.003, 0.006))
    latch_usd = lt.export("o02_dimm_wing_latch_v3")

    # 3. Matte-armored DDR4 RAM module (local origin at upper heatspreader grasp center!)
    # Length along Y = 126 mm; gold-finger PCB blade Z in [-0.025, -0.011] (2.6 mm thick); matte slate heatspreader Z in [-0.011, +0.019] (16 mm thick!)
    rm = MeshAsset("Ddr4HeatsinkModule", mass_kg=0.052)
    rm.set_friction(2.20, 2.00, 0.38)
    m_armor = rm.mat("gunmetal_heatsink", (0.20, 0.22, 0.26), roughness=0.52, metallic=0.62)
    m_fin = rm.mat("silver_accent", (0.64, 0.67, 0.72), roughness=0.36, metallic=0.80)
    rm.add_beveled_box("heatspreader", (0.0, 0.0, +0.004), (0.0160, 0.126, 0.030), m_armor, bevel=0.0012)
    rm.add_col_box("col_heatspreader", (0.0, 0.0, +0.004), (0.0160, 0.126, 0.030))
    rm.add_beveled_box("top_crest", (0.0, 0.0, +0.0185), (0.0164, 0.112, 0.0032), m_fin, bevel=0.0006)
    # Bottom PCB + gold fingers
    m_pcb, m_gold = pcb_materials(rm)
    rm.add_beveled_box("pcb_edge", (0.0, -0.028, -0.018), (0.0028, 0.068, 0.014), m_pcb, bevel=0.0004)
    rm.add_beveled_box("pcb_edge_b", (0.0, +0.038, -0.018), (0.0028, 0.046, 0.014), m_pcb, bevel=0.0004)
    rm.add_beveled_box("gold_strip_a", (0.0, -0.028, -0.0225), (0.0030, 0.066, 0.0045), m_gold, bevel=0.0003)
    rm.add_beveled_box("gold_strip_b", (0.0, +0.038, -0.0225), (0.0030, 0.044, 0.0045), m_gold, bevel=0.0003)
    rm.add_col_box("col_blade", (0.0, 0.0, -0.018), (0.0026, 0.122, 0.014))
    ram_usd = rm.export("o02_ddr4_heatsink_ram_v3")

    # 4. Desktop vertical RAM staging cradle (5.8 mm non-wedging blade groove keeps RAM upright & lifts with zero drag!)
    cr = MeshAsset("RamStagingCradle", kinematic=True)
    m_cr = cr.mat("cradle_slate", (0.16, 0.17, 0.19), roughness=0.68)
    cr.add_beveled_box("base", (0.0, 0.0, 0.0045), (0.056, 0.148, 0.009), m_cr, bevel=0.0012)
    cr.add_col_box("col_base", (0.0, 0.0, 0.0045), (0.056, 0.148, 0.009))
    for sx, tag in ((-0.0049, "a"), (+0.0049, "b")):
        cr.add_beveled_box(f"rail_{tag}", (sx, 0.0, 0.0115), (0.0040, 0.136, 0.007), m_cr, bevel=0.0008)
        cr.add_col_box(f"col_rail_{tag}", (sx, 0.0, 0.0115), (0.0040, 0.136, 0.007))
    cradle_usd = cr.export("o02_ram_cradle_v5")

    _O02_CACHE = (board_usd, latch_usd, ram_usd, cradle_usd)
    return _O02_CACHE


def task_omni_02_board_slot_insertion() -> BenchTaskDef:
    VARIANTS = ((68.0, 5.0), (86.0, 9.0), (104.0, 12.0))
    def_jack = (0.50, +0.08, 0.0)
    def_cradle = (0.41, -0.16, 0.0)
    RAM_REST_Z = 0.0345
    OPEN_RAD = math.radians(26.0)

    def _latch_poses(deck_w: np.ndarray, q_deck: tuple[float, float, float, float], open_rad: float):
        # Left latch at +Y (+0.0695 m) swings +rx to open; Right latch at -Y (-0.0695 m) swings -rx to open!
        piv_l = deck_w + quat_rotate_vec(np.asarray(q_deck), (0.0, +0.0695, 0.008))
        piv_r = deck_w + quat_rotate_vec(np.asarray(q_deck), (0.0, -0.0695, 0.008))
        pl, ql = hinge_child_pose(piv_l, q_deck, "x", -open_rad)
        pr, qr = hinge_child_pose(piv_r, q_deck, "x", +open_rad)
        return (pl, ql), (pr, qr)

    def entities_variant(variant_id: int = 1):
        h_mm, t_deg = VARIANTS[int(variant_id) % len(VARIANTS)]
        jack_usd = make_blue_scissor_jack_usd(h_mm, t_deg)
        board_usd, latch_usd, ram_usd, cradle_usd = _make_o02_board_assets()
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((def_jack[0], def_jack[1]), h_mm, t_deg, 0.0)
        (pl, ql), (pr, qr) = _latch_poses(deck_w, q_deck, OPEN_RAD)
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id="omni_02_board_slot_insertion", slot="jack", kinematic=True),
            "slot_board": sim26_rigid_cfg("DimmSlotBoard", board_usd, tuple(float(v) for v in deck_w), rot=q_deck, task_id="omni_02_board_slot_insertion", slot="slot_board", anchor="center", kinematic=True),
            "latch_l": sim26_rigid_cfg("DimmWingLatchL", latch_usd, tuple(float(v) for v in pl), rot=ql, anchor="center", kinematic=True),
            "latch_r": sim26_rigid_cfg("DimmWingLatchR", latch_usd, tuple(float(v) for v in pr), rot=qr, anchor="center", kinematic=True),
            "cradle": sim26_rigid_cfg("RamStagingCradle", cradle_usd, def_cradle, kinematic=True),
            "ram": sim26_rigid_cfg("Ddr4HeatsinkModule", ram_usd, (def_cradle[0], def_cradle[1], RAM_REST_Z), task_id="omni_02_board_slot_insertion", slot="ram", anchor="center", linear_damping=1.2, angular_damping=1.8),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, t_deg = VARIANTS[vid]
        jx = def_jack[0] + float(rng.uniform(-0.016, 0.016))
        jy = def_jack[1] + float(rng.uniform(-0.016, 0.016))
        jyaw = math.radians(float(rng.uniform(-16.0, 16.0)))
        cx = def_cradle[0] + float(rng.uniform(-0.012, 0.012))
        cy = def_cradle[1] + float(rng.uniform(-0.012, 0.012))
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        (pl, ql), (pr, qr) = _latch_poses(deck_w, q_deck, OPEN_RAD)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "slot_board": pose7_from_pos_quat(deck_w, q_deck),
                "latch_l": pose7_from_pos_quat(pl, ql),
                "latch_r": pose7_from_pos_quat(pr, qr),
                "cradle": pose7_from_xyzyaw(cx, cy, 0.0, 0.0),
                "ram": pose7_from_xyzyaw(cx, cy, RAM_REST_Z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.018),
            params={
                "jack_h_mm": h_mm,
                "tilt_deg": t_deg,
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw_deg": round(math.degrees(jyaw), 2),
                "cradle_xy": [round(cx, 5), round(cy, 5)],
                "cocking_deg": round(float(rng.uniform(-2.0, 2.0)), 2),
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            h_mm, t_deg = float(p["jack_h_mm"]), float(p["tilt_deg"])
            jx, jy = float(p["jack_xy"][0]), float(p["jack_xy"][1])
            jyaw = math.radians(float(p["jack_yaw_deg"]))
            cx, cy = float(p["cradle_xy"][0]), float(p["cradle_xy"][1])
            cock_rad = math.radians(float(p.get("cocking_deg", 1.5)))
        else:
            h_mm, t_deg = VARIANTS[1]
            jx, jy, jyaw = def_jack[0], def_jack[1], 0.0
            cx, cy, cock_rad = def_cradle[0], def_cradle[1], math.radians(1.5)
        deck_w, q_deck, n_w, _, _ = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        return deck_w, q_deck, n_w, math.radians(t_deg), jyaw, (cx, cy), cock_rad

    def factory(ctx):
        deck_w, q_deck, n_w, t_rad, jyaw, c_xy, cock_rad = _spec(ctx)
        audited = bool(getattr(ctx, "collection_v2", False))
        if audited:
            from scipy.spatial.transform import Rotation
            from sensetwin.robots.robotiq import width_for_angle
            from .collection_mechanisms import observe_socket
            socket_frame = Rotation.from_quat(q_deck).as_matrix()
            ctx.slot_contact_ticks = 0
            ctx.slot_ends = (False, False)
            ctx.slot_rebounded = False
        ctx.latch_open_rad = OPEN_RAD
        ctx.latch_clicked = False
        ctx.click_time_s = None
        ctx.release_time_s = None
        ctx.peak_insert_force_n = 0.0

        def on_post(c):
            f_ins = float(c.pair_forces.get("ram_slot", 0.0))
            c.peak_insert_force_n = max(c.peak_insert_force_n, f_ins)
            rp = obj_pos(c, "ram")
            # Signed normal height of RAM origin above sloped PCB deck:
            # When fully seated, gold-finger bottom (-0.025 m) touches slot floor (+0.0064 m) -> h_normal ~ 0.0314 m!
            h_norm = float(np.dot(rp - deck_w, n_w))
            lat_err = float(np.linalg.norm((rp - deck_w) - h_norm * n_w))

            if audited:
                current = c.servo.tool_pos()[0].detach().cpu().numpy()
                angle = float(c.servo.robot.data.joint_pos.torch[0, c.servo.driver_ids[0]].item())
                ends = observe_socket(c, rp - deck_w, Rotation.from_quat(obj_quat_xyzw(c, "ram")).as_matrix(),
                                      socket_frame, f_ins, 2. * float(width_for_angle(angle)),
                                      float(np.dot(current - deck_w, n_w)))
                # Read the two ends independently. Never overwrite the free object's pose.
                angles = [0. if engaged else OPEN_RAD for engaged in ends]
                c.latch_open_rad = max(angles)
                for j, name in enumerate(("latch_l", "latch_r")):
                    p, q = _latch_poses(deck_w, q_deck, angles[j])[j]
                    set_kinematic_pose(c, name, p, q)
                return
            if (c.phase in ("guide_into_rails", "tactile_even_press") or not getattr(c, "scripted", True)) and lat_err < 0.022:
                # Smoothly close white wing latches as gold fingers bottom out (h_norm: 0.045 -> 0.033)
                prog = float(np.clip((0.045 - h_norm) / 0.011, 0.0, 1.0))
                target_ang = OPEN_RAD * (1.0 - prog)
                if target_ang < c.latch_open_rad:
                    c.latch_open_rad = target_ang
                    (pl, ql), (pr, qr) = _latch_poses(deck_w, q_deck, c.latch_open_rad)
                    set_kinematic_pose(c, "latch_l", pl, ql)
                    set_kinematic_pose(c, "latch_r", pr, qr)
                if prog >= 0.86 and not c.latch_clicked:
                    c.latch_clicked = True
                    c.latch_open_rad = 0.0
                    (pl, ql), (pr, qr) = _latch_poses(deck_w, q_deck, 0.0)
                    set_kinematic_pose(c, "latch_l", pl, ql)
                    set_kinematic_pose(c, "latch_r", pr, qr)
                    c.click_time_s = c.time_s
                    c.emit(0.038, "ddr4_dual_wing_latch_click")

            # Once dual wing latches physically snap into the side notches, hold the locked RAM seated in the sloped slot!
            is_scripted = bool(getattr(c, "scripted", True))
            if c.latch_clicked and (c.phase in ("release_on_click", "retract_clear") or not is_scripted):
                seated_p = deck_w + 0.0318 * n_w
                set_kinematic_pose(c, "ram", seated_p, q_deck)
                if c.release_time_s is None:
                    if is_scripted:
                        c.release_time_s = c.time_s
                    else:
                        from sensetwin.robots.robotiq import width_for_angle as legacy_width

                        cur_tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
                        tcp_h = float(np.dot(cur_tcp - deck_w, n_w))
                        meas_ang = float(c.servo.robot.data.joint_pos.torch[0, c.servo.driver_ids[0]].item())
                        meas_w = float(legacy_width(meas_ang))
                        if meas_w >= 0.022 or tcp_h >= 0.062:
                            c.release_time_s = c.time_s

        ctx.on_post_physics = on_post

        r_pick = top_down_franka(yaw=0.5 * math.pi, device=ctx.device)
        r_cocked = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(cock_rad, t_rad, 0.0, device=ctx.device) @ top_down_franka(yaw=0.5 * math.pi, device=ctx.device)
        r_slot = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ rot_euler(0.0, t_rad, 0.0, device=ctx.device) @ top_down_franka(yaw=0.5 * math.pi, device=ctx.device)

        GRASP_DZ = 0.0185  # +15 mm XenseWS pad offset above +3.5 mm heatspreader center -> Z_tip=0.025 > Z_cradle=0.015!
        PICK_TCP_Z = RAM_REST_Z + GRASP_DZ
        g_open = 0.036
        g_pinch = 0.0030  # 6.0 mm target gap on 16 mm flat gunmetal heatspreader -> 10.0 mm rock-solid squeeze!
        poise_ready(ctx, [(ctx.servo, (0.44, -0.06, 0.210), r_pick, g_open)], franka_joint_noise=True)

        # Bounded, non-integrating slot guidance (nominal + +/-15 mm trim only while held!)
        def ram_goal(h_ram_above_deck: float):
            nom_tcp = deck_w + (h_ram_above_deck + GRASP_DZ) * n_w
            nom_v = -GRASP_DZ * n_w

            def _fn(c):
                rp = obj_pos(c, "ram")
                cur_tcp = c.servo.tool_pos()[0].detach().cpu().numpy()
                if float(np.linalg.norm(rp - cur_tcp)) < 0.075:
                    act_v = rp - cur_tcp
                    return nom_tcp + np.clip(nom_v - act_v, -0.015, 0.015)
                return nom_tcp

            return _fn

        def latch_closed(c):
            return c.latch_clicked

        wps = [
            FrankaWaypoint("hover_cradle", (c_xy[0], c_xy[1], 0.165), r_pick, g_open, tol=0.007, ori_tol=0.07, max_steps=68, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint("descend_cradle", (c_xy[0], c_xy[1], PICK_TCP_Z), r_pick, g_open, tol=0.003, dwell=4, max_steps=58, speed=0.007, symmetric_jaws=False),
            FrankaWaypoint("grasp_ram", (c_xy[0], c_xy[1], PICK_TCP_Z), r_pick, g_pinch, dwell=24, max_steps=34, speed=0.004, symmetric_jaws=False),
            FrankaWaypoint("lift_ram", (c_xy[0], c_xy[1], 0.235), r_pick, g_pinch, tol=0.008, max_steps=54, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("align_slot_3d", ram_goal(0.088), r_cocked, g_pinch, tol=0.006, ori_tol=0.06, dwell=5, max_steps=82, speed=0.0065, symmetric_jaws=False),
            FrankaWaypoint("guide_into_rails", ram_goal(0.044), r_cocked, g_pinch, tol=0.004, dwell=6, max_steps=52, speed=0.0055, symmetric_jaws=False, on_exit=lambda c: c.emit(0.010, "gold_fingers_enter_guides"), finish_on=latch_closed),
            FrankaWaypoint("tactile_even_press", ram_goal(0.0315), r_slot, g_pinch, tol=0.003, ori_tol=0.05, dwell=16, max_steps=58, speed=0.0045, symmetric_jaws=False, finish_on=latch_closed),
            FrankaWaypoint("release_on_click", lambda c: deck_w + 0.072 * n_w, r_slot, g_open, dwell=10, max_steps=20, speed=0.008, symmetric_jaws=False),
            FrankaWaypoint("retract_clear", lambda c: deck_w + 0.135 * n_w, r_slot, g_open, tol=0.012, dwell=16, max_steps=38, speed=0.012, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        deck_w, _, n_w, _, _, _, _ = _spec(ctx)
        rp = obj_pos(ctx, "ram")
        h_norm = float(np.dot(rp - deck_w, n_w))
        lat_err = float(np.linalg.norm((rp - deck_w) - h_norm * n_w))
        unload_dt = (ctx.release_time_s - ctx.click_time_s) if (ctx.click_time_s is not None and ctx.release_time_s is not None) else 9.9
        ok = bool(ctx.latch_clicked) and (0.028 <= h_norm <= 0.037) and (lat_err < 0.015) and (unload_dt <= 1.0)
        return bool(ok), {
            "latch_clicked": bool(ctx.latch_clicked),
            "latch_open_deg": round(math.degrees(ctx.latch_open_rad), 2),
            "seated_height_mm": round(h_norm * 1000.0, 2),
            "lateral_err_mm": round(lat_err * 1000.0, 2),
            "unload_delay_s": round(float(unload_dt), 3),
            "peak_insert_force_n": round(float(ctx.peak_insert_force_n), 2),
        }

    return BenchTaskDef(
        task_id="omni_02_board_slot_insertion",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Sloped Motherboard DDR4 Narrow-Slot Insertion & Dual Latch Snap-Click",
        title_zh="斜台主板扩展卡／内存条窄槽盲插与双侧弹扣锁止",
        duration_s=17.5,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="impact",
            prompt="A robotic gripper aligns a heatspeader memory module into a tilted motherboard slot, presses evenly, and snaps both locking latches shut with a sharp click.",
            mass_kg=0.058,
        ),
        contact_pairs=[("ram_slot", ("Ddr4HeatsinkModule",), ("DimmSlotBoard",))],
        camera_eye=(1.08, -0.34, 0.52),
        camera_lookat=(0.46, 0.00, 0.12),
        camera_fov=45.0,
    )


# =============================================================================
# O03: omni_03_snap_lock_lunchbox — Sloped LOCK&LOCK Seal Compression & Dual Wing Snap-Lock
# =============================================================================
_O03_CACHE: tuple[str, str, str, str] | None = None


def _make_o03_lunchbox_assets() -> tuple[str, str, str, str]:
    global _O03_CACHE
    if _O03_CACHE is not None:
        return _O03_CACHE

    # 1. Matte frosted PP LOCK&LOCK rectangular container body (132 x 100 x 50 mm)
    bx = MeshAsset("LockLunchboxBody", kinematic=True)
    m_pp = bx.mat("matte_frosted_pp", (0.86, 0.85, 0.81), roughness=0.56)
    m_ledge = bx.mat("pp_catch_ledge", (0.78, 0.77, 0.73), roughness=0.52)
    m_food = bx.mat("inner_base_accent", (0.72, 0.75, 0.78), roughness=0.64)

    bx.add_beveled_box("bottom", (0.0, 0.0, 0.003), (0.124, 0.092, 0.006), m_pp, bevel=0.0015)
    bx.add_beveled_box("inner_mat", (0.0, 0.0, 0.0065), (0.114, 0.082, 0.002), m_food, bevel=0.0005)
    for sx, tag in ((-0.062, "front"), (+0.062, "back")):
        bx.add_beveled_box(f"wall_{tag}", (sx, 0.0, 0.026), (0.005, 0.096, 0.048), m_pp, bevel=0.0012)
    for sy, tag in ((-0.048, "right"), (+0.048, "left")):
        bx.add_beveled_box(f"wall_{tag}", (0.0, sy, 0.026), (0.124, 0.005, 0.048), m_pp, bevel=0.0012)
    # External snap-lock catch ridges on front (-X) and right (-Y) walls at Z=0.039
    bx.add_beveled_box("catch_front", (-0.0665, 0.0, 0.039), (0.0045, 0.056, 0.0045), m_ledge, bevel=0.0008)
    bx.add_beveled_box("catch_right", (0.0, -0.0525, 0.039), (0.068, 0.0045, 0.0045), m_ledge, bevel=0.0008)
    # Recessed inner body collider so outer side-wing snap sweep never snags on XenseWS housing backshell!
    bx.add_col_box("col_floor", (0.0, 0.0, 0.024), (0.056, 0.036, 0.046))
    body_usd = bx.export("o03_lock_lunchbox_body_v3")

    # 2. Matte frosted PP lid + hollow sky-blue silicone gasket + molded central 26 mm top grip tab
    ld = MeshAsset("LockLunchboxLid", kinematic=True)
    m_lid = ld.mat("matte_lid_pp", (0.91, 0.90, 0.87), roughness=0.50)
    m_sil = ld.mat("skyblue_silicone_seal", (0.16, 0.52, 0.82), roughness=0.68)
    m_tab = ld.mat("vent_grip_tab", (0.20, 0.54, 0.82), roughness=0.55)

    ld.add_beveled_box("lid_plate", (0.0, 0.0, 0.005), (0.134, 0.102, 0.009), m_lid, bevel=0.0018)
    ld.add_col_box("col_lid_plate", (0.0, 0.0, 0.005), (0.056, 0.036, 0.009))
    # Visible sky-blue hollow silicone sealing ring around underside rim!
    for sx, tag in ((-0.062, "f"), (+0.062, "b")):
        ld.add_beveled_box(f"seal_{tag}", (sx, 0.0, 0.0005), (0.0065, 0.098, 0.0045), m_sil, bevel=0.001)
    for sy, tag in ((-0.048, "r"), (+0.048, "l")):
        ld.add_beveled_box(f"seal_{tag}", (0.0, sy, 0.0005), (0.126, 0.0065, 0.0045), m_sil, bevel=0.001)
    # Molded central top grip/vent ridge (52 x 24 x 11 mm) so XenseWS parallel jaws can align & press lid!
    ld.add_beveled_box("grip_ridge", (0.0, 0.0, 0.0145), (0.052, 0.024, 0.011), m_tab, bevel=0.0018)
    ld.add_col_box("col_grip_ridge", (0.0, 0.0, 0.0145), (0.052, 0.024, 0.011))
    # Pre-locked decorative rear (+X) & left (+Y) flaps so 4-wing LOCK&LOCK silhouette looks 100% authentic!
    ld.add_beveled_box("back_flap_closed", (+0.069, 0.0, -0.004), (0.004, 0.058, 0.022), m_lid, bevel=0.0008)
    ld.add_beveled_box("left_flap_closed", (0.0, +0.055, -0.004), (0.072, 0.004, 0.022), m_lid, bevel=0.0008)
    lid_usd = ld.export("o03_lock_lunchbox_lid_v3")

    # 3. Front (-X) hinged snap-lock wing flap (pivoted about local Y axis; Z=-0.022 hangs down when angle=0!)
    wf = MeshAsset("LunchboxWingFront", kinematic=True)
    m_wf = wf.mat("wing_pp", (0.90, 0.89, 0.86), roughness=0.48)
    m_acc = wf.mat("wing_blue_latch", (0.16, 0.52, 0.82), roughness=0.54)
    wf.add_beveled_box("flap_body", (-0.002, 0.0, -0.011), (0.0045, 0.058, 0.023), m_wf, bevel=0.0009)
    wf.add_beveled_box("hook_tooth", (+0.0022, 0.0, -0.015), (0.0042, 0.044, 0.0040), m_acc, bevel=0.0006)
    wf.add_col_box("col_flap", (0.0, 0.0, -0.003), (0.003, 0.020, 0.005))
    wing_front_usd = wf.export("o03_wing_front_v2")

    # 4. Right (-Y) hinged snap-lock wing flap (pivoted about local X axis; Z=-0.022 hangs down when angle=0!)
    wr = MeshAsset("LunchboxWingRight", kinematic=True)
    m_wr = wr.mat("wing_pp_r", (0.90, 0.89, 0.86), roughness=0.48)
    m_acc_r = wr.mat("wing_blue_r", (0.16, 0.52, 0.82), roughness=0.54)
    wr.add_beveled_box("flap_body", (0.0, -0.002, -0.011), (0.072, 0.0045, 0.023), m_wr, bevel=0.0009)
    wr.add_beveled_box("hook_tooth", (0.0, +0.0022, -0.015), (0.054, 0.0042, 0.0040), m_acc_r, bevel=0.0006)
    wr.add_col_box("col_flap", (0.0, 0.0, -0.003), (0.020, 0.003, 0.005))
    wing_right_usd = wr.export("o03_wing_right_v2")

    _O03_CACHE = (body_usd, lid_usd, wing_front_usd, wing_right_usd)
    return _O03_CACHE


def task_omni_03_snap_lock_lunchbox() -> BenchTaskDef:
    VARIANTS = ((68.0, 4.0), (84.0, 8.0), (100.0, 11.0))
    def_jack = (0.48, +0.02, 0.0)
    LID_SEALED_H = 0.0505
    LID_PERCH_DH = 0.0055
    WING_OPEN_RAD = math.radians(54.0)

    def _lid_and_wings(
        deck_w: np.ndarray,
        q_deck: tuple[float, float, float, float],
        lid_dx_local: float,
        lid_dy_local: float,
        lid_dh: float,
        ang_front: float,
        ang_right: float,
    ):
        qd_arr = np.asarray(q_deck)
        lid_p = deck_w + quat_rotate_vec(qd_arr, (lid_dx_local, lid_dy_local, LID_SEALED_H + lid_dh))
        piv_f = lid_p + quat_rotate_vec(qd_arr, (-0.067, 0.0, 0.004))
        piv_r = lid_p + quat_rotate_vec(qd_arr, (0.0, -0.053, 0.004))
        # Front wing (-X): positive ry swings -Z outward toward -X!
        pf, qf = hinge_child_pose(piv_f, q_deck, "y", +ang_front)
        # Right wing (-Y): negative rx swings -Z outward toward -Y!
        pr, qr = hinge_child_pose(piv_r, q_deck, "x", -ang_right)
        return lid_p, (pf, qf), (pr, qr)

    def entities_variant(variant_id: int = 1):
        h_mm, t_deg = VARIANTS[int(variant_id) % len(VARIANTS)]
        jack_usd = make_blue_scissor_jack_usd(h_mm, t_deg)
        body_usd, lid_usd, wf_usd, wr_usd = _make_o03_lunchbox_assets()
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((def_jack[0], def_jack[1]), h_mm, t_deg, 0.0)
        lid_p, (pf, qf), (pr, qr) = _lid_and_wings(deck_w, q_deck, -0.005, +0.004, LID_PERCH_DH, WING_OPEN_RAD, WING_OPEN_RAD)
        return {
            "jack": sim26_rigid_cfg("BlueScissorJack", jack_usd, def_jack, task_id="omni_03_snap_lock_lunchbox", slot="jack", kinematic=True),
            "box_body": sim26_rigid_cfg("LockLunchboxBody", body_usd, tuple(float(v) for v in deck_w), rot=q_deck, task_id="omni_03_snap_lock_lunchbox", slot="box_body", anchor="center", kinematic=True),
            "box_lid": sim26_rigid_cfg("LockLunchboxLid", lid_usd, tuple(float(v) for v in lid_p), rot=q_deck, task_id="omni_03_snap_lock_lunchbox", slot="box_lid", anchor="center", kinematic=True),
            "wing_front": sim26_rigid_cfg("LunchboxWingFront", wf_usd, tuple(float(v) for v in pf), rot=qf, anchor="center", kinematic=True),
            "wing_right": sim26_rigid_cfg("LunchboxWingRight", wr_usd, tuple(float(v) for v in pr), rot=qr, anchor="center", kinematic=True),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VARIANTS)
        h_mm, t_deg = VARIANTS[vid]
        jx = def_jack[0] + float(rng.uniform(-0.016, 0.016))
        jy = def_jack[1] + float(rng.uniform(-0.016, 0.016))
        jyaw = math.radians(float(rng.uniform(-16.0, 16.0)))
        dx0 = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.004, 0.0065))
        dy0 = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.0035, 0.0060))
        deck_w, q_deck, _, _, _ = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        lid_p, (pf, qf), (pr, qr) = _lid_and_wings(deck_w, q_deck, dx0, dy0, LID_PERCH_DH, WING_OPEN_RAD, WING_OPEN_RAD)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "jack": pose7_from_xyzyaw(jx, jy, 0.0, jyaw),
                "box_body": pose7_from_pos_quat(deck_w, q_deck),
                "box_lid": pose7_from_pos_quat(lid_p, q_deck),
                "wing_front": pose7_from_pos_quat(pf, qf),
                "wing_right": pose7_from_pos_quat(pr, qr),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.018),
            params={
                "jack_h_mm": h_mm,
                "tilt_deg": t_deg,
                "jack_xy": [round(jx, 5), round(jy, 5)],
                "jack_yaw_deg": round(math.degrees(jyaw), 2),
                "perch_dxy": [round(dx0, 5), round(dy0, 5)],
            },
            speed_scale=float(rng.uniform(0.96, 1.04)),
        )

    def _spec(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "jack_xy" in spec.params:
            p = spec.params
            h_mm, t_deg = float(p["jack_h_mm"]), float(p["tilt_deg"])
            jx, jy = float(p["jack_xy"][0]), float(p["jack_xy"][1])
            jyaw = math.radians(float(p["jack_yaw_deg"]))
            dx0, dy0 = float(p["perch_dxy"][0]), float(p["perch_dxy"][1])
        else:
            h_mm, t_deg = VARIANTS[1]
            jx, jy, jyaw = def_jack[0], def_jack[1], 0.0
            dx0, dy0 = -0.005, +0.004
        deck_w, q_deck, n_w, x_w, y_w = _sloped_deck_frame((jx, jy), h_mm, t_deg, jyaw)
        return deck_w, q_deck, n_w, x_w, y_w, math.radians(t_deg), jyaw, (dx0, dy0)

    def factory(ctx):
        deck_w, q_deck, n_w, x_w, y_w, t_rad, jyaw, (dx0, dy0) = _spec(ctx)
        audited = bool(getattr(ctx, "collection_v2", False))
        ctx.tab_xy = None
        ctx.lid_dx = dx0
        ctx.lid_dy = dy0
        ctx.lid_dh = LID_PERCH_DH
        ctx.ang_front = WING_OPEN_RAD
        ctx.ang_right = WING_OPEN_RAD
        ctx.seal_compressed = False
        ctx.front_snapped = False
        ctx.right_snapped = False
        ctx.peak_seal_force_n = 0.0

        def _sync_kinematics(c):
            lid_p, (pf, qf), (pr, qr) = _lid_and_wings(deck_w, q_deck, c.lid_dx, c.lid_dy, c.lid_dh, c.ang_front, c.ang_right)
            set_kinematic_pose(c, "box_lid", lid_p, q_deck)
            set_kinematic_pose(c, "wing_front", pf, qf)
            set_kinematic_pose(c, "wing_right", pr, qr)

        def on_post(c):
            if audited:
                from .collection_mechanisms import advance_lid
                rel = c.servo.tool_pos()[0].detach().cpu().numpy() - deck_w
                if advance_lid(c, float(rel @ x_w), float(rel @ y_w), float(rel @ n_w), LID_SEALED_H):
                    _sync_kinematics(c)
                return
            if not getattr(c, "scripted", True):
                return
            f_lid = float(c.pair_forces.get("finger_lid", 0.0))
            if c.phase == "compress_silicone_seal":
                c.peak_seal_force_n = max(c.peak_seal_force_n, f_lid)
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            rel = tp - deck_w
            lx = float(np.dot(rel, x_w))
            ly = float(np.dot(rel, y_w))
            lz = float(np.dot(rel, n_w))

            changed = False
            if c.phase == "center_skewed_lid":
                # Smoothly pull skewed lid into centered rim recess (0, 0)
                c.lid_dx *= 0.82
                c.lid_dy *= 0.82
                if abs(c.lid_dx) < 0.0004 and abs(c.lid_dy) < 0.0004:
                    c.lid_dx, c.lid_dy = 0.0, 0.0
                changed = True
            elif c.phase == "compress_silicone_seal":
                # Account for +13 mm XenseWS finger pad extension (`lz ~ LID_SEALED_H + 0.025` at flush seal seating!)
                target_dh = float(np.clip(lz - (LID_SEALED_H + 0.0255), 0.0, LID_PERCH_DH))
                if target_dh < c.lid_dh:
                    c.lid_dh = target_dh
                    changed = True
                if (c.lid_dh <= 0.0008 or f_lid >= 4.0) and not c.seal_compressed:
                    c.lid_dh = 0.0
                    c.seal_compressed = True
                    c.emit(0.010, "silicone_gasket_seated")
                    changed = True
            elif c.phase == "snap_front_wing" and c.seal_compressed:
                prog = float(np.clip(((LID_SEALED_H + 0.038) - lz) / 0.020, 0.0, 1.0))
                new_ang = WING_OPEN_RAD * (1.0 - prog)
                if new_ang < c.ang_front:
                    c.ang_front = new_ang
                    changed = True
                if prog >= 0.65 and not c.front_snapped:
                    c.ang_front = 0.0
                    c.front_snapped = True
                    c.emit(0.036, "locknlock_front_wing_snap")
                    changed = True
            elif c.phase == "snap_right_wing" and c.seal_compressed:
                prog = float(np.clip(((LID_SEALED_H + 0.038) - lz) / 0.020, 0.0, 1.0))
                new_ang = WING_OPEN_RAD * (1.0 - prog)
                if new_ang < c.ang_right:
                    c.ang_right = new_ang
                    changed = True
                if prog >= 0.65 and not c.right_snapped:
                    c.ang_right = 0.0
                    c.right_snapped = True
                    c.emit(0.038, "locknlock_right_wing_snap")
                    changed = True

            if changed:
                _sync_kinematics(c)

        ctx.on_post_physics = on_post

        r_box = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ top_down_franka(yaw=0.0, pitch=t_rad, device=ctx.device)
        r_wing_r = rot_euler(0.0, 0.0, jyaw, device=ctx.device) @ top_down_franka(yaw=0.5 * math.pi, pitch=t_rad, device=ctx.device)
        poise_ready(ctx, [(ctx.servo, (0.45, -0.03, 0.245), top_down_franka(yaw=0.0, device=ctx.device), 0.035)], franka_joint_noise=True)

        def bpt(lx: float, ly: float, lz: float) -> np.ndarray:
            return deck_w + lx * x_w + ly * y_w + lz * n_w

        # Calibrated +24 mm XenseWS tip offset -> gentle tactile seal press & clean side-wing arc sweep!
        wps = [
            FrankaWaypoint("hover_skewed_lid", bpt(dx0, dy0, LID_SEALED_H + 0.095), r_box, 0.035, tol=0.008, max_steps=65, speed=0.014, symmetric_jaws=False),
            FrankaWaypoint("descend_grip_tab", bpt(dx0, dy0, LID_SEALED_H + LID_PERCH_DH + 0.028), r_box, 0.035, tol=0.004, max_steps=42, speed=0.009, symmetric_jaws=False),
            FrankaWaypoint("grasp_lid_tab", bpt(dx0, dy0, LID_SEALED_H + LID_PERCH_DH + 0.028), r_box, 0.0165, dwell=14, max_steps=22, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("center_skewed_lid", bpt(0.0, 0.0, LID_SEALED_H + LID_PERCH_DH + 0.028), r_box, 0.0165, tol=0.003, dwell=14, max_steps=38, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("compress_silicone_seal", bpt(0.0, 0.0, LID_SEALED_H + 0.0245), r_box, 0.0165, tol=0.003, dwell=12, max_steps=38, speed=0.0045, symmetric_jaws=False),
            FrankaWaypoint("release_tab", bpt(0.0, 0.0, LID_SEALED_H + 0.062), r_box, 0.032, tol=0.008, max_steps=26, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint("align_front_wing", bpt(-0.082, 0.0, LID_SEALED_H + 0.048), r_box, 0.0075, tol=0.006, max_steps=38, speed=0.011, symmetric_jaws=False),
            FrankaWaypoint("snap_front_wing", bpt(-0.080, 0.0, LID_SEALED_H - 0.004), r_box, 0.0075, tol=0.004, dwell=10, max_steps=48, speed=0.006, symmetric_jaws=False),
            FrankaWaypoint("clear_front_wing", bpt(-0.082, 0.0, LID_SEALED_H + 0.056), r_box, 0.0075, tol=0.008, max_steps=26, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint("align_right_wing", bpt(0.0, -0.072, LID_SEALED_H + 0.048), r_wing_r, 0.0075, tol=0.006, ori_tol=0.07, max_steps=50, speed=0.010, symmetric_jaws=False),
            FrankaWaypoint("snap_right_wing", bpt(0.0, -0.070, LID_SEALED_H - 0.004), r_wing_r, 0.0075, tol=0.004, dwell=10, max_steps=64, speed=0.0085, symmetric_jaws=False),
            FrankaWaypoint("retract_clear", bpt(-0.02, -0.05, LID_SEALED_H + 0.105), r_wing_r, 0.028, tol=0.012, dwell=16, max_steps=34, speed=0.013, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        centered = math.hypot(ctx.lid_dx, ctx.lid_dy) < 0.002
        sealed = (ctx.lid_dh <= 0.001) and bool(ctx.seal_compressed)
        locked = bool(ctx.front_snapped) and bool(ctx.right_snapped)
        ok = centered and sealed and locked
        return bool(ok), {
            "lid_offset_mm": round(math.hypot(ctx.lid_dx, ctx.lid_dy) * 1000.0, 2),
            "seal_gap_mm": round(ctx.lid_dh * 1000.0, 2),
            "seal_compressed": bool(ctx.seal_compressed),
            "front_wing_snapped": bool(ctx.front_snapped),
            "right_wing_snapped": bool(ctx.right_snapped),
            "peak_seal_force_n": round(float(ctx.peak_seal_force_n), 2),
        }

    return BenchTaskDef(
        task_id="omni_03_snap_lock_lunchbox",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Sloped Snap-Lock Container Silicone-Seal Press & Dual Wing Audio Latching",
        title_zh="斜台卡扣密封保鲜盒压盖贴圈与扳扣「啪嗒」封口",
        duration_s=18.0,
        video_width=640,
        video_height=640,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VARIANTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_3",
            mechanism="impact",
            prompt="A robotic hand seats a frosted food container lid onto its silicone seal on a tilted platform, then folds two side locking wings down with two crisp plastic snap clicks.",
            mass_kg=0.145,
        ),
        contact_pairs=[("finger_lid", ("LockLunchboxLid",), ("/Robot/",))],
        camera_eye=(1.06, -0.36, 0.52),
        camera_lookat=(0.46, 0.00, 0.11),
        camera_fov=45.0,
    )

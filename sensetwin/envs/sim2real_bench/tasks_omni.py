"""5 High-Poly Omni-Modal (3D + GelSight Tactile + 48 kHz Audio) Tasks — Minimalist Sim2Real v4."""
from __future__ import annotations

import math
import numpy as np

from sensetwin.sim.deps import RigidBodyPropertiesCfg, RigidObjectCfg, UsdFileCfg
from sensetwin.envs.kit import contact_material
from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.randomization import (
    EpisodeSpec,
    pose7_from_pos_quat,
    pose7_from_xyzyaw,
    rot2d_xy,
    sample_arm_joint_noise,
    transform_local_pt,
)
from sensetwin.envs.sim2real_bench.servos import (
    aloha_horizontal,
    aloha_top_down,
    rot_euler,
    top_down_franka,
)
from sensetwin.envs.sim2real_bench.task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    FrankaWaypoint,
    FrankaWaypointController,
    euler_quat,
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
    quat_up_z,
    rigid_cfg,
    yaw_quat,
)


# ---------------------------------------------------------------------------
# 22. omni_01_scarlett_xlr (Franka + GelSight + 3D PC + Audio)
#     JD/Taobao SKU: Focusrite Scarlett Solo 红色声卡 + Neutrik 卡农 XLR 公头线（随机 6D 位姿 + 盲插偏置）
# ---------------------------------------------------------------------------
def _make_scarlett_xlr_assets() -> tuple[str, str]:
    s = MeshAsset("FocusriteScarlett", kinematic=True)
    m_red = s.mat("scarlett_crimson", (0.76, 0.06, 0.10), roughness=0.22, metallic=0.78, clearcoat=0.35)
    m_face = s.mat("scarlett_obsidian", (0.08, 0.09, 0.11), roughness=0.18, clearcoat=0.65)
    m_knob = s.mat("gain_knob", (0.18, 0.20, 0.24), roughness=0.26, metallic=0.75)
    m_sock = s.mat("xlr_shroud", (0.16, 0.17, 0.20), roughness=0.32, metallic=0.65)

    s.add_beveled_box("chassis", (0.068, 0.0, 0.026), (0.060, 0.144, 0.052), m_red, bevel=0.004)
    s.add_beveled_box("panel_right", (0.004, 0.036, 0.026), (0.068, 0.084, 0.052), m_face, bevel=0.002)
    s.add_beveled_box("panel_left", (0.004, -0.060, 0.026), (0.068, 0.030, 0.052), m_face, bevel=0.002)
    s.add_beveled_box("panel_floor", (0.004, -0.025, 0.0025), (0.068, 0.040, 0.005), m_sock, bevel=0.001)
    s.add_beveled_box("panel_roof", (0.004, -0.025, 0.0495), (0.068, 0.040, 0.005), m_sock, bevel=0.001)
    s.add_beveled_box("red_top_wrap", (0.008, 0.0, 0.053), (0.066, 0.146, 0.003), m_red, bevel=0.001)
    # Clean real aluminum gain knob (removed decorative neon halo ring!)
    s.add_lathe("gain_dial", [(0.0, 0.0), (0.013, 0.0), (0.0125, 0.012), (0.011, 0.014), (0.0, 0.014)], m_knob, center=(-0.031, 0.034, 0.026), segments=40, euler_deg=(0, -90, 0))

    s.add_col_box("col_chassis", (0.068, 0.0, 0.026), (0.060, 0.144, 0.052))
    s.add_col_box("col_pr", (0.004, 0.036, 0.026), (0.068, 0.084, 0.052))
    s.add_col_box("col_pl", (0.004, -0.060, 0.026), (0.068, 0.030, 0.052))
    s.add_col_box("col_fl", (0.004, -0.025, 0.0025), (0.068, 0.040, 0.005))
    s.add_col_box("col_rf", (0.004, -0.025, 0.0495), (0.068, 0.040, 0.005))
    scarlett_usd = s.export("omni_01_scarlett")

    x = MeshAsset("NeutrikXLR", mass_kg=0.055)
    x.set_friction(1.20, 1.05, 0.02)
    m_blk = x.mat("xlr_black", (0.11, 0.12, 0.14), roughness=0.40, metallic=0.40)
    m_chr = x.mat("xlr_chrome", (0.86, 0.89, 0.93), roughness=0.12, metallic=0.96)
    x.add_beveled_box("barrel_grip", (-0.006, 0.0, 0.0), (0.052, 0.022, 0.024), m_blk, bevel=0.004)
    x.add_lathe("xlr_nose", [(0.0, 0.0), (0.0095, 0.0), (0.0095, 0.043), (0.0082, 0.045), (0.0, 0.045)], m_chr, center=(0.020, 0.0, 0.0), segments=40, euler_deg=(0, 90, 0))
    x.add_beveled_box("latch_tab", (0.020, 0.0, 0.013), (0.014, 0.008, 0.004), m_chr, bevel=0.001)
    x.add_tube_sweep("boot_tail", [(-0.030, 0.0, 0.0), (-0.056, 0.0, 0.0)], [0.0072, 0.0050], m_blk, segments=24, cap_ends=True)

    x.add_col_box("col_grip", (-0.006, 0.0, 0.0), (0.052, 0.022, 0.024))
    x.add_col_cylinder("col_nose", (0.042, 0.0, 0.0), 0.0095, 0.044, euler_deg=(0, 90, 0))
    x.add_col_cylinder("col_boot", (-0.042, 0.0, 0.0), 0.006, 0.020, euler_deg=(0, 90, 0))
    xlr_usd = x.export("omni_01_xlr_plug")
    return scarlett_usd, xlr_usd


def task_omni_01_scarlett_xlr() -> BenchTaskDef:
    scarlett_usd, xlr_usd = _make_scarlett_xlr_assets()
    def_scarlett_pos = (0.58, 0.06, 0.0)
    def_yaw_s = math.radians(15.0)
    def_xlr_start = (0.39, -0.09, 0.013)

    def entities():
        return {
            "scarlett": rigid_cfg("FocusriteScarlett", scarlett_usd, def_scarlett_pos, rot=yaw_quat(def_yaw_s), kinematic=True),
            "xlr": rigid_cfg("NeutrikXLR", xlr_usd, def_xlr_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        sx = def_scarlett_pos[0] + float(rng.uniform(-0.022, 0.020))
        sy = def_scarlett_pos[1] + float(rng.uniform(-0.024, 0.024))
        syaw = math.radians(float(rng.uniform(4.0, 26.0)))
        xx = def_xlr_start[0] + float(rng.uniform(-0.026, 0.026))
        xy = def_xlr_start[1] + float(rng.uniform(-0.026, 0.026))
        xyaw = math.radians(float(rng.uniform(-16.0, 16.0)))
        grasp_dx = float(rng.uniform(-0.012, -0.004))
        feel_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        feel_dy = feel_sign * float(rng.uniform(0.0025, 0.0045))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "scarlett": pose7_from_xyzyaw(sx, sy, 0.0, syaw),
                "xlr": pose7_from_xyzyaw(xx, xy, 0.013, xyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "scarlett_xy": [round(sx, 5), round(sy, 5)],
                "scarlett_yaw_deg": round(math.degrees(syaw), 3),
                "xlr_xy": [round(xx, 5), round(xy, 5)],
                "xlr_yaw_deg": round(math.degrees(xyaw), 3),
                "grasp_dx_m": round(grasp_dx, 4),
                "feel_dy_m": round(feel_dy, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "scarlett_xy" in spec.params:
            sx, sy = float(spec.params["scarlett_xy"][0]), float(spec.params["scarlett_xy"][1])
            syaw = math.radians(float(spec.params["scarlett_yaw_deg"]))
            xyaw = math.radians(float(spec.params["xlr_yaw_deg"]))
            grasp_dx = float(spec.params.get("grasp_dx_m", -0.008))
            feel_dy = float(spec.params.get("feel_dy_m", 0.003))
        else:
            sx, sy, syaw, xyaw = def_scarlett_pos[0], def_scarlett_pos[1], def_yaw_s, 0.0
            grasp_dx, feel_dy = -0.008, 0.003
        return (sx, sy, 0.0), syaw, xyaw, grasp_dx, feel_dy

    def factory(ctx):
        s_pos, syaw, xyaw, grasp_dx, feel_dy = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=xyaw, device=ctx.device)
        rot_dock = top_down_franka(yaw=syaw, device=ctx.device)
        gx_w, gy_w = rot2d_xy(xyaw, grasp_dx, 0.0)
        ctx.xlr_xy_off = np.array(rot2d_xy(syaw, grasp_dx, 0.0), dtype=np.float64)

        p_entry = np.array(transform_local_pt(s_pos, syaw, (-0.110, -0.025, 0.032)), dtype=np.float64)
        p_feel = np.array(transform_local_pt(s_pos, syaw, (-0.086, -0.025 + feel_dy, 0.032)), dtype=np.float64)
        p_align = np.array(transform_local_pt(s_pos, syaw, (-0.086, -0.025, 0.032)), dtype=np.float64)
        p_dock = np.array(transform_local_pt(s_pos, syaw, (-0.036, -0.025, 0.032)), dtype=np.float64)
        p_ret = np.array(transform_local_pt(s_pos, syaw, (-0.150, -0.025, 0.155)), dtype=np.float64)

        def cal_xlr(c):
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            xp = obj_pos(c, "xlr")
            c.xlr_xy_off = np.clip(tp[:2] - xp[:2], -0.035, 0.035)

        wps = [
            FrankaWaypoint("hover_xlr", lambda c: obj_pos(c, "xlr") + np.array([gx_w, gy_w, 0.11]), rot_pick, 0.038, ori_tol=0.07, max_steps=42),
            FrankaWaypoint("descend_xlr", lambda c: np.array([obj_pos(c, "xlr")[0] + gx_w, obj_pos(c, "xlr")[1] + gy_w, 0.023]), rot_pick, 0.038, tol=0.010, max_steps=38, speed=0.012),
            FrankaWaypoint("grasp_xlr", lambda c: np.array([obj_pos(c, "xlr")[0] + gx_w, obj_pos(c, "xlr")[1] + gy_w, 0.023]), rot_pick, 0.0085, dwell=14, max_steps=22, speed=0.006, on_enter=lambda c: c.emit(0.007, "grip_xlr")),
            FrankaWaypoint("lift_rotate_align", lambda c: (p_entry[0] + c.xlr_xy_off[0], p_entry[1] + c.xlr_xy_off[1], 0.082), rot_dock, 0.0085, tol=0.014, ori_tol=0.06, dwell=6, max_steps=55, speed=0.012, ori_weight=0.65),
            FrankaWaypoint("approach_shroud", lambda c: (p_entry[0] + c.xlr_xy_off[0], p_entry[1] + c.xlr_xy_off[1], 0.032), rot_dock, 0.0085, tol=0.010, ori_tol=0.06, dwell=4, max_steps=38, speed=0.010, ori_weight=0.65, on_enter=cal_xlr),
            FrankaWaypoint(
                "blind_tactile_feel", lambda c: (p_feel[0] + c.xlr_xy_off[0], p_feel[1] + c.xlr_xy_off[1], 0.032), rot_dock, 0.0085, tol=0.010, dwell=4, max_steps=30, speed=0.007, ori_weight=0.60,
                on_enter=lambda c: c.emit(0.010, "shroud_rim_contact"),
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.45),
            ),
            FrankaWaypoint("align_axis", lambda c: (p_align[0] + c.xlr_xy_off[0], p_align[1] + c.xlr_xy_off[1], 0.032), rot_dock, 0.0085, tol=0.007, dwell=4, max_steps=24, speed=0.006, ori_weight=0.60),
            FrankaWaypoint(
                "dock_and_latch_click", lambda c: (p_dock[0] + c.xlr_xy_off[0], p_dock[1] + c.xlr_xy_off[1], 0.032), rot_dock, 0.0085, tol=0.010, dwell=8, max_steps=56, speed=0.006, ori_weight=0.60,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.65),
                on_exit=lambda c: c.emit(0.030, "xlr_latch_lock_click"),
            ),
            FrankaWaypoint("release_xlr", lambda c: (p_dock[0] + c.xlr_xy_off[0], p_dock[1] + c.xlr_xy_off[1], 0.032), rot_dock, 0.038, dwell=10, max_steps=16, speed=0.006),
            FrankaWaypoint("retract", tuple(p_ret.tolist()), rot_dock, 0.038, dwell=12, max_steps=38, speed=0.015),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        s_pos, syaw, _, _, _ = _spec_params(ctx)
        dock_center = np.array(transform_local_pt(s_pos, syaw, (-0.036, -0.025, 0.024)), dtype=np.float64)
        p = obj_pos(ctx, "xlr")
        dist = float(np.linalg.norm(p[:2] - dock_center[:2]))
        ok = (dist < 0.055) and (0.008 < p[2] < 0.048)
        return ok, {"final_xlr_pos": p.round(4).tolist(), "target_dock": dock_center.round(4).tolist(), "xy_err_m": round(dist, 4)}

    return BenchTaskDef(
        task_id="omni_01_scarlett_xlr",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Rotated Focusrite Scarlett Audio Interface + Shrouded XLR Blind Latch Docking",
        title_zh="随机角度 Focusrite Scarlett 声卡遮挡式卡农 XLR 盲插锁止",
        duration_s=10.0,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            prompt="A metallic Neutrik XLR connector feels the shrouded socket bezel of a crimson Focusrite audio interface, aligns accurately, and locks home with a crisp chrome latch click.",
            mass_kg=0.12,
            damping_scale=1.6,
        ),
        contact_pairs=[
            ("xlr_scarlett", ("NeutrikXLR",), ("FocusriteScarlett",)),
            ("xlr_table", ("NeutrikXLR",), ("Table",)),
        ],
        camera_eye=(1.16, -0.44, 0.52),
        camera_lookat=(0.48, 0.0, 0.06),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 23. omni_02_bimanual_clear_pour (ALOHA 2 + GelSight + 3D PC + Audio) — 3 Coaster Heights + Hidden Pre-Fill!
#     JD/Taobao SKU: 高硼硅透明玻璃手冲分享壶 + 一次性纸杯（配手柄托架）+ 橡木增高垫（2.5 / 4.5 / 6.5 cm）+ 硅胶防漏手冲咖啡垫
# ---------------------------------------------------------------------------
POUR_COASTER_HEIGHTS = (0.025, 0.045, 0.065)
_CLEAR_POUR_CACHE: dict[int, tuple[str, str, str, str, str]] = {}


def _make_bimanual_clear_pour_assets(variant_id: int = 1) -> tuple[str, str, str, str, str]:
    vid = int(variant_id) % len(POUR_COASTER_HEIGHTS)
    if vid in _CLEAR_POUR_CACHE:
        return _CLEAR_POUR_CACHE[vid]
    ch = POUR_COASTER_HEIGHTS[vid]

    # Commercial matte-black silicone pour-over spill tray (64x36 cm, 2.4 cm spill lip — ¥22 JD/Taobao SKU)
    tray = MeshAsset("SiliconeDripTray", kinematic=True)
    tray.set_friction(1.20, 1.05, 0.0)
    m_sil = tray.mat("silicone_matte", (0.12, 0.13, 0.15), roughness=0.72, clearcoat=0.05)
    tray.add_beveled_box("tray_floor", (0.0, 0.0, 0.0010), (0.64, 0.36, 0.002), m_sil, bevel=0.0005)
    for name, pos, sz in [
        ("lip_nx", (-0.320, 0.0, 0.012), (0.014, 0.372, 0.024)),
        ("lip_px", (0.320, 0.0, 0.012), (0.014, 0.372, 0.024)),
        ("lip_ny", (0.0, -0.180, 0.012), (0.640, 0.014, 0.024)),
        ("lip_py", (0.0, 0.180, 0.012), (0.640, 0.014, 0.024)),
    ]:
        tray.add_beveled_box(name, pos, sz, m_sil, bevel=0.002)
        tray.add_col_box(f"col_{name}", pos, sz)
    tray_usd = tray.export("omni_02_silicone_drip_tray")

    co = MeshAsset("CupCoaster", kinematic=True)
    m_oak = co.mat("oak_coaster", (0.62, 0.44, 0.26), roughness=0.45, clearcoat=0.18, preset="oak", uv_scale=(1.5, 1.5))
    co.add_lathe("coaster_mesh", [(0.0, 0.0), (0.044, 0.0), (0.046, 0.004), (0.046, ch - 0.003), (0.044, ch), (0.0, ch)], m_oak, segments=48)
    co.add_col_cylinder("col_ped", (0.0, 0.0, ch * 0.5), 0.046, ch)
    coaster_usd = co.export(f"omni_02_cup_coaster_v{vid}")

    c = MeshAsset("MidAirPaperCup", mass_kg=0.045)
    c.set_friction(1.60, 1.45, 0.0)
    m_p = c.mat("paper_white", (0.95, 0.94, 0.90), roughness=0.76)
    m_holder = c.mat("clip_holder_pp", (0.18, 0.20, 0.24), roughness=0.42, clearcoat=0.15)
    cup_prof = [
        (0.0, 0.0), (0.039, 0.0), (0.041, 0.005), (0.052, 0.095),
        (0.054, 0.097), (0.050, 0.098), (0.047, 0.095), (0.037, 0.020), (0.0, 0.020),
    ]
    c.add_lathe("cup_mesh", cup_prof, m_p, segments=64)
    # Clean commercial clip-on dark PP cup-holder sleeve & handle (y=0.063 clears rim cleanly!)
    c.add_lathe("holder_ring", [(0.045, 0.033), (0.0505, 0.063)], m_holder, segments=64)
    c.add_beveled_box("cup_tab", (0.0, 0.063, 0.048), (0.016, 0.030, 0.036), m_holder, bevel=0.002)
    c.add_beveled_box("cup_tab_top", (0.0, 0.063, 0.069), (0.030, 0.032, 0.008), m_holder, bevel=0.002)
    c.add_beveled_box("cup_tab_bot", (0.0, 0.063, 0.027), (0.030, 0.032, 0.008), m_holder, bevel=0.002)
    c.add_col_hollow_wedges("cup_col", 0.058, 0.043, 0.053, 0.076, wall=0.006, segments=16, closed_bottom=False)
    c.add_col_cylinder("col_bot", (0.0, 0.0, 0.010), 0.045, 0.020)
    c.add_col_box("col_tab", (0.0, 0.063, 0.048), (0.016, 0.030, 0.036))
    c.add_col_box("col_tt", (0.0, 0.063, 0.069), (0.030, 0.032, 0.008))
    c.add_col_box("col_tb", (0.0, 0.063, 0.027), (0.030, 0.032, 0.008))
    cup_usd = c.export("omni_02_paper_cup_v2")

    g = MeshAsset("GlassCarafe", mass_kg=0.058)
    g.set_friction(2.00, 1.85, 0.0)
    m_gl = g.mat("borosilicate_glass", (0.86, 0.96, 1.0), roughness=0.025, metallic=0.02, opacity=0.25, clearcoat=1.0, clearcoat_roughness=0.02, ior=1.52)
    m_hd = g.mat("carafe_handle", (0.16, 0.18, 0.22), roughness=0.38, clearcoat=0.25)
    car_prof = [
        (0.0, 0.0), (0.032, 0.0), (0.035, 0.005), (0.033, 0.090),
        (0.0345, 0.092), (0.030, 0.0925), (0.027, 0.089), (0.027, 0.012), (0.0, 0.012),
    ]
    g.add_lathe("carafe_mesh", car_prof, m_gl, segments=64, double_sided=True)
    g.add_beveled_box("spout_f", (-0.034, 0.0, 0.089), (0.010, 0.022, 0.004), m_gl, bevel=0.001, euler_deg=(0, -10, 0))
    g.add_beveled_box("handle", (0.0, -0.052, 0.048), (0.016, 0.036, 0.038), m_hd, bevel=0.003)
    g.add_beveled_box("h_t", (0.0, -0.052, 0.067), (0.032, 0.038, 0.008), m_hd, bevel=0.002)
    g.add_beveled_box("h_b", (0.0, -0.052, 0.029), (0.032, 0.038, 0.008), m_hd, bevel=0.002)
    g.add_col_hollow_wedges("car_col", 0.051, 0.033, 0.033, 0.078, wall=0.005, segments=16, closed_bottom=False)
    g.add_col_cylinder("col_bot", (0.0, 0.0, 0.006), 0.034, 0.012)
    g.add_col_box("col_sp", (-0.034, 0.0, 0.089), (0.010, 0.022, 0.004), euler_deg=(0, -10, 0))
    g.add_col_box("col_h", (0.0, -0.052, 0.048), (0.016, 0.036, 0.038))
    g.add_col_box("col_ht", (0.0, -0.052, 0.067), (0.032, 0.038, 0.008))
    g.add_col_box("col_hb", (0.0, -0.052, 0.029), (0.032, 0.038, 0.008))
    carafe_usd = g.export("omni_02_glass_carafe_v3")

    # Zero-popcorn Cylinder drop collider matching aud_01, paired with FP32-conditioned rotational damping
    d = MeshAsset("ClearWaterDrop", mass_kg=0.0050)
    d.set_friction(0.08, 0.06, 0.0)
    m_w = d.mat("water", (0.28, 0.78, 0.99), roughness=0.03, opacity=0.72, clearcoat=1.0, ior=1.33)
    d.add_vis_sphere("drop_vis", (0.0, 0.0, 0.0), 0.0072, m_w)
    d.add_col_cylinder("col_drop", (0.0, 0.0, 0.0), 0.0068, 0.0136)
    drop_usd = d.export("omni_02_water_drop_v4")
    _CLEAR_POUR_CACHE[vid] = (tray_usd, coaster_usd, cup_usd, carafe_usd, drop_usd)
    return tray_usd, coaster_usd, cup_usd, carafe_usd, drop_usd


def task_omni_02_bimanual_clear_pour() -> BenchTaskDef:
    def_cup_xy = (0.375, 0.020)
    def_car_xy = (0.510, -0.020)
    n_drops = 11

    def _drop_slot(cx: float, cy: float, z0: float, idx: int) -> tuple[float, float, float]:
        layer = idx // 4
        ang = (idx % 4) * math.pi * 0.5 + layer * 0.4
        return (cx + 0.0135 * math.cos(ang), cy + 0.0135 * math.sin(ang), z0 + 0.021 + layer * 0.0165)

    def entities_variant(variant_id: int = 1):
        vid = int(variant_id) % len(POUR_COASTER_HEIGHTS)
        ch = POUR_COASTER_HEIGHTS[vid]
        tray_usd, coaster_usd, cup_usd, carafe_usd, drop_usd = _make_bimanual_clear_pour_assets(vid)
        ents = {
            "drip_tray": rigid_cfg("SiliconeDripTray", tray_usd, (0.38, 0.0, 0.0), kinematic=True),
            "coaster_cup": rigid_cfg("CupCoaster", coaster_usd, (def_cup_xy[0], def_cup_xy[1], 0.0), kinematic=True),
            "coaster_carafe": rigid_cfg("CarafeCoaster", coaster_usd, (def_car_xy[0], def_car_xy[1], 0.0), kinematic=True),
            "cup": rigid_cfg(
                "MidAirPaperCup", cup_usd, (def_cup_xy[0], def_cup_xy[1], ch + 0.002),
                linear_damping=3.5, angular_damping=3.5,
            ),
            "carafe": rigid_cfg(
                "GlassCarafe", carafe_usd, (def_car_xy[0], def_car_xy[1], ch + 0.002),
                linear_damping=3.5, angular_damping=3.5,
            ),
        }
        for i in range(n_drops):
            ents[f"drop_{i}"] = rigid_cfg(
                f"ClearWaterDrop_{i}", drop_usd, _drop_slot(def_car_xy[0], def_car_xy[1], ch + 0.002, i),
                linear_damping=0.22, angular_damping=0.0002,
            )
        return ents

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(POUR_COASTER_HEIGHTS)
        ch = POUR_COASTER_HEIGHTS[vid]
        cux = def_cup_xy[0] + float(rng.uniform(-0.014, 0.014))
        cuy = def_cup_xy[1] + float(rng.uniform(-0.012, 0.012))
        cax = def_car_xy[0] + float(rng.uniform(-0.014, 0.014))
        cay = def_car_xy[1] + float(rng.uniform(-0.012, 0.012))
        pre_drops = int(rng.choice([0, 2, 3]))
        pour_lift_dz = float(rng.uniform(0.048, 0.056))
        pour_z = ch + pour_lift_dz + 0.048
        ep_poses = {
            "coaster_cup": pose7_from_xyzyaw(cux, cuy, 0.0, 0.0),
            "coaster_carafe": pose7_from_xyzyaw(cax, cay, 0.0, 0.0),
            "cup": pose7_from_xyzyaw(cux, cuy, ch + 0.002, 0.0),
            "carafe": pose7_from_xyzyaw(cax, cay, ch + 0.002, 0.0),
        }
        for i in range(n_drops):
            if i < pre_drops:
                px, py, pz = _drop_slot(cux, cuy, ch + 0.012, i)
            else:
                px, py, pz = _drop_slot(cax, cay, ch + 0.002, i - pre_drops)
            ep_poses[f"drop_{i}"] = pose7_from_xyzyaw(px, py, pz, 0.0)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses=ep_poses,
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.020),
            params={
                "coaster_h_m": ch,
                "cup_xy": [round(cux, 5), round(cuy, 5)],
                "carafe_xy": [round(cax, 5), round(cay, 5)],
                "pre_fill_drops": pre_drops,
                "pour_cup_z_m": round(pour_z, 4),
            },
            speed_scale=float(rng.uniform(0.93, 1.07)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(POUR_COASTER_HEIGHTS) if spec is not None else 1
        ch = POUR_COASTER_HEIGHTS[vid]
        if spec is not None and "cup_xy" in spec.params:
            cu = (float(spec.params["cup_xy"][0]), float(spec.params["cup_xy"][1]))
            ca = (float(spec.params["carafe_xy"][0]), float(spec.params["carafe_xy"][1]))
            pre = int(spec.params.get("pre_fill_drops", 0))
            pz = float(spec.params.get("pour_cup_z_m", ch + 0.090))
        else:
            cu, ca, pre, pz = def_cup_xy, def_car_xy, 0, ch + 0.090
        return ch, cu, ca, pre, pz

    def factory(ctx):
        ch, cu, ca, pre_drops, pz = _spec_params(ctx)
        rl_hold = aloha_horizontal("left", yaw=0.0, device=ctx.device)
        # Keep symmetric_jaws=False throughout so D405 stays upright (+Z_w, wrist_rotate ~ +1.57 rad) and pouring (-2.16 rad) lands right at -0.59 rad!
        rr_hold = aloha_horizontal("right", yaw=0.0, device=ctx.device)
        rr_mid = rot_euler(0.0, math.radians(-74.0), 0.0, device=ctx.device) @ rr_hold
        rr_upright_stop = rot_euler(0.0, math.radians(-32.0), 0.0, device=ctx.device) @ rr_hold
        rr_pour1 = rot_euler(0.0, math.radians(-78.0), 0.0, device=ctx.device) @ rr_hold
        rr_pour2 = rot_euler(0.0, math.radians(-124.0), 0.0, device=ctx.device) @ rr_hold
        pour_dwell = max(34, 54 - pre_drops * 5)

        l_air = (cu[0], cu[1] + 0.063, max(pz, ch + 0.096))
        r_lift_z = min(0.285, l_air[2] + 0.120)
        ctx.car_y_off = 0.052

        def cal_carafe_y(c):
            rp = c.servo.right.tool_pos()[0].detach().cpu().numpy()
            car_p = obj_pos(c, "carafe")
            dy = float(car_p[1] - rp[1])
            if 0.046 <= dy <= 0.058:
                c.car_y_off = dy

        def _r_pour_z(c, offset: float) -> float:
            cp_z = float(obj_pos(c, "cup")[2])
            return float(np.clip(cp_z + offset, l_air[2] + 0.110, 0.286))

        def measure_fill(c, _k):
            cp = obj_pos(c, "cup")
            cnt = 0
            for i in range(n_drops):
                dp = obj_pos(c, f"drop_{i}")
                if np.hypot(dp[0] - cp[0], dp[1] - cp[1]) < 0.052 and (cp[2] + 0.005 < dp[2] < cp[2] + 0.095):
                    cnt += 1
            c.fill_fraction = max(c.fill_fraction, min(0.86, cnt / 8.0))
            c.custom_activity = 0.85
            c.custom_speed = 0.24

        wps = [
            BimanualWaypoint(
                "approach_high",
                (cu[0], cu[1] + 0.112, ch + 0.106), rl_hold, 0.040,
                (ca[0], ca[1] - 0.102, ch + 0.106), rr_hold, 0.040,
                tol=0.018, dwell=1, max_steps=50, speed=0.022, ori_weight=0.28, symmetric_jaws=False,
            ),
            BimanualWaypoint(
                "approach_level",
                (cu[0], cu[1] + 0.112, ch + 0.050), rl_hold, 0.040,
                (ca[0], ca[1] - 0.102, ch + 0.050), rr_hold, 0.040,
                tol=0.014, dwell=2, max_steps=42, speed=0.016, ori_weight=0.38, symmetric_jaws=False,
            ),
            BimanualWaypoint(
                "engage_both",
                lambda c: obj_pos(c, "cup") + np.array([0, 0.063, 0.048]), rl_hold, 0.040,
                lambda c: obj_pos(c, "carafe") + np.array([0, -0.052, 0.048]), rr_hold, 0.040,
                tol=0.006, dwell=4, max_steps=50, speed=0.012, ori_weight=0.45, symmetric_jaws=False,
            ),
            BimanualWaypoint(
                "gentle_grasp_cup_and_carafe",
                lambda c: obj_pos(c, "cup") + np.array([0, 0.063, 0.048]), rl_hold, 0.0054,
                lambda c: obj_pos(c, "carafe") + np.array([0, -0.052, 0.048]), rr_hold, 0.0052,
                dwell=16, max_steps=24, speed=0.006, ori_weight=0.45, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.006, "gentle_cup_and_glass_grip"),
            ),
            BimanualWaypoint(
                "lift_straight_up",
                l_air, rl_hold, 0.0054,
                (ca[0] + 0.015, ca[1] - 0.052, r_lift_z), rr_hold, 0.0052,
                tol=0.014, dwell=6, max_steps=50, speed=0.009, ori_weight=0.52, symmetric_jaws=False,
                on_exit=cal_carafe_y,
            ),
            BimanualWaypoint(
                "lift_cup_midair_and_carafe_above",
                l_air, rl_hold, 0.0054,
                lambda c: np.array([obj_pos(c, "cup")[0] + 0.084, obj_pos(c, "cup")[1] - (c.car_y_off + 0.012), _r_pour_z(c, 0.170)]), rr_hold, 0.0052,
                tol=0.014, dwell=6, max_steps=44, speed=0.009, ori_weight=0.52, symmetric_jaws=False,
            ),
            BimanualWaypoint(
                "pour_start",
                l_air, rl_hold, 0.0054,
                lambda c: np.array([obj_pos(c, "cup")[0] + 0.058, obj_pos(c, "cup")[1] - (c.car_y_off + 0.018), _r_pour_z(c, 0.166)]), rr_pour1, 0.0052,
                tol=0.016, ori_tol=0.14, dwell=12, max_steps=46, speed=0.007, ori_weight=0.68, symmetric_jaws=False,
                on_step=measure_fill, on_enter=lambda c: c.emit(0.012, "pour_stream_start"),
            ),
            BimanualWaypoint(
                "pour_to_85pct",
                l_air, rl_hold, 0.0054,
                lambda c: np.array([obj_pos(c, "cup")[0] + 0.048, obj_pos(c, "cup")[1] - (c.car_y_off + 0.020), _r_pour_z(c, 0.162)]), rr_pour2, 0.0052,
                tol=0.018, ori_tol=0.14, dwell=pour_dwell + 12, max_steps=90, speed=0.006, ori_weight=0.68, symmetric_jaws=False,
                on_step=measure_fill,
            ),
            BimanualWaypoint(
                "cutoff_mid",
                l_air, rl_hold, 0.0054,
                lambda c: np.array([obj_pos(c, "cup")[0] + 0.088, obj_pos(c, "cup")[1] - c.car_y_off, _r_pour_z(c, 0.172)]), rr_mid, 0.0056,
                tol=0.018, ori_tol=0.18, dwell=4, max_steps=34, speed=0.006, ori_weight=0.30, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.006, "pour_cutoff"),
            ),
            BimanualWaypoint(
                "cutoff_upright_85pct",
                l_air, rl_hold, 0.0054,
                lambda c: np.array([obj_pos(c, "cup")[0] + 0.104, obj_pos(c, "cup")[1] - c.car_y_off, _r_pour_z(c, 0.174)]), rr_upright_stop, 0.0056,
                tol=0.018, dwell=12, max_steps=38, speed=0.006, ori_weight=0.28, symmetric_jaws=False,
            ),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        ch, _, _, pre_drops, _ = _spec_params(ctx)
        cp = obj_pos(ctx, "cup")
        up = quat_up_z(obj_quat_xyzw(ctx, "cup"))
        in_cup = 0
        for i in range(n_drops):
            dp = obj_pos(ctx, f"drop_{i}")
            if np.hypot(dp[0] - cp[0], dp[1] - cp[1]) < 0.056 and (cp[2] + 0.002 < dp[2] < cp[2] + 0.105):
                in_cup += 1
        ok = (cp[2] > ch + 0.025) and (up > 0.78) and (in_cup >= 5) and (in_cup - pre_drops >= 3)
        return ok, {"coaster_h_m": ch, "pre_fill_drops": pre_drops, "cup_pos": cp.round(4).tolist(), "cup_up_z": round(up, 3), "drops_in_cup": in_cup, "fill_fraction": round(ctx.fill_fraction, 3)}

    return BenchTaskDef(
        task_id="omni_02_bimanual_clear_pour",
        modality="omni",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Clear Borosilicate Carafe Pour into Mid-Air Paper Cup (3 Coaster Heights + Hidden Pre-Fill)",
        title_zh="双臂高硼硅透明玻璃壶凌空倒入纸杯（3 高度增高垫 + 隐藏水位 85% 停倒）",
        duration_s=14.2,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(POUR_COASTER_HEIGHTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="fluid",
            prompt="Water pours from a clear borosilicate glass carafe into a handheld paper cup with rising hollow cavity pitch then stops cleanly at eighty-five percent.",
            mass_kg=0.14,
            cavity_pitch_hz=(390.0, 1240.0),
        ),
        contact_pairs=[
            ("drops_cup", ("ClearWaterDrop_",), ("MidAirPaperCup",)),
            ("cup_table", ("MidAirPaperCup",), ("Table",)),
        ],
        camera_eye=(1.32, 0.0, 0.60),
        camera_lookat=(0.44, 0.0, 0.17),
        camera_fov=50.0,
    )


# ---------------------------------------------------------------------------
# 24. omni_03_elevated_console_dock (Franka + GelSight + 3D PC + Audio) — Minimalist (No Fake Monitor!) + 3 Riser Heights
#     JD/Taobao SKU: Nintendo Switch 掌机与底座 + 楠竹桌面增高架（5 / 7 / 9 cm 3 变体 + 随机角度）
# ---------------------------------------------------------------------------
DOCK_RISER_HEIGHTS = (0.050, 0.070, 0.090)
_CONSOLE_DOCK_CACHE: dict[int, tuple[str, str]] = {}


def _make_console_dock_assets(variant_id: int = 1) -> tuple[str, str]:
    vid = int(variant_id) % len(DOCK_RISER_HEIGHTS)
    if vid in _CONSOLE_DOCK_CACHE:
        return _CONSOLE_DOCK_CACHE[vid]
    rh = DOCK_RISER_HEIGHTS[vid]

    d = MeshAsset("ConsoleDock", kinematic=True)
    m_bam = d.mat("bamboo_riser", (0.80, 0.64, 0.42), roughness=0.40, clearcoat=0.18, preset="birch", uv_scale=(1.5, 1.5))
    m_dock = d.mat("switch_dock_matte", (0.10, 0.11, 0.13), roughness=0.38, clearcoat=0.15)

    leg_h = rh - 0.014
    d.add_beveled_box("riser_top", (0.0, 0.0, rh - 0.007), (0.132, 0.182, 0.014), m_bam, bevel=0.0025)
    d.add_beveled_box("riser_leg_py", (0.0, 0.082, leg_h * 0.5), (0.126, 0.014, leg_h), m_bam, bevel=0.002)
    d.add_beveled_box("riser_leg_ny", (0.0, -0.082, leg_h * 0.5), (0.126, 0.014, leg_h), m_bam, bevel=0.002)
    d.add_beveled_box("dock_floor", (0.0, 0.0, rh + 0.006), (0.098, 0.156, 0.012), m_dock, bevel=0.002)
    d.add_beveled_box("dock_back", (0.027, 0.0, rh + 0.029), (0.020, 0.156, 0.034), m_dock, bevel=0.003)
    d.add_beveled_box("dock_front", (-0.027, 0.0, rh + 0.028), (0.020, 0.156, 0.032), m_dock, bevel=0.003)

    d.add_col_box("col_riser", (0.0, 0.0, rh * 0.5), (0.124, 0.174, rh))
    d.add_col_box("col_floor", (0.0, 0.0, rh + 0.006), (0.098, 0.156, 0.012))
    d.add_col_box("col_back", (0.027, 0.0, rh + 0.029), (0.020, 0.156, 0.034))
    d.add_col_box("col_front", (-0.027, 0.0, rh + 0.028), (0.020, 0.156, 0.032))
    dock_usd = d.export(f"omni_03_console_dock_v{vid}")

    c = MeshAsset("HandheldConsole", mass_kg=0.11)
    c.set_friction(1.20, 1.05, 0.02)
    m_scr2 = c.mat("switch_oled", (0.08, 0.10, 0.14), roughness=0.10, metallic=0.15, clearcoat=0.9)
    m_blue = c.mat("joycon_blue", (0.05, 0.66, 0.94), roughness=0.32, clearcoat=0.25)
    m_red = c.mat("joycon_red", (0.96, 0.24, 0.22), roughness=0.32, clearcoat=0.25)

    c.add_beveled_box("center_body", (0.0, 0.0, 0.0), (0.014, 0.088, 0.088), m_scr2, bevel=0.002)
    c.add_beveled_box("joy_left", (0.0, 0.056, 0.0), (0.014, 0.024, 0.088), m_blue, bevel=0.004)
    c.add_beveled_box("joy_right", (0.0, -0.056, 0.0), (0.014, 0.024, 0.088), m_red, bevel=0.004)
    c.add_col_box("col_center", (0.0, 0.0, 0.0), (0.014, 0.088, 0.088))
    c.add_col_box("col_jl", (0.0, 0.056, 0.0), (0.014, 0.024, 0.088))
    c.add_col_box("col_jr", (0.0, -0.056, 0.0), (0.014, 0.024, 0.088))
    con_usd = c.export("omni_03_handheld_console")
    _CONSOLE_DOCK_CACHE[vid] = (dock_usd, con_usd)
    return dock_usd, con_usd


def task_omni_03_elevated_console_dock() -> BenchTaskDef:
    def_dock_pos = (0.50, 0.09, 0.0)
    def_yaw_d = math.radians(15.0)
    def_con_start = (0.42, -0.11, 0.045)

    def entities_variant(variant_id: int = 1):
        dock_usd, con_usd = _make_console_dock_assets(variant_id)
        return {
            "dock": rigid_cfg("ConsoleDock", dock_usd, def_dock_pos, rot=yaw_quat(def_yaw_d), kinematic=True),
            "console": rigid_cfg("HandheldConsole", con_usd, def_con_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(DOCK_RISER_HEIGHTS)
        rh = DOCK_RISER_HEIGHTS[vid]
        dx = def_dock_pos[0] + float(rng.uniform(-0.022, 0.022))
        dy = def_dock_pos[1] + float(rng.uniform(-0.022, 0.022))
        dyaw = math.radians(float(rng.uniform(2.0, 26.0)))
        cx = def_con_start[0] + float(rng.uniform(-0.026, 0.026))
        cy = def_con_start[1] + float(rng.uniform(-0.024, 0.024))
        cyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "dock": pose7_from_xyzyaw(dx, dy, 0.0, dyaw),
                "console": pose7_from_xyzyaw(cx, cy, 0.045, cyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "riser_h_m": rh,
                "dock_xy": [round(dx, 5), round(dy, 5)],
                "dock_yaw_deg": round(math.degrees(dyaw), 3),
                "con_xy": [round(cx, 5), round(cy, 5)],
                "con_yaw_deg": round(math.degrees(cyaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(DOCK_RISER_HEIGHTS) if spec is not None else 1
        rh = DOCK_RISER_HEIGHTS[vid]
        if spec is not None and "dock_xy" in spec.params:
            dx, dy = float(spec.params["dock_xy"][0]), float(spec.params["dock_xy"][1])
            dyaw = math.radians(float(spec.params["dock_yaw_deg"]))
            cx, cy = float(spec.params["con_xy"][0]), float(spec.params["con_xy"][1])
            cyaw = math.radians(float(spec.params["con_yaw_deg"]))
        else:
            dx, dy, dyaw = def_dock_pos[0], def_dock_pos[1], def_yaw_d
            cx, cy, cyaw = def_con_start[0], def_con_start[1], 0.0
        return rh, (dx, dy, 0.0), dyaw, (cx, cy), cyaw

    def factory(ctx):
        rh, dock_pos, yaw_d, con_xy, yaw_c = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=math.pi * 0.5 + yaw_c, device=ctx.device)
        rot_dock = top_down_franka(yaw=math.pi * 0.5 + yaw_d, device=ctx.device)
        z_hi = max(0.27, rh + 0.205)
        z_above = rh + 0.180
        z_mouth = rh + 0.132
        z_glide = rh + 0.090

        ctx.con_xy_off = np.zeros(2, dtype=np.float64)

        def cal_console(c):
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            cp = obj_pos(c, "console")
            c.con_xy_off = np.clip(tp[:2] - cp[:2], -0.050, 0.050)

        wps = [
            FrankaWaypoint("hover_con", lambda c: obj_pos(c, "console") + np.array([0, 0, 0.14]), rot_pick, 0.038, ori_tol=0.07, dwell=4, max_steps=55, ori_weight=0.65),
            FrankaWaypoint("descend_con", lambda c: obj_pos(c, "console") + np.array([0, 0, 0.034]), rot_pick, 0.038, tol=0.010, ori_tol=0.10, max_steps=40, speed=0.012, ori_weight=0.55),
            FrankaWaypoint("grasp_con", lambda c: obj_pos(c, "console") + np.array([0, 0, 0.034]), rot_pick, 0.0040, dwell=14, max_steps=22, speed=0.007, ori_weight=0.55, on_enter=lambda c: c.emit(0.007, "grip_console")),
            FrankaWaypoint("lift_high", (con_xy[0], con_xy[1], z_hi), rot_dock, 0.0040, tol=0.016, ori_tol=0.08, max_steps=45, speed=0.013, ori_weight=0.65),
            FrankaWaypoint("above_dock_slot", lambda c: (dock_pos[0] + c.con_xy_off[0], dock_pos[1] + c.con_xy_off[1], z_above), rot_dock, 0.0040, tol=0.007, ori_tol=0.06, dwell=6, max_steps=50, speed=0.011, ori_weight=0.68, on_enter=cal_console),
            FrankaWaypoint("align_slot_mouth", lambda c: (dock_pos[0] + c.con_xy_off[0], dock_pos[1] + c.con_xy_off[1], z_mouth), rot_dock, 0.0040, tol=0.004, ori_tol=0.05, dwell=8, max_steps=38, speed=0.007, ori_weight=0.72),
            FrankaWaypoint(
                "glide_into_slot", lambda c: (dock_pos[0] + c.con_xy_off[0], dock_pos[1] + c.con_xy_off[1], z_glide), rot_dock, 0.0040, tol=0.006, dwell=12, max_steps=54, speed=0.004, ori_weight=0.72,
                on_step=lambda c, _k: setattr(c, "custom_activity", 0.55),
                on_exit=lambda c: c.emit(0.026, "usbc_dock_click"),
            ),
            FrankaWaypoint("release_con", lambda c: (dock_pos[0] + c.con_xy_off[0], dock_pos[1] + c.con_xy_off[1], z_glide), rot_dock, 0.040, dwell=10, max_steps=16, speed=0.006, ori_weight=0.60),
            FrankaWaypoint("retract", (dock_pos[0], dock_pos[1], z_hi + 0.02), rot_dock, 0.040, dwell=12, max_steps=35, speed=0.016),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        rh, dock_pos, _, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "console")
        up = quat_up_z(obj_quat_xyzw(ctx, "console"))
        xy = float(np.hypot(p[0] - dock_pos[0], p[1] - dock_pos[1]))
        ok = (xy < 0.038) and (p[2] > rh + 0.025) and (up > 0.85)
        return ok, {"riser_h_m": rh, "final_console_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="omni_03_elevated_console_dock",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Nintendo Switch Console into Elevated Bamboo Riser Deep-Slot Dock (3 Heights)",
        title_zh="Switch 掌机精准插入多高度楠竹增高架任意角度深槽底座并触底锁止",
        duration_s=10.5,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(DOCK_RISER_HEIGHTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="impact",
            prompt="A slim handheld gaming console slides smoothly into a matte-black deep-slot dock on a bamboo stand and clicks firmly onto the USB-C connector.",
            mass_kg=0.14,
            damping_scale=1.5,
        ),
        contact_pairs=[
            ("console_dock", ("HandheldConsole",), ("ConsoleDock",)),
            ("console_table", ("HandheldConsole",), ("Table",)),
        ],
        camera_eye=(1.20, -0.44, 0.60),
        camera_lookat=(0.50, 0.04, 0.14),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 25. omni_04_bimanual_air_shake_sort (ALOHA 2 + GelSight + 3D PC + Audio) — 50/50 Rattle vs Silent!
#     JD/Taobao SKU: 马口铁密封圆罐（120g 等重，v0 响罐 vs v1 静音罐）+ 得力绿/蓝桌面分拣筐
# ---------------------------------------------------------------------------
def _make_air_shake_sort_assets() -> tuple[str, str, str, str, str]:
    def _add_can_vis(asset: MeshAsset):
        m_alu = asset.mat("tin_alu", (0.82, 0.84, 0.88), roughness=0.18, metallic=0.92)
        m_lid = asset.mat("can_amber", (0.92, 0.56, 0.14), roughness=0.30, clearcoat=0.35)
        can_prof = [(0.0, 0.0), (0.021, 0.0), (0.0222, 0.003), (0.0222, 0.082), (0.021, 0.084), (0.0, 0.084)]
        asset.add_lathe("can_body", can_prof, m_alu, segments=64)
        asset.add_lathe("can_lid", [(0.021, 0.081), (0.0234, 0.082), (0.0234, 0.087), (0.022, 0.0885), (0.0, 0.0885)], m_lid, segments=64)

    t = MeshAsset("AirShakeTin", mass_kg=0.095)
    t.set_friction(1.85, 1.70, 0.01)
    _add_can_vis(t)
    t.add_col_hollow_wedges("can_col", 0.042, 0.022, 0.022, 0.084, wall=0.0035, segments=14, closed_bottom=True, bottom_thickness=0.006)
    t.add_col_cylinder("col_lid", (0.0, 0.0, 0.085), 0.023, 0.005)
    tin_rattle_usd = t.export("omni_04_air_shake_tin")

    ts = MeshAsset("AirShakeTin", mass_kg=0.115)
    ts.set_friction(1.85, 1.70, 0.01)
    _add_can_vis(ts)
    ts.add_col_cylinder("can_col", (0.0, 0.0, 0.042), 0.022, 0.084)
    ts.add_col_cylinder("col_lid", (0.0, 0.0, 0.085), 0.023, 0.005)
    tin_silent_usd = ts.export("omni_04_air_silent_tin")

    bd = MeshAsset("AirSteelBead", mass_kg=0.004)
    bd.set_friction(0.15, 0.12, 0.45)
    m_st = bd.mat("bead_steel", (0.88, 0.90, 0.94), roughness=0.12, metallic=0.96)
    bd.add_vis_sphere("bead_vis", (0.0, 0.0, 0.0), 0.0050, m_st)
    bd.add_col_cylinder("col_bead", (0.0, 0.0, 0.0), 0.0048, 0.0096)
    bead_usd = bd.export("omni_04_steel_bead")

    def make_bin(name: str, color: tuple[float, float, float]) -> str:
        bn = MeshAsset(name, kinematic=True)
        mb = bn.mat("deli_bin", color, roughness=0.40, clearcoat=0.18)
        for nm, c, sz in (
            ("floor", (0.0, 0.0, 0.004), (0.128, 0.128, 0.008)),
            ("w_px", (0.061, 0.0, 0.022), (0.006, 0.128, 0.036)),
            ("w_nx", (-0.061, 0.0, 0.022), (0.006, 0.128, 0.036)),
            ("w_py", (0.0, 0.061, 0.022), (0.128, 0.006, 0.036)),
            ("w_ny", (0.0, -0.061, 0.022), (0.128, 0.006, 0.036)),
        ):
            bn.add_beveled_box(nm, c, sz, mb, bevel=0.0018)
            bn.add_col_box(f"col_{nm}", c, sz)
        return bn.export(f"omni_04_{name.lower()}")

    return tin_rattle_usd, tin_silent_usd, bead_usd, make_bin("OmniGreenBin", (0.16, 0.66, 0.34)), make_bin("OmniBlueBin", (0.16, 0.40, 0.80))


def task_omni_04_bimanual_air_shake_sort() -> BenchTaskDef:
    tin_rattle_usd, tin_silent_usd, bead_usd, green_bin, blue_bin = _make_air_shake_sort_assets()
    def_tin_start = (0.44, 0.12, 0.002)
    def_green_pos = (0.525, -0.115, 0.0)
    def_blue_pos = (0.375, -0.115, 0.0)
    n_beads = 5

    def entities_variant(variant_id: int = 0):
        has_beads = (int(variant_id) % 2) == 0
        ents = {
            "green_bin": rigid_cfg("OmniGreenBin", green_bin, def_green_pos, kinematic=True),
            "blue_bin": rigid_cfg("OmniBlueBin", blue_bin, def_blue_pos, kinematic=True),
            "tin": rigid_cfg(
                "AirShakeTin", tin_rattle_usd if has_beads else tin_silent_usd, def_tin_start,
                linear_damping=0.45, angular_damping=0.80,
            ),
        }
        if has_beads:
            for i in range(n_beads):
                ang = 2.0 * math.pi * i / n_beads
                ents[f"bead_{i}"] = rigid_cfg(
                    f"AirSteelBead_{i}", bead_usd,
                    (def_tin_start[0] + 0.008 * math.cos(ang), def_tin_start[1] + 0.008 * math.sin(ang), 0.018 + 0.010 * (i % 2)),
                    linear_damping=0.03, angular_damping=0.03,
                )
        return ents

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % 2
        has_beads = (vid == 0)
        tx = def_tin_start[0] + float(rng.uniform(-0.022, 0.022))
        ty = def_tin_start[1] + float(rng.uniform(-0.018, 0.018))
        gx = def_green_pos[0] + float(rng.uniform(-0.014, 0.014))
        gy = def_green_pos[1] + float(rng.uniform(-0.014, 0.014))
        bx = def_blue_pos[0] + float(rng.uniform(-0.014, 0.014))
        by = def_blue_pos[1] + float(rng.uniform(-0.014, 0.014))
        mid_x = 0.44 + float(rng.uniform(-0.018, 0.018))
        mid_y = 0.02 + float(rng.uniform(-0.014, 0.014))
        mid_z = float(rng.uniform(0.195, 0.228))
        ep_poses = {
            "green_bin": pose7_from_xyzyaw(gx, gy, 0.0, 0.0),
            "blue_bin": pose7_from_xyzyaw(bx, by, 0.0, 0.0),
            "tin": pose7_from_xyzyaw(tx, ty, 0.002, 0.0),
        }
        if has_beads:
            for i in range(n_beads):
                ang = 2.0 * math.pi * i / n_beads
                ep_poses[f"bead_{i}"] = pose7_from_xyzyaw(
                    tx + 0.008 * math.cos(ang), ty + 0.008 * math.sin(ang), 0.018 + 0.010 * (i % 2), 0.0
                )
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses=ep_poses,
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "has_beads": has_beads,
                "target_bin": "green" if has_beads else "blue",
                "tin_xy": [round(tx, 5), round(ty, 5)],
                "green_xy": [round(gx, 5), round(gy, 5)],
                "blue_xy": [round(bx, 5), round(by, 5)],
                "handover_xyz": [round(mid_x, 5), round(mid_y, 5), round(mid_z, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % 2 if spec is not None else 0
        has_beads = (vid == 0)
        if spec is not None and "green_xy" in spec.params:
            gxy = (float(spec.params["green_xy"][0]), float(spec.params["green_xy"][1]))
            bxy = (float(spec.params["blue_xy"][0]), float(spec.params["blue_xy"][1]))
            mx, my, mz = [float(v) for v in spec.params["handover_xyz"]]
        else:
            gxy, bxy = (def_green_pos[0], def_green_pos[1]), (def_blue_pos[0], def_blue_pos[1])
            mx, my, mz = 0.44, 0.02, 0.210
        return has_beads, (gxy if has_beads else bxy), (mx, my, mz)

    def factory(ctx):
        has_beads, target_bin_xy, (mx, my, mz) = _spec_params(ctx)
        ctx.max_air_z = 0.0
        ctx.shook = False

        def rec_air(c, _k):
            z = float(obj_pos(c, "tin")[2])
            if z > c.max_air_z:
                c.max_air_z = z

        def on_shake(c, _k):
            rec_air(c, _k)
            c.shook = True
            if has_beads:
                c.custom_activity = 0.90
                c.custom_speed = 0.45
            else:
                c.custom_activity = 0.04
                c.custom_speed = 0.02

        rl_top = aloha_top_down("left", yaw=0.0, pitch=-0.25, device=ctx.device)
        rr_side = aloha_horizontal("right", yaw=0.0, device=ctx.device)
        rr_drop = aloha_horizontal("right", yaw=0.0, pitch=0.28, device=ctx.device)
        r_wait = (0.44, -0.16, 0.16)
        l_wait = (0.44, 0.20, 0.20)
        # Grip right at the tin COM (tin_z + 0.042 = mz - 0.028) & shake purely along jaw-normal +/-X (zero slip/pitch!)
        r_air_z = mz - 0.030
        grip_w = 0.0170  # Sweet spot on 44mm tin (r - 5mm): rock-solid shake hold with zero spring catapult!

        wps = [
            BimanualWaypoint("approach_tin", lambda c: obj_pos(c, "tin") + np.array([0, 0, 0.15]), rl_top, 0.038, r_wait, rr_side, 0.038, max_steps=42),
            BimanualWaypoint("descend_upper_tin", lambda c: obj_pos(c, "tin") + np.array([0, 0, 0.068]), rl_top, 0.038, r_wait, rr_side, 0.038, tol=0.010, max_steps=38, speed=0.013),
            BimanualWaypoint(
                "left_grasp_upper", lambda c: obj_pos(c, "tin") + np.array([0, 0, 0.068]), rl_top, grip_w,
                r_wait, rr_side, 0.038, dwell=12, max_steps=20, speed=0.008, on_enter=lambda c: c.emit(0.008, "grip_canister"),
            ),
            BimanualWaypoint("lift_to_midair_handover", (mx, my, mz), rl_top, grip_w, (mx, my - 0.11, r_air_z), rr_side, 0.038, tol=0.014, dwell=4, max_steps=50, speed=0.014, on_step=rec_air),
            BimanualWaypoint("right_receive_lower_body", (mx, my, mz), rl_top, grip_w, (mx, my, r_air_z), rr_side, 0.038, tol=0.010, dwell=4, max_steps=40, speed=0.011, on_step=rec_air),
            BimanualWaypoint(
                "dual_midair_transfer", (mx, my, mz), rl_top, grip_w, (mx, my, r_air_z), rr_side, grip_w,
                dwell=14, max_steps=24, speed=0.006, on_step=rec_air, on_enter=lambda c: c.emit(0.014, "midair_canister_clink"),
            ),
            BimanualWaypoint("left_release_retract", (mx, my, mz + 0.055), rl_top, 0.040, (mx, my, r_air_z), rr_side, grip_w, tol=0.018, dwell=8, max_steps=20, speed=0.012, on_step=rec_air),
            BimanualWaypoint("shake_1", l_wait, rl_top, 0.040, (mx + 0.036, my, r_air_z), rr_side, grip_w, tol=0.014, max_steps=18, speed=0.015, on_step=on_shake, on_enter=(lambda c: c.emit(0.020, "rattle_1")) if has_beads else None),
            BimanualWaypoint("shake_2", l_wait, rl_top, 0.040, (mx - 0.036, my, r_air_z), rr_side, grip_w, tol=0.014, max_steps=18, speed=0.015, on_step=on_shake, on_enter=(lambda c: c.emit(0.020, "rattle_2")) if has_beads else None),
            BimanualWaypoint("shake_3", l_wait, rl_top, 0.040, (mx + 0.036, my, r_air_z), rr_side, grip_w, tol=0.014, max_steps=18, speed=0.015, on_step=on_shake, on_enter=(lambda c: c.emit(0.020, "rattle_3")) if has_beads else None),
            BimanualWaypoint("shake_4", l_wait, rl_top, 0.040, (mx - 0.020, my, r_air_z), rr_side, grip_w, tol=0.014, max_steps=18, speed=0.015, on_step=on_shake, on_enter=(lambda c: c.emit(0.020, "rattle_4")) if has_beads else None),
            # Carry upright over target bin first, then pitch slightly downward only during vertical descent into bin!
            BimanualWaypoint("above_target_bin", l_wait, rl_top, 0.040, (target_bin_xy[0], target_bin_xy[1], 0.165), rr_side, grip_w, tol=0.014, dwell=4, max_steps=44, speed=0.012),
            BimanualWaypoint("lower_target_bin", l_wait, rl_top, 0.040, (target_bin_xy[0], target_bin_xy[1], 0.072), rr_drop, grip_w, tol=0.012, dwell=4, max_steps=40, speed=0.009, on_exit=lambda c: c.emit(0.018, "canister_in_bin")),
            BimanualWaypoint("release_bin", l_wait, rl_top, 0.040, (target_bin_xy[0], target_bin_xy[1], 0.072), rr_drop, 0.040, dwell=12, max_steps=18, speed=0.006),
            BimanualWaypoint("retract_done", l_wait, rl_top, 0.040, (target_bin_xy[0], target_bin_xy[1] - 0.06, 0.18), rr_drop, 0.040, dwell=12, max_steps=32, speed=0.014),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        has_beads, target_bin_xy, _ = _spec_params(ctx)
        p = obj_pos(ctx, "tin")
        xy = float(np.hypot(p[0] - target_bin_xy[0], p[1] - target_bin_xy[1]))
        ok = (ctx.max_air_z > 0.11) and ctx.shook and (xy < 0.055) and (p[2] < 0.050)
        return ok, {"has_beads": has_beads, "target_bin": "green" if has_beads else "blue", "final_tin_pos": p.round(4).tolist(), "max_air_z_m": round(ctx.max_air_z, 4), "bin_xy_err_m": round(xy, 4), "shook": ctx.shook}

    return BenchTaskDef(
        task_id="omni_04_bimanual_air_shake_sort",
        modality="omni",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Mid-Air 120 g Tinplate Canister Handover & 50/50 Rattle-vs-Silent Bin Sort",
        title_zh="双臂随机空中接力马口铁密封罐并听辨 50/50 响罐/静罐分拣入绿/蓝筐",
        duration_s=11.5,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=2,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="granular",
            prompt="Two robotic arms transfer an aluminum canister in mid-air, shake it to distinguish rattling beads from silence, and sort it into the matching bin.",
            mass_kg=0.12,
            shaker_preset=11,
        ),
        contact_pairs=[
            ("beads_tin", ("AirSteelBead_",), ("AirShakeTin",)),
            ("tin_bin", ("AirShakeTin",), ("OmniGreenBin", "OmniBlueBin", "Table")),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, 0.0, 0.12),
        camera_fov=50.0,
    )


# ---------------------------------------------------------------------------
# 26. omni_05_power_drill_screw (Franka + GelSight + 3D PC + 48 kHz Audio) — 3 Tilt Variants (6°/10°/14°) + Random Depth!
#     JD/Taobao SKU: 博世 Bosch GO 2 智能电动螺丝刀 + 6°/10°/14° 斜面松木块 + M4×25 木螺丝 + 极简桌面底座
# ---------------------------------------------------------------------------
SCREW_TILT_DEGS = (6.0, 10.0, 14.0)
SCREW_SURF_LOCAL = np.array([0.0, 0.0, 0.056], dtype=np.float64)
DRILL_BIT_TIP_Z = -0.108
_DRILL_CACHE: dict[int, tuple[str, str, str, str]] = {}


def _make_power_drill_screw_assets(variant_id: int = 1) -> tuple[str, str, str, str]:
    vid = int(variant_id) % len(SCREW_TILT_DEGS)
    if vid in _DRILL_CACHE:
        return _DRILL_CACHE[vid]
    tilt_deg = SCREW_TILT_DEGS[vid]
    tilt_rad = math.radians(tilt_deg)
    st = math.sin(tilt_rad)
    ct = math.cos(tilt_rad)

    def _tilted_to_block(lx: float, ly: float, ls: float) -> tuple[float, float, float]:
        return (
            float(SCREW_SURF_LOCAL[0] + lx * ct + ls * st),
            float(SCREW_SURF_LOCAL[1] + ly),
            float(SCREW_SURF_LOCAL[2] - lx * st + ls * ct),
        )

    wb = MeshAsset("WoodScrewBlock", kinematic=True)
    wb.set_friction(0.10, 0.08, 0.01)
    m_pine = wb.mat("pine_wood", (0.84, 0.68, 0.46), roughness=0.52, preset="birch", uv_scale=(1.6, 1.6))
    m_base = wb.mat("clamp_walnut", (0.28, 0.18, 0.11), roughness=0.48, preset="walnut")
    m_ring = wb.mat("pilot_bore_dark", (0.34, 0.24, 0.14), roughness=0.75)

    wb.add_beveled_box("bench_base", (0.0, 0.0, 0.010), (0.140, 0.136, 0.020), m_base, bevel=0.003)
    wb.add_col_box("col_bench_base", (0.0, 0.0, 0.010), (0.140, 0.136, 0.020))

    for nm, lx, ly, ls, sz in (
        ("slab_px", +0.034, 0.0, -0.021, (0.052, 0.120, 0.042)),
        ("slab_nx", -0.034, 0.0, -0.021, (0.052, 0.120, 0.042)),
        ("slab_py", 0.0, +0.034, -0.021, (0.016, 0.052, 0.042)),
        ("slab_ny", 0.0, -0.034, -0.021, (0.016, 0.052, 0.042)),
    ):
        pos = _tilted_to_block(lx, ly, ls)
        wb.add_beveled_box(nm, pos, sz, m_pine, bevel=0.002, euler_deg=(0.0, tilt_deg, 0.0))
        wb.add_col_box(f"col_{nm}", pos, sz, euler_deg=(0.0, tilt_deg, 0.0))

    fl_pos = _tilted_to_block(0.0, 0.0, -0.044)
    wb.add_beveled_box("bore_floor", fl_pos, (0.044, 0.044, 0.008), m_ring, bevel=0.001, euler_deg=(0.0, tilt_deg, 0.0))
    wb.add_col_box("col_bore_floor", fl_pos, (0.044, 0.044, 0.008), euler_deg=(0.0, tilt_deg, 0.0))
    wb.add_lathe(
        "pilot_collar",
        [(0.0082, -0.001), (0.0135, -0.001), (0.0135, 0.0008), (0.0082, 0.0008)],
        m_ring, center=tuple(SCREW_SURF_LOCAL), segments=32, euler_deg=(0.0, tilt_deg, 0.0),
    )
    block_usd = wb.export(f"omni_05_wood_block_v{vid}")

    sc = MeshAsset("SteelScrew", mass_kg=0.018)
    sc.set_friction(0.12, 0.10, 0.01)
    m_ss = sc.mat("screw_stainless", (0.86, 0.89, 0.93), roughness=0.14, metallic=0.96)
    m_slot = sc.mat("phillips_cross", (0.14, 0.15, 0.18), roughness=0.45, metallic=0.75)
    screw_prof = [
        (0.0, -0.036), (0.0045, -0.033), (0.0065, -0.028),
        (0.0065, -0.002), (0.0118, 0.0065), (0.0118, 0.0090), (0.0098, 0.0102), (0.0, 0.0104),
    ]
    sc.add_lathe("screw_mesh", screw_prof, m_ss, segments=40)
    sc.add_beveled_box("cross_x", (0.0, 0.0, 0.0105), (0.013, 0.0028, 0.0012), m_slot, bevel=0.0003)
    sc.add_beveled_box("cross_y", (0.0, 0.0, 0.0105), (0.0028, 0.013, 0.0012), m_slot, bevel=0.0003)
    sc.add_col_cylinder("col_shank", (0.0, 0.0, -0.018), 0.0065, 0.036)
    sc.add_col_cylinder("col_head", (0.0, 0.0, 0.005), 0.0115, 0.010)
    screw_usd = sc.export("omni_05_steel_screw")

    dr = MeshAsset("BoschGo2", mass_kg=0.090)
    dr.set_friction(1.60, 1.45, 0.02)
    m_blue = dr.mat("bosch_blue", (0.04, 0.24, 0.52), roughness=0.34, clearcoat=0.25)
    m_rub = dr.mat("bosch_rubber", (0.10, 0.11, 0.13), roughness=0.72)
    m_red = dr.mat("bosch_red", (0.86, 0.12, 0.14), roughness=0.32, clearcoat=0.30)
    m_chk = dr.mat("bosch_chuck", (0.82, 0.85, 0.90), roughness=0.18, metallic=0.94)
    m_bit = dr.mat("ph2_steel", (0.64, 0.67, 0.72), roughness=0.22, metallic=0.95)

    body_prof = [
        (0.0, -0.056), (0.0145, -0.056), (0.0160, -0.048), (0.0162, 0.016),
        (0.0198, 0.018), (0.0200, 0.025), (0.0175, 0.028), (0.0, 0.0285),
    ]
    dr.add_lathe("bosch_body", body_prof, m_blue, segments=48)
    dr.add_lathe("grip_rubber_band", [(0.0164, -0.038), (0.0168, -0.036), (0.0168, 0.008), (0.0164, 0.010)], m_rub, segments=48)
    dr.add_beveled_box("red_switch", (0.0165, 0.0, -0.014), (0.0035, 0.009, 0.018), m_red, bevel=0.0008)
    dr.add_lathe("torque_ring", [(0.0155, -0.062), (0.0165, -0.060), (0.0165, -0.050), (0.0155, -0.048)], m_rub, segments=24)
    dr.add_lathe("hex_chuck", [(0.008, -0.078), (0.0115, -0.075), (0.0115, -0.060), (0.014, -0.058)], m_chk, segments=32)
    dr.add_lathe("ph2_bit", [(0.0, -0.108), (0.0045, -0.107), (0.0048, -0.076)], m_bit, segments=6)
    dr.add_lathe("magnetic_sleeve", [(0.005, -0.106), (0.0082, -0.106), (0.0082, -0.098), (0.005, -0.096)], m_chk, segments=32)

    dr.add_col_cylinder("col_grip", (0.0, 0.0, -0.018), 0.0155, 0.074)
    dr.add_col_cylinder("col_flange", (0.0, 0.0, 0.023), 0.0200, 0.010)
    dr.add_col_cylinder("col_chuck", (0.0, 0.0, -0.068), 0.0110, 0.022)
    dr.add_col_cylinder("col_bit", (0.0, 0.0, -0.093), 0.0075, 0.030)
    drill_usd = dr.export("omni_05_bosch_go2")

    # Minimalist matte-black desktop screwdriver cup (no decorative blue trim strip)
    st_b = MeshAsset("DrillStand", kinematic=True)
    st_b.set_friction(0.15, 0.12, 0.01)
    m_st = st_b.mat("stand_matte", (0.14, 0.15, 0.18), roughness=0.45)
    st_b.add_beveled_box("base_plate", (0.0, 0.0, 0.007), (0.080, 0.080, 0.014), m_st, bevel=0.003)
    st_b.add_lathe("cup_outer", [(0.022, 0.014), (0.028, 0.014), (0.028, 0.072), (0.024, 0.074), (0.022, 0.072)], m_st, segments=48)
    st_b.add_col_box("col_base", (0.0, 0.0, 0.007), (0.080, 0.080, 0.014))
    st_b.add_col_hollow_wedges("col_cup", 0.044, 0.024, 0.024, 0.060, wall=0.004, segments=14, closed_bottom=False)
    stand_usd = st_b.export("omni_05_drill_stand")

    _DRILL_CACHE[vid] = (block_usd, screw_usd, drill_usd, stand_usd)
    return block_usd, screw_usd, drill_usd, stand_usd


def task_omni_05_power_drill_screw() -> BenchTaskDef:
    def_block_pos = (0.50, 0.09, 0.0)
    def_stand_pos = (0.42, -0.14, 0.0)
    def_drill_z = 0.126
    def_s_start = 0.024

    def _axis_world(tilt_rad: float, byaw: float) -> np.ndarray:
        return np.array(
            [math.cos(byaw) * math.sin(tilt_rad), math.sin(byaw) * math.sin(tilt_rad), math.cos(tilt_rad)],
            dtype=np.float64,
        )

    def entities_variant(variant_id: int = 1):
        vid = int(variant_id) % len(SCREW_TILT_DEGS)
        tilt_rad = math.radians(SCREW_TILT_DEGS[vid])
        block_usd, screw_usd, drill_usd, stand_usd = _make_power_drill_screw_assets(vid)
        surf_w = np.array(def_block_pos, dtype=np.float64) + SCREW_SURF_LOCAL
        screw_start = surf_w + def_s_start * _axis_world(tilt_rad, 0.0)
        screw_cfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/SteelScrew",
            spawn=UsdFileCfg(
                usd_path=screw_usd,
                rigid_props=RigidBodyPropertiesCfg(
                    kinematic_enabled=False,
                    disable_gravity=True,
                    linear_damping=14.0,
                    angular_damping=10.0,
                ),
                physics_material=contact_material(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(float(v) for v in screw_start),
                rot=euler_quat(ry=tilt_rad),
            ),
        )
        return {
            "block": rigid_cfg("WoodScrewBlock", block_usd, def_block_pos, kinematic=True),
            "stand": rigid_cfg("DrillStand", stand_usd, def_stand_pos, kinematic=True),
            "screw": screw_cfg,
            "drill": rigid_cfg("BoschGo2", drill_usd, (def_stand_pos[0], def_stand_pos[1], def_drill_z)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(SCREW_TILT_DEGS)
        tilt_deg = SCREW_TILT_DEGS[vid]
        tilt_rad = math.radians(tilt_deg)
        bx = def_block_pos[0] + float(rng.uniform(-0.022, 0.022))
        by = def_block_pos[1] + float(rng.uniform(-0.022, 0.022))
        byaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        stx = def_stand_pos[0] + float(rng.uniform(-0.022, 0.022))
        sty = def_stand_pos[1] + float(rng.uniform(-0.022, 0.022))
        s_start = float(rng.uniform(0.019, 0.027))
        surf_w = np.array([bx, by, 0.0], dtype=np.float64) + SCREW_SURF_LOCAL
        ax_w = _axis_world(tilt_rad, byaw)
        sc_p = surf_w + s_start * ax_w
        sc_q = euler_quat(ry=tilt_rad, rz=byaw)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "block": pose7_from_xyzyaw(bx, by, 0.0, byaw),
                "stand": pose7_from_xyzyaw(stx, sty, 0.0, 0.0),
                "screw": pose7_from_pos_quat(sc_p, sc_q),
                "drill": pose7_from_xyzyaw(stx, sty, def_drill_z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "tilt_deg": tilt_deg,
                "block_xy": [round(bx, 5), round(by, 5)],
                "block_yaw_deg": round(math.degrees(byaw), 3),
                "stand_xy": [round(stx, 5), round(sty, 5)],
                "s_start_m": round(s_start, 5),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(SCREW_TILT_DEGS) if spec is not None else 1
        tilt_deg = SCREW_TILT_DEGS[vid]
        tilt_rad = math.radians(tilt_deg)
        if spec is not None and "block_xy" in spec.params:
            bx, by = float(spec.params["block_xy"][0]), float(spec.params["block_xy"][1])
            byaw = math.radians(float(spec.params["block_yaw_deg"]))
            stx, sty = float(spec.params["stand_xy"][0]), float(spec.params["stand_xy"][1])
            s_start = float(spec.params.get("s_start_m", def_s_start))
        else:
            bx, by, byaw = def_block_pos[0], def_block_pos[1], 0.0
            stx, sty, s_start = def_stand_pos[0], def_stand_pos[1], def_s_start
        surf_w = np.array([bx, by, 0.0], dtype=np.float64) + SCREW_SURF_LOCAL
        ax_w = _axis_world(tilt_rad, byaw)
        return tilt_deg, tilt_rad, byaw, surf_w, ax_w, (stx, sty), s_start

    def factory(ctx):
        _, tilt_rad, byaw, surf_w, ax_w, stand_xy, s_start = _spec_params(ctx)
        ctx.clutch_clicked = False
        rot_pick = top_down_franka(yaw=0.0, device=ctx.device)
        # Exact 6-DoF coaxial alignment along tilted+yawed screw axis, with pure axial spin around tool +Z!
        rot_align = rot_euler(0.0, 0.0, byaw, device=ctx.device) @ top_down_franka(yaw=0.0, pitch=tilt_rad, device=ctx.device)
        rot_drive1 = rot_align @ rot_euler(0.0, 0.0, math.radians(-55.0), device=ctx.device)
        rot_drive2 = rot_align @ rot_euler(0.0, 0.0, math.radians(-115.0), device=ctx.device)

        L_bit = abs(DRILL_BIT_TIP_Z)

        def coaxial_pt(s_tip: float) -> np.ndarray:
            return surf_w + (s_tip + L_bit) * ax_w

        def on_drive(c, _k):
            c.custom_activity = 0.85
            c.custom_speed = 0.22

        def on_clutch(c, k):
            c.custom_activity = 0.72
            if k in (2, 7, 12):
                c.clutch_clicked = True
                c.emit(0.024, f"clutch_ratchet_{k}")

        wps = [
            FrankaWaypoint("hover_drill", lambda c: obj_pos(c, "drill") + np.array([0, 0, 0.11]), rot_pick, 0.040, max_steps=40, symmetric_jaws=False),
            FrankaWaypoint("descend_drill", lambda c: obj_pos(c, "drill") + np.array([0, 0, 0.002]), rot_pick, 0.040, tol=0.009, max_steps=38, speed=0.011, symmetric_jaws=False),
            FrankaWaypoint(
                "grasp_bosch_go2", lambda c: obj_pos(c, "drill") + np.array([0, 0, 0.002]), rot_pick, 0.0120,
                dwell=14, max_steps=22, speed=0.006, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.007, "grip_screwdriver"),
            ),
            FrankaWaypoint("lift_clear_stand", (stand_xy[0], stand_xy[1], 0.255), rot_pick, 0.0120, tol=0.015, max_steps=38, speed=0.013, symmetric_jaws=False),
            FrankaWaypoint(
                "tilt_coaxial_above_screw", coaxial_pt(s_start + 0.052), rot_align, 0.0120,
                tol=0.010, ori_tol=0.06, dwell=6, max_steps=52, speed=0.012, ori_weight=0.72, symmetric_jaws=False,
            ),
            FrankaWaypoint(
                "engage_phillips_head", coaxial_pt(s_start + 0.008), rot_align, 0.0120,
                tol=0.008, ori_tol=0.06, dwell=4, max_steps=38, speed=0.008, ori_weight=0.72, symmetric_jaws=False,
                on_exit=lambda c: c.emit(0.012, "bit_engage_clink"),
            ),
            FrankaWaypoint(
                "drive_screw_stage1", coaxial_pt(max(0.012, s_start * 0.65)), rot_drive1, 0.0120,
                tol=0.008, ori_tol=0.10, dwell=4, max_steps=46, speed=0.006, ori_weight=0.75, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.016, "motor_wood_bite"), on_step=on_drive,
            ),
            FrankaWaypoint(
                "drive_screw_flush", coaxial_pt(0.006), rot_drive2, 0.0120,
                tol=0.008, ori_tol=0.10, dwell=6, max_steps=54, speed=0.005, ori_weight=0.75, symmetric_jaws=False,
                on_step=on_drive,
            ),
            FrankaWaypoint(
                "torque_clutch_ratchet_stop", coaxial_pt(0.005), rot_drive2, 0.0120,
                tol=0.010, dwell=16, max_steps=20, speed=0.004, ori_weight=0.75, symmetric_jaws=False,
                on_step=on_clutch,
            ),
            FrankaWaypoint(
                "retract_coaxial", coaxial_pt(0.095), rot_drive2, 0.0120,
                tol=0.014, dwell=12, max_steps=38, speed=0.014, ori_weight=0.65, symmetric_jaws=False,
            ),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        tilt_deg, _, _, surf_w, ax_w, _, s_start = _spec_params(ctx)
        ps = obj_pos(ctx, "screw")
        rel = ps - surf_w
        s_final = float(np.dot(rel, ax_w))
        rad_err = float(np.linalg.norm(rel - s_final * ax_w))
        driven_m = s_start - s_final
        ok = (driven_m >= 0.010) and (s_final < 0.014) and (rad_err < 0.018) and ctx.clutch_clicked
        return ok, {
            "tilt_deg": tilt_deg,
            "s_start_mm": round(s_start * 1000.0, 2),
            "s_final_mm": round(s_final * 1000.0, 2),
            "driven_depth_mm": round(driven_m * 1000.0, 2),
            "radial_err_mm": round(rad_err * 1000.0, 2),
            "clutch_clicked": ctx.clutch_clicked,
        }

    return BenchTaskDef(
        task_id="omni_05_power_drill_screw",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Bosch GO 2 Electric Screwdriver Driving M4 Screw Flush into Tilted Pine Block (3 Angles)",
        title_zh="博世 GO 2 电动螺丝刀 6°/10°/14° 斜面同轴钻入木螺丝并听离合器咔哒声停机",
        duration_s=11.0,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(SCREW_TILT_DEGS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="scrape",
            prompt="An electric cordless screwdriver engages a steel Phillips screw head on a tilted pine wood block with a metallic clink, whirs steadily while driving the screw flush into wood, and ends with three crisp mechanical torque-clutch ratchet clicks.",
            mass_kg=0.14,
            damping_scale=1.4,
            texture_cutoff_hz=11500.0,
        ),
        contact_pairs=[
            ("drill_screw", ("BoschGo2",), ("SteelScrew",)),
            ("screw_wood", ("SteelScrew",), ("WoodScrewBlock",)),
            ("drill_stand", ("BoschGo2",), ("DrillStand", "Table")),
        ],
        camera_eye=(1.16, -0.36, 0.56),
        camera_lookat=(0.48, 0.02, 0.13),
        camera_fov=46.0,
    )


def get_tasks() -> list[BenchTaskDef]:
    from sensetwin.envs.sim2real_bench.task_chip_fragile import task_omni_06_fragile_chip
    return [
        task_omni_01_scarlett_xlr(),
        task_omni_02_bimanual_clear_pour(),
        task_omni_03_elevated_console_dock(),
        task_omni_04_bimanual_air_shake_sort(),
        task_omni_05_power_drill_screw(),
        task_omni_06_fragile_chip(),
    ]

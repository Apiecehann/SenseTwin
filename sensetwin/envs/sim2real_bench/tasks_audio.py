"""7 High-Poly Audio (48 kHz) Sim2Real Tasks — Minimalist Anti-Cheat Sim2Real v4 (5 Franka + 2 ALOHA 2)."""
from __future__ import annotations

import math
import numpy as np

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset
from sensetwin.envs.sim2real_bench.randomization import (
    EpisodeSpec,
    pose7_from_xyzyaw,
    rot2d_xy,
    sample_arm_joint_noise,
    transform_local_pt,
)
from sensetwin.envs.sim2real_bench.servos import aloha_top_down, top_down_franka
from sensetwin.envs.sim2real_bench.task_kit import (
    BimanualWaypoint,
    BimanualWaypointController,
    FrankaWaypoint,
    FrankaWaypointController,
    obj_pos,
    obj_quat_xyzw,
    quat_yaw,
    rigid_cfg,
)


# ---------------------------------------------------------------------------
# 15. aud_01_blind_pouring (Franka+Robotiq) — Gooseneck Pour-Over Kettle & Opaque Mug (Hidden Pre-Fill!)
#     JD/Taobao SKU: 哑光黑细口手冲壶（弧形天鹅颈壶嘴+胡桃木柄）+ 不透明釉面陶瓷马克杯（隐藏初始水位 0/25/50%）
# ---------------------------------------------------------------------------
def _make_blind_pouring_assets() -> tuple[str, str, str]:
    m = MeshAsset("OpaqueMug", kinematic=True)
    m_cer = m.mat("ceramic_teal", (0.10, 0.38, 0.42), roughness=0.18, clearcoat=0.55, clearcoat_roughness=0.08)
    m_in = m.mat("ceramic_cream", (0.94, 0.92, 0.86), roughness=0.18, clearcoat=0.40)

    mug_prof = [
        (0.0, 0.0), (0.042, 0.0), (0.046, 0.006), (0.052, 0.105),
        (0.0535, 0.1075), (0.050, 0.109), (0.0465, 0.107), (0.045, 0.104),
    ]
    m.add_lathe("mug_outer", mug_prof, m_cer, segments=64)
    m.add_lathe("mug_inner", [(0.045, 0.104), (0.039, 0.020), (0.0, 0.020)], m_in, segments=64)
    h_pts = [
        (0.0, 0.049, 0.084), (0.0, 0.070, 0.082), (0.0, 0.077, 0.068),
        (0.0, 0.076, 0.046), (0.0, 0.068, 0.032), (0.0, 0.047, 0.030),
    ]
    m.add_tube_sweep("mug_handle", h_pts, 0.0052, m_cer, segments=20, cap_ends=True)
    m.add_col_hollow_wedges("mug_col", 0.056, 0.044, 0.052, 0.104, wall=0.006, segments=18, closed_bottom=False)
    m.add_col_cylinder("col_base", (0.0, 0.0, 0.010), 0.047, 0.020)
    mug_usd = m.export("aud_01_opaque_mug")

    k = MeshAsset("PourKettle", mass_kg=0.075)
    k.set_friction(1.25, 1.10, 0.02)
    m_blk = k.mat("kettle_matte_black", (0.11, 0.12, 0.14), roughness=0.34, metallic=0.45, clearcoat=0.15)
    m_wood = k.mat("kettle_walnut", (0.46, 0.28, 0.15), roughness=0.40, clearcoat=0.22, preset="walnut")
    m_steel = k.mat("kettle_rim", (0.82, 0.85, 0.88), roughness=0.18, metallic=0.92)

    kettle_prof = [
        (0.0, 0.0), (0.034, 0.0), (0.0365, 0.005), (0.036, 0.088),
        (0.037, 0.090), (0.032, 0.090), (0.030, 0.087), (0.0285, 0.012), (0.0, 0.012),
    ]
    k.add_lathe("kettle_body", kettle_prof, m_blk, segments=64)
    k.add_lathe("kettle_rim_ring", [(0.0345, 0.0885), (0.0372, 0.0885), (0.0372, 0.0905), (0.0345, 0.0905)], m_steel, segments=64)
    # Authentic curved S-neck gooseneck spout visual + open top pour lip so rigid water beads pour smoothly!
    neck_pts = [
        (0.0, 0.034, 0.026), (0.0, 0.048, 0.036), (0.0, 0.052, 0.056),
        (0.0, 0.054, 0.076), (0.0, 0.064, 0.089),
    ]
    neck_rs = [0.0068, 0.0058, 0.0052, 0.0046, 0.0038]
    k.add_tube_sweep("gooseneck_spout", neck_pts, neck_rs, m_blk, segments=20, cap_ends=True)
    # Clean walnut handle with top/bottom flanges for reliable Robotiq grasp
    k.add_beveled_box("h_top", (0.0, -0.046, 0.074), (0.034, 0.034, 0.009), m_blk, bevel=0.002)
    k.add_beveled_box("h_bot", (0.0, -0.046, 0.020), (0.034, 0.034, 0.009), m_blk, bevel=0.002)
    k.add_beveled_box("handle", (0.0, -0.052, 0.047), (0.018, 0.020, 0.050), m_wood, bevel=0.0035)

    k.add_col_hollow_wedges("kettle_col", 0.045, 0.034, 0.036, 0.088, wall=0.006, segments=16, closed_bottom=False)
    k.add_col_cylinder("col_bottom", (0.0, 0.0, 0.006), 0.037, 0.012)
    k.add_col_box("col_sp_f", (0.0, 0.044, 0.088), (0.030, 0.026, 0.004), euler_deg=(-14, 0, 0))
    k.add_col_box("col_sp_l", (0.016, 0.044, 0.095), (0.004, 0.026, 0.016), euler_deg=(-14, 0, 0))
    k.add_col_box("col_sp_r", (-0.016, 0.044, 0.095), (0.004, 0.026, 0.016), euler_deg=(-14, 0, 0))
    k.add_col_box("col_ht", (0.0, -0.046, 0.074), (0.034, 0.034, 0.009))
    k.add_col_box("col_hb", (0.0, -0.046, 0.020), (0.034, 0.034, 0.009))
    k.add_col_box("col_hd", (0.0, -0.052, 0.047), (0.018, 0.020, 0.050))
    kettle_usd = k.export("aud_01_pour_kettle")

    d = MeshAsset("WaterDrop", mass_kg=0.005)
    d.set_friction(0.05, 0.04, 0.01)
    m_w = d.mat("water_drop", (0.28, 0.78, 0.99), roughness=0.03, opacity=0.72, clearcoat=1.0, ior=1.33)
    d.add_vis_sphere("drop_vis", (0.0, 0.0, 0.0), 0.0082, m_w)
    d.add_col_cylinder("col_drop", (0.0, 0.0, 0.0), 0.0076, 0.0152)
    drop_usd = d.export("aud_01_water_drop")
    return mug_usd, kettle_usd, drop_usd


def task_aud_01_blind_pouring() -> BenchTaskDef:
    mug_usd, kettle_usd, drop_usd = _make_blind_pouring_assets()
    def_mug_pos = (0.48, 0.10, 0.0)
    def_kettle_start = (0.48, -0.10, 0.002)
    n_drops = 14

    def _drop_slot_in_container(cx: float, cy: float, local_idx: int, z0: float = 0.028) -> tuple[float, float, float]:
        layer = local_idx // 4
        slot = local_idx % 4
        ang = slot * math.pi * 0.5 + layer * 0.4
        r = 0.013
        return (cx + r * math.cos(ang), cy + r * math.sin(ang), z0 + layer * 0.0175)

    def entities():
        ents = {
            "mug": rigid_cfg("OpaqueMug", mug_usd, def_mug_pos, kinematic=True),
            "kettle": rigid_cfg("PourKettle", kettle_usd, def_kettle_start),
        }
        for i in range(n_drops):
            ents[f"drop_{i}"] = rigid_cfg(
                f"WaterDrop_{i}", drop_usd, _drop_slot_in_container(def_kettle_start[0], def_kettle_start[1], i),
                linear_damping=0.08, angular_damping=0.08,
            )
        return ents

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        mx = def_mug_pos[0] + float(rng.uniform(-0.022, 0.022))
        my = def_mug_pos[1] + float(rng.uniform(-0.020, 0.022))
        kx = def_kettle_start[0] + float(rng.uniform(-0.022, 0.022))
        ky = def_kettle_start[1] + float(rng.uniform(-0.020, 0.020))
        # Hidden initial pre-fill inside the opaque mug (invisible to vision -> forces rising cavity pitch audio cutoff!)
        pre_fill_drops = int(rng.choice([0, 2, 4]))
        ep_poses = {
            "mug": pose7_from_xyzyaw(mx, my, 0.0, 0.0),
            "kettle": pose7_from_xyzyaw(kx, ky, 0.002, 0.0),
        }
        for i in range(n_drops):
            if i < pre_fill_drops:
                px, py, pz = _drop_slot_in_container(mx, my, i, z0=0.032)
            else:
                px, py, pz = _drop_slot_in_container(kx, ky, i - pre_fill_drops, z0=0.028)
            ep_poses[f"drop_{i}"] = pose7_from_xyzyaw(px, py, pz, 0.0)
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses=ep_poses,
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "mug_xy": [round(mx, 5), round(my, 5)],
                "kettle_xy": [round(kx, 5), round(ky, 5)],
                "pre_fill_drops": pre_fill_drops,
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "mug_xy" in spec.params:
            mx, my = float(spec.params["mug_xy"][0]), float(spec.params["mug_xy"][1])
            kx, ky = float(spec.params["kettle_xy"][0]), float(spec.params["kettle_xy"][1])
            pre = int(spec.params.get("pre_fill_drops", 0))
        else:
            mx, my = def_mug_pos[0], def_mug_pos[1]
            kx, ky = def_kettle_start[0], def_kettle_start[1]
            pre = 0
        return (mx, my, 0.0), (kx, ky), pre

    def factory(ctx):
        mug_pos, kettle_xy, pre_drops = _spec_params(ctx)
        rot_hold = top_down_franka(yaw=math.pi * 0.5, device=ctx.device)
        rot_pour0 = top_down_franka(yaw=math.pi * 0.5, roll=math.radians(-48.0), device=ctx.device)
        rot_pour1 = top_down_franka(yaw=math.pi * 0.5, roll=math.radians(-88.0), device=ctx.device)
        rot_pour2 = top_down_franka(yaw=math.pi * 0.5, roll=math.radians(-124.0), device=ctx.device)
        pour_dwell = max(24, 48 - pre_drops * 5)

        def measure_fill(c, _k):
            cnt = 0
            for i in range(n_drops):
                p = obj_pos(c, f"drop_{i}")
                if np.hypot(p[0] - mug_pos[0], p[1] - mug_pos[1]) < 0.052 and p[2] < 0.120:
                    cnt += 1
            frac = min(0.86, cnt / 9.0)
            c.fill_fraction = max(c.fill_fraction, frac)
            c.custom_activity = 0.85
            c.custom_speed = 0.25

        # Keep symmetric_jaws=False throughout and stage roll through -48 -> -88 -> -124 deg so Franka never whips the kettle!
        wps = [
            FrankaWaypoint("hover_handle", lambda c: obj_pos(c, "kettle") + np.array([0, -0.052, 0.15]), rot_hold, 0.038, ori_tol=0.07, dwell=4, max_steps=60, ori_weight=0.65, symmetric_jaws=False),
            FrankaWaypoint("descend_handle", lambda c: obj_pos(c, "kettle") + np.array([0, -0.052, 0.047]), rot_hold, 0.038, tol=0.010, ori_tol=0.09, max_steps=42, speed=0.011, ori_weight=0.55, symmetric_jaws=False),
            FrankaWaypoint(
                "grasp_handle", lambda c: obj_pos(c, "kettle") + np.array([0, -0.052, 0.047]), rot_hold, 0.0052,
                dwell=14, max_steps=22, speed=0.006, ori_weight=0.55, symmetric_jaws=False, on_enter=lambda c: c.emit(0.008, "grip_kettle"),
            ),
            FrankaWaypoint("lift_kettle", (kettle_xy[0], kettle_xy[1] - 0.052, 0.255), rot_hold, 0.0052, tol=0.015, max_steps=46, speed=0.011, ori_weight=0.55, symmetric_jaws=False),
            FrankaWaypoint("align_over_mug", (mug_pos[0], mug_pos[1] - 0.075, 0.250), rot_hold, 0.0052, tol=0.013, dwell=4, max_steps=46, speed=0.011, ori_weight=0.55, symmetric_jaws=False),
            FrankaWaypoint(
                "tilt_pour_pre", (mug_pos[0], mug_pos[1] - 0.064, 0.246), rot_pour0, 0.0052, tol=0.018, ori_tol=0.14, dwell=4, max_steps=34, speed=0.009,
                ori_weight=0.65, symmetric_jaws=False,
            ),
            FrankaWaypoint(
                "tilt_pour_start", (mug_pos[0], mug_pos[1] - 0.052, 0.242), rot_pour1, 0.0052, tol=0.018, ori_tol=0.14, dwell=10, max_steps=40, speed=0.009,
                ori_weight=0.65, symmetric_jaws=False, on_step=measure_fill, on_enter=lambda c: c.emit(0.012, "pour_stream_start"),
            ),
            FrankaWaypoint(
                "tilt_pour_deep", (mug_pos[0], mug_pos[1] - 0.038, 0.230), rot_pour2, 0.0052, tol=0.020, ori_tol=0.14, dwell=pour_dwell, max_steps=86, speed=0.008,
                ori_weight=0.65, symmetric_jaws=False, on_step=measure_fill,
            ),
            FrankaWaypoint(
                "untilt_mid", (mug_pos[0], mug_pos[1] - 0.09, 0.255), rot_pour0, 0.0052, tol=0.018, ori_tol=0.16, dwell=4, max_steps=30, speed=0.012,
                ori_weight=0.60, symmetric_jaws=False, on_enter=lambda c: c.emit(0.006, "pour_stop_cutoff"),
            ),
            FrankaWaypoint(
                "stop_at_85pct_upright", (mug_pos[0], mug_pos[1] - 0.13, 0.265), rot_hold, 0.0052, tol=0.018, dwell=8, max_steps=36, speed=0.014,
                ori_weight=0.55, symmetric_jaws=False,
            ),
            FrankaWaypoint("set_kettle_down", (kettle_xy[0], kettle_xy[1] - 0.052, 0.072), rot_hold, 0.0052, tol=0.015, dwell=8, max_steps=45, speed=0.014, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        mug_pos, _, pre_drops = _spec_params(ctx)
        in_mug = 0
        for i in range(n_drops):
            p = obj_pos(ctx, f"drop_{i}")
            if np.hypot(p[0] - mug_pos[0], p[1] - mug_pos[1]) < 0.052 and 0.010 < p[2] < 0.120:
                in_mug += 1
        newly_poured = in_mug - pre_drops
        ok = (in_mug >= 6) and (newly_poured >= 3)
        return ok, {"pre_fill_drops": pre_drops, "drops_in_mug": in_mug, "newly_poured": newly_poured, "fill_fraction": round(ctx.fill_fraction, 3)}

    return BenchTaskDef(
        task_id="aud_01_blind_pouring",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Blind Liquid Pouring into Opaque Ceramic Mug (Hidden Pre-Fill, Stop at 85%)",
        title_zh="盲倒水入隐藏初始水位的不透明陶瓷杯并听声 85% 停手",
        duration_s=14.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="fluid",
            prompt="Water pours steadily from a matte-black gooseneck pour-over kettle into an opaque ceramic mug with rising hollow pitch before stopping cleanly.",
            mass_kg=0.22,
            cavity_pitch_hz=(380.0, 1250.0),
        ),
        contact_pairs=[
            ("drops_mug", ("WaterDrop_",), ("OpaqueMug",)),
            ("kettle_table", ("PourKettle",), ("Table",)),
        ],
        camera_eye=(1.18, -0.44, 0.58),
        camera_lookat=(0.48, 0.02, 0.14),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 16. aud_02_weight_matched_shake (Franka+Robotiq) — 50/50 Rattling vs Silent Identical Tinplate Canisters!
#     JD/Taobao SKU: 马口铁密封茶叶小圆罐 ×2（120g 等重，50/50 随机响罐 vs 静音棉罐）+ 得力绿/蓝桌面分拣筐
# ---------------------------------------------------------------------------
def _make_shake_tin_assets() -> tuple[str, str, str, tuple[str, str]]:
    def _add_tin_visual(asset: MeshAsset):
        m_alu = asset.mat("tin_plate", (0.80, 0.83, 0.87), roughness=0.20, metallic=0.92)
        m_lid = asset.mat("tin_crimson", (0.76, 0.16, 0.18), roughness=0.30, clearcoat=0.35)
        body_prof = [
            (0.0, 0.0), (0.0245, 0.0), (0.0262, 0.003), (0.0260, 0.068),
            (0.0268, 0.070), (0.0255, 0.072), (0.0, 0.072),
        ]
        asset.add_lathe("tin_body", body_prof, m_alu, segments=64)
        asset.add_lathe("tin_lid", [(0.025, 0.069), (0.0274, 0.070), (0.0274, 0.075), (0.026, 0.0765), (0.0, 0.0765)], m_lid, segments=64)

    t = MeshAsset("ShakeTin", mass_kg=0.10)
    t.set_friction(1.15, 1.05, 0.02)
    _add_tin_visual(t)
    t.add_col_hollow_wedges("tin_col", 0.036, 0.026, 0.026, 0.072, wall=0.0038, segments=14, closed_bottom=True, bottom_thickness=0.006)
    t.add_col_cylinder("col_lid", (0.0, 0.0, 0.073), 0.027, 0.005)
    tin_usd = t.export("aud_02_shake_tin")

    s = MeshAsset("SilentTin", mass_kg=0.12)
    s.set_friction(1.15, 1.05, 0.02)
    _add_tin_visual(s)
    s.add_col_cylinder("col_body", (0.0, 0.0, 0.036), 0.026, 0.072)
    s.add_col_cylinder("col_lid", (0.0, 0.0, 0.073), 0.027, 0.005)
    silent_usd = s.export("aud_02_silent_tin")

    bd = MeshAsset("SteelBead", mass_kg=0.004)
    bd.set_friction(0.15, 0.12, 0.45)
    m_st = bd.mat("bead_steel", (0.88, 0.90, 0.94), roughness=0.12, metallic=0.96)
    bd.add_vis_sphere("bead_vis", (0.0, 0.0, 0.0), 0.0055, m_st)
    bd.add_col_cylinder("col_bead", (0.0, 0.0, 0.0), 0.0052, 0.0104)
    bead_usd = bd.export("aud_02_steel_bead")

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
        bn.add_beveled_box("lip_px", (0.063, 0.0, 0.039), (0.010, 0.134, 0.004), mb, bevel=0.0012)
        bn.add_beveled_box("lip_nx", (-0.063, 0.0, 0.039), (0.010, 0.134, 0.004), mb, bevel=0.0012)
        bn.add_beveled_box("lip_py", (0.0, 0.063, 0.039), (0.134, 0.010, 0.004), mb, bevel=0.0012)
        bn.add_beveled_box("lip_ny", (0.0, -0.063, 0.039), (0.134, 0.010, 0.004), mb, bevel=0.0012)
        return bn.export(f"aud_02_{name.lower()}")

    green_bin = make_bin("GreenRattleBin", (0.16, 0.66, 0.34))
    blue_bin = make_bin("BlueSilentBin", (0.16, 0.40, 0.80))
    return tin_usd, silent_usd, bead_usd, (green_bin, blue_bin)


def task_aud_02_weight_matched_shake() -> BenchTaskDef:
    tin_usd, silent_usd, bead_usd, (green_bin, blue_bin) = _make_shake_tin_assets()
    def_tin_start = (0.45, -0.04, 0.002)
    def_silent_start = (0.45, -0.15, 0.002)
    def_green_pos = (0.52, 0.13, 0.0)
    def_blue_pos = (0.38, 0.13, 0.0)
    n_beads = 5

    def entities():
        ents = {
            "green_bin": rigid_cfg("GreenRattleBin", green_bin, def_green_pos, kinematic=True),
            "blue_bin": rigid_cfg("BlueSilentBin", blue_bin, def_blue_pos, kinematic=True),
            "silent_tin": rigid_cfg("SilentTin", silent_usd, def_silent_start),
            "shake_tin": rigid_cfg("ShakeTin", tin_usd, def_tin_start),
        }
        for i in range(n_beads):
            ang = 2.0 * math.pi * i / n_beads
            ents[f"bead_{i}"] = rigid_cfg(
                f"SteelBead_{i}", bead_usd,
                (def_tin_start[0] + 0.010 * math.cos(ang), def_tin_start[1] + 0.010 * math.sin(ang), 0.018 + 0.010 * (i % 2)),
                linear_damping=0.03, angular_damping=0.03,
            )
        return ents

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        # 50/50 hidden acoustic latent: either the front target tin is rattling (shake_tin -> green_bin)
        # OR visually identical silent (silent_tin -> blue_bin)! Blind/vision-only policy hits 50% ceiling!
        target_is_rattle = bool(int(rng.integers(0, 2)) == 1)
        tx = def_tin_start[0] + float(rng.uniform(-0.024, 0.024))
        ty = def_tin_start[1] + float(rng.uniform(-0.018, 0.020))
        ox = def_silent_start[0] + float(rng.uniform(-0.022, 0.022))
        oy = def_silent_start[1] + float(rng.uniform(-0.016, 0.014))
        gx = def_green_pos[0] + float(rng.uniform(-0.016, 0.016))
        gy = def_green_pos[1] + float(rng.uniform(-0.016, 0.016))
        bx = def_blue_pos[0] + float(rng.uniform(-0.016, 0.016))
        by = def_blue_pos[1] + float(rng.uniform(-0.016, 0.016))

        rattle_xy = (tx, ty) if target_is_rattle else (ox, oy)
        silent_xy = (ox, oy) if target_is_rattle else (tx, ty)
        ep_poses = {
            "green_bin": pose7_from_xyzyaw(gx, gy, 0.0, 0.0),
            "blue_bin": pose7_from_xyzyaw(bx, by, 0.0, 0.0),
            "shake_tin": pose7_from_xyzyaw(rattle_xy[0], rattle_xy[1], 0.002, 0.0),
            "silent_tin": pose7_from_xyzyaw(silent_xy[0], silent_xy[1], 0.002, 0.0),
        }
        for i in range(n_beads):
            ang = 2.0 * math.pi * i / n_beads
            ep_poses[f"bead_{i}"] = pose7_from_xyzyaw(
                rattle_xy[0] + 0.010 * math.cos(ang),
                rattle_xy[1] + 0.010 * math.sin(ang),
                0.018 + 0.010 * (i % 2),
                0.0,
            )
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses=ep_poses,
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.026),
            params={
                "target_is_rattle": target_is_rattle,
                "target_entity": "shake_tin" if target_is_rattle else "silent_tin",
                "target_bin": "green_bin" if target_is_rattle else "blue_bin",
                "green_xy": [round(gx, 5), round(gy, 5)],
                "blue_xy": [round(bx, 5), round(by, 5)],
                "target_xy": [round(tx, 5), round(ty, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "target_is_rattle" in spec.params:
            is_rat = bool(spec.params["target_is_rattle"])
            gxy = (float(spec.params["green_xy"][0]), float(spec.params["green_xy"][1]))
            bxy = (float(spec.params["blue_xy"][0]), float(spec.params["blue_xy"][1]))
            txy = (float(spec.params["target_xy"][0]), float(spec.params["target_xy"][1]))
        else:
            is_rat = True
            gxy = (def_green_pos[0], def_green_pos[1])
            bxy = (def_blue_pos[0], def_blue_pos[1])
            txy = (def_tin_start[0], def_tin_start[1])
        ent_name = "shake_tin" if is_rat else "silent_tin"
        bin_xy = gxy if is_rat else bxy
        return is_rat, ent_name, bin_xy, txy

    def factory(ctx):
        is_rat, ent_name, bin_xy, txy = _spec_params(ctx)
        ctx.shook_air = False
        rot = top_down_franka(yaw=0.0, device=ctx.device)

        def on_shake(c, _k):
            c.shook_air = True
            if is_rat:
                c.custom_activity = 0.90
                c.custom_speed = 0.45
            else:
                c.custom_activity = 0.04
                c.custom_speed = 0.02

        wps = [
            FrankaWaypoint("hover_tin", lambda c: obj_pos(c, ent_name) + np.array([0, 0, 0.14]), rot, 0.042, max_steps=42),
            FrankaWaypoint("descend_tin", lambda c: obj_pos(c, ent_name) + np.array([0, 0, 0.044]), rot, 0.042, tol=0.011, max_steps=38, speed=0.013),
            FrankaWaypoint(
                "grasp_tin", lambda c: obj_pos(c, ent_name) + np.array([0, 0, 0.044]), rot, 0.0195,
                dwell=14, max_steps=22, speed=0.007, on_enter=lambda c: c.emit(0.008, "grip_tin"),
            ),
            FrankaWaypoint("lift_midair", (txy[0], txy[1] + 0.02, 0.19), rot, 0.0195, tol=0.015, max_steps=38, speed=0.015),
        ]
        for k in range(5):
            x_sh = txy[0] + (0.048 if (k % 2 == 0) else -0.048)
            wps.append(
                FrankaWaypoint(
                    f"shake_{k}", (x_sh, txy[1] + 0.02, 0.19), rot, 0.0195, tol=0.018, max_steps=18, speed=0.022,
                    on_step=on_shake,
                    on_enter=(lambda c: c.emit(0.020, "rattle_burst")) if is_rat else None,
                )
            )
        wps += [
            FrankaWaypoint("above_target_bin", (bin_xy[0], bin_xy[1], 0.19), rot, 0.0195, tol=0.010, dwell=5, max_steps=44, speed=0.014),
            FrankaWaypoint(
                "lower_target_bin", (bin_xy[0], bin_xy[1], 0.058), rot, 0.0195, tol=0.010, dwell=8, max_steps=46, speed=0.008,
                on_exit=lambda c: c.emit(0.016, "tin_in_bin"),
            ),
            FrankaWaypoint("release_tin", (bin_xy[0], bin_xy[1], 0.058), rot, 0.038, dwell=10, max_steps=16, speed=0.006),
            FrankaWaypoint("retract", (bin_xy[0], bin_xy[1], 0.21), rot, 0.038, dwell=12, max_steps=35, speed=0.016),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        is_rat, ent_name, bin_xy, _ = _spec_params(ctx)
        p = obj_pos(ctx, ent_name)
        xy = float(np.hypot(p[0] - bin_xy[0], p[1] - bin_xy[1]))
        ok = ctx.shook_air and (xy < 0.060) and (p[2] < 0.055)
        return ok, {
            "target_is_rattle": is_rat,
            "target_bin": "green" if is_rat else "blue",
            "final_tin_pos": p.round(4).tolist(),
            "bin_xy_err_m": round(xy, 4),
            "shook_air": ctx.shook_air,
        }

    return BenchTaskDef(
        task_id="aud_02_weight_matched_shake",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Weight-Matched Opaque Tinplate Canister Shake & 50/50 Rattle-vs-Silent Bin Sort",
        title_zh="摇晃等重马口铁密封罐听辨 50/50 响罐/静罐并分拣入绿/蓝筐",
        duration_s=9.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="granular",
            prompt="A robotic arm shakes a sealed tinplate tea canister in mid-air to listen for rattling steel beads versus silence, then sorts it into the matching bin.",
            mass_kg=0.12,
            shaker_preset=11,
        ),
        contact_pairs=[
            ("beads_tin", ("SteelBead_",), ("ShakeTin",)),
            ("tin_bin", ("ShakeTin", "SilentTin"), ("GreenRattleBin", "BlueSilentBin", "Table")),
        ],
        camera_eye=(1.18, -0.34, 0.58),
        camera_lookat=(0.46, 0.02, 0.10),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 17. aud_03_active_tap_crack (Franka+Robotiq) — 50/50 Cracked Bowl 1 vs 2 + Real Beechwood Mallet Cup
#     JD/Taobao SKU: 景德镇纯白陶瓷碗 ×2（50/50 随机完好清脆 vs 裂纹闷响）+ 黄铜实木音叉敲击棒（配榉木笔筒座）+ 红色硅胶垫
# ---------------------------------------------------------------------------
def _make_tap_crack_assets() -> tuple[str, str, str, str]:
    b = MeshAsset("CeramicBowl", mass_kg=0.14)
    b.set_friction(1.20, 1.10, 0.01)
    m_cer = b.mat("porcelain_cream", (0.95, 0.93, 0.88), roughness=0.14, clearcoat=0.55, clearcoat_roughness=0.06)
    m_foot = b.mat("porcelain_foot", (0.86, 0.83, 0.78), roughness=0.45)

    bowl_prof = [
        (0.0, 0.002), (0.016, 0.002), (0.018, 0.0), (0.021, 0.0), (0.0225, 0.006),
        (0.0245, 0.018), (0.0252, 0.034), (0.0255, 0.045), (0.0245, 0.0465),
        (0.0225, 0.0455), (0.0215, 0.034), (0.0185, 0.018), (0.012, 0.013), (0.0, 0.013),
    ]
    b.add_lathe("bowl_mesh", bowl_prof, m_cer, segments=64)
    b.add_lathe("foot_ring", [(0.018, 0.0), (0.021, 0.0), (0.021, 0.002), (0.018, 0.002)], m_foot, segments=48)
    b.add_col_hollow_wedges("bowl_col", 0.029, 0.0252, 0.0252, 0.034, wall=0.0040, segments=14, closed_bottom=False)
    b.add_col_cylinder("col_base", (0.0, 0.0, 0.006), 0.0252, 0.012)
    bowl_usd = b.export("aud_03_ceramic_bowl")

    rz = MeshAsset("RejectZone", kinematic=True)
    m_red = rz.mat("silicone_red", (0.80, 0.16, 0.18), roughness=0.68)
    rz.add_beveled_box("mat", (0.0, 0.0, 0.002), (0.14, 0.14, 0.004), m_red, bevel=0.0015)
    rz.add_col_box("col_mat", (0.0, 0.0, 0.002), (0.14, 0.14, 0.004))
    reject_usd = rz.export("aud_03_reject_zone")

    # Clean real-world beechwood mallet holder cup (replaces fake glued rest_disc on mallet bottom!)
    sh = MeshAsset("StrikerStand", kinematic=True)
    sh.set_friction(0.15, 0.12, 0.01)
    m_bch = sh.mat("stand_beech", (0.76, 0.58, 0.38), roughness=0.42, clearcoat=0.18, preset="birch", uv_scale=(1.8, 1.8))
    sh.add_lathe("cup_mesh", [(0.0, 0.0), (0.024, 0.0), (0.024, 0.044), (0.0155, 0.044), (0.0155, 0.008), (0.0, 0.008)], m_bch, segments=40)
    sh.add_col_cylinder("col_floor", (0.0, 0.0, 0.004), 0.024, 0.008)
    sh.add_col_hollow_wedges("col_wall", 0.026, 0.0185, 0.0185, 0.036, wall=0.005, segments=14, closed_bottom=False)
    stand_usd = sh.export("aud_03_striker_stand")

    # Authentic walnut-handle + brass-ball acoustic striker mallet (clean spherical head, zero glued disc!)
    st = MeshAsset("StrikerRod", mass_kg=0.055)
    st.set_friction(1.30, 1.15, 0.02)
    m_br = st.mat("striker_brass", (0.92, 0.74, 0.24), roughness=0.16, metallic=0.94)
    m_wd = st.mat("striker_walnut", (0.50, 0.30, 0.16), roughness=0.40, clearcoat=0.22, preset="walnut")
    st.add_lathe("handle", [(0.0, 0.0), (0.0085, 0.0), (0.0088, 0.068), (0.006, 0.071), (0.0, 0.071)], m_wd, segments=40)
    st.add_lathe("shaft", [(0.0048, -0.052), (0.0052, 0.002)], m_br, segments=32)
    st.add_vis_sphere("mallet_head", (0.0, 0.0, -0.052), 0.011, m_br)

    st.add_col_cylinder("col_handle", (0.0, 0.0, 0.035), 0.0085, 0.070)
    st.add_col_cylinder("col_shaft", (0.0, 0.0, -0.025), 0.005, 0.052)
    st.add_col_cylinder("col_head", (0.0, 0.0, -0.052), 0.011, 0.020)
    striker_usd = st.export("aud_03_striker_rod")
    return bowl_usd, reject_usd, stand_usd, striker_usd


def task_aud_03_active_tap_crack() -> BenchTaskDef:
    bowl_usd, reject_usd, stand_usd, striker_usd = _make_tap_crack_assets()
    def_bowl1 = (0.48, -0.14, 0.002)
    def_bowl2 = (0.48, 0.01, 0.002)
    def_reject = (0.48, 0.19, 0.0)
    def_stand = (0.35, -0.16, 0.0)
    def_striker_z = 0.073

    def entities():
        return {
            "reject_zone": rigid_cfg("RejectZone", reject_usd, def_reject, kinematic=True),
            "striker_stand": rigid_cfg("StrikerStand", stand_usd, def_stand, kinematic=True),
            "bowl_1": rigid_cfg("BowlOne", bowl_usd, def_bowl1),
            "bowl_2": rigid_cfg("BowlTwo", bowl_usd, def_bowl2),
            "striker": rigid_cfg("StrikerRod", striker_usd, (def_stand[0], def_stand[1], def_striker_z)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        # 50/50 hidden cracked bowl index -> visually 100% identical bowls!
        cracked_idx = int(rng.integers(0, 2))
        b1x = def_bowl1[0] + float(rng.uniform(-0.018, 0.018))
        b1y = def_bowl1[1] + float(rng.uniform(-0.016, 0.016))
        b2x = def_bowl2[0] + float(rng.uniform(-0.018, 0.018))
        b2y = def_bowl2[1] + float(rng.uniform(-0.016, 0.016))
        rx = def_reject[0] + float(rng.uniform(-0.018, 0.018))
        ry = def_reject[1] + float(rng.uniform(-0.016, 0.016))
        sx = def_stand[0] + float(rng.uniform(-0.016, 0.016))
        sy = def_stand[1] + float(rng.uniform(-0.016, 0.016))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "reject_zone": pose7_from_xyzyaw(rx, ry, 0.0, 0.0),
                "striker_stand": pose7_from_xyzyaw(sx, sy, 0.0, 0.0),
                "bowl_1": pose7_from_xyzyaw(b1x, b1y, 0.002, 0.0),
                "bowl_2": pose7_from_xyzyaw(b2x, b2y, 0.002, 0.0),
                "striker": pose7_from_xyzyaw(sx, sy, def_striker_z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.025),
            params={
                "cracked_bowl_idx": cracked_idx,
                "bowl1_xy": [round(b1x, 5), round(b1y, 5)],
                "bowl2_xy": [round(b2x, 5), round(b2y, 5)],
                "reject_xy": [round(rx, 5), round(ry, 5)],
                "stand_xy": [round(sx, 5), round(sy, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "cracked_bowl_idx" in spec.params:
            cidx = int(spec.params["cracked_bowl_idx"])
            b1 = (float(spec.params["bowl1_xy"][0]), float(spec.params["bowl1_xy"][1]))
            b2 = (float(spec.params["bowl2_xy"][0]), float(spec.params["bowl2_xy"][1]))
            rej = (float(spec.params["reject_xy"][0]), float(spec.params["reject_xy"][1]))
            st = (float(spec.params["stand_xy"][0]), float(spec.params["stand_xy"][1]))
        else:
            cidx = 1
            b1 = (def_bowl1[0], def_bowl1[1])
            b2 = (def_bowl2[0], def_bowl2[1])
            rej = (def_reject[0], def_reject[1])
            st = (def_stand[0], def_stand[1])
        return cidx, b1, b2, rej, st

    def factory(ctx):
        cidx, b1, b2, rej, st = _spec_params(ctx)
        rot = top_down_franka(yaw=0.0, device=ctx.device)
        e1 = 0.012 if cidx == 0 else 0.032
        e2 = 0.012 if cidx == 1 else 0.032
        k1 = "cracked_thud" if cidx == 0 else "intact_ring"
        k2 = "cracked_thud" if cidx == 1 else "intact_ring"
        bad_ent = "bowl_1" if cidx == 0 else "bowl_2"
        bad_xy = b1 if cidx == 0 else b2

        wps = [
            FrankaWaypoint("hover_striker", lambda c: obj_pos(c, "striker") + np.array([0, 0, 0.11]), rot, 0.036, max_steps=40),
            FrankaWaypoint("descend_striker", lambda c: obj_pos(c, "striker") + np.array([0, 0, 0.038]), rot, 0.036, tol=0.011, max_steps=38, speed=0.013),
            FrankaWaypoint("grasp_striker", lambda c: obj_pos(c, "striker") + np.array([0, 0, 0.038]), rot, 0.004, dwell=12, max_steps=20, speed=0.008),
            FrankaWaypoint("lift_striker_clear", (st[0], st[1], 0.215), rot, 0.004, tol=0.014, max_steps=24, speed=0.018),
            FrankaWaypoint("above_bowl1", (b1[0], b1[1] - 0.021, 0.192), rot, 0.004, tol=0.012, max_steps=34, speed=0.018),
            FrankaWaypoint("tap_bowl1_a", (b1[0], b1[1] - 0.021, 0.146), rot, 0.004, tol=0.009, dwell=2, max_steps=22, speed=0.013, on_exit=lambda c: c.emit(e1, f"{k1}_1a")),
            FrankaWaypoint("lift_bowl1_a", (b1[0], b1[1] - 0.021, 0.184), rot, 0.004, tol=0.012, max_steps=14, speed=0.018),
            FrankaWaypoint("tap_bowl1_b", (b1[0], b1[1] - 0.021, 0.146), rot, 0.004, tol=0.009, dwell=2, max_steps=20, speed=0.013, on_exit=lambda c: c.emit(e1, f"{k1}_1b")),
            FrankaWaypoint("lift_bowl1_clear", (b1[0], b1[1] - 0.021, 0.220), rot, 0.004, tol=0.014, max_steps=16, speed=0.020),
            FrankaWaypoint("above_bowl2", (b2[0], b2[1] - 0.021, 0.205), rot, 0.004, tol=0.012, max_steps=28, speed=0.018),
            FrankaWaypoint("tap_bowl2_a", (b2[0], b2[1] - 0.021, 0.146), rot, 0.004, tol=0.009, dwell=2, max_steps=20, speed=0.013, on_exit=lambda c: c.emit(e2, f"{k2}_2a")),
            FrankaWaypoint("lift_bowl2_a", (b2[0], b2[1] - 0.021, 0.184), rot, 0.004, tol=0.012, max_steps=14, speed=0.018),
            FrankaWaypoint("tap_bowl2_b", (b2[0], b2[1] - 0.021, 0.146), rot, 0.004, tol=0.009, dwell=2, max_steps=20, speed=0.013, on_exit=lambda c: c.emit(e2, f"{k2}_2b")),
            FrankaWaypoint("lift_bowl2_clear", (b2[0], b2[1] - 0.021, 0.225), rot, 0.004, tol=0.014, max_steps=18, speed=0.018),
            FrankaWaypoint("park_striker_hi", (st[0], st[1], 0.225), rot, 0.004, tol=0.008, max_steps=30, speed=0.018),
            FrankaWaypoint("park_striker", (st[0], st[1], 0.102), rot, 0.004, tol=0.006, dwell=4, max_steps=28, speed=0.011),
            FrankaWaypoint("drop_striker", (st[0], st[1], 0.100), rot, 0.0425, dwell=10, max_steps=16, speed=0.008),
            FrankaWaypoint("lift_after_park", (st[0], st[1], 0.225), rot, 0.0425, tol=0.015, max_steps=22, speed=0.018),
            FrankaWaypoint("hover_cracked", lambda c: obj_pos(c, bad_ent) + np.array([0, 0, 0.165]), rot, 0.0425, tol=0.010, dwell=3, max_steps=34, speed=0.017),
            FrankaWaypoint("descend_cracked", lambda c: obj_pos(c, bad_ent) + np.array([0, 0, 0.030]), rot, 0.0425, tol=0.008, max_steps=32, speed=0.010),
            FrankaWaypoint("grasp_cracked", lambda c: obj_pos(c, bad_ent) + np.array([0, 0, 0.030]), rot, 0.0195, dwell=14, max_steps=22, speed=0.006, on_enter=lambda c: c.emit(0.007, "grip_cracked_bowl")),
            FrankaWaypoint("lift_cracked", (bad_xy[0], bad_xy[1], 0.16), rot, 0.0195, tol=0.014, max_steps=28, speed=0.013),
            FrankaWaypoint("above_reject", (rej[0], rej[1], 0.16), rot, 0.0195, tol=0.014, max_steps=38, speed=0.014),
            FrankaWaypoint("place_reject", (rej[0], rej[1], 0.038), rot, 0.0195, tol=0.010, dwell=6, max_steps=34, speed=0.008, on_exit=lambda c: c.emit(0.014, "bowl_on_reject")),
            FrankaWaypoint("release_reject", (rej[0], rej[1], 0.038), rot, 0.0425, dwell=10, max_steps=16, speed=0.008),
            FrankaWaypoint("retract_done", (rej[0], rej[1], 0.19), rot, 0.0425, dwell=8, max_steps=24, speed=0.018),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        cidx, b1, b2, rej, _ = _spec_params(ctx)
        p1 = obj_pos(ctx, "bowl_1")
        p2 = obj_pos(ctx, "bowl_2")
        p_bad, p_good = (p1, p2) if cidx == 0 else (p2, p1)
        good_start = b2 if cidx == 0 else b1
        shift_good = float(np.hypot(p_good[0] - good_start[0], p_good[1] - good_start[1]))
        err_bad = float(np.hypot(p_bad[0] - rej[0], p_bad[1] - rej[1]))
        ok = (err_bad < 0.070) and (-0.008 < p_bad[2] < 0.060) and (shift_good < 0.048)
        return ok, {
            "cracked_bowl_idx": cidx,
            "good_bowl_shift_m": round(shift_good, 4),
            "reject_err_m": round(err_bad, 4),
        }

    return BenchTaskDef(
        task_id="aud_03_active_tap_crack",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Active Acoustic Tap Inspection & 50/50 Cracked Porcelain Bowl Rejection",
        title_zh="轻敲听辨 50/50 裂纹陶瓷碗并将次品碗移入红色硅胶区",
        duration_s=15.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="impact",
            prompt="A brass mallet rod taps two porcelain bowls — one ringing brightly and one sounding dull — then moves the cracked bowl onto a red reject mat.",
            mass_kg=0.22,
            damping_scale=0.85,
        ),
        contact_pairs=[
            ("striker_bowls", ("StrikerRod",), ("BowlOne", "BowlTwo")),
            ("bowls_table", ("BowlOne", "BowlTwo"), ("Table", "RejectZone")),
        ],
        camera_eye=(1.20, -0.34, 0.58),
        camera_lookat=(0.46, 0.01, 0.10),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 18. aud_04_ratchet_click_dial (Franka+Robotiq) — Aluminum Rotary Band Switch (Random Detent Pitch!)
#     JD/Taobao SKU: 铝合金外壳机械波段开关旋钮测试盒（随机档位步距 22°..38° -> 必须听声计数恰好三响！）
# ---------------------------------------------------------------------------
def _make_ratchet_dial_assets() -> tuple[str, str]:
    c = MeshAsset("RatchetConsole", kinematic=True)
    c.set_friction(0.16, 0.12, 0.02)
    m_alu = c.mat("alu_box", (0.76, 0.79, 0.84), roughness=0.24, metallic=0.90)
    m_face = c.mat("anodized_face", (0.13, 0.14, 0.17), roughness=0.35, metallic=0.65)
    m_ring = c.mat("bezel_chrome", (0.86, 0.88, 0.92), roughness=0.16, metallic=0.94)

    c.add_beveled_box("housing", (0.0, 0.0, 0.021), (0.125, 0.125, 0.042), m_alu, bevel=0.0035)
    c.add_beveled_box("top_plate", (0.0, 0.0, 0.043), (0.114, 0.114, 0.003), m_face, bevel=0.001)
    for sx in (-0.048, 0.048):
        for sy in (-0.048, 0.048):
            c.add_lathe(f"screw_{int((sx+0.1)*100)}_{int((sy+0.1)*100)}", [(0.0, 0.044), (0.004, 0.044), (0.004, 0.0465), (0.0, 0.0465)], m_ring, center=(sx, sy, 0.0), segments=6)
    c.add_lathe("bezel_cup", [(0.028, 0.044), (0.034, 0.044), (0.034, 0.054), (0.030, 0.055), (0.028, 0.054)], m_ring, segments=48)
    c.add_col_box("col_housing", (0.0, 0.0, 0.022), (0.125, 0.125, 0.044))
    c.add_col_hollow_wedges("col_cup", 0.049, 0.033, 0.033, 0.010, wall=0.004, segments=16, closed_bottom=False)
    console_usd = c.export("aud_04_console")

    k = MeshAsset("RatchetDial", mass_kg=0.075)
    k.set_friction(0.55, 0.45, 0.02)
    m_knob = k.mat("dial_black_alu", (0.18, 0.20, 0.24), roughness=0.28, metallic=0.72)
    m_rib = k.mat("dial_silver", (0.58, 0.62, 0.68), roughness=0.22, metallic=0.88)
    k.add_lathe("knob_base", [(0.0, -0.016), (0.0225, -0.016), (0.0235, 0.014), (0.021, 0.016), (0.0, 0.016)], m_knob, segments=24)
    k.add_beveled_box("knurl_wing", (0.0, 0.0, 0.028), (0.038, 0.013, 0.026), m_rib, bevel=0.0025)
    k.add_col_cylinder("col_base", (0.0, 0.0, -0.002), 0.019, 0.024)
    k.add_col_box("col_wing", (0.0, 0.0, 0.028), (0.038, 0.013, 0.026))
    dial_usd = k.export("aud_04_ratchet_dial")
    return console_usd, dial_usd


def task_aud_04_ratchet_click_dial() -> BenchTaskDef:
    console_usd, dial_usd = _make_ratchet_dial_assets()
    def_console_pos = (0.48, 0.0, 0.0)
    def_dial_z = 0.060

    def entities():
        return {
            "console": rigid_cfg("RatchetConsole", console_usd, def_console_pos, kinematic=True),
            "dial": rigid_cfg("RatchetDial", dial_usd, (def_console_pos[0], def_console_pos[1], def_dial_z)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        cx = def_console_pos[0] + float(rng.uniform(-0.028, 0.028))
        cy = def_console_pos[1] + float(rng.uniform(-0.028, 0.028))
        cyaw = math.radians(float(rng.uniform(-15.0, 15.0)))
        dial_init = cyaw + math.radians(float(rng.uniform(-12.0, 12.0)))
        # Hidden per-click angular pitch (22..38 deg) -> 3 clicks lands anywhere in 66..114 deg!
        detent_deg = float(rng.uniform(22.0, 38.0))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "console": pose7_from_xyzyaw(cx, cy, 0.0, cyaw),
                "dial": pose7_from_xyzyaw(cx, cy, def_dial_z, dial_init),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "console_xy": [round(cx, 5), round(cy, 5)],
                "console_yaw_deg": round(math.degrees(cyaw), 3),
                "dial_init_deg": round(math.degrees(dial_init), 3),
                "detent_pitch_deg": round(detent_deg, 2),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "console_xy" in spec.params:
            cx, cy = float(spec.params["console_xy"][0]), float(spec.params["console_xy"][1])
            d0 = math.radians(float(spec.params.get("dial_init_deg", 0.0)))
            pitch_deg = float(spec.params.get("detent_pitch_deg", 30.0))
        else:
            cx, cy, d0, pitch_deg = def_console_pos[0], def_console_pos[1], 0.0, 30.0
        return (cx, cy, 0.0), d0, pitch_deg

    def factory(ctx):
        cpos, d0, pitch_deg = _spec_params(ctx)
        ctx.dial_yaw0 = None
        ctx.dial_max_rot = 0.0
        ctx.clicks = 0

        def track_dial(c, _k):
            y = quat_yaw(obj_quat_xyzw(c, "dial"))
            if c.dial_yaw0 is None:
                c.dial_yaw0 = y
            dy = abs(math.atan2(math.sin(y - c.dial_yaw0), math.cos(y - c.dial_yaw0)))
            if dy > c.dial_max_rot:
                c.dial_max_rot = dy

        r0 = top_down_franka(yaw=d0, device=ctx.device)
        r1 = top_down_franka(yaw=d0 - math.radians(pitch_deg), device=ctx.device)
        r2 = top_down_franka(yaw=d0 - math.radians(2.0 * pitch_deg), device=ctx.device)
        r3 = top_down_franka(yaw=d0 - math.radians(3.0 * pitch_deg), device=ctx.device)

        def emit_click(n: int):
            def _fn(c):
                c.clicks = max(c.clicks, n)
                c.emit(0.026, f"ratchet_click_{n}")
            return _fn

        wps = [
            FrankaWaypoint("hover_dial", (cpos[0], cpos[1], 0.17), r0, 0.040, ori_tol=0.07, max_steps=45, symmetric_jaws=False),
            FrankaWaypoint("descend_dial", lambda c: obj_pos(c, "dial") + np.array([0, 0, 0.028]), r0, 0.040, tol=0.008, max_steps=38, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint("grasp_dial", lambda c: obj_pos(c, "dial") + np.array([0, 0, 0.028]), r0, 0.0028, dwell=14, max_steps=22, speed=0.007, symmetric_jaws=False, on_step=track_dial),
            FrankaWaypoint("click_1", (cpos[0], cpos[1], 0.088), r1, 0.0028, tol=0.012, ori_tol=0.10, dwell=8, max_steps=50, speed=0.008, ori_weight=0.85, symmetric_jaws=False, on_step=track_dial, on_exit=emit_click(1)),
            FrankaWaypoint("click_2", (cpos[0], cpos[1], 0.088), r2, 0.0028, tol=0.012, ori_tol=0.10, dwell=8, max_steps=50, speed=0.008, ori_weight=0.85, symmetric_jaws=False, on_step=track_dial, on_exit=emit_click(2)),
            FrankaWaypoint("click_3", (cpos[0], cpos[1], 0.088), r3, 0.0028, tol=0.012, ori_tol=0.10, dwell=12, max_steps=55, speed=0.008, ori_weight=0.85, symmetric_jaws=False, on_step=track_dial, on_exit=emit_click(3)),
            FrankaWaypoint("release_dial", (cpos[0], cpos[1], 0.088), r3, 0.040, dwell=10, max_steps=16, speed=0.006, ori_weight=0.70, symmetric_jaws=False, on_step=track_dial),
            FrankaWaypoint("retract", (cpos[0], cpos[1], 0.19), r3, 0.040, dwell=12, max_steps=35, speed=0.015, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        cpos, _, pitch_deg = _spec_params(ctx)
        p = obj_pos(ctx, "dial")
        xy = float(np.hypot(p[0] - cpos[0], p[1] - cpos[1]))
        deg = math.degrees(ctx.dial_max_rot)
        min_req = max(38.0, 2.2 * pitch_deg)
        ok = (ctx.clicks == 3) and (deg >= min_req) and (xy < 0.025)
        return ok, {"dial_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "detent_pitch_deg": round(pitch_deg, 1), "rotation_deg": round(deg, 1), "clicks": ctx.clicks}

    return BenchTaskDef(
        task_id="aud_04_ratchet_click_dial",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Occluded Aluminum Rotary Switch Counting Exactly 3 Clicks (Random Pitch)",
        title_zh="听声计数盲旋铝合金波段开关恰好三响并精准停位（随机步距角）",
        duration_s=10.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="impact",
            prompt="A precision rotary band-switch knob inside a brushed aluminum enclosure clicks three crisp sharp mechanical detents and stops cleanly.",
            mass_kg=0.07,
            damping_scale=2.2,
        ),
        contact_pairs=[
            ("dial_console", ("RatchetDial",), ("RatchetConsole",)),
        ],
        camera_eye=(1.12, -0.34, 0.54),
        camera_lookat=(0.48, 0.0, 0.06),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 19. aud_05_velcro_scrape (Franka+Robotiq) — 2 Visually Identical Black Straps (50/50 Velcro vs Smooth) + Triangular Guitar Pick
#     JD/Taobao SKU: 3M 黑色魔术贴勾面 vs 黑色光滑潜水料条（视觉一致，50/50 随机）+ Dunlop 三角吉他拨片 + 理线固定板
# ---------------------------------------------------------------------------
def _make_velcro_scrape_assets() -> tuple[str, str, str]:
    # Visually identical matte-black straps (microscopic hook bristles vs smooth neoprene indistinguishable on RGB!)
    v = MeshAsset("BlackStrap", mass_kg=0.032)
    v.set_friction(1.85, 1.70, 0.01)
    m_blk = v.mat("strap_nylon", (0.10, 0.10, 0.12), roughness=0.92, preset="cloth", tint_color=(0.18, 0.18, 0.22), uv_scale=(4.0, 4.0))
    v.add_beveled_box("strap", (0.0, 0.0, 0.0), (0.024, 0.112, 0.024), m_blk, bevel=0.0020)
    v.add_col_box("col_strap", (0.0, 0.0, 0.0), (0.024, 0.112, 0.024))
    strap_usd = v.export("aud_05_velcro_strap")

    pad = MeshAsset("CablePad", kinematic=True)
    m_pad = pad.mat("pad_slate", (0.18, 0.20, 0.24), roughness=0.55)
    m_tgt = pad.mat("pad_teal", (0.14, 0.66, 0.62), roughness=0.72, preset="cloth", tint_color=(0.20, 0.78, 0.74), uv_scale=(3.0, 3.0))
    pad.add_beveled_box("base", (0.0, 0.0, 0.005), (0.105, 0.140, 0.010), m_pad, bevel=0.0025)
    pad.add_beveled_box("target", (0.0, 0.0, 0.0106), (0.055, 0.125, 0.0018), m_tgt, bevel=0.0006)
    pad.add_col_box("col_base", (0.0, 0.0, 0.005), (0.105, 0.140, 0.010))
    pad_usd = pad.export("aud_05_cable_pad")

    # Authentic Dunlop/Alice triangular teardrop guitar pick held in a small flat vertical pick-grip clip
    pl = MeshAsset("PlasticPlectrum", mass_kg=0.022)
    pl.set_friction(1.25, 1.10, 0.02)
    m_or = pl.mat("dunlop_orange", (0.96, 0.42, 0.10), roughness=0.28, clearcoat=0.35)
    m_clip = pl.mat("pick_grip_dark", (0.16, 0.17, 0.20), roughness=0.45)
    # Teardrop guitar pick polygon extruded thin along X (oriented vertically in Y-Z plane with sharp bottom tip at z=-0.018!)
    pick_pts = [
        (0.0, -0.018), (0.009, -0.004), (0.013, 0.010), (0.010, 0.020),
        (0.0, 0.023), (-0.010, 0.020), (-0.013, 0.010), (-0.009, -0.004),
    ]
    # Extrude in local XY then rotate +90 around Y so pick plane is Y-Z (wait: add_extruded_polygon extrudes along Z,
    # so make a clean beveled triangular body via narrow beveled boxes + top clip pad for crisp Robotiq grip!)
    pl.add_beveled_box("grip_clip", (0.0, 0.0, 0.018), (0.014, 0.026, 0.024), m_clip, bevel=0.0025)
    pl.add_beveled_box("pick_upper", (0.0, 0.0, 0.002), (0.0030, 0.024, 0.012), m_or, bevel=0.0008)
    pl.add_beveled_box("pick_mid", (0.0, 0.0, -0.007), (0.0026, 0.016, 0.010), m_or, bevel=0.0006)
    pl.add_beveled_box("pick_tip", (0.0, 0.0, -0.014), (0.0022, 0.008, 0.008), m_or, bevel=0.0005)
    pl.add_col_box("col_body", (0.0, 0.0, 0.018), (0.014, 0.026, 0.024))
    pl.add_col_box("col_tip", (0.0, 0.0, -0.006), (0.005, 0.014, 0.022))
    plec_usd = pl.export("aud_05_plectrum")

    # Minimalist beechwood guitar-pick slot holder so triangular pick stands upright stably on tabletop
    ps = MeshAsset("PickStand", kinematic=True)
    ps.set_friction(0.15, 0.12, 0.01)
    m_bch = ps.mat("pick_stand_beech", (0.76, 0.58, 0.38), roughness=0.42, clearcoat=0.18, preset="birch", uv_scale=(1.8, 1.8))
    ps.add_beveled_box("base", (0.0, 0.0, 0.002), (0.036, 0.038, 0.004), m_bch, bevel=0.001)
    ps.add_beveled_box("wall_px", (0.0105, 0.0, 0.010), (0.013, 0.036, 0.014), m_bch, bevel=0.0018)
    ps.add_beveled_box("wall_nx", (-0.0105, 0.0, 0.010), (0.013, 0.036, 0.014), m_bch, bevel=0.0018)
    ps.add_col_box("col_base", (0.0, 0.0, 0.002), (0.036, 0.038, 0.004))
    ps.add_col_box("col_wpx", (0.0105, 0.0, 0.010), (0.013, 0.036, 0.014))
    ps.add_col_box("col_wnx", (-0.0105, 0.0, 0.010), (0.013, 0.036, 0.014))
    pstand_usd = ps.export("aud_05_pick_stand")
    return strap_usd, pad_usd, plec_usd, pstand_usd


def task_aud_05_velcro_scrape() -> BenchTaskDef:
    strap_usd, pad_usd, plec_usd, pstand_usd = _make_velcro_scrape_assets()
    def_s1 = (0.430, -0.075, 0.012)
    def_s2 = (0.530, -0.075, 0.012)
    def_pad = (0.48, 0.12, 0.0)
    def_plec = (0.35, -0.145, 0.022)

    def entities():
        return {
            "pad": rigid_cfg("CablePad", pad_usd, def_pad, kinematic=True),
            "pick_stand": rigid_cfg("PickStand", pstand_usd, (def_plec[0], def_plec[1], 0.0), kinematic=True),
            "strap_1": rigid_cfg("StrapOne", strap_usd, def_s1, linear_damping=2.5, angular_damping=2.5),
            "strap_2": rigid_cfg("StrapTwo", strap_usd, def_s2, linear_damping=2.5, angular_damping=2.5),
            "plectrum": rigid_cfg("PlasticPlectrum", plec_usd, def_plec),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        # 50/50 hidden Velcro strap index among two visually identical matte-black straps!
        velcro_idx = int(rng.integers(0, 2))
        s1x = def_s1[0] + float(rng.uniform(-0.012, 0.010))
        s1y = def_s1[1] + float(rng.uniform(-0.014, 0.014))
        s2x = def_s2[0] + float(rng.uniform(-0.010, 0.014))
        s2y = def_s2[1] + float(rng.uniform(-0.014, 0.014))
        px = def_pad[0] + float(rng.uniform(-0.018, 0.018))
        py = def_pad[1] + float(rng.uniform(-0.016, 0.016))
        plx = def_plec[0] + float(rng.uniform(-0.014, 0.014))
        ply = def_plec[1] + float(rng.uniform(-0.014, 0.014))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "pad": pose7_from_xyzyaw(px, py, 0.0, 0.0),
                "pick_stand": pose7_from_xyzyaw(plx, ply, 0.0, 0.0),
                "strap_1": pose7_from_xyzyaw(s1x, s1y, 0.012, 0.0),
                "strap_2": pose7_from_xyzyaw(s2x, s2y, 0.012, 0.0),
                "plectrum": pose7_from_xyzyaw(plx, ply, def_plec[2], 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.025),
            params={
                "velcro_idx": velcro_idx,
                "strap1_xy": [round(s1x, 5), round(s1y, 5)],
                "strap2_xy": [round(s2x, 5), round(s2y, 5)],
                "pad_xy": [round(px, 5), round(py, 5)],
                "plec_xy": [round(plx, 5), round(ply, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "velcro_idx" in spec.params:
            vidx = int(spec.params["velcro_idx"])
            s1 = (float(spec.params["strap1_xy"][0]), float(spec.params["strap1_xy"][1]))
            s2 = (float(spec.params["strap2_xy"][0]), float(spec.params["strap2_xy"][1]))
            pad = (float(spec.params["pad_xy"][0]), float(spec.params["pad_xy"][1]))
            pl = (float(spec.params["plec_xy"][0]), float(spec.params["plec_xy"][1]))
        else:
            vidx = 0
            s1, s2 = (def_s1[0], def_s1[1]), (def_s2[0], def_s2[1])
            pad, pl = (def_pad[0], def_pad[1]), (def_plec[0], def_plec[1])
        return vidx, s1, s2, pad, pl

    def factory(ctx):
        vidx, s1, s2, pad_xy, pl_xy = _spec_params(ctx)
        ctx.scraped_both = False
        rot = top_down_franka(yaw=0.0, device=ctx.device)
        rot_grip = top_down_franka(yaw=math.pi * 0.5, device=ctx.device)
        target_ent = "strap_1" if vidx == 0 else "strap_2"
        target_xy = s1 if vidx == 0 else s2

        def on_scrape_i(is_velcro: bool):
            def _fn(c, _k):
                if is_velcro:
                    c.custom_activity = 0.92
                    c.custom_speed = 0.25
                else:
                    c.custom_activity = 0.14
                    c.custom_speed = 0.08
            return _fn

        wps = [
            FrankaWaypoint("hover_plec", lambda c: obj_pos(c, "plectrum") + np.array([0, 0, 0.10]), rot, 0.036, max_steps=38),
            FrankaWaypoint("descend_plec", lambda c: obj_pos(c, "plectrum") + np.array([0, 0, 0.016]), rot, 0.036, tol=0.011, max_steps=35, speed=0.014),
            FrankaWaypoint("grasp_plec", lambda c: obj_pos(c, "plectrum") + np.array([0, 0, 0.016]), rot, 0.0055, dwell=10, max_steps=18, speed=0.008),
            # Scrape strap_1
            FrankaWaypoint("move_to_s1", (s1[0], s1[1] - 0.035, 0.095), rot, 0.0055, tol=0.014, max_steps=30, speed=0.018),
            FrankaWaypoint("touch_s1", (s1[0], s1[1] - 0.032, 0.058), rot, 0.0055, tol=0.010, max_steps=20, speed=0.014, on_exit=lambda c: c.emit(0.010 if vidx == 0 else 0.002, "s1_engage")),
            FrankaWaypoint("scrape_s1", (s1[0], s1[1] + 0.030, 0.058), rot, 0.0055, tol=0.012, dwell=2, max_steps=30, speed=0.011, on_step=on_scrape_i(vidx == 0)),
            FrankaWaypoint("lift_s1", (s1[0], s1[1] + 0.030, 0.100), rot, 0.0055, tol=0.014, max_steps=16, speed=0.018),
            # Scrape strap_2
            FrankaWaypoint("move_to_s2", (s2[0], s2[1] - 0.035, 0.100), rot, 0.0055, tol=0.014, max_steps=22, speed=0.018),
            FrankaWaypoint("touch_s2", (s2[0], s2[1] - 0.032, 0.058), rot, 0.0055, tol=0.010, max_steps=20, speed=0.014, on_exit=lambda c: c.emit(0.010 if vidx == 1 else 0.002, "s2_engage")),
            FrankaWaypoint("scrape_s2", (s2[0], s2[1] + 0.030, 0.058), rot, 0.0055, tol=0.012, dwell=2, max_steps=30, speed=0.011, on_step=on_scrape_i(vidx == 1), on_exit=lambda c: setattr(c, "scraped_both", True)),
            FrankaWaypoint("lift_after_scrape", (s2[0], s2[1] + 0.030, 0.130), rot, 0.0055, tol=0.015, max_steps=18, speed=0.018),
            # Park pick
            FrankaWaypoint("park_plec_hi", (pl_xy[0], pl_xy[1], 0.130), rot, 0.0055, tol=0.015, max_steps=26, speed=0.018),
            FrankaWaypoint("park_plec", (pl_xy[0], pl_xy[1], 0.050), rot, 0.0055, tol=0.015, max_steps=22, speed=0.014),
            FrankaWaypoint("drop_plec", (pl_xy[0], pl_xy[1], 0.050), rot, 0.040, dwell=8, max_steps=14, speed=0.008),
            FrankaWaypoint("lift_after_drop", (pl_xy[0], pl_xy[1], 0.145), rot, 0.040, tol=0.016, max_steps=18, speed=0.018),
            # Grasp ONLY the Velcro strap (24mm wide x 24mm tall): full mid-height wrap + gentle transit + wide release!
            FrankaWaypoint("hover_velcro", (target_xy[0], target_xy[1], 0.115), rot_grip, 0.030, tol=0.006, ori_tol=0.05, dwell=4, max_steps=44, ori_weight=0.65),
            FrankaWaypoint("descend_velcro", (target_xy[0], target_xy[1], 0.0110), rot_grip, 0.030, tol=0.003, ori_tol=0.06, dwell=5, max_steps=42, speed=0.010, ori_weight=0.60),
            FrankaWaypoint("grasp_velcro", (target_xy[0], target_xy[1], 0.0110), rot_grip, 0.0040, dwell=14, max_steps=22, speed=0.006, ori_weight=0.60),
            FrankaWaypoint("lift_velcro_vertical", (target_xy[0], target_xy[1], 0.125), rot_grip, 0.0040, tol=0.014, dwell=4, max_steps=38, speed=0.007, ori_weight=0.60),
            FrankaWaypoint("above_pad", (pad_xy[0], pad_xy[1], 0.125), rot_grip, 0.0040, tol=0.008, dwell=4, max_steps=54, speed=0.008, ori_weight=0.60),
            FrankaWaypoint("fasten_velcro", (pad_xy[0], pad_xy[1], 0.028), rot_grip, 0.0040, tol=0.007, dwell=8, max_steps=36, speed=0.009, ori_weight=0.60, on_exit=lambda c: c.emit(0.015, "velcro_fasten_press")),
            FrankaWaypoint("release_velcro", (pad_xy[0], pad_xy[1], 0.028), rot_grip, 0.042, dwell=14, max_steps=20, speed=0.006, ori_weight=0.60),
            FrankaWaypoint("retract", (pad_xy[0], pad_xy[1], 0.17), rot_grip, 0.042, dwell=10, max_steps=28, speed=0.010),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        vidx, s1, s2, pad_xy, _ = _spec_params(ctx)
        p1 = obj_pos(ctx, "strap_1")
        p2 = obj_pos(ctx, "strap_2")
        p_vel, p_other = (p1, p2) if vidx == 0 else (p2, p1)
        other_start = s2 if vidx == 0 else s1
        xy_pad = float(np.hypot(p_vel[0] - pad_xy[0], p_vel[1] - pad_xy[1]))
        other_shift = float(np.hypot(p_other[0] - other_start[0], p_other[1] - other_start[1]))
        ok = ctx.scraped_both and (xy_pad < 0.062) and (p_vel[2] < 0.035) and (other_shift < 0.065)
        return ok, {"velcro_idx": vidx, "pad_xy_err_m": round(xy_pad, 4), "other_shift_m": round(other_shift, 4), "scraped_both": ctx.scraped_both}

    return BenchTaskDef(
        task_id="aud_05_velcro_scrape",
        modality="audio",
        robot_mode="franka_robotiq",
        title_en="Acoustic 50/50 Velcro-vs-Smooth Texture Scrape Identification & Fastening",
        title_zh="拨片刮擦两条视觉一致黑带听辨 50/50 魔术贴并粘贴固定",
        duration_s=18.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="scrape",
            prompt="An orange guitar pick scrapes across two black straps — one smooth and quiet, one rasping crisply across nylon Velcro hooks — then fastens the Velcro strap onto a pad.",
            mass_kg=0.05,
            texture_cutoff_hz=14500.0,
        ),
        contact_pairs=[
            ("plec_velcro", ("PlasticPlectrum",), ("StrapOne", "StrapTwo")),
            ("velcro_pad", ("StrapOne", "StrapTwo"), ("CablePad", "Table")),
        ],
        camera_eye=(1.18, -0.36, 0.54),
        camera_lookat=(0.46, 0.0, 0.08),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 20. aud_06_bimanual_zipper (ALOHA 2) — Canvas Zipper Pouch (Stochastic Snag Position & Occurrence!)
#     JD/Taobao SKU: MUJI/得力 藏青粗帆布黄铜齿拉链笔袋（随机卡布与否 + 随机卡布位置）
# ---------------------------------------------------------------------------
def _make_zipper_assets() -> tuple[str, str]:
    p = MeshAsset("ZipperPouch", kinematic=True)
    m_fab = p.mat("canvas_navy", (0.14, 0.22, 0.36), roughness=0.86, preset="cloth", tint_color=(0.22, 0.34, 0.56), uv_scale=(2.6, 2.6))
    m_brass = p.mat("zip_brass", (0.88, 0.72, 0.26), roughness=0.20, metallic=0.92)
    m_leather = p.mat("anchor_leather", (0.58, 0.36, 0.18), roughness=0.55, preset="walnut")

    p.add_beveled_box("pouch_body", (0.0, 0.0, 0.018), (0.115, 0.210, 0.036), m_fab, bevel=0.008)
    p.add_beveled_box("rail_px", (0.014, 0.0, 0.042), (0.016, 0.195, 0.012), m_fab, bevel=0.002)
    p.add_beveled_box("rail_nx", (-0.014, 0.0, 0.042), (0.016, 0.195, 0.012), m_fab, bevel=0.002)
    for idx in range(18):
        ty = -0.085 + idx * 0.010
        p.add_beveled_box(f"tooth_p_{idx}", (0.0068, ty, 0.045), (0.004, 0.004, 0.004), m_brass, bevel=0.0005)
        p.add_beveled_box(f"tooth_n_{idx}", (-0.0068, ty + 0.004, 0.045), (0.004, 0.004, 0.004), m_brass, bevel=0.0005)
    p.add_beveled_box("anchor_loop", (0.0, 0.105, 0.032), (0.032, 0.022, 0.024), m_leather, bevel=0.004)

    p.add_col_box("col_body", (0.0, 0.0, 0.018), (0.115, 0.210, 0.036))
    p.add_col_box("col_rpx", (0.017, 0.0, 0.042), (0.015, 0.195, 0.012))
    p.add_col_box("col_rnx", (-0.017, 0.0, 0.042), (0.015, 0.195, 0.012))
    p.add_col_box("col_loop", (0.0, 0.105, 0.032), (0.032, 0.022, 0.024))
    pouch_usd = p.export("aud_06_zipper_pouch_v2")

    z = MeshAsset("ZipperPull", mass_kg=0.025)
    z.set_friction(0.18, 0.14, 0.02)
    m_z = z.mat("slider_brass", (0.94, 0.76, 0.24), roughness=0.16, metallic=0.95)
    z.add_beveled_box("slider_core", (0.0, 0.0, 0.0), (0.010, 0.018, 0.010), m_z, bevel=0.0018)
    z.add_beveled_box("pull_tab", (0.0, 0.0, 0.016), (0.008, 0.022, 0.024), m_z, bevel=0.0022)
    z.add_col_box("col_core", (0.0, 0.0, 0.0), (0.010, 0.018, 0.010))
    z.add_col_box("col_tab", (0.0, 0.0, 0.016), (0.008, 0.022, 0.024))
    zip_usd = z.export("aud_06_zipper_pull")
    return pouch_usd, zip_usd


def task_aud_06_bimanual_zipper() -> BenchTaskDef:
    pouch_usd, zip_usd = _make_zipper_assets()
    def_pouch_pos = (0.44, 0.0, 0.0)
    def_zip_y_loc = 0.036

    def entities():
        return {
            "pouch": rigid_cfg("ZipperPouch", pouch_usd, def_pouch_pos, kinematic=True),
            "zipper": rigid_cfg("ZipperPull", zip_usd, (def_pouch_pos[0], def_pouch_pos[1] + def_zip_y_loc, 0.042)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        px = def_pouch_pos[0] + float(rng.uniform(-0.022, 0.022))
        py = def_pouch_pos[1] + float(rng.uniform(-0.016, 0.016))
        has_snag = bool(float(rng.random()) < 0.70)
        snag_y_loc = float(rng.uniform(-0.028, 0.006))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "pouch": pose7_from_xyzyaw(px, py, 0.0, 0.0),
                "zipper": pose7_from_xyzyaw(px, py + def_zip_y_loc, 0.042, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "pouch_xy": [round(px, 5), round(py, 5)],
                "has_snag": has_snag,
                "snag_y_loc_m": round(snag_y_loc, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "pouch_xy" in spec.params:
            px, py = float(spec.params["pouch_xy"][0]), float(spec.params["pouch_xy"][1])
            has_snag = bool(spec.params.get("has_snag", True))
            snag_y = float(spec.params.get("snag_y_loc_m", 0.002))
        else:
            px, py, has_snag, snag_y = def_pouch_pos[0], def_pouch_pos[1], True, 0.002
        return (px, py, 0.0), has_snag, snag_y

    def factory(ctx):
        pouch_pos, has_snag, snag_y = _spec_params(ctx)
        ctx.snag_reversed = False
        rl = aloha_top_down("left", yaw=0.0, pitch=0.0, device=ctx.device)
        rr = aloha_top_down("right", yaw=0.0, pitch=0.0, device=ctx.device)
        l_anchor = (pouch_pos[0] + 0.018, pouch_pos[1] + 0.112, 0.045)

        def on_zip(c, _k):
            c.custom_activity = 0.85
            c.custom_speed = 0.22

        def on_rev(c, _k):
            c.snag_reversed = True
            c.custom_activity = 0.75
            c.custom_speed = 0.14

        wps = [
            BimanualWaypoint(
                "approach_pouch",
                (pouch_pos[0] + 0.018, pouch_pos[1] + 0.112, 0.13), rl, 0.036,
                lambda c: obj_pos(c, "zipper") + np.array([0, 0, 0.09]), rr, 0.036,
                max_steps=44,
            ),
            BimanualWaypoint(
                "descend_anchor_and_tab",
                l_anchor, rl, 0.032,
                lambda c: obj_pos(c, "zipper") + np.array([0, 0, 0.018]), rr, 0.036,
                tol=0.006, max_steps=46, speed=0.012,
            ),
            BimanualWaypoint(
                "grasp_both",
                l_anchor, rl, 0.014,
                lambda c: obj_pos(c, "zipper") + np.array([0, 0, 0.018]), rr, 0.002,
                dwell=12, max_steps=20, speed=0.008, on_enter=lambda c: c.emit(0.008, "zip_grip"),
            ),
        ]
        if has_snag:
            wps += [
                BimanualWaypoint(
                    "pull_to_snag",
                    l_anchor, rl, 0.014,
                    (pouch_pos[0], pouch_pos[1] + snag_y, 0.060), rr, 0.002,
                    tol=0.012, dwell=4, max_steps=42, speed=0.009,
                    on_step=on_zip, on_exit=lambda c: c.emit(0.018, "cloth_snag_stall"),
                ),
                BimanualWaypoint(
                    "micro_reverse_clear_snag",
                    l_anchor, rl, 0.014,
                    (pouch_pos[0], pouch_pos[1] + snag_y + 0.022, 0.062), rr, 0.002,
                    tol=0.011, dwell=4, max_steps=26, speed=0.008,
                    on_step=on_rev, on_exit=lambda c: c.emit(0.010, "snag_cleared"),
                ),
            ]
        wps += [
            BimanualWaypoint(
                "pull_zip_closed",
                l_anchor, rl, 0.014,
                (pouch_pos[0], pouch_pos[1] - 0.075, 0.060), rr, 0.002,
                tol=0.012, dwell=6, max_steps=56, speed=0.010,
                on_step=on_zip, on_exit=lambda c: c.emit(0.016, "zip_closed_stop"),
            ),
            BimanualWaypoint("release", l_anchor, rl, 0.036, (pouch_pos[0], pouch_pos[1] - 0.075, 0.060), rr, 0.036, dwell=10, max_steps=16, speed=0.007),
            BimanualWaypoint("retract", (pouch_pos[0], pouch_pos[1] + 0.16, 0.16), rl, 0.036, (pouch_pos[0], pouch_pos[1] - 0.12, 0.16), rr, 0.036, dwell=12, max_steps=35, speed=0.015),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        pouch_pos, has_snag, snag_y = _spec_params(ctx)
        p = obj_pos(ctx, "zipper")
        snag_ok = (ctx.snag_reversed if has_snag else True)
        ok = snag_ok and (p[1] < pouch_pos[1] - 0.042) and (abs(p[0] - pouch_pos[0]) < 0.035)
        return ok, {"final_zip_pos": p.round(4).tolist(), "has_snag": has_snag, "snag_y_loc_m": round(snag_y, 4), "snag_reversed": ctx.snag_reversed}

    return BenchTaskDef(
        task_id="aud_06_bimanual_zipper",
        modality="audio",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Canvas Pouch Brass Zipper Pull with Stochastic Cloth-Snag Recovery",
        title_zh="双臂拉动帆布黄铜齿拉链笔袋（随机位置卡布听声微退解卡）",
        duration_s=10.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="scrape",
            prompt="Brass zipper teeth zip briskly along a navy canvas pencil pouch, reacting to any cloth snag with a brief micro-reversal before zipping smoothly shut.",
            mass_kg=0.06,
            texture_cutoff_hz=13500.0,
        ),
        contact_pairs=[
            ("zip_pouch", ("ZipperPull",), ("ZipperPouch",)),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, 0.0, 0.08),
        camera_fov=50.0,
    )


# ---------------------------------------------------------------------------
# 21. aud_07_bimanual_snap_latch (ALOHA 2) — Lock&Lock HPL806 (50/50 First-Try Click vs Audio-Triggered Retry!)
#     JD/Taobao SKU: 乐扣乐扣 HPL806 四面锁扣透明保鲜盒（50/50 随机首压成功 vs 闷响触发重对齐扣锁）
# ---------------------------------------------------------------------------
def _make_snap_latch_assets() -> tuple[str, str]:
    b = MeshAsset("BentoBox", kinematic=True)
    m_pp = b.mat("locklock_pp", (0.86, 0.92, 0.96), roughness=0.14, opacity=0.45, clearcoat=0.85, ior=1.49)
    m_lid = b.mat("locklock_lid", (0.92, 0.95, 0.98), roughness=0.22, opacity=0.68, clearcoat=0.65)
    m_gasket = b.mat("silicone_blue", (0.08, 0.52, 0.90), roughness=0.45)
    m_catch = b.mat("catch_slate", (0.24, 0.30, 0.36), roughness=0.42)

    b.add_beveled_box("box_body", (0.0, 0.0, 0.025), (0.125, 0.135, 0.050), m_pp, bevel=0.007)
    b.add_beveled_box("box_lid", (0.0, 0.0, 0.054), (0.130, 0.140, 0.008), m_lid, bevel=0.003)
    b.add_beveled_box("gasket_px", (0.060, 0.0, 0.049), (0.005, 0.126, 0.005), m_gasket, bevel=0.001)
    b.add_beveled_box("gasket_nx", (-0.060, 0.0, 0.049), (0.005, 0.126, 0.005), m_gasket, bevel=0.001)
    b.add_beveled_box("gasket_py", (0.0, 0.064, 0.049), (0.120, 0.005, 0.005), m_gasket, bevel=0.001)
    b.add_beveled_box("gasket_ny", (0.0, -0.064, 0.049), (0.120, 0.005, 0.005), m_gasket, bevel=0.001)

    b.add_beveled_box("guide_l", (0.034, -0.084, 0.027), (0.012, 0.032, 0.054), m_catch, bevel=0.002)
    b.add_beveled_box("guide_r", (-0.034, -0.084, 0.027), (0.012, 0.032, 0.054), m_catch, bevel=0.002)
    b.add_beveled_box("lock_stop", (0.0, -0.084, 0.006), (0.076, 0.032, 0.012), m_catch, bevel=0.002)
    b.add_beveled_box("front_lip", (0.0, -0.099, 0.027), (0.076, 0.006, 0.054), m_catch, bevel=0.0015)

    b.add_col_box("col_body", (0.0, 0.0, 0.025), (0.125, 0.135, 0.050))
    b.add_col_box("col_lid", (0.0, 0.0, 0.054), (0.130, 0.140, 0.008))
    b.add_col_box("col_gl", (0.034, -0.084, 0.027), (0.012, 0.032, 0.054))
    b.add_col_box("col_gr", (-0.034, -0.084, 0.027), (0.012, 0.032, 0.054))
    b.add_col_box("col_stop", (0.0, -0.084, 0.006), (0.076, 0.032, 0.012))
    b.add_col_box("col_front_lip", (0.0, -0.099, 0.027), (0.076, 0.006, 0.054))
    bento_usd = b.export("aud_07_bento_box")

    lt = MeshAsset("SnapLatchTab", mass_kg=0.024)
    lt.set_friction(0.55, 0.45, 0.04)
    m_wing = lt.mat("latch_blue_coral", (0.08, 0.56, 0.92), roughness=0.30, clearcoat=0.4)
    lt.add_beveled_box("tab", (0.0, 0.0, 0.0), (0.028, 0.014, 0.026), m_wing, bevel=0.003)
    lt.add_col_box("col_tab", (0.0, 0.0, 0.0), (0.028, 0.014, 0.026))
    latch_usd = lt.export("aud_07_snap_latch")
    return bento_usd, latch_usd


def task_aud_07_bimanual_snap_latch() -> BenchTaskDef:
    bento_usd, latch_usd = _make_snap_latch_assets()
    def_bento_pos = (0.44, 0.02, 0.0)
    def_latch_dy = -0.068
    def_latch_z = 0.071

    def entities():
        return {
            "bento": rigid_cfg("BentoBox", bento_usd, def_bento_pos, kinematic=True),
            "latch": rigid_cfg("SnapLatchTab", latch_usd, (def_bento_pos[0], def_bento_pos[1] + def_latch_dy, def_latch_z)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        bx = def_bento_pos[0] + float(rng.uniform(-0.020, 0.020))
        by = def_bento_pos[1] + float(rng.uniform(-0.014, 0.014))
        first_try_aligned = bool(int(rng.integers(0, 2)) == 1)
        miss_sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        # Keep >=52mm X offset during misaligned lid press so ALOHA GelSight housing (half-width 32mm) never clips the 28mm SnapLatchTab (14+32=46mm)!
        miss_dx = miss_sign * float(rng.uniform(0.052, 0.062))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "bento": pose7_from_xyzyaw(bx, by, 0.0, 0.0),
                "latch": pose7_from_xyzyaw(bx, by + def_latch_dy, def_latch_z, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.022),
            params={
                "bento_xy": [round(bx, 5), round(by, 5)],
                "first_try_aligned": first_try_aligned,
                "miss_dx_m": round(miss_dx, 4),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "bento_xy" in spec.params:
            bx, by = float(spec.params["bento_xy"][0]), float(spec.params["bento_xy"][1])
            first_ok = bool(spec.params.get("first_try_aligned", False))
            miss_dx = float(spec.params.get("miss_dx_m", 0.055))
        else:
            bx, by, first_ok, miss_dx = def_bento_pos[0], def_bento_pos[1], False, 0.055
        return (bx, by, 0.0), first_ok, miss_dx

    def factory(ctx):
        bento_pos, first_ok, miss_dx = _spec_params(ctx)
        ctx.attempt1_done = False
        ctx.snapped_click = False
        rl = aloha_top_down("left", yaw=0.0, pitch=-0.30, device=ctx.device)
        rr = aloha_top_down("right", yaw=0.0, pitch=-0.30, device=ctx.device)
        l_press = (bento_pos[0], bento_pos[1] + 0.02, 0.068)
        ly = bento_pos[1] + def_latch_dy

        wps = [
            BimanualWaypoint("approach_bento", (bento_pos[0], bento_pos[1] + 0.02, 0.15), rl, 0.012, (bento_pos[0] + (0.0 if first_ok else miss_dx), ly - 0.004, 0.14), rr, 0.036 if first_ok else 0.008, max_steps=42),
            BimanualWaypoint(
                "left_press_lid_steady", l_press, rl, 0.012, (bento_pos[0] + (0.0 if first_ok else miss_dx), ly - 0.004, 0.115), rr, 0.036 if first_ok else 0.008,
                tol=0.013, max_steps=38, speed=0.012, on_enter=lambda c: c.emit(0.006, "lid_stabilize"),
            ),
        ]
        if not first_ok:
            wps += [
                BimanualWaypoint(
                    "attempt1_misaligned_thud", l_press, rl, 0.012, (bento_pos[0] + miss_dx, ly, 0.068), rr, 0.008,
                    tol=0.012, dwell=8, max_steps=32, speed=0.011,
                    on_exit=lambda c: setattr(c, "attempt1_done", True) or c.emit(0.012, "misaligned_dull_thud"),
                ),
                BimanualWaypoint("lift_after_thud", l_press, rl, 0.012, (bento_pos[0] + miss_dx, ly, 0.132), rr, 0.038, tol=0.012, max_steps=22, speed=0.014),
                BimanualWaypoint("lift_realign_center", l_press, rl, 0.012, (bento_pos[0], ly, 0.132), rr, 0.038, tol=0.009, max_steps=28, speed=0.012),
            ]
        wps += [
            BimanualWaypoint("grasp_latch_tab", l_press, rl, 0.012, lambda c: obj_pos(c, "latch") + np.array([0, 0, 0.007]), rr, 0.038, tol=0.009, max_steps=32, speed=0.009),
            BimanualWaypoint("close_on_tab", l_press, rl, 0.012, lambda c: obj_pos(c, "latch") + np.array([0, 0, 0.007]), rr, 0.010, dwell=10, max_steps=18, speed=0.007),
            # Lift tab cleanly ABOVE box_lid top (z=0.058, tab bottom = R_z-0.020 -> R_z=0.084 clears rim by 6mm!), then drop squarely into [-0.096, -0.070] pocket!
            BimanualWaypoint("lift_clear_rim", l_press, rl, 0.012, (bento_pos[0], ly, 0.084), rr, 0.010, tol=0.008, max_steps=22, speed=0.009),
            BimanualWaypoint("flip_over_rim", l_press, rl, 0.012, (bento_pos[0], bento_pos[1] - 0.083, 0.084), rr, 0.010, tol=0.008, dwell=2, max_steps=26, speed=0.008),
            BimanualWaypoint(
                "snap_lock_click", l_press, rl, 0.012, (bento_pos[0], bento_pos[1] - 0.083, 0.029), rr, 0.010,
                tol=0.009, dwell=10, max_steps=40, speed=0.009,
                on_exit=lambda c: setattr(c, "snapped_click", True) or c.emit(0.032, "crisp_snap_latch_click"),
            ),
            BimanualWaypoint("release_in_pocket", l_press, rl, 0.012, (bento_pos[0], bento_pos[1] - 0.083, 0.029), rr, 0.036, dwell=8, max_steps=14, speed=0.008),
            BimanualWaypoint("lift_straight_clear", l_press, rl, 0.012, (bento_pos[0], bento_pos[1] - 0.083, 0.145), rr, 0.036, tol=0.014, max_steps=24, speed=0.015),
            BimanualWaypoint("release_and_retract", (bento_pos[0], bento_pos[1] + 0.08, 0.16), rl, 0.036, (bento_pos[0], bento_pos[1] - 0.14, 0.16), rr, 0.036, dwell=10, max_steps=34, speed=0.015),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        bento_pos, first_ok, _ = _spec_params(ctx)
        p = obj_pos(ctx, "latch")
        drop = def_latch_z - float(p[2])
        retry_ok = True if first_ok else ctx.attempt1_done
        ok = retry_ok and ctx.snapped_click and (abs(p[0] - bento_pos[0]) < 0.035) and (bento_pos[1] - 0.115 < p[1] < bento_pos[1] - 0.055) and (0.012 < p[2] < 0.048) and (drop > 0.022)
        return ok, {"first_try_aligned": first_ok, "final_latch_pos": p.round(4).tolist(), "latch_drop_m": round(drop, 4), "snapped_click": ctx.snapped_click}

    return BenchTaskDef(
        task_id="aud_07_bimanual_snap_latch",
        modality="audio",
        robot_mode="aloha_bimanual",
        title_en="Bimanual Lock&Lock Snap-Latch Locking (50/50 First-Try Click vs Audio Retry)",
        title_zh="双臂压稳乐扣保鲜盒并听声判断 50/50 首压扣锁或闷响纠错",
        duration_s=11.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="impact",
            prompt="A robotic arm presses a Lock&Lock plastic food container lid steady while the other arm listens for a crisp plastic snap-latch click or retries after a dull misaligned thud.",
            mass_kg=0.10,
            damping_scale=1.6,
        ),
        contact_pairs=[
            ("latch_bento", ("SnapLatchTab",), ("BentoBox",)),
            ("latch_table", ("SnapLatchTab",), ("Table",)),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, 0.0, 0.08),
        camera_fov=50.0,
    )


def get_tasks() -> list[BenchTaskDef]:
    return [
        task_aud_01_blind_pouring(),
        task_aud_02_weight_matched_shake(),
        task_aud_03_active_tap_crack(),
        task_aud_04_ratchet_click_dial(),
        task_aud_05_velcro_scrape(),
        task_aud_06_bimanual_zipper(),
        task_aud_07_bimanual_snap_latch(),
    ]

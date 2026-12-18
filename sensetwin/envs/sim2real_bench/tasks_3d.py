"""7 High-Poly 3D Geometry Manipulation Tasks — JD/Taobao Sim2Real v3 (6 Franka+Robotiq + 1 Left-Right ALOHA 2)."""
from __future__ import annotations

import math
import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import MeshAsset, bind_pbr_material
from sensetwin.envs.sim2real_bench.randomization import (
    EpisodeSpec,
    pose7_from_pos_quat,
    pose7_from_xyzyaw,
    rot2d_xy,
    sample_arm_joint_noise,
    transform_local_pt,
)
from sensetwin.envs.sim2real_bench.servos import aloha_top_down, rot_euler, top_down_franka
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
# 1. 3d_01_buzz_wire (Franka+Robotiq) — Real Purchasable Desktop 3D Buzz-Wire Kit
#    JD/Taobao SKU: 实木盒式电子火线冲击/电流急急棒 (Ø7.2mm不锈钢3D弯管 + 绝缘热缩起止区 + 蜂鸣灯/开关/一体U型柄托)
#    Randomization: 5 distinct 3D double-arch wire variants + continuous (dx, dy, yaw) fixture pose + arm start noise
# ---------------------------------------------------------------------------
BUZZ_WIRE_DEFAULT_ORIGIN = (0.475, 0.0, 0.0)
BUZZ_WIRE_VARIANTS = (
    "classic_s_arch",
    "mirror_s_arch",
    "high_crown_c",
    "rear_twin_camel",
    "triple_chicane",
)


def _buzz_wire_pt_local(u: float, variant_id: int = 0) -> tuple[float, float, float]:
    """C2-smooth 3D wire curve in fixture-local frame (centered at x=0, y=0) for 5 distinct bent-wire courses."""
    y = -0.156 + 0.312 * u
    s = max(0.0, min(1.0, (u - 0.16) / 0.68))
    if s <= 0.0 or s >= 1.0:
        return (0.0, y, 0.148)
    env = math.sin(math.pi * s) ** 2
    s1 = math.sin(math.pi * s)
    s2 = math.sin(2.0 * math.pi * s)
    s3 = math.sin(3.0 * math.pi * s)
    vid = int(variant_id) % len(BUZZ_WIRE_VARIANTS)
    if vid == 0:
        # Classic asymmetric S-wave + double arch
        x = 0.044 * s2 * s1
        z = 0.148 + 0.036 * env + 0.020 * s3 * env + 0.008 * s2 * env
    elif vid == 1:
        # Mirror-phase S-wave + reversed peak heights (opposite wrist yaw sequence!)
        x = -0.044 * s2 * s1
        z = 0.148 + 0.038 * env - 0.018 * s3 * env - 0.010 * s2 * env
    elif vid == 2:
        # Forward +X deep C-bow with high cathedral central arch
        x = 0.044 * env + 0.010 * s3 * env
        z = 0.148 + 0.058 * env - 0.008 * s2 * env
    elif vid == 3:
        # Rearward -X C-bow with twin camelback humps & central saddle dip
        x = -0.040 * env + 0.012 * s2 * s1
        z = 0.148 + 0.028 * env + 0.026 * (s2 * s2) * s1
    else:
        # 3-lobe chicane wave + rising tilted ridge
        x = 0.028 * s3 * s1
        z = 0.148 + 0.040 * env + 0.018 * s2 * env
    return (x, y, z)


def _buzz_wire_yaw_local(u: float, variant_id: int = 0) -> float:
    """Fixture-local Z wrist yaw [rad] keeping the brass ring plane perpendicular to the 3D wire XY tangent."""
    du = 0.008
    p0 = _buzz_wire_pt_local(max(0.0, u - du), variant_id)
    p1 = _buzz_wire_pt_local(min(1.0, u + du), variant_id)
    tx = p1[0] - p0[0]
    ty = p1[1] - p0[1]
    return -math.atan2(tx, max(ty, 1e-6))


_BUZZ_WIRE_CACHE: dict[int, tuple[str, str]] = {}


def _make_buzz_wire_assets(variant_id: int = 0) -> tuple[str, str]:
    vid = int(variant_id) % len(BUZZ_WIRE_VARIANTS)
    if vid in _BUZZ_WIRE_CACHE:
        return _BUZZ_WIRE_CACHE[vid]

    # Fixture modeled cleanly around local origin (0, 0, 0) so (x, y, yaw) hot-reset rotates around box center!
    f = MeshAsset("BuzzWireFixture", kinematic=True)
    m_beech = f.mat("beech_box", (0.74, 0.55, 0.35), roughness=0.42, clearcoat=0.18, preset="birch", uv_scale=(1.6, 1.6))
    m_deck = f.mat("acrylic_panel", (0.11, 0.12, 0.14), roughness=0.28, metallic=0.15, clearcoat=0.35)
    m_rubber = f.mat("rubber_insul", (0.08, 0.08, 0.09), roughness=0.78, metallic=0.0)
    m_cradle = f.mat("anodized_cradle", (0.16, 0.17, 0.20), roughness=0.38, metallic=0.78)
    m_brass = f.mat("brass_flange", (0.88, 0.70, 0.24), roughness=0.22, metallic=0.92)
    m_chrome = f.mat("steel_wire", (0.86, 0.89, 0.93), roughness=0.14, metallic=0.96)
    m_screw = f.mat("m3_steel", (0.78, 0.80, 0.84), roughness=0.22, metallic=0.94)
    m_start_band = f.mat("start_band_green", (0.14, 0.62, 0.30), roughness=0.32, metallic=0.45)
    m_end_band = f.mat("end_band_gold", (0.90, 0.66, 0.14), roughness=0.26, metallic=0.65)

    # 1. Minimalist functional beechwood base (380 x 156 x 34 mm) + rubber feet + clean matte top plate + 4 M3 screws
    #    (Zero decorative switches/LEDs — clean 1:1 Sim2Real tabletop fixture!)
    for fi_idx, (sx, sy) in enumerate([(-0.062, -0.172), (0.062, -0.172), (-0.062, 0.172), (0.062, 0.172)]):
        f.add_lathe(
            f"foot_{fi_idx}",
            [(0.0, 0.0), (0.008, 0.0), (0.008, 0.003), (0.0, 0.003)],
            m_rubber, center=(sx, sy, 0.0), segments=20,
        )
    f.add_beveled_box("base_wood", (0.0, 0.0, 0.020), (0.156, 0.380, 0.034), m_beech, bevel=0.004)
    f.add_beveled_box("base_panel", (0.0, 0.0, 0.037), (0.132, 0.354, 0.004), m_deck, bevel=0.0012)
    for idx_sc, (sx, sy) in enumerate([(-0.056, -0.166), (0.056, -0.166), (-0.056, 0.166), (0.056, 0.166)]):
        f.add_lathe(
            f"panel_screw_{idx_sc}",
            [(0.0, 0.039), (0.0034, 0.039), (0.0034, 0.0408), (0.0022, 0.0414), (0.0, 0.0414)],
            m_screw, center=(sx, sy, 0.0), segments=18,
        )
    f.add_col_box("col_base", (0.0, 0.0, 0.0195), (0.156, 0.380, 0.039))

    # 2. Continuous bent Ø7.2mm (r=3.6mm) stainless chrome wire rising from two brass hex-flange mounts on the panel!
    p0 = _buzz_wire_pt_local(0.0, vid)
    p1 = _buzz_wire_pt_local(1.0, vid)
    r_bend = 0.016
    for tag, y_end in (("mount_start", p0[1] - r_bend), ("mount_end", p1[1] + r_bend)):
        f.add_lathe(
            f"{tag}_flange",
            [(0.0, 0.039), (0.0155, 0.039), (0.0155, 0.0435), (0.0105, 0.046), (0.0085, 0.046), (0.0085, 0.055), (0.0055, 0.057), (0.0, 0.057)],
            m_brass, center=(0.0, y_end, 0.0), segments=6,
        )
        f.add_col_cylinder(f"col_{tag}", (0.0, y_end, 0.092), 0.009, 0.106)

    full_wire_pts = []
    for k in range(6):
        zk = 0.042 + (p0[2] - r_bend - 0.042) * (k / 5.0)
        full_wire_pts.append((0.0, p0[1] - r_bend, zk))
    for k in range(1, 9):
        ang = (math.pi * 0.5) * (k / 8.0)
        full_wire_pts.append((0.0, p0[1] - r_bend * math.cos(ang), p0[2] - r_bend + r_bend * math.sin(ang)))
    for i in range(1, 96):
        full_wire_pts.append(_buzz_wire_pt_local(i / 96.0, vid))
    for k in range(1, 9):
        ang = (math.pi * 0.5) * (k / 8.0)
        full_wire_pts.append((0.0, p1[1] + r_bend * math.sin(ang), p1[2] - r_bend + r_bend * math.cos(ang)))
    for k in range(1, 6):
        zk = (p1[2] - r_bend) - (p1[2] - r_bend - 0.042) * (k / 5.0)
        full_wire_pts.append((0.0, p1[1] + r_bend, zk))
    f.add_tube_sweep("wire_smooth", full_wire_pts, 0.0036, m_chrome, segments=24, closed_loop=False, cap_ends=True)

    # Matte-black insulated heat-shrink rubber sleeves at start & end safe zones + colored start/finish indicator bands
    for tag, u_a, u_b in (("insul_start", 0.005, 0.148), ("insul_end", 0.852, 0.995)):
        sl_pts = [_buzz_wire_pt_local(u_a + (u_b - u_a) * (k / 10.0), vid) for k in range(11)]
        f.add_tube_sweep(tag, sl_pts, 0.0048, m_rubber, segments=20, closed_loop=False, cap_ends=True)
    for tag, u_a, u_b, mat_b in (
        ("band_start", 0.136, 0.150, m_start_band),
        ("band_end", 0.850, 0.864, m_end_band),
    ):
        b_pts = [_buzz_wire_pt_local(u_a + (u_b - u_a) * (k / 4.0), vid) for k in range(5)]
        f.add_tube_sweep(tag, b_pts, 0.0052, mat_b, segments=20, closed_loop=False, cap_ends=True)

    # Bare metallic wire collision capsules ONLY in the uninsulated active zone u in [0.15, 0.85]!
    n_col_seg = 36
    for i in range(n_col_seg):
        ua = 0.15 + 0.70 * (i / n_col_seg)
        ub = 0.15 + 0.70 * ((i + 1) / n_col_seg)
        f.add_col_capsule(f"wire_col_{i}", _buzz_wire_pt_local(ua, vid), _buzz_wire_pt_local(ub, vid), 0.0035)

    # 4. Solid 1-piece machined anodized U-Fork Collar Cradles (post rises directly into cantilever arm & welded U-bracket!)
    u_start, u_end = 0.055, 0.945
    p_s, p_e = _buzz_wire_pt_local(u_start, vid), _buzz_wire_pt_local(u_end, vid)
    z_shelf_top = p_s[2] + 0.0418
    z_shelf_c = z_shelf_top - 0.0022
    x_rear = -0.056
    lip_h = 0.0040
    for tag, pc, dir_open in (("cradle_start", p_s, +1.0), ("cradle_end", p_e, -1.0)):
        yc = pc[1]
        y_back = yc - dir_open * 0.0175
        # Rear anodized post aligned directly under cantilever arm at (x_rear, y_back) — zero floating gap!
        f.add_lathe(
            f"{tag}_post",
            [(0.0, 0.039), (0.0085, 0.039), (0.0085, 0.0435), (0.0048, 0.0455), (0.0048, z_shelf_top + 0.0005), (0.0, z_shelf_top + 0.0005)],
            m_cradle, center=(x_rear, y_back, 0.0), segments=24,
        )
        # Flush cantilever arm joining post center (x_rear, y_back) cleanly into the rear bridge bar
        arm_dx = abs(x_rear) + 0.004
        f.add_beveled_box(f"{tag}_arm", (x_rear * 0.5, y_back, z_shelf_c), (arm_dx, 0.0076, 0.0044), m_cradle, bevel=0.0007)
        # Solid rear bridge bar fusing left & right prongs into ONE continuous machined U-bracket
        f.add_beveled_box(f"{tag}_bridge", (0.0, y_back, z_shelf_c), (0.0450, 0.0064, 0.0044), m_cradle, bevel=0.0007)
        # Wide solid U-fork floor prongs extending flush to outer walls (inner throat = 18.4mm, outer edge = +/-22.5mm)
        for side_s, sgn in (("L", -1.0), ("R", +1.0)):
            sx_prong = sgn * 0.01585
            f.add_beveled_box(f"{tag}_prong_{side_s}", (sx_prong, yc, z_shelf_c), (0.0133, 0.033, 0.0044), m_cradle, bevel=0.0006)
            f.add_col_box(f"col_{tag}_prong_{side_s}", (sx_prong, yc, z_shelf_c), (0.0133, 0.033, 0.0044))
            # Outer locating rim fused 1.0mm down into prong floor (37.8mm inner pocket for Ø28.4mm collar!)
            x_wall = sgn * 0.0207
            f.add_beveled_box(f"{tag}_wall_{side_s}", (x_wall, yc, z_shelf_top + lip_h * 0.5 - 0.0005), (0.0036, 0.033, lip_h + 0.0010), m_cradle, bevel=0.0005)
            f.add_col_box(f"col_{tag}_wall_{side_s}", (x_wall, yc, z_shelf_top + lip_h * 0.5), (0.0036, 0.032, lip_h))
        # Back stop lip fused flush onto rear bridge bar
        f.add_beveled_box(f"{tag}_back", (0.0, y_back, z_shelf_top + lip_h * 0.5 - 0.0005), (0.0450, 0.0044, lip_h + 0.0010), m_cradle, bevel=0.0005)
        f.add_col_box(f"col_{tag}_back", (0.0, y_back, z_shelf_top + lip_h * 0.5), (0.0450, 0.0044, lip_h))

    fixture_usd = f.export(f"3d_01_buzz_wire_fixture_v{vid}")

    # 5. Authentic Buzz-Wire Wand (shared across all 5 wire variants)
    w = MeshAsset("BuzzRingWand", mass_kg=0.058)
    w.set_friction(2.20, 2.00, 0.02)
    m_w_handle = w.mat("wand_beech", (0.70, 0.49, 0.29), roughness=0.36, clearcoat=0.24, preset="birch")
    m_w_brass = w.mat("wand_brass", (0.93, 0.75, 0.27), roughness=0.16, metallic=0.94)
    w.add_lathe(
        "handle_neck",
        [(0.0, 0.050), (0.0092, 0.050), (0.0094, 0.068), (0.0, 0.068)],
        m_w_handle, segments=36,
    )
    # Symmetric chamfered 16.8x16.8mm beechwood dowel handle (prevents lateral V-wedging inside 4-bar Robotiq pads during ±60° wrist yaw!)
    w.add_beveled_box("handle_grip", (0.0, 0.0, 0.093), (0.0168, 0.0168, 0.050), m_w_handle, bevel=0.0036)
    w.add_lathe(
        "handle_pommel",
        [(0.0, 0.118), (0.0112, 0.118), (0.0118, 0.122), (0.0112, 0.127), (0.0082, 0.130), (0.0040, 0.132), (0.0, 0.1325)],
        m_w_handle, segments=40,
    )
    w.add_lathe(
        "ferrule_collar",
        [(0.0, 0.042), (0.0142, 0.042), (0.0142, 0.0475), (0.0125, 0.0495), (0.0095, 0.0505), (0.0, 0.0505)],
        m_w_brass, segments=48,
    )
    w.add_lathe("stem", [(0.0, 0.0190), (0.0032, 0.0190), (0.0032, 0.0425), (0.0, 0.0425)], m_w_brass, segments=24)
    R_ring = 0.0200
    ring_pts = [
        (R_ring * math.cos(2.0 * math.pi * i / 48.0), 0.0, R_ring * math.sin(2.0 * math.pi * i / 48.0))
        for i in range(48)
    ]
    w.add_tube_sweep("ring_torus", ring_pts, 0.0020, m_w_brass, segments=20, closed_loop=True)
    w.add_col_box("col_handle", (0.0, 0.0, 0.093), (0.0168, 0.0168, 0.050))
    w.add_col_cylinder("col_pommel", (0.0, 0.0, 0.124), 0.0116, 0.0120)
    w.add_col_cylinder("col_collar", (0.0, 0.0, 0.046), 0.0142, 0.0080)
    w.add_col_cylinder("col_stem", (0.0, 0.0, 0.0308), 0.0032, 0.0210)
    for i in range(16):
        a0 = 2.0 * math.pi * i / 16.0
        a1 = 2.0 * math.pi * (i + 1) / 16.0
        w.add_col_capsule(
            f"ring_col_{i}",
            (R_ring * math.cos(a0), 0.0, R_ring * math.sin(a0)),
            (R_ring * math.cos(a1), 0.0, R_ring * math.sin(a1)),
            0.0020,
        )
    wand_usd = w.export("3d_01_buzz_wand")
    _BUZZ_WIRE_CACHE[vid] = (fixture_usd, wand_usd)
    return fixture_usd, wand_usd


def task_3d_01_buzz_wire() -> BenchTaskDef:
    u_start, u_end = 0.055, 0.945

    def entities_variant(variant_id: int = 0):
        fixture_usd, wand_usd = _make_buzz_wire_assets(variant_id)
        p_s_world = transform_local_pt(BUZZ_WIRE_DEFAULT_ORIGIN, 0.0, _buzz_wire_pt_local(u_start, variant_id))
        return {
            "fixture": rigid_cfg("BuzzWireFixture", fixture_usd, BUZZ_WIRE_DEFAULT_ORIGIN, kinematic=True),
            "wand": rigid_cfg("BuzzRingWand", wand_usd, p_s_world),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(BUZZ_WIRE_VARIANTS)
        fx = BUZZ_WIRE_DEFAULT_ORIGIN[0] + float(rng.uniform(-0.028, 0.028))
        fy = BUZZ_WIRE_DEFAULT_ORIGIN[1] + float(rng.uniform(-0.035, 0.035))
        fyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        wand_p = transform_local_pt((fx, fy, 0.0), fyaw, _buzz_wire_pt_local(u_start, vid))
        speed_scale = float(rng.uniform(0.92, 1.08))
        recov = bool(rng.random() < 0.25)
        hover_dx = float(rng.uniform(-0.008, 0.008)) if recov else 0.0
        hover_dy = float(rng.uniform(-0.008, 0.008)) if recov else 0.0
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "fixture": pose7_from_xyzyaw(fx, fy, 0.0, fyaw),
                "wand": pose7_from_xyzyaw(wand_p[0], wand_p[1], wand_p[2], fyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.030),
            params={
                "variant_name": BUZZ_WIRE_VARIANTS[vid],
                "fixture_xy": [round(fx, 5), round(fy, 5)],
                "fixture_yaw_deg": round(math.degrees(fyaw), 3),
                "hover_jitter_xy": [round(hover_dx, 5), round(hover_dy, 5)],
            },
            speed_scale=speed_scale,
            recovery_injected=recov,
        )

    def _spec_frame(ctx) -> tuple[int, tuple[float, float, float], float, float, np.ndarray]:
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(BUZZ_WIRE_VARIANTS) if spec is not None else 0
        if spec is not None and "fixture_xy" in spec.params:
            fx, fy = float(spec.params["fixture_xy"][0]), float(spec.params["fixture_xy"][1])
            fyaw = math.radians(float(spec.params.get("fixture_yaw_deg", 0.0)))
            sp_scale = float(spec.speed_scale)
            hj = spec.params.get("hover_jitter_xy", [0.0, 0.0])
            hover_jit = np.array([float(hj[0]), float(hj[1]), 0.0], dtype=np.float64)
        else:
            fx, fy = BUZZ_WIRE_DEFAULT_ORIGIN[0], BUZZ_WIRE_DEFAULT_ORIGIN[1]
            fyaw = 0.0
            sp_scale = 1.0
            hover_jit = np.zeros(3, dtype=np.float64)
        return vid, (fx, fy, 0.0), fyaw, sp_scale, hover_jit

    def factory(ctx):
        vid, fix_origin, fyaw, sp_scale, hover_jit = _spec_frame(ctx)

        def _pt_world(u: float) -> tuple[float, float, float]:
            return transform_local_pt(fix_origin, fyaw, _buzz_wire_pt_local(u, vid))

        def _yaw_world(u: float) -> float:
            return fyaw + _buzz_wire_yaw_local(u, vid)

        wand_start = _pt_world(u_start)
        wand_finish = _pt_world(u_end)

        ctx.wire_max_force = 0.0
        ctx.ring_min_y = 1.0
        ctx.ring_max_y = -1.0
        ctx.max_abs_yaw_deg = 0.0
        ctx.tool_int = np.array([0.006, 0.0, 0.016], dtype=np.float64)
        ctx.grasp_z_off = 0.077
        ctx.desc_k = 0
        ctx.spline_k = 0
        ctx.lift_k = 0
        ctx.seat_k = 0
        ctx.seat_xy_trim = np.zeros(2, dtype=np.float64)

        rot_base = top_down_franka(yaw=fyaw, device=ctx.device)
        z_init = 0.077
        z_hover_clear = 0.138  # glides horizontally at z~0.363m (82mm ABOVE 0.281m pommel top — zero approach smack!)
        z_lift = 0.0080
        w_open = 0.034   # generous 72mm jaw opening (~24mm clearance per side around 23.6mm pommel!)
        w_grip = 0.0040  # firm balanced pinch on symmetric 16.8x16.8mm beechwood dowel (zero slip, zero lateral wedging!)
        n_desc = 20
        n_lift = 12
        n_track = int(np.clip(round(172.0 / max(0.75, sp_scale)), 156, 188))
        n_seat = 16

        # Uniform 3D arc-length parameterization in world frame for this variant & pose
        _u_grid = np.linspace(u_start, u_end, 401)
        _pts_grid = np.array([_pt_world(float(ug)) for ug in _u_grid], dtype=np.float64)
        _seg_len = np.linalg.norm(np.diff(_pts_grid, axis=0), axis=1)
        _arc_s = np.concatenate([[0.0], np.cumsum(_seg_len)])
        _arc_s /= max(float(_arc_s[-1]), 1e-9)

        def _servo_tool_cmd(c, tool_des: np.ndarray, *, integrate: bool = True, vel_ff: np.ndarray | None = None) -> np.ndarray:
            """Anti-windup collocated tool-point P+I+FF gravity-sag compensator (<1.5mm dynamic tracking)."""
            tp = c.servo.tool_pos()[0].detach().cpu().numpy().astype(np.float64)
            err = tool_des - tp
            if integrate and float(np.linalg.norm(err)) < 0.028:
                c.tool_int = np.clip(
                    c.tool_int + 0.10 * np.clip(err, -0.015, 0.015),
                    np.array([-0.015, -0.015, -0.015]),
                    np.array([0.020, 0.015, 0.020]),
                )
            ff = vel_ff if vel_ff is not None else np.zeros(3, dtype=np.float64)
            return tool_des + c.tool_int + 0.65 * np.clip(err, -0.018, 0.018) + ff

        def cal_wand_grasp(c):
            wp = obj_pos(c, "wand")
            tp = c.servo.tool_pos()[0].detach().cpu().numpy().astype(np.float64)
            c.grasp_z_off = float(np.clip(tp[2] - wp[2], 0.058, 0.095))

        def _z_bias_for_u(u: float) -> float:
            if u < 0.125 or u > 0.830:
                return z_lift
            if u < 0.175:
                return z_lift * (0.175 - u) / 0.050
            if u > 0.760:
                return z_lift * (u - 0.760) / 0.070
            return 0.0

        def _spline_u(k: int) -> float:
            frac = max(0.0, min(1.0, k / float(max(1, n_track - 1))))
            ramp = 0.08
            if frac < ramp:
                s_arc = 0.5 * (frac * frac) / (ramp * (1.0 - ramp))
            elif frac > 1.0 - ramp:
                rem = 1.0 - frac
                s_arc = 1.0 - 0.5 * (rem * rem) / (ramp * (1.0 - ramp))
            else:
                s_arc = (frac - 0.5 * ramp) / (1.0 - ramp)
            return float(np.interp(max(0.0, min(1.0, s_arc)), _arc_s, _u_grid))

        def _spline_tool_des(c, k: int) -> np.ndarray:
            u = _spline_u(k)
            pt = _pt_world(u)
            return np.array([pt[0], pt[1], pt[2] + c.grasp_z_off + _z_bias_for_u(u)], dtype=np.float64)

        def track_wire_step(c, k: int):
            c.spline_k = k + 1
            f_wire = c.pair_forces.get("wire_ring", 0.0)
            c.wire_max_force = max(c.wire_max_force, f_wire)
            p = obj_pos(c, "wand")
            if p[2] > 0.11:
                _, y_loc = rot2d_xy(-fyaw, float(p[0]) - fix_origin[0], float(p[1]) - fix_origin[1])
                c.ring_min_y = min(c.ring_min_y, float(y_loc))
                c.ring_max_y = max(c.ring_max_y, float(y_loc))

        def hover_pos(c):
            return _servo_tool_cmd(c, obj_pos(c, "wand") + hover_jit + np.array([0.0, 0.0, z_init + z_hover_clear]), integrate=True)

        def descend_pos(c):
            frac = min(1.0, (c.desc_k + 1) / float(n_desc))
            z_cur = z_init + z_hover_clear * (1.0 - frac)
            return _servo_tool_cmd(c, obj_pos(c, "wand") + hover_jit * (1.0 - frac) + np.array([0.0, 0.0, z_cur]), integrate=True)

        def grasp_pos(c):
            return _servo_tool_cmd(c, obj_pos(c, "wand") + np.array([0.0, 0.0, z_init]), integrate=True)

        def lift_pos(c):
            frac = min(1.0, (c.lift_k + 1) / float(n_lift))
            return _servo_tool_cmd(c, np.array([wand_start[0], wand_start[1], wand_start[2] + c.grasp_z_off + z_lift * frac]))

        def spline_pos(c):
            p_cur = _spline_tool_des(c, c.spline_k)
            p_nxt = _spline_tool_des(c, min(n_track - 1, c.spline_k + 1))
            return _servo_tool_cmd(c, p_cur, vel_ff=0.85 * (p_nxt - p_cur))

        def spline_rot(c):
            u = _spline_u(c.spline_k)
            yaw_u = _yaw_world(u)
            c.max_abs_yaw_deg = max(c.max_abs_yaw_deg, abs(math.degrees(yaw_u)))
            return top_down_franka(yaw=yaw_u, device=c.device)

        def cal_seat_trim(c):
            wp = obj_pos(c, "wand")
            c.seat_xy_trim = np.clip(np.array(wand_finish[:2]) - wp[:2], -0.009, 0.009)

        def seat_pos(c):
            frac = min(1.0, (c.seat_k + 1) / float(n_seat))
            z_cur = z_lift * (1.0 - frac) + 0.0003 * frac
            xy_trim = c.seat_xy_trim * min(1.0, frac * 2.0)
            return _servo_tool_cmd(
                c,
                np.array([
                    wand_finish[0] + xy_trim[0],
                    wand_finish[1] + xy_trim[1],
                    wand_finish[2] + c.grasp_z_off + z_cur,
                ]),
            )

        def release_pos(c):
            return _servo_tool_cmd(
                c,
                np.array([
                    wand_finish[0] + c.seat_xy_trim[0],
                    wand_finish[1] + c.seat_xy_trim[1],
                    wand_finish[2] + c.grasp_z_off + 0.0005,
                ]),
            )

        def retract_pos(c):
            return _servo_tool_cmd(
                c,
                np.array([
                    wand_finish[0] + c.seat_xy_trim[0],
                    wand_finish[1] + c.seat_xy_trim[1],
                    wand_finish[2] + c.grasp_z_off + 0.090,
                ]),
                integrate=False,
            )

        wps = [
            FrankaWaypoint(
                "hover_wand", hover_pos, rot_base, w_open,
                tol=0.015, ori_tol=0.08, dwell=2, max_steps=30, speed=0.025, ori_weight=0.45,
            ),
            FrankaWaypoint(
                "descend_wand", descend_pos, rot_base, w_open,
                tol=-1.0, max_steps=n_desc, speed=0.018, ori_weight=0.40,
                on_step=lambda c, k: setattr(c, "desc_k", k + 1),
            ),
            FrankaWaypoint(
                "grasp_wand", grasp_pos, rot_base, w_grip,
                tol=-1.0, max_steps=10, speed=0.018, ori_weight=0.35,
                on_enter=lambda c: c.emit(0.004, "grip_wand"),
                on_exit=cal_wand_grasp,
            ),
            FrankaWaypoint(
                "lift_clear_start", lift_pos, rot_base, w_grip,
                tol=-1.0, max_steps=n_lift, speed=0.018, ori_weight=0.45,
                on_step=lambda c, k: setattr(c, "lift_k", k + 1),
            ),
            FrankaWaypoint(
                "track_3d_wire", spline_pos, spline_rot, w_grip,
                tol=-1.0, max_steps=n_track, speed=0.022, ori_weight=0.50,
                on_step=track_wire_step,
            ),
            FrankaWaypoint(
                "seat_finish_cradle", seat_pos, rot_base, w_grip,
                tol=-1.0, max_steps=n_seat, speed=0.018, ori_weight=0.45,
                on_enter=cal_seat_trim,
                on_step=lambda c, k: (setattr(c, "seat_k", k + 1), track_wire_step(c, n_track - 1)),
                on_exit=lambda c: c.emit(0.007, "park_cradle_click"),
            ),
            FrankaWaypoint(
                "release_wand", release_pos, rot_base, 0.028,
                tol=-1.0, max_steps=10, speed=0.018, ori_weight=0.40,
            ),
            FrankaWaypoint(
                "retract_finish", retract_pos, rot_base, 0.028,
                tol=0.026, dwell=10, max_steps=28, speed=0.020, ori_weight=0.40,
            ),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        vid, fix_origin, fyaw, _, _ = _spec_frame(ctx)
        wand_finish = transform_local_pt(fix_origin, fyaw, _buzz_wire_pt_local(u_end, vid))
        p = obj_pos(ctx, "wand")
        up_z = float(quat_up_z(obj_quat_xyzw(ctx, "wand")))
        tracked_span = ctx.ring_max_y - ctx.ring_min_y
        end_err = float(np.linalg.norm(p[:2] - np.array(wand_finish[:2])))
        z_err = abs(float(p[2]) - float(wand_finish[2]))
        ok = (
            (ctx.ring_max_y > 0.10)
            and (tracked_span > 0.22)
            and (ctx.wire_max_force < 0.8)
            and (end_err < 0.018)
            and (z_err < 0.008)
            and (up_z > 0.95)
        )
        return ok, {
            "variant": BUZZ_WIRE_VARIANTS[vid],
            "final_wand_pos": p.round(4).tolist(),
            "ring_min_y_loc": round(ctx.ring_min_y, 4),
            "ring_max_y_loc": round(ctx.ring_max_y, 4),
            "tracked_span_m": round(tracked_span, 4),
            "max_wire_force_n": round(ctx.wire_max_force, 3),
            "max_wrist_yaw_deg": round(ctx.max_abs_yaw_deg, 1),
            "finish_park_xy_err_mm": round(end_err * 1000.0, 2),
            "finish_park_z_err_mm": round(z_err * 1000.0, 2),
            "final_wand_up_z": round(up_z, 3),
        }

    return BenchTaskDef(
        task_id="3d_01_buzz_wire",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="3D Buzz-Wire Zero-Contact Ring Tracking",
        title_zh="三维金属弯曲路径无接触跟踪（桌面实木火线冲击）",
        duration_s=11.0,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(BUZZ_WIRE_VARIANTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            prompt="A robotic gripper lifts a wooden-handled brass ring wand from its cradle, guides it smoothly along a curved 3D stainless steel buzz-wire without touching it, and gently parks the brass collar back into the finish cradle with a light metallic click.",
            mass_kg=0.06,
            damping_scale=0.65,
        ),
        contact_pairs=[
            ("wire_ring", ("BuzzWireFixture/Collision/wire_col_",), ("BuzzRingWand/Collision/ring_col_",)),
            ("wand_cradle", ("BuzzRingWand/Collision/col_collar",), ("BuzzWireFixture/Collision/col_cradle_",)),
            ("wand_table", ("BuzzRingWand",), ("Table", "BuzzWireFixture")),
        ],
        camera_eye=(1.14, -0.34, 0.56),
        camera_lookat=(0.47, 0.0, 0.14),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 2. 3d_02_hang_mug (Franka+Robotiq) — Walnut Mug Tree + IKEA White Ceramic Mug
# ---------------------------------------------------------------------------
def _apply_mug_and_rack_finish(stage: Usd.Stage):
    root = "/World/envs/env_0"
    walnut_mat = bind_pbr_material(
        stage, f"{root}/LabStudio/MatRackWalnut",
        (0.45, 0.28, 0.15), roughness=0.38, clearcoat=0.28, clearcoat_roughness=0.22,
        preset="walnut", uv_scale=(1.2, 1.2),
    )
    tip_mat = bind_pbr_material(stage, f"{root}/LabStudio/MatRackTip", (0.22, 0.09, 0.03), roughness=0.34, clearcoat=0.25)
    rack = stage.GetPrimAtPath(f"{root}/MugRack/Product/Visual")
    if rack:
        for prim in list(Usd.PrimRange(rack)):
            if prim.IsA(UsdGeom.Mesh):
                uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
                if uv and prim.GetName() != "Base":
                    vals = np.asarray(uv.Get()).copy()
                    if vals.ndim == 2 and vals.shape[1] == 2:
                        uv.Set(vals[:, ::-1].copy())
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(walnut_mat)
            elif prim.IsA(UsdGeom.Sphere):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(tip_mat)

    mug = stage.GetPrimAtPath(f"{root}/CeramicMug/Product/Visual")
    if mug:
        glaze_mat = bind_pbr_material(
            stage, f"{root}/LabStudio/MatMugGlaze",
            (0.92, 0.90, 0.85), roughness=0.14, clearcoat=0.45, clearcoat_roughness=0.08,
        )
        for prim in list(Usd.PrimRange(mug)):
            if prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(glaze_mat)


def task_3d_02_hang_mug(*, rolling_mm: float | None = None) -> BenchTaskDef:
    from sensetwin.content.daily_product_assets import (
        build_product,
        mug_geometry,
    )
    from sensetwin.sim.backends.newton_materials import bind_materials
    from .hang_mug_materials import hang_mug_materials

    materials = hang_mug_materials(rolling_mm)
    rack_usd = build_product("rack", "", 1.0)
    mass_scale = 0.55
    mug_usd = build_product("mug", "white", mass_scale)
    mg = mug_geometry("white")
    ap_local = tuple(float(v) for v in mg["aperture"])

    def_rack_pos = (0.50, 0.16, 0.0)
    def_mug_start = (0.46, -0.11, 0.043)

    def entities():
        bind_materials(materials)
        return {
            "rack": rigid_cfg("MugRack", rack_usd, def_rack_pos, kinematic=True),
            "mug": rigid_cfg(
                "CeramicMug",
                mug_usd,
                def_mug_start,
                rot=yaw_quat(0.0),
            ),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        rx = def_rack_pos[0] + float(rng.uniform(-0.024, 0.024))
        ry = def_rack_pos[1] + float(rng.uniform(-0.022, 0.022))
        ryaw = math.radians(float(rng.uniform(-16.0, 16.0)))
        mx = def_mug_start[0] + float(rng.uniform(-0.032, 0.032))
        my = def_mug_start[1] + float(rng.uniform(-0.032, 0.032))
        myaw = math.radians(float(rng.uniform(-24.0, 24.0)))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "rack": pose7_from_xyzyaw(rx, ry, 0.0, ryaw),
                "mug": pose7_from_xyzyaw(mx, my, def_mug_start[2], myaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "rack_xy": [round(rx, 5), round(ry, 5)],
                "rack_yaw_deg": round(math.degrees(ryaw), 3),
                "mug_xy": [round(mx, 5), round(my, 5)],
                "mug_yaw_deg": round(math.degrees(myaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "rack_xy" in spec.params:
            rx, ry = float(spec.params["rack_xy"][0]), float(spec.params["rack_xy"][1])
            ryaw = math.radians(float(spec.params.get("rack_yaw_deg", 0.0)))
            mx, my = float(spec.params["mug_xy"][0]), float(spec.params["mug_xy"][1])
            myaw = math.radians(float(spec.params.get("mug_yaw_deg", 0.0)))
        else:
            rx, ry, ryaw = def_rack_pos[0], def_rack_pos[1], 0.0
            mx, my, myaw = def_mug_start[0], def_mug_start[1], 0.0
        return (rx, ry, 0.0), ryaw, (mx, my), myaw

    def factory(ctx):
        rack_origin, ryaw, mug_xy0, myaw = _spec_params(ctx)
        ctx.handle_off = np.array([0.0491, 0.0, 0.014], dtype=np.float64)
        rot_pick = top_down_franka(yaw=myaw, device=ctx.device)
        rot_hang = top_down_franka(
            yaw=ryaw,
            pitch=-0.35,
            device=ctx.device,
        )

        def peg_w(lx: float, ly: float, lz: float) -> np.ndarray:
            return np.array(transform_local_pt(rack_origin, ryaw, (lx, ly, lz)), dtype=np.float64)

        p_pre = peg_w(0.0, -0.102, 0.268)
        p_tip = peg_w(0.0, -0.068, 0.253)
        p_mid = peg_w(0.0, -0.036, 0.236)
        p_seat = peg_w(0.0, -0.034, 0.235)
        p_clear = peg_w(0.0, -0.110, 0.222)
        p_up = peg_w(0.0, -0.110, 0.345)

        def cal_mug_handle(c):
            h_w = obj_pos(c, "mug") + quat_rotate_vec(obj_quat_xyzw(c, "mug"), ap_local)
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            c.handle_off = np.clip(tp - h_w, -0.10, 0.10)

        w_grip = 0.0320
        wps = [
            FrankaWaypoint("hover_mug", lambda c: obj_pos(c, "mug") + np.array([0, 0, 0.125]), rot_pick, 0.0425, ori_tol=0.07, dwell=2, max_steps=42, ori_weight=0.65),
            FrankaWaypoint("descend_mug", lambda c: obj_pos(c, "mug") + np.array([0, 0, 0.018]), rot_pick, 0.0425, tol=0.008, ori_tol=0.08, max_steps=38, speed=0.013, ori_weight=0.60),
            FrankaWaypoint(
                "grasp_mug", lambda c: obj_pos(c, "mug") + np.array([0, 0, 0.018]), rot_pick, w_grip,
                dwell=12, max_steps=20, speed=0.008, ori_weight=0.60,
            ),
            FrankaWaypoint(
                "lift_mug", (mug_xy0[0] + 0.03, mug_xy0[1] + 0.02, 0.285), rot_hang, w_grip,
                tol=0.014, ori_tol=0.07, dwell=3, max_steps=46, speed=0.014, ori_weight=0.65,
            ),
            FrankaWaypoint(
                "approach_peg_tip", lambda c: p_pre + c.handle_off, rot_hang, w_grip,
                tol=0.009, ori_tol=0.07, dwell=3, max_steps=42, speed=0.013, ori_weight=0.62, on_enter=cal_mug_handle,
            ),
            FrankaWaypoint(
                "thread_peg_tip", lambda c: p_tip + c.handle_off, rot_hang, w_grip,
                tol=0.008, max_steps=34, speed=0.010, ori_weight=0.62,
            ),
            FrankaWaypoint(
                "thread_peg_mid", lambda c: p_mid + c.handle_off, rot_hang, w_grip,
                tol=0.008, dwell=3, max_steps=34, speed=0.009, ori_weight=0.62,
            ),
            FrankaWaypoint(
                "seat_on_peg", lambda c: p_seat + c.handle_off, rot_hang, w_grip,
                tol=0.014, dwell=6, max_steps=26, speed=0.008, ori_weight=0.62,
            ),
            FrankaWaypoint("release_mug", lambda c: p_seat + c.handle_off, rot_hang, 0.0425, dwell=10, max_steps=16, speed=0.008, ori_weight=0.60),
            FrankaWaypoint(
                "retract_from_peg",
                lambda c: p_clear + c.handle_off,
                rot_hang,
                0.0425,
                tol=0.016,
                dwell=4,
                max_steps=24,
                speed=0.010,
            ),
            FrankaWaypoint("retract_up", lambda c: p_up + c.handle_off, rot_hang, 0.0425, tol=0.016, dwell=4, max_steps=32, speed=0.016),
            FrankaWaypoint("retract_clear", (0.42, -0.10, 0.345), rot_hang, 0.0425, dwell=16, max_steps=36, speed=0.018),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        rack_origin, ryaw, _, _ = _spec_params(ctx)
        hang_ref = transform_local_pt(rack_origin, ryaw, (0.0, -0.045, 0.0))
        p = obj_pos(ctx, "mug")
        xy_err = float(np.hypot(p[0] - hang_ref[0], p[1] - hang_ref[1]))
        ok = (p[2] > 0.11) and (xy_err < 0.095)
        return ok, {"final_mug_pos": p.round(4).tolist(), "hang_xy_err_m": round(xy_err, 4)}

    return BenchTaskDef(
        task_id="3d_02_hang_mug",
        timed_waypoints=True,
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Hang Sculpted Ceramic Mug onto Walnut Mug Tree Peg",
        title_zh="将陶瓷马克杯挂上斜角胡桃木杯架挂钩",
        duration_s=11.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="impact",
            prompt="A robotic gripper lifts a glazed ceramic mug, threads its curved handle onto a wooden mug tree peg with a clear ceramic clink, and releases it to hang steadily.",
            mass_kg=0.18 * mass_scale,
            damping_scale=0.85,
        ),
        contact_pairs=[
            ("mug_rack", ("CeramicMug",), ("MugRack",)),
            ("mug_table", ("CeramicMug",), ("Table",)),
        ],
        camera_eye=(1.22, -0.34, 0.58),
        camera_lookat=(0.46, 0.04, 0.16),
        camera_fov=46.0,
        post_scene_hook=_apply_mug_and_rack_finish,
    )


# ---------------------------------------------------------------------------
# 3. 3d_03_tulip_vase (Franka+Robotiq) — Blown-Glass Vase (3 Height Variants) + Tulip + Plain Porcelain Rests
#    JD/Taobao SKU: 收腰窄口玻璃花瓶（11.5 / 13.2 / 15.0 cm）+ 仿真郁金香 + 纯白瓷筷架 ×2
# ---------------------------------------------------------------------------
VASE_HEIGHTS = (0.115, 0.132, 0.150)
_TULIP_VASE_CACHE: dict[int, tuple[str, str, str]] = {}


def _make_tulip_vase_assets(variant_id: int = 1) -> tuple[str, str, str]:
    vid = int(variant_id) % len(VASE_HEIGHTS)
    if vid in _TULIP_VASE_CACHE:
        return _TULIP_VASE_CACHE[vid]
    h_vase = VASE_HEIGHTS[vid]
    v = MeshAsset("GlassVase", kinematic=True)
    m_glass = v.mat(
        "blown_glass", (0.88, 0.96, 1.0),
        roughness=0.025, metallic=0.02, opacity=0.22, clearcoat=1.0, clearcoat_roughness=0.02, ior=1.52,
    )
    outer = []
    for k in range(25):
        t = k / 24.0
        z = 0.002 + (h_vase - 0.002) * t
        r = 0.042 + 0.006 * math.sin(math.pi * t * 1.15) - 0.005 * math.sin(2.0 * math.pi * t) * t
        if t > 0.90:
            r += 0.003 * ((t - 0.90) / 0.10) ** 2
        outer.append((r, z))
    lip_top_r, lip_top_z = outer[-1]
    rim = [
        (lip_top_r + 0.0012, lip_top_z + 0.0015),
        (lip_top_r - 0.0015, lip_top_z + 0.0025),
        (lip_top_r - 0.0038, lip_top_z),
    ]
    inner = [(max(0.010, r - 0.0038), max(0.012, z)) for r, z in reversed(outer[2:])]
    profile = [(0.0, 0.0), (0.041, 0.0)] + outer + rim + inner + [(0.0, 0.012)]
    v.add_lathe("vase_glass", profile, m_glass, segments=64, double_sided=True)
    v.add_col_hollow_wedges("vase_col", h_vase * 0.5 + 0.002, 0.044, 0.043, h_vase, wall=0.004, segments=16, closed_bottom=True, bottom_thickness=0.014)
    vase_usd = v.export(f"3d_03_glass_vase_v{vid}")

    # Minimalist pure-white glazed porcelain chopstick/pen rests (zero extra decorative bands)
    cr = MeshAsset("TulipCradle", kinematic=True)
    m_porc = cr.mat("porcelain_white", (0.94, 0.93, 0.90), roughness=0.14, clearcoat=0.55, clearcoat_roughness=0.08)
    for idx, cy in enumerate((-0.062, 0.070)):
        cr.add_beveled_box(f"porc_rest_{idx}", (0.0, cy, 0.008), (0.048, 0.016, 0.016), m_porc, bevel=0.0045)
        cr.add_beveled_box(f"porc_wing_p_{idx}", (0.020, cy, 0.012), (0.010, 0.015, 0.014), m_porc, bevel=0.0035)
        cr.add_beveled_box(f"porc_wing_n_{idx}", (-0.020, cy, 0.012), (0.010, 0.015, 0.014), m_porc, bevel=0.0035)
        cr.add_col_box(f"col_r{idx}", (0.0, cy, 0.008), (0.046, 0.018, 0.016))
    cradle_usd = cr.export("3d_03_tulip_cradle")

    t = MeshAsset("TulipFlower", mass_kg=0.045)
    m_stem = t.mat("stem_green", (0.15, 0.48, 0.18), roughness=0.45, clearcoat=0.10)
    m_leaf = t.mat("leaf_emerald", (0.12, 0.42, 0.16), roughness=0.42, clearcoat=0.12)
    m_petal_out = t.mat("petal_rose", (0.92, 0.22, 0.44), roughness=0.34, clearcoat=0.15)
    m_petal_in = t.mat("petal_coral", (0.98, 0.45, 0.56), roughness=0.30, clearcoat=0.18)
    m_stamen = t.mat("stamen_gold", (0.95, 0.78, 0.18), roughness=0.55)

    stem_zs = np.linspace(-0.092, 0.074, 24)
    stem_pts = [(0.0022 * math.sin(math.pi * (z + 0.092) / 0.166), 0.0, float(z)) for z in stem_zs]
    stem_rs = [0.0058 + 0.0014 * (1.0 - (z + 0.092) / 0.166) for z in stem_zs]
    t.add_tube_sweep("stem_smooth", stem_pts, stem_rs, m_stem, segments=24, cap_ends=True)
    t.add_lathe("calyx", [(0.005, 0.068), (0.011, 0.074), (0.013, 0.078), (0.008, 0.079)], m_stem, segments=32)
    t.add_vis_sphere("stamen", (0.0, 0.0, 0.088), 0.007, m_stamen)

    def _petal_ctrl(r_base: float, r_belly: float, r_tip: float, h: float, w: float) -> np.ndarray:
        vs = np.array([-1.0, -0.35, 0.35, 1.0])
        us = np.array([0.0, 0.35, 0.72, 1.0])
        grid = np.zeros((4, 4, 3), dtype=np.float64)
        w_prof = [0.22, 1.05, 0.92, 0.10]
        r_prof = [r_base, r_belly, r_belly * 0.95, r_tip]
        for iu, u in enumerate(us):
            for iv, v in enumerate(vs):
                cup = 0.0055 * (1.0 - v * v) * math.sin(math.pi * u)
                grid[iu, iv, 0] = r_prof[iu] + cup
                grid[iu, iv, 1] = v * w * w_prof[iu]
                grid[iu, iv, 2] = 0.074 + u * h
        return grid

    for ring_idx, (r_b, r_m, r_t, h_p, w_p, ang_off, mat_p) in enumerate((
        (0.007, 0.016, 0.011, 0.036, 0.012, 0.0, m_petal_in),
        (0.008, 0.020, 0.015, 0.040, 0.014, 60.0, m_petal_out),
    )):
        ctrl = _petal_ctrl(r_b, r_m, r_t, h_p, w_p)
        for k in range(3):
            t.add_bezier_patch(
                f"petal_r{ring_idx}_{k}", ctrl, mat_p, nu=12, nv=10,
                euler_deg=(0.0, 0.0, ang_off + k * 120.0),
            )

    for l_idx, z_rot in enumerate((35.0, 215.0)):
        l_ctrl = np.zeros((4, 4, 3), dtype=np.float64)
        vs = np.array([-1.0, -0.33, 0.33, 1.0])
        w_l = [0.25, 1.0, 0.75, 0.05]
        r_l = [0.006, 0.015, 0.023, 0.030]
        z_l = [-0.042, -0.015, 0.016, 0.036]
        for iu in range(4):
            for iv, v in enumerate(vs):
                l_ctrl[iu, iv, 0] = r_l[iu] - 0.0025 * (v * v)
                l_ctrl[iu, iv, 1] = v * 0.011 * w_l[iu]
                l_ctrl[iu, iv, 2] = z_l[iu]
        t.add_bezier_patch(f"leaf_{l_idx}", l_ctrl, m_leaf, nu=12, nv=8, euler_deg=(0.0, 0.0, z_rot))

    t.add_col_cylinder("col_stem", (0.0, 0.0, -0.010), 0.0095, 0.165)
    t.add_col_cylinder("col_bud", (0.0, 0.0, 0.088), 0.016, 0.032)
    tulip_usd = t.export("3d_03_tulip")
    _TULIP_VASE_CACHE[vid] = (vase_usd, cradle_usd, tulip_usd)
    return vase_usd, cradle_usd, tulip_usd


def task_3d_03_tulip_vase() -> BenchTaskDef:
    def_vase_pos = (0.48, 0.038, 0.0)
    def_cradle_pos = (0.44, -0.145, 0.0)
    def_tulip_z = 0.0265

    def entities_variant(variant_id: int = 1):
        vase_usd, cradle_usd, tulip_usd = _make_tulip_vase_assets(variant_id)
        return {
            "vase": rigid_cfg("GlassVase", vase_usd, def_vase_pos, kinematic=True),
            "cradle": rigid_cfg("TulipCradle", cradle_usd, def_cradle_pos, kinematic=True),
            "tulip": rigid_cfg("TulipFlower", tulip_usd, (def_cradle_pos[0], def_cradle_pos[1], def_tulip_z), rot=euler_quat(rx=-math.pi * 0.5)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(VASE_HEIGHTS)
        vx = def_vase_pos[0] + float(rng.uniform(-0.028, 0.028))
        vy = def_vase_pos[1] + float(rng.uniform(-0.022, 0.028))
        cx = def_cradle_pos[0] + float(rng.uniform(-0.026, 0.026))
        cy = def_cradle_pos[1] + float(rng.uniform(-0.022, 0.020))
        cyaw = math.radians(float(rng.uniform(-16.0, 16.0)))
        tulip_q = euler_quat(rx=-math.pi * 0.5, rz=cyaw)
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "vase": pose7_from_xyzyaw(vx, vy, 0.0, 0.0),
                "cradle": pose7_from_xyzyaw(cx, cy, 0.0, cyaw),
                "tulip": pose7_from_pos_quat((cx, cy, def_tulip_z), tulip_q),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "vase_height_m": VASE_HEIGHTS[vid],
                "vase_xy": [round(vx, 5), round(vy, 5)],
                "cradle_xy": [round(cx, 5), round(cy, 5)],
                "cradle_yaw_deg": round(math.degrees(cyaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(VASE_HEIGHTS) if spec is not None else 1
        h_vase = VASE_HEIGHTS[vid]
        if spec is not None and "vase_xy" in spec.params:
            vx, vy = float(spec.params["vase_xy"][0]), float(spec.params["vase_xy"][1])
            cx, cy = float(spec.params["cradle_xy"][0]), float(spec.params["cradle_xy"][1])
            cyaw = math.radians(float(spec.params.get("cradle_yaw_deg", 0.0)))
        else:
            vx, vy = def_vase_pos[0], def_vase_pos[1]
            cx, cy, cyaw = def_cradle_pos[0], def_cradle_pos[1], 0.0
        return h_vase, (vx, vy, 0.0), (cx, cy), cyaw

    def factory(ctx):
        h_vase, vase_pos, cradle_xy, cyaw = _spec_params(ctx)
        ctx.tulip_xy_off = np.zeros(2, dtype=np.float64)
        rot_pick = top_down_franka(yaw=math.pi * 0.5 + cyaw, device=ctx.device)
        rot_upright = rot_euler(math.radians(98.0), 0.0, 0.0, device=ctx.device) @ top_down_franka(yaw=math.pi * 0.5, device=ctx.device)
        sx_off, sy_off = rot2d_xy(cyaw, 0.0, 0.028)
        stem_off = np.array([sx_off, sy_off, 0.0], dtype=np.float64)
        z_above = h_vase + 0.145
        z_insert = h_vase + 0.024

        def cal_tulip(c):
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            p = obj_pos(c, "tulip")
            c.tulip_xy_off = np.clip(tp[:2] - p[:2], -0.09, 0.09)

        wps = [
            FrankaWaypoint("hover_tulip", lambda c: obj_pos(c, "tulip") + stem_off + np.array([0, 0.0, 0.125]), rot_pick, 0.036, ori_tol=0.07, dwell=4, max_steps=50, ori_weight=0.65),
            FrankaWaypoint("descend_tulip", lambda c: np.array([obj_pos(c, "tulip")[0] + sx_off, obj_pos(c, "tulip")[1] + sy_off, 0.026]), rot_pick, 0.036, tol=0.010, ori_tol=0.09, max_steps=38, speed=0.013, ori_weight=0.58),
            FrankaWaypoint(
                "grasp_stem", lambda c: np.array([obj_pos(c, "tulip")[0] + sx_off, obj_pos(c, "tulip")[1] + sy_off, 0.026]), rot_pick, 0.005,
                dwell=14, max_steps=22, speed=0.007, ori_weight=0.55, on_enter=lambda c: c.emit(0.004, "grip_stem"),
            ),
            FrankaWaypoint("lift_tulip", (cradle_xy[0], cradle_xy[1] + 0.04, max(0.275, z_above + 0.010)), rot_pick, 0.005, tol=0.016, max_steps=40, speed=0.015, ori_weight=0.55),
            FrankaWaypoint(
                "flip_upright", (0.47, -0.03, max(0.295, z_above + 0.025)), rot_upright, 0.005,
                tol=0.016, ori_tol=0.11, dwell=8, max_steps=62, speed=0.014, ori_weight=0.68, symmetric_jaws=False,
            ),
            FrankaWaypoint(
                "above_vase", lambda c: (vase_pos[0] + c.tulip_xy_off[0], vase_pos[1] + c.tulip_xy_off[1], z_above), rot_upright, 0.005,
                tol=0.008, ori_tol=0.09, dwell=6, max_steps=46, speed=0.012, ori_weight=0.68, symmetric_jaws=False, on_enter=cal_tulip,
            ),
            FrankaWaypoint(
                "insert_vase", lambda c: (vase_pos[0] + c.tulip_xy_off[0], vase_pos[1] + c.tulip_xy_off[1], z_insert), rot_upright, 0.005,
                tol=0.008, dwell=6, max_steps=48, speed=0.009, ori_weight=0.65, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.014, "glass_rim_clink"),
            ),
            FrankaWaypoint(
                "release_tulip", lambda c: (vase_pos[0] + c.tulip_xy_off[0], vase_pos[1] + c.tulip_xy_off[1], z_insert), rot_upright, 0.0425,
                dwell=14, max_steps=20, speed=0.007, ori_weight=0.58, symmetric_jaws=False,
                on_enter=lambda c: c.emit(0.010, "glass_settle"),
            ),
            FrankaWaypoint(
                "retract_back", lambda c: (vase_pos[0] + c.tulip_xy_off[0], vase_pos[1] + c.tulip_xy_off[1] - 0.15, z_insert + 0.022), rot_upright, 0.0425,
                dwell=12, max_steps=42, speed=0.013, symmetric_jaws=False,
            ),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        h_vase, vase_pos, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "tulip")
        q = obj_quat_xyzw(ctx, "tulip")
        up = abs(quat_up_z(q))
        xy = float(np.hypot(p[0] - vase_pos[0], p[1] - vase_pos[1]))
        ok = (xy < 0.045) and (p[2] > 0.05) and (up > 0.70)
        return ok, {"vase_h_m": h_vase, "final_tulip_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="3d_03_tulip_vase",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Flip Tulip Upright & Insert into Blown-Glass Vase",
        title_zh="将郁金香翻转竖直插入窄口透明玻璃花瓶",
        duration_s=11.0,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(VASE_HEIGHTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="glass_2",
            mechanism="impact",
            prompt="A robotic arm picks up a tulip flower, rotates it upright, and places its stem gently into a clear glass vase with a light glassy rim clink.",
            mass_kg=0.16,
            damping_scale=0.75,
        ),
        contact_pairs=[
            ("tulip_vase", ("TulipFlower",), ("GlassVase",)),
            ("tulip_table", ("TulipFlower",), ("Table",)),
        ],
        camera_eye=(1.18, -0.36, 0.56),
        camera_lookat=(0.46, -0.02, 0.14),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 4. 3d_04_transparent_cup_carrier (Franka+Robotiq) — Transparent Cup onto Elevated 2x2 Carrier (3 Riser Heights!)
#    JD/Taobao SKU: 透明 PC/PET 奶茶杯 + 可降解纸浆四格外卖杯托 + 楠竹桌面增高架（3.5 / 5.5 / 7.5 cm）
# ---------------------------------------------------------------------------
CARRIER_RISER_HEIGHTS = (0.035, 0.055, 0.075)
CARRIER_CELLS = ((-0.050, -0.050), (-0.050, 0.050), (0.050, -0.050), (0.050, 0.050))
_CUP_CARRIER_CACHE: dict[int, tuple[str, str, str]] = {}


def _make_cup_carrier_assets(variant_id: int = 1) -> tuple[str, str, str]:
    vid = int(variant_id) % len(CARRIER_RISER_HEIGHTS)
    if vid in _CUP_CARRIER_CACHE:
        return _CUP_CARRIER_CACHE[vid]
    rz = CARRIER_RISER_HEIGHTS[vid]
    t = MeshAsset("CupCarrier", kinematic=True)
    m_bam = t.mat("bamboo_riser", (0.78, 0.62, 0.40), roughness=0.42, clearcoat=0.18, preset="birch", uv_scale=(1.5, 1.5))
    m_kraft = t.mat("kraft_pulp", (0.76, 0.62, 0.45), roughness=0.82, preset="oak", tint_color=(0.88, 0.76, 0.60), uv_scale=(2.0, 2.0))
    m_kraft_in = t.mat("kraft_inner", (0.64, 0.50, 0.36), roughness=0.88)

    t.add_beveled_box("riser_top", (0.0, 0.0, rz - 0.006), (0.228, 0.228, 0.012), m_bam, bevel=0.0025)
    t.add_beveled_box("riser_leg_py", (0.0, 0.104, (rz - 0.012) * 0.5), (0.220, 0.014, rz - 0.012), m_bam, bevel=0.002)
    t.add_beveled_box("riser_leg_ny", (0.0, -0.104, (rz - 0.012) * 0.5), (0.220, 0.014, rz - 0.012), m_bam, bevel=0.002)
    t.add_col_box("col_riser_top", (0.0, 0.0, rz - 0.006), (0.228, 0.228, 0.012))
    t.add_col_box("col_riser_leg_py", (0.0, 0.104, (rz - 0.012) * 0.5), (0.220, 0.014, rz - 0.012))
    t.add_col_box("col_riser_leg_ny", (0.0, -0.104, (rz - 0.012) * 0.5), (0.220, 0.014, rz - 0.012))

    t.add_beveled_box("floor", (0.0, 0.0, rz + 0.004), (0.210, 0.210, 0.008), m_kraft, bevel=0.0025)
    for name, c, s in (
        ("w_px", (0.101, 0.0, rz + 0.015), (0.008, 0.210, 0.022)),
        ("w_nx", (-0.101, 0.0, rz + 0.015), (0.008, 0.210, 0.022)),
        ("w_py", (0.0, 0.101, rz + 0.015), (0.210, 0.008, 0.022)),
        ("w_ny", (0.0, -0.101, rz + 0.015), (0.210, 0.008, 0.022)),
        ("div_x", (0.0, 0.0, rz + 0.017), (0.008, 0.200, 0.026)),
        ("div_y", (0.0, 0.0, rz + 0.017), (0.200, 0.008, 0.026)),
        ("center_post", (0.0, 0.0, rz + 0.026), (0.022, 0.022, 0.036)),
    ):
        t.add_beveled_box(name, c, s, m_kraft, bevel=0.002)
        t.add_col_box(f"col_{name}", c, s)
    t.add_col_box("col_floor", (0.0, 0.0, rz + 0.004), (0.210, 0.210, 0.008))
    for ix, cx in enumerate((-0.050, 0.050)):
        for iy, cy in enumerate((-0.050, 0.050)):
            t.add_lathe(
                f"well_ring_{ix}_{iy}",
                [(0.024, rz + 0.0082), (0.034, rz + 0.0082), (0.036, rz + 0.0096), (0.033, rz + 0.0096)],
                m_kraft_in, center=(cx, cy, 0.0), segments=48,
            )
    carrier_usd = t.export(f"3d_04_cup_carrier_v{vid}")

    c = MeshAsset("ClearCup", mass_kg=0.045)
    c.set_friction(1.05, 0.95, 0.02)
    m_pc = c.mat("clear_pc", (0.88, 0.96, 1.0), roughness=0.03, metallic=0.02, opacity=0.26, clearcoat=1.0, clearcoat_roughness=0.03, ior=1.56)
    m_rim = c.mat("clear_rim", (0.90, 0.97, 1.0), roughness=0.08, opacity=0.58, clearcoat=1.0)
    outer_pts = [(0.0, 0.0), (0.022, 0.0), (0.024, 0.004)]
    for k in range(25):
        u = k / 24.0
        z = 0.004 + 0.066 * u
        r = 0.024 + 0.0045 * u
        for rz_rib in (0.024, 0.036, 0.048):
            if abs(z - rz_rib) < 0.0022:
                r += 0.0009 * math.cos(math.pi * (z - rz_rib) / 0.0044)
        outer_pts.append((r, z))
    outer_pts += [(0.0305, 0.0715), (0.0295, 0.073), (0.0265, 0.0725), (0.0260, 0.070), (0.0215, 0.012), (0.0, 0.012)]
    c.add_lathe("pc_body", outer_pts, m_pc, segments=64, double_sided=True)
    c.add_lathe("pc_lip", [(0.0265, 0.071), (0.0306, 0.0712), (0.0306, 0.0728), (0.0265, 0.0728)], m_rim, segments=64)
    c.add_col_hollow_wedges("pc_col", 0.036, 0.024, 0.0285, 0.072, wall=0.0035, segments=16, closed_bottom=True, bottom_thickness=0.014)
    cup_usd = c.export("3d_04_clear_cup")

    d = MeshAsset("DistractorCup", mass_kg=0.14)
    m_op = d.mat("ceramic_slate", (0.18, 0.38, 0.56), roughness=0.22, clearcoat=0.45, clearcoat_roughness=0.10)
    m_in = d.mat("ceramic_cream", (0.94, 0.92, 0.88), roughness=0.20, clearcoat=0.35)
    d.add_lathe(
        "tumbler_outer",
        [(0.0, 0.0), (0.024, 0.0), (0.026, 0.005), (0.031, 0.074), (0.032, 0.076), (0.0285, 0.0765), (0.028, 0.074)],
        m_op, segments=64,
    )
    d.add_lathe("tumbler_inner", [(0.028, 0.074), (0.023, 0.008), (0.0, 0.008)], m_in, segments=64)
    d.add_col_cylinder("col_d", (0.0, 0.0, 0.038), 0.029, 0.076)
    dist_usd = d.export("3d_04_distractor_cup")
    _CUP_CARRIER_CACHE[vid] = (carrier_usd, cup_usd, dist_usd)
    return carrier_usd, cup_usd, dist_usd


def task_3d_04_transparent_cup_carrier() -> BenchTaskDef:
    def_carrier_pos = (0.49, 0.105, 0.0)
    def_cup_start = (0.42, -0.135, 0.002)

    def entities_variant(variant_id: int = 1):
        vid = int(variant_id) % len(CARRIER_RISER_HEIGHTS)
        rz = CARRIER_RISER_HEIGHTS[vid]
        carrier_usd, cup_usd, dist_usd = _make_cup_carrier_assets(vid)
        dist_cell = transform_local_pt(def_carrier_pos, 0.0, (CARRIER_CELLS[3][0], CARRIER_CELLS[3][1], rz + 0.010))
        return {
            "carrier": rigid_cfg("CupCarrier", carrier_usd, def_carrier_pos, kinematic=True),
            "distractor": rigid_cfg("DistractorCup", dist_usd, dist_cell),
            "cup": rigid_cfg("ClearCup", cup_usd, def_cup_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(CARRIER_RISER_HEIGHTS)
        rz = CARRIER_RISER_HEIGHTS[vid]
        cx = def_carrier_pos[0] + float(rng.uniform(-0.022, 0.022))
        cy = def_carrier_pos[1] + float(rng.uniform(-0.022, 0.022))
        cyaw = math.radians(float(rng.uniform(-14.0, 14.0)))
        ux = def_cup_start[0] + float(rng.uniform(-0.030, 0.030))
        uy = def_cup_start[1] + float(rng.uniform(-0.028, 0.028))
        perm = rng.permutation(len(CARRIER_CELLS))
        dist_idx, tgt_idx = int(perm[0]), int(perm[1])
        dist_p = transform_local_pt((cx, cy, 0.0), cyaw, (CARRIER_CELLS[dist_idx][0], CARRIER_CELLS[dist_idx][1], rz + 0.010))
        tgt_p = transform_local_pt((cx, cy, 0.0), cyaw, (CARRIER_CELLS[tgt_idx][0], CARRIER_CELLS[tgt_idx][1], rz + 0.010))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "carrier": pose7_from_xyzyaw(cx, cy, 0.0, cyaw),
                "distractor": pose7_from_xyzyaw(*dist_p, cyaw),
                "cup": pose7_from_xyzyaw(ux, uy, 0.002, 0.0),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "riser_height_m": rz,
                "carrier_xy": [round(cx, 5), round(cy, 5)],
                "carrier_yaw_deg": round(math.degrees(cyaw), 3),
                "dist_cell_idx": dist_idx,
                "target_cell_idx": tgt_idx,
                "target_cell_xyz": [round(float(v), 5) for v in tgt_p],
                "cup_xy": [round(ux, 5), round(uy, 5)],
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(CARRIER_RISER_HEIGHTS) if spec is not None else 1
        rz = CARRIER_RISER_HEIGHTS[vid]
        if spec is not None and "target_cell_xyz" in spec.params:
            tgt = tuple(float(v) for v in spec.params["target_cell_xyz"])
            cyaw = math.radians(float(spec.params.get("carrier_yaw_deg", 0.0)))
            ux, uy = float(spec.params["cup_xy"][0]), float(spec.params["cup_xy"][1])
        else:
            tgt = transform_local_pt(def_carrier_pos, 0.0, (CARRIER_CELLS[0][0], CARRIER_CELLS[0][1], rz + 0.010))
            cyaw = 0.0
            ux, uy = def_cup_start[0], def_cup_start[1]
        return rz, tgt, cyaw, (ux, uy)

    def factory(ctx):
        rz, target_cell, cyaw, cup_xy = _spec_params(ctx)
        ctx.cup_xy_off = np.zeros(2, dtype=np.float64)
        rot_pick = top_down_franka(yaw=0.0, device=ctx.device)
        rot_place = top_down_franka(yaw=cyaw, device=ctx.device)
        z_lift = max(0.245, rz + 0.185)

        def cal_cup(c):
            tp = c.servo.tool_pos()[0].detach().cpu().numpy()
            cp = obj_pos(c, "cup")
            c.cup_xy_off = np.clip(tp[:2] - cp[:2], -0.025, 0.025)

        wps = [
            FrankaWaypoint("hover_cup", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.145]), rot_pick, 0.042, max_steps=44),
            FrankaWaypoint("descend_cup", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.052]), rot_pick, 0.042, tol=0.009, max_steps=40, speed=0.013),
            FrankaWaypoint(
                "grasp_cup", lambda c: obj_pos(c, "cup") + np.array([0, 0, 0.052]), rot_pick, 0.0215,
                dwell=14, max_steps=22, speed=0.007, on_enter=lambda c: c.emit(0.006, "grip_plastic_cup"),
            ),
            FrankaWaypoint("lift_cup", (cup_xy[0], cup_xy[1] + 0.02, z_lift), rot_place, 0.0215, tol=0.016, dwell=3, max_steps=42, speed=0.015),
            FrankaWaypoint(
                "above_cell", lambda c: (target_cell[0] + c.cup_xy_off[0], target_cell[1] + c.cup_xy_off[1], rz + 0.175),
                rot_place, 0.0215, tol=0.008, dwell=6, max_steps=48, speed=0.014, on_enter=cal_cup,
            ),
            FrankaWaypoint(
                "lower_cell", lambda c: (target_cell[0] + c.cup_xy_off[0], target_cell[1] + c.cup_xy_off[1], rz + 0.064),
                rot_place, 0.0215, tol=0.008, dwell=10, max_steps=48, speed=0.009,
                on_exit=lambda c: c.emit(0.014, "cup_seat_carrier"),
            ),
            FrankaWaypoint("release_cup", lambda c: (target_cell[0] + c.cup_xy_off[0], target_cell[1] + c.cup_xy_off[1], rz + 0.064), rot_place, 0.038, dwell=12, max_steps=18, speed=0.007),
            FrankaWaypoint("retract_up", lambda c: (target_cell[0] + c.cup_xy_off[0], target_cell[1] + c.cup_xy_off[1], rz + 0.210), rot_place, 0.038, dwell=12, max_steps=38, speed=0.016),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        rz, target_cell, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "cup")
        up = quat_up_z(obj_quat_xyzw(ctx, "cup"))
        xy = float(np.hypot(p[0] - target_cell[0], p[1] - target_cell[1]))
        ok = (xy < 0.044) and (rz - 0.005 < p[2] < rz + 0.050) and (up > 0.78)
        return ok, {"riser_z_m": rz, "final_cup_pos": p.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="3d_04_transparent_cup_carrier",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Transparent Cup into Elevated Molded 2×2 Carrier",
        title_zh="透明奶茶杯放入楠竹增高架上的外卖杯托",
        duration_s=9.0,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(CARRIER_RISER_HEIGHTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="plastic_hard_2",
            mechanism="impact",
            prompt="A robotic gripper lifts a clear rigid plastic cup from a matte workbench and sets it cleanly into an elevated molded cardboard cup carrier with a soft hollow thud.",
            mass_kg=0.10,
            damping_scale=1.1,
        ),
        contact_pairs=[
            ("cup_carrier", ("ClearCup",), ("CupCarrier",)),
            ("cup_table", ("ClearCup",), ("Table",)),
        ],
        camera_eye=(1.20, -0.30, 0.62),
        camera_lookat=(0.45, 0.02, 0.12),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 5. 3d_05_elevated_stack_blocks (Franka+Robotiq) — Montessori Blocks on Elevated Bamboo Riser (3 Heights!)
#    JD/Taobao SKU: 楠竹桌面增高架（5 / 8 / 11 cm 变体）+ 蒙氏 44mm 实木彩色方块积木
# ---------------------------------------------------------------------------
STACK_PED_HEIGHTS = (0.050, 0.080, 0.110)
_STACK_BLOCKS_CACHE: dict[int, tuple[str, str, str]] = {}


def _make_stack_blocks_assets(variant_id: int = 1) -> tuple[str, str, str]:
    vid = int(variant_id) % len(STACK_PED_HEIGHTS)
    if vid in _STACK_BLOCKS_CACHE:
        return _STACK_BLOCKS_CACHE[vid]
    h_ped = STACK_PED_HEIGHTS[vid]
    p = MeshAsset("Pedestal", kinematic=True)
    m_bam = p.mat("bamboo_stand", (0.80, 0.64, 0.42), roughness=0.40, clearcoat=0.20, preset="birch", uv_scale=(1.5, 1.5))
    m_pad = p.mat("anti_slip_felt", (0.20, 0.21, 0.23), roughness=0.88)
    leg_h = h_ped - 0.016
    p.add_beveled_box("deck_top", (0.0, 0.0, h_ped - 0.007), (0.162, 0.146, 0.014), m_bam, bevel=0.003)
    p.add_beveled_box("leg_py", (0.0, 0.064, 0.003 + leg_h * 0.5), (0.156, 0.014, leg_h), m_bam, bevel=0.0025)
    p.add_beveled_box("leg_ny", (0.0, -0.064, 0.003 + leg_h * 0.5), (0.156, 0.014, leg_h), m_bam, bevel=0.0025)
    p.add_beveled_box("foot_py", (0.0, 0.064, 0.0015), (0.148, 0.012, 0.003), m_pad, bevel=0.0005)
    p.add_beveled_box("foot_ny", (0.0, -0.064, 0.0015), (0.148, 0.012, 0.003), m_pad, bevel=0.0005)
    p.add_col_box("col_deck", (0.0, 0.0, h_ped - 0.007), (0.162, 0.146, 0.014))
    p.add_col_box("col_leg_py", (0.0, 0.064, 0.003 + leg_h * 0.5), (0.156, 0.014, leg_h))
    p.add_col_box("col_leg_ny", (0.0, -0.064, 0.003 + leg_h * 0.5), (0.156, 0.014, leg_h))
    ped_usd = p.export(f"3d_05_pedestal_v{vid}")

    def make_block(name: str, tint: tuple[float, float, float]) -> str:
        b = MeshAsset(name, mass_kg=0.085)
        b.set_friction(1.05, 0.95, 0.01)
        mb = b.mat("wood_block", tint, roughness=0.40, clearcoat=0.18, preset="birch", tint_color=tint, uv_scale=(1.6, 1.6))
        b.add_beveled_box("cube_vis", (0.0, 0.0, 0.0), (0.044, 0.044, 0.044), mb, bevel=0.004)
        b.add_col_box("cube_col", (0.0, 0.0, 0.0), (0.044, 0.044, 0.044))
        return b.export(f"3d_05_{name.lower()}")

    red_usd = make_block("RedBlock", (0.86, 0.22, 0.18))
    blue_usd = make_block("BlueBlock", (0.18, 0.44, 0.86))
    _STACK_BLOCKS_CACHE[vid] = (ped_usd, red_usd, blue_usd)
    return ped_usd, red_usd, blue_usd


def task_3d_05_elevated_stack_blocks() -> BenchTaskDef:
    def_ped_pos = (0.48, 0.095, 0.0)
    def_red_start = (0.44, -0.115, 0.022)

    def entities_variant(variant_id: int = 1):
        vid = int(variant_id) % len(STACK_PED_HEIGHTS)
        h_ped = STACK_PED_HEIGHTS[vid]
        ped_usd, red_usd, blue_usd = _make_stack_blocks_assets(vid)
        return {
            "pedestal": rigid_cfg("Pedestal", ped_usd, def_ped_pos, kinematic=True),
            "blue_block": rigid_cfg("BlueBlock", blue_usd, (def_ped_pos[0], def_ped_pos[1], h_ped + 0.022)),
            "red_block": rigid_cfg("RedBlock", red_usd, def_red_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(STACK_PED_HEIGHTS)
        h_ped = STACK_PED_HEIGHTS[vid]
        px = def_ped_pos[0] + float(rng.uniform(-0.024, 0.024))
        py = def_ped_pos[1] + float(rng.uniform(-0.024, 0.024))
        pyaw = math.radians(float(rng.uniform(-15.0, 15.0)))
        bx_loc = float(rng.uniform(-0.020, 0.020))
        by_loc = float(rng.uniform(-0.016, 0.016))
        blue_p = transform_local_pt((px, py, 0.0), pyaw, (bx_loc, by_loc, h_ped + 0.022))
        byaw = pyaw + math.radians(float(rng.uniform(-25.0, 25.0)))
        rx = def_red_start[0] + float(rng.uniform(-0.035, 0.035))
        ry = def_red_start[1] + float(rng.uniform(-0.035, 0.035))
        ryaw = math.radians(float(rng.uniform(-28.0, 28.0)))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "pedestal": pose7_from_xyzyaw(px, py, 0.0, pyaw),
                "blue_block": pose7_from_xyzyaw(*blue_p, byaw),
                "red_block": pose7_from_xyzyaw(rx, ry, 0.022, ryaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "ped_height_m": h_ped,
                "ped_xy": [round(px, 5), round(py, 5)],
                "red_xy": [round(rx, 5), round(ry, 5)],
                "red_yaw_deg": round(math.degrees(ryaw), 3),
                "blue_yaw_deg": round(math.degrees(byaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(STACK_PED_HEIGHTS) if spec is not None else 1
        h_ped = STACK_PED_HEIGHTS[vid]
        if spec is not None and "red_xy" in spec.params:
            rx, ry = float(spec.params["red_xy"][0]), float(spec.params["red_xy"][1])
            ryaw = math.radians(float(spec.params.get("red_yaw_deg", 0.0)))
            byaw = math.radians(float(spec.params.get("blue_yaw_deg", 0.0)))
        else:
            rx, ry, ryaw, byaw = def_red_start[0], def_red_start[1], 0.0, 0.0
        return h_ped, (rx, ry), ryaw, byaw

    def factory(ctx):
        h_ped, red_xy, ryaw, byaw = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=ryaw, device=ctx.device)
        rot_place = top_down_franka(yaw=byaw, device=ctx.device)
        z_lift = max(0.22, h_ped + 0.145)
        wps = [
            FrankaWaypoint("hover_red", lambda c: obj_pos(c, "red_block") + np.array([0, 0, 0.115]), rot_pick, 0.038, ori_tol=0.08, max_steps=42),
            FrankaWaypoint("descend_red", lambda c: obj_pos(c, "red_block") + np.array([0, 0, 0.005]), rot_pick, 0.038, tol=0.009, max_steps=38, speed=0.013),
            FrankaWaypoint(
                "grasp_red", lambda c: obj_pos(c, "red_block") + np.array([0, 0, 0.005]), rot_pick, 0.017,
                dwell=12, max_steps=20, speed=0.008, on_enter=lambda c: c.emit(0.006, "grip_wood_block"),
            ),
            FrankaWaypoint("lift_red", (red_xy[0], red_xy[1] + 0.02, z_lift), rot_place, 0.017, tol=0.016, max_steps=38, speed=0.016),
            FrankaWaypoint("above_blue", lambda c: obj_pos(c, "blue_block") + np.array([0, 0, 0.110]), rot_place, 0.017, tol=0.010, ori_tol=0.08, max_steps=44, speed=0.015),
            FrankaWaypoint(
                "place_on_blue", lambda c: obj_pos(c, "blue_block") + np.array([0, 0, 0.050]), rot_place, 0.017,
                tol=0.008, dwell=8, max_steps=44, speed=0.009,
                on_exit=lambda c: c.emit(0.016, "block_stack_click"),
            ),
            FrankaWaypoint("release_red", lambda c: obj_pos(c, "blue_block") + np.array([0, 0, 0.050]), rot_place, 0.038, dwell=10, max_steps=16, speed=0.008),
            FrankaWaypoint("retract", lambda c: obj_pos(c, "blue_block") + np.array([0, 0, 0.165]), rot_place, 0.038, dwell=12, max_steps=35, speed=0.016),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        h_ped, _, _, _ = _spec_params(ctx)
        pr = obj_pos(ctx, "red_block")
        pb = obj_pos(ctx, "blue_block")
        xy = float(np.hypot(pr[0] - pb[0], pr[1] - pb[1]))
        dz = float(pr[2] - pb[2])
        ok = (xy < 0.028) and (0.032 < dz < 0.056) and (pr[2] > h_ped + 0.045)
        return ok, {"ped_h_m": h_ped, "red_pos": pr.round(4).tolist(), "blue_pos": pb.round(4).tolist(), "xy_err_m": round(xy, 4), "dz_m": round(dz, 4)}

    return BenchTaskDef(
        task_id="3d_05_elevated_stack_blocks",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="Stack Montessori Hardwood Block on Elevated Bamboo Desktop Riser",
        title_zh="在楠竹桌面增高架上精准叠放蒙氏木块",
        duration_s=8.0,
        build_entities=lambda: entities_variant(1),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(STACK_PED_HEIGHTS),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="wood_hard_2",
            mechanism="impact",
            prompt="A robotic gripper picks up a solid red wooden block and stacks it neatly onto a blue wooden block on an elevated bamboo stand with a crisp dry wooden knock.",
            mass_kg=0.14,
            damping_scale=0.95,
        ),
        contact_pairs=[
            ("red_blue", ("RedBlock",), ("BlueBlock",)),
            ("blue_ped", ("BlueBlock",), ("Pedestal",)),
        ],
        camera_eye=(1.18, -0.28, 0.58),
        camera_lookat=(0.46, 0.02, 0.11),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 6. 3d_06_book_bookshelf (Franka+Robotiq) — Hardcover Book into 15° Walnut Bookshelf
# ---------------------------------------------------------------------------
def _add_hardcover_book_visual(
    asset: MeshAsset,
    prefix: str,
    center: tuple[float, float, float],
    size_xyz: tuple[float, float, float],
    cover_mat,
    page_mat,
    gold_mat,
):
    cx, cy, cz = center
    dx, dy, dz = size_xyz
    board_t = 0.0028
    asset.add_beveled_box(f"{prefix}_cov_p", (cx, cy + (dy - board_t) * 0.5, cz), (dx, board_t, dz), cover_mat, bevel=0.0008)
    asset.add_beveled_box(f"{prefix}_cov_n", (cx, cy - (dy - board_t) * 0.5, cz), (dx, board_t, dz), cover_mat, bevel=0.0008)
    asset.add_beveled_box(f"{prefix}_pages", (cx + 0.001, cy, cz), (dx - 0.006, dy - 2.0 * board_t, dz - 0.007), page_mat, bevel=0.0006)
    r_sp = dy * 0.5
    ang = np.linspace(math.pi * 0.5, 1.5 * math.pi, 16)
    spine_xy = [(cx - dx * 0.5 + 0.003 + r_sp * math.cos(a), cy + r_sp * math.sin(a)) for a in ang]
    spine_xy += [(cx - dx * 0.5 + 0.006, cy - r_sp), (cx - dx * 0.5 + 0.006, cy + r_sp)]
    asset.add_extruded_polygon(f"{prefix}_spine", spine_xy, cz - dz * 0.5, cz + dz * 0.5, cover_mat, bevel=0.0008)
    r_band = r_sp + 0.0006
    ang_b = np.linspace(math.pi * 0.62, 1.38 * math.pi, 12)
    band_xy = [(cx - dx * 0.5 + 0.003 + r_band * math.cos(a), cy + r_band * math.sin(a)) for a in ang_b]
    band_xy += [(cx - dx * 0.5 + 0.003 + (r_sp - 0.001) * math.cos(a), cy + (r_sp - 0.001) * math.sin(a)) for a in reversed(ang_b)]
    for b_idx, bz in enumerate((cz - dz * 0.30, cz + dz * 0.30)):
        asset.add_extruded_polygon(f"{prefix}_band_{b_idx}", band_xy, bz - 0.0020, bz + 0.0020, gold_mat, bevel=0.0003)


BOOK_SLOT_MODES = (
    ("center", 0.0, +0.071, -0.071),
    ("left", +0.060, -0.010, -0.071),
    ("right", -0.060, +0.071, +0.010),
)
_BOOK_SHELF_CACHE: dict[int, tuple[str, str]] = {}


def _make_book_shelf_assets(variant_id: int = 0) -> tuple[str, str]:
    vid = int(variant_id) % len(BOOK_SLOT_MODES)
    if vid in _BOOK_SHELF_CACHE:
        return _BOOK_SHELF_CACHE[vid]
    _, _, y_grn, y_nav = BOOK_SLOT_MODES[vid]
    sh = MeshAsset("Bookshelf", kinematic=True)
    m_wood = sh.mat("shelf_walnut", (0.48, 0.30, 0.16), roughness=0.40, clearcoat=0.22, preset="walnut", uv_scale=(1.4, 1.4))
    m_grn = sh.mat("book_forest", (0.14, 0.38, 0.26), roughness=0.78, preset="cloth", tint_color=(0.24, 0.58, 0.40), uv_scale=(2.5, 2.5))
    m_nav = sh.mat("book_navy", (0.16, 0.24, 0.48), roughness=0.78, preset="cloth", tint_color=(0.24, 0.36, 0.68), uv_scale=(2.5, 2.5))
    m_page = sh.mat("cream_pages", (0.94, 0.91, 0.84), roughness=0.82)
    m_gold = sh.mat("gold_foil", (0.94, 0.78, 0.28), roughness=0.18, metallic=0.92)

    for nm, c, s in (
        ("base", (0.0, 0.0, 0.006), (0.155, 0.228, 0.012)),
        ("back", (0.072, 0.0, 0.076), (0.012, 0.228, 0.140)),
        ("left_end", (0.0, 0.108, 0.076), (0.155, 0.012, 0.140)),
        ("right_end", (0.0, -0.108, 0.076), (0.155, 0.012, 0.140)),
    ):
        sh.add_beveled_box(nm, c, s, m_wood, bevel=0.0025)
        sh.add_col_box(f"col_{nm}", c, s)

    _add_hardcover_book_visual(sh, "nb_green", (-0.006, y_grn, 0.061), (0.114, 0.056, 0.098), m_grn, m_page, m_gold)
    _add_hardcover_book_visual(sh, "nb_navy", (-0.004, y_nav, 0.060), (0.110, 0.056, 0.096), m_nav, m_page, m_gold)
    sh.add_col_box("col_nb_green", (-0.006, y_grn, 0.061), (0.114, 0.058, 0.098))
    sh.add_col_box("col_nb_navy", (-0.004, y_nav, 0.060), (0.110, 0.058, 0.096))
    shelf_usd = sh.export(f"3d_06_bookshelf_v{vid}")

    bk = MeshAsset("HardcoverBook", mass_kg=0.11)
    bk.set_friction(1.25, 1.15, 0.02)
    m_red = bk.mat("book_crimson", (0.76, 0.20, 0.18), roughness=0.76, preset="cloth", tint_color=(0.90, 0.28, 0.24), uv_scale=(2.5, 2.5))
    m_pg = bk.mat("book_pages", (0.95, 0.92, 0.86), roughness=0.80)
    m_gd = bk.mat("book_gold", (0.94, 0.78, 0.28), roughness=0.18, metallic=0.92)
    _add_hardcover_book_visual(bk, "target", (0.0, 0.0, 0.0), (0.114, 0.028, 0.122), m_red, m_pg, m_gd)
    bk.add_col_box("col_book", (0.0, 0.0, 0.0), (0.114, 0.028, 0.122))
    book_usd = bk.export("3d_06_book")
    _BOOK_SHELF_CACHE[vid] = (shelf_usd, book_usd)
    return shelf_usd, book_usd


def task_3d_06_book_bookshelf() -> BenchTaskDef:
    def_shelf_pos = (0.455, 0.125, 0.0)
    def_shelf_yaw = math.radians(105.0)
    def_book_start = (0.45, -0.15, 0.061)
    def_book_yaw = math.radians(60.0)

    def entities_variant(variant_id: int = 0):
        shelf_usd, book_usd = _make_book_shelf_assets(variant_id)
        return {
            "bookshelf": rigid_cfg("Bookshelf", shelf_usd, def_shelf_pos, rot=yaw_quat(def_shelf_yaw), kinematic=True),
            "book": rigid_cfg("HardcoverBook", book_usd, def_book_start, rot=yaw_quat(def_book_yaw)),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        vid = int(variant_id) % len(BOOK_SLOT_MODES)
        sx = def_shelf_pos[0] + float(rng.uniform(-0.022, 0.022))
        sy = def_shelf_pos[1] + float(rng.uniform(-0.022, 0.022))
        syaw = math.radians(float(rng.uniform(88.0, 122.0)))
        bx = def_book_start[0] + float(rng.uniform(-0.026, 0.026))
        by = def_book_start[1] + float(rng.uniform(-0.022, 0.024))
        byaw = math.radians(float(rng.uniform(38.0, 82.0)))
        return EpisodeSpec(
            seed=seed,
            variant_id=vid,
            entity_poses={
                "bookshelf": pose7_from_xyzyaw(sx, sy, 0.0, syaw),
                "book": pose7_from_xyzyaw(bx, by, def_book_start[2], byaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.028),
            params={
                "slot_mode": BOOK_SLOT_MODES[vid][0],
                "shelf_xy": [round(sx, 5), round(sy, 5)],
                "shelf_yaw_deg": round(math.degrees(syaw), 3),
                "book_xy": [round(bx, 5), round(by, 5)],
                "book_yaw_deg": round(math.degrees(byaw), 3),
            },
            speed_scale=float(rng.uniform(0.92, 1.08)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        vid = int(spec.variant_id) % len(BOOK_SLOT_MODES) if spec is not None else 0
        slot_name, slot_y_loc, _, _ = BOOK_SLOT_MODES[vid]
        if spec is not None and "shelf_xy" in spec.params:
            sx, sy = float(spec.params["shelf_xy"][0]), float(spec.params["shelf_xy"][1])
            syaw = math.radians(float(spec.params["shelf_yaw_deg"]))
            bx, by = float(spec.params["book_xy"][0]), float(spec.params["book_xy"][1])
            byaw = math.radians(float(spec.params["book_yaw_deg"]))
        else:
            sx, sy, syaw = def_shelf_pos[0], def_shelf_pos[1], def_shelf_yaw
            bx, by, byaw = def_book_start[0], def_book_start[1], def_book_yaw
        slot_center = np.array(transform_local_pt((sx, sy, 0.0), syaw, (-0.008, slot_y_loc, 0.073)), dtype=np.float64)
        slot_entry = np.array(transform_local_pt((sx, sy, 0.0), syaw, (-0.158, slot_y_loc, 0.073)), dtype=np.float64)
        return slot_name, slot_center, slot_entry, syaw, (bx, by), byaw

    def factory(ctx):
        _, slot_center, slot_entry, shelf_yaw, book_xy, book_yaw = _spec_params(ctx)
        rot_pick = top_down_franka(yaw=book_yaw, device=ctx.device)
        rot_align = top_down_franka(yaw=shelf_yaw, device=ctx.device)

        def on_slide(c, _k):
            c.custom_activity = 0.55
            c.custom_speed = 0.09

        wps = [
            FrankaWaypoint("hover_book", lambda c: obj_pos(c, "book") + np.array([0, 0, 0.140]), rot_pick, 0.040, ori_tol=0.07, max_steps=38, symmetric_jaws=False),
            FrankaWaypoint("descend_book", lambda c: obj_pos(c, "book") + np.array([0, 0, 0.042]), rot_pick, 0.040, tol=0.008, max_steps=34, speed=0.012, symmetric_jaws=False),
            FrankaWaypoint(
                "grasp_book", lambda c: obj_pos(c, "book") + np.array([0, 0, 0.042]), rot_pick, 0.0085,
                dwell=12, max_steps=18, speed=0.007, symmetric_jaws=False, on_enter=lambda c: c.emit(0.006, "grip_book"),
            ),
            FrankaWaypoint("lift_vertical", (book_xy[0], book_xy[1], 0.215), rot_pick, 0.0085, tol=0.012, max_steps=34, speed=0.014, ori_weight=0.65, symmetric_jaws=False),
            FrankaWaypoint("align_above_entry", (slot_entry[0], slot_entry[1], 0.205), rot_align, 0.0085, tol=0.012, ori_tol=0.07, max_steps=42, speed=0.014, ori_weight=0.65, symmetric_jaws=False),
            FrankaWaypoint("descend_to_slot", (slot_entry[0], slot_entry[1], 0.140), rot_align, 0.0085, tol=0.008, ori_tol=0.07, max_steps=34, speed=0.011, ori_weight=0.65, symmetric_jaws=False),
            FrankaWaypoint(
                "slide_into_shelf", (slot_center[0], slot_center[1], 0.140), rot_align, 0.0085,
                tol=0.008, dwell=4, max_steps=56, speed=0.010, ori_weight=0.65, symmetric_jaws=False,
                on_step=on_slide,
            ),
            FrankaWaypoint(
                "seat_on_floor", (slot_center[0], slot_center[1], 0.116), rot_align, 0.0085,
                tol=0.007, dwell=6, max_steps=24, speed=0.008, ori_weight=0.65, symmetric_jaws=False,
                on_exit=lambda c: c.emit(0.014, "book_seat_shelf"),
            ),
            FrankaWaypoint("release_book", (slot_center[0], slot_center[1], 0.116), rot_align, 0.040, dwell=10, max_steps=16, speed=0.007, symmetric_jaws=False),
            FrankaWaypoint("retract", (slot_center[0], slot_center[1], 0.255), rot_align, 0.040, dwell=14, max_steps=32, speed=0.016, symmetric_jaws=False),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        slot_name, slot_center, _, _, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "book")
        up = quat_up_z(obj_quat_xyzw(ctx, "book"))
        xy = float(np.hypot(p[0] - slot_center[0], p[1] - slot_center[1]))
        ok = (xy < 0.055) and (up > 0.85)
        return ok, {"slot_mode": slot_name, "final_book_pos": p.round(4).tolist(), "slot_world": slot_center.round(4).tolist(), "xy_err_m": round(xy, 4), "upright_z": round(up, 3)}

    return BenchTaskDef(
        task_id="3d_06_book_bookshelf",
        modality="3d",
        robot_mode="franka_robotiq",
        title_en="6-DoF Align Cloth Hardcover & Slide into Rotated Walnut Bookshelf",
        title_zh="对齐任意角度胡桃木书架并插入硬壳书空位",
        duration_s=11.0,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=len(BOOK_SLOT_MODES),
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="cardboard_2",
            mechanism="scrape",
            prompt="A robotic gripper lifts a cloth-bound hardcover book, aligns it with a wooden bookshelf, and slides it smoothly between two books onto the shelf.",
            mass_kg=0.22,
            texture_cutoff_hz=7500.0,
        ),
        contact_pairs=[
            ("book_shelf", ("HardcoverBook",), ("Bookshelf",)),
            ("book_table", ("HardcoverBook",), ("Table",)),
        ],
        camera_eye=(1.18, -0.32, 0.56),
        camera_lookat=(0.48, 0.02, 0.11),
        camera_fov=46.0,
    )


# ---------------------------------------------------------------------------
# 7. 3d_07_bimanual_wrench_handover (Left-Right ALOHA 2) — SATA 14mm Wrench & Industrial Tool Tray
#    JD/Taobao SKU: 世达 SATA 40210 14mm 镀铬两用扳手 + 世达/得力工业加强筋零件收纳盘（配黄色内衬）
# ---------------------------------------------------------------------------
def _make_wrench_handover_assets() -> tuple[str, str]:
    w = MeshAsset("SteelWrench", mass_kg=0.048)
    w.set_friction(1.80, 1.60, 0.02)
    m_chrome = w.mat("forged_chrome", (0.85, 0.88, 0.92), roughness=0.16, metallic=0.95)
    m_recess = w.mat("shank_satin", (0.64, 0.68, 0.73), roughness=0.34, metallic=0.88)
    m_ring_in = w.mat("ring_dark", (0.34, 0.37, 0.42), roughness=0.40, metallic=0.85)

    w.add_beveled_box("shank_core", (0.0, 0.0, 0.0), (0.0155, 0.164, 0.0082), m_recess, bevel=0.0014)
    w.add_beveled_box("rib_px", (0.0066, 0.0, 0.0), (0.0038, 0.156, 0.0114), m_chrome, bevel=0.0012)
    w.add_beveled_box("rib_nx", (-0.0066, 0.0, 0.0), (0.0038, 0.156, 0.0114), m_chrome, bevel=0.0012)

    jaw_poly = []
    ang_open_lo = math.radians(52.0)
    ang_open_hi = math.radians(108.0)
    for k in range(25):
        a = ang_open_hi + (2.0 * math.pi - (ang_open_hi - ang_open_lo)) * (k / 24.0)
        jaw_poly.append((0.002 + 0.021 * math.cos(a), 0.097 + 0.021 * math.sin(a)))
    jaw_poly += [
        (0.002 + 0.010 * math.cos(ang_open_lo), 0.097 + 0.010 * math.sin(ang_open_lo)),
        (0.007, 0.092),
        (-0.005, 0.092),
        (0.002 + 0.010 * math.cos(ang_open_hi), 0.097 + 0.010 * math.sin(ang_open_hi)),
    ]
    w.add_extruded_polygon("open_jaw", jaw_poly, -0.0062, 0.0062, m_chrome, bevel=0.0014)

    ring_prof = [
        (0.0105, -0.0060), (0.0185, -0.0060), (0.0200, -0.0040),
        (0.0200, 0.0040), (0.0185, 0.0060), (0.0105, 0.0060),
        (0.0095, 0.0045), (0.0095, -0.0045), (0.0105, -0.0060),
    ]
    w.add_lathe("box_end_ring", ring_prof, m_chrome, center=(0.0, -0.096, 0.0), segments=48)
    w.add_lathe("box_end_flute", [(0.0093, -0.0048), (0.0102, -0.0048), (0.0102, 0.0048), (0.0093, 0.0048)], m_ring_in, center=(0.0, -0.096, 0.0), segments=12)

    w.add_col_box("col_shank", (0.0, 0.0, 0.0), (0.0185, 0.168, 0.0130))
    w.add_col_box("col_jaw", (0.0, 0.096, 0.0), (0.036, 0.036, 0.012))
    w.add_col_cylinder("col_ring", (0.0, -0.096, 0.0), 0.019, 0.012)
    wrench_usd = w.export("3d_07_steel_wrench")

    # Commercial industrial molded ABS/PP tool parts tray (slate-blue ribbed body + high-contrast yellow anti-slip liner!)
    tr = MeshAsset("WrenchTray", kinematic=True)
    m_shell = tr.mat("tray_industrial_blue", (0.14, 0.28, 0.44), roughness=0.42, clearcoat=0.18)
    m_rim = tr.mat("tray_dark_rim", (0.12, 0.14, 0.18), roughness=0.58)
    m_yel = tr.mat("liner_yellow", (0.95, 0.78, 0.14), roughness=0.68)

    tr.add_beveled_box("case_base", (0.0, 0.0, 0.006), (0.112, 0.306, 0.012), m_shell, bevel=0.0025)
    tr.add_beveled_box("yellow_bed", (0.0, 0.0, 0.013), (0.072, 0.266, 0.004), m_yel, bevel=0.0008)
    for nm, c, s in (
        ("wall_px", (0.046, 0.0, 0.022), (0.020, 0.306, 0.020)),
        ("wall_nx", (-0.046, 0.0, 0.022), (0.020, 0.306, 0.020)),
        ("wall_py", (0.0, 0.143, 0.022), (0.072, 0.020, 0.020)),
        ("wall_ny", (0.0, -0.143, 0.022), (0.072, 0.020, 0.020)),
    ):
        tr.add_beveled_box(nm, c, s, m_shell, bevel=0.0025)
        tr.add_col_box(f"col_{nm}", c, s)
    # Molded industrial reinforcing ribs along outside edges + dark protective top lip
    for ry in (-0.10, -0.05, 0.0, 0.05, 0.10):
        tr.add_beveled_box(f"rib_px_{int((ry+0.2)*100)}", (0.057, ry, 0.017), (0.003, 0.006, 0.022), m_rim, bevel=0.0006)
        tr.add_beveled_box(f"rib_nx_{int((ry+0.2)*100)}", (-0.057, ry, 0.017), (0.003, 0.006, 0.022), m_rim, bevel=0.0006)
    tr.add_col_box("col_floor", (0.0, 0.0, 0.008), (0.112, 0.306, 0.016))
    tray_usd = tr.export("3d_07_wrench_tray")
    return wrench_usd, tray_usd


def task_3d_07_bimanual_wrench_handover() -> BenchTaskDef:
    wrench_usd, tray_usd = _make_wrench_handover_assets()
    # Geometrically guaranteed >=16.4mm separation at worst-case opposing extrema AND dead-center in both ALOHA workspaces!
    def_wrench_start = (0.355, 0.095, 0.0070)
    def_tray_pos = (0.530, -0.100, 0.0)

    def entities():
        return {
            "tray": rigid_cfg("WrenchTray", tray_usd, def_tray_pos, kinematic=True),
            "wrench": rigid_cfg("SteelWrench", wrench_usd, def_wrench_start),
        }

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        wx = def_wrench_start[0] + float(rng.uniform(-0.017, 0.017))
        wy = def_wrench_start[1] + float(rng.uniform(-0.015, 0.015))
        wyaw = math.radians(float(rng.uniform(-12.0, 12.0)))
        tx = def_tray_pos[0] + float(rng.uniform(-0.016, 0.016))
        ty = def_tray_pos[1] + float(rng.uniform(-0.015, 0.015))
        tyaw = math.radians(float(rng.uniform(-12.0, 12.0)))
        mid_x = 0.44 + float(rng.uniform(-0.018, 0.018))
        mid_y = 0.030 + float(rng.uniform(-0.012, 0.012))
        mid_z = float(rng.uniform(0.165, 0.198))
        return EpisodeSpec(
            seed=seed,
            variant_id=0,
            entity_poses={
                "tray": pose7_from_xyzyaw(tx, ty, 0.0, tyaw),
                "wrench": pose7_from_xyzyaw(wx, wy, 0.0070, wyaw),
            },
            robot_joint_noise=sample_arm_joint_noise(rng, "aloha_bimanual", scale_rad=0.024),
            params={
                "wrench_xy": [round(wx, 5), round(wy, 5)],
                "wrench_yaw_deg": round(math.degrees(wyaw), 3),
                "tray_xy": [round(tx, 5), round(ty, 5)],
                "tray_yaw_deg": round(math.degrees(tyaw), 3),
                "handover_xyz": [round(mid_x, 5), round(mid_y, 5), round(mid_z, 5)],
            },
            speed_scale=float(rng.uniform(0.93, 1.07)),
        )

    def _spec_params(ctx):
        spec = getattr(ctx, "ep_spec", None)
        if spec is not None and "tray_xy" in spec.params:
            tx, ty = float(spec.params["tray_xy"][0]), float(spec.params["tray_xy"][1])
            tyaw = math.radians(float(spec.params.get("tray_yaw_deg", 0.0)))
            wyaw = math.radians(float(spec.params.get("wrench_yaw_deg", 0.0)))
            mx, my, mz = [float(v) for v in spec.params["handover_xyz"]]
        else:
            tx, ty, tyaw, wyaw = def_tray_pos[0], def_tray_pos[1], 0.0, 0.0
            mx, my, mz = 0.44, 0.034, 0.215
        return (tx, ty, 0.0), tyaw, wyaw, (mx, my, mz)

    def factory(ctx):
        tray_pos, tyaw, wyaw, (mid_x, mid_y, mid_z) = _spec_params(ctx)
        ctx.handover_max_z = 0.0
        ctx.r_xy_off = np.array([0.0, -0.046], dtype=np.float64)
        # Near-vertical pitch=-0.18 wraps the full 17mm flat silicone pad around the 13mm shank with zero corner pop-out!
        rl_pick = aloha_top_down("left", yaw=wyaw, pitch=-0.18, device=ctx.device)
        rl_hand = aloha_top_down("left", yaw=0.0, pitch=-0.18, device=ctx.device)
        rr_hand = aloha_top_down("right", yaw=0.0, pitch=-0.18, device=ctx.device)
        rr_dock = aloha_top_down("right", yaw=tyaw, pitch=-0.18, device=ctx.device)

        def track_z(c, _k):
            ctx.handover_max_z = max(ctx.handover_max_z, float(obj_pos(c, "wrench")[2]))

        def wrench_body_pt(c, dy_local: float, dz_world: float = 0.0):
            pose = c.scene["wrench"].data.root_link_pose_w.torch[0].detach().cpu().numpy()
            pos = pose[:3].astype(np.float64)
            qx, qy, qz, qw = [float(v) for v in pose[3:7]]
            y_axis = np.array([
                2.0 * (qx * qy - qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz + qx * qw),
            ], dtype=np.float64)
            if y_axis[1] < 0.0:
                y_axis = -y_axis
            pt = pos + dy_local * y_axis
            pt[2] += dz_world
            # Defensive workspace clamp so IK never chases an out-of-bounds pose
            pt[0] = float(np.clip(pt[0], 0.25, 0.65))
            pt[1] = float(np.clip(pt[1], -0.25, 0.25))
            pt[2] = float(np.clip(pt[2], 0.008, 0.30))
            return pt

        def pick_pt(c, dz_extra: float = 0.0):
            pt = wrench_body_pt(c, +0.032, 0.0)
            # At pitch=-0.18 rad, pad bottom is ~8.0mm below tool_pos:
            # z=0.0102 keeps pads 2.2mm clear of table while engaging 10.8mm of the 13mm shank!
            pt[2] = max(0.0102, float(pt[2]) + 0.0036) + dz_extra
            return pt

        def cal_right_hand(c):
            s = getattr(c.servo, "right", None) or getattr(c.servo, "arm_r", None)
            if s is not None and hasattr(s, "tool_pos"):
                tp = s.tool_pos()[0].detach().cpu().numpy()
                wp = obj_pos(c, "wrench")
                c.r_xy_off = np.clip(tp[:2] - wp[:2], -0.09, 0.09)

        l_rest = (0.44, 0.23, 0.22)
        r_rest = (0.44, -0.23, 0.22)
        # col_shank half-width=9.25mm; 5.0mm finger_pos gives firm ~4.2N pinch (zero slip, zero ejection!)
        grip = 0.0050
        wps = [
            BimanualWaypoint("approach_wrench", lambda c: pick_pt(c, 0.095), rl_pick, 0.038, r_rest, rr_hand, 0.038, ori_tol=0.08, max_steps=44),
            BimanualWaypoint("descend_wrench", lambda c: pick_pt(c, 0.0), rl_pick, 0.038, r_rest, rr_hand, 0.038, tol=0.004, ori_tol=0.08, max_steps=42, speed=0.011),
            BimanualWaypoint(
                "grasp_left_arm", lambda c: pick_pt(c, 0.0), rl_pick, grip, r_rest, rr_hand, 0.038, dwell=14, max_steps=22, speed=0.006,
                on_enter=lambda c: c.emit(0.008, "wrench_pickup"),
            ),
            BimanualWaypoint("lift_to_midair_center", (mid_x, mid_y, mid_z), rl_hand, grip, (mid_x, -0.155, mid_z + 0.015), rr_hand, 0.040, tol=0.010, max_steps=48, speed=0.012, on_step=track_z),
            BimanualWaypoint("right_arm_align_midair", (mid_x, mid_y, mid_z), rl_hand, grip, lambda c: wrench_body_pt(c, -0.046, 0.001), rr_hand, 0.040, tol=0.005, max_steps=44, speed=0.013, on_step=track_z),
            BimanualWaypoint(
                "dual_grasp_handover", (mid_x, mid_y, mid_z), rl_hand, grip, lambda c: wrench_body_pt(c, -0.046, 0.001), rr_hand, grip,
                dwell=14, max_steps=22, speed=0.006, on_step=track_z, on_enter=lambda c: c.emit(0.016, "handover_metal_click"),
            ),
            BimanualWaypoint("release_left_arm", (mid_x, mid_y, mid_z), rl_hand, 0.038, lambda c: wrench_body_pt(c, -0.046, 0.001), rr_hand, grip, dwell=10, max_steps=16, speed=0.006, on_step=track_z),
            BimanualWaypoint(
                "retract_left_move_over_tray", l_rest, rl_hand, 0.038,
                lambda c: (tray_pos[0] + 0.002 + c.r_xy_off[0], tray_pos[1] + 0.002 + c.r_xy_off[1], 0.145), rr_dock, grip,
                tol=0.008, max_steps=52, speed=0.011, on_enter=cal_right_hand, on_step=track_z,
            ),
            BimanualWaypoint(
                "align_over_yellow_bed", l_rest, rl_hand, 0.038,
                lambda c: (tray_pos[0] + 0.002 + c.r_xy_off[0], tray_pos[1] + 0.002 + c.r_xy_off[1], 0.085), rr_dock, grip,
                tol=0.005, max_steps=30, speed=0.008, on_enter=cal_right_hand,
            ),
            BimanualWaypoint(
                "dock_into_tray", l_rest, rl_hand, 0.038,
                lambda c: (tray_pos[0] + c.r_xy_off[0], tray_pos[1] + c.r_xy_off[1], 0.026), rr_dock, grip,
                tol=0.005, dwell=8, max_steps=44, speed=0.007, on_enter=cal_right_hand,
                on_exit=lambda c: c.emit(0.018, "wrench_seat_tray"),
            ),
            BimanualWaypoint("release_in_tray", l_rest, rl_hand, 0.038, lambda c: (tray_pos[0] + c.r_xy_off[0], tray_pos[1] + c.r_xy_off[1], 0.026), rr_dock, 0.024, dwell=14, max_steps=20, speed=0.005),
            BimanualWaypoint("lift_clear_tray", l_rest, rl_hand, 0.038, lambda c: (tray_pos[0] + c.r_xy_off[0], tray_pos[1] + c.r_xy_off[1], 0.115), rr_dock, 0.024, tol=0.010, max_steps=22, speed=0.010),
            BimanualWaypoint("finish_retract", l_rest, rl_hand, 0.038, r_rest, rr_hand, 0.036, dwell=12, max_steps=32, speed=0.014),
        ]
        return BimanualWaypointController(wps)

    def check(ctx):
        tray_pos, _, _, _ = _spec_params(ctx)
        p = obj_pos(ctx, "wrench")
        xy = float(np.hypot(p[0] - tray_pos[0], p[1] - tray_pos[1]))
        ok = (ctx.handover_max_z > 0.12) and (xy < 0.026) and (p[2] < 0.028)
        return ok, {
            "final_wrench_pos": p.round(4).tolist(),
            "handover_max_z_m": round(ctx.handover_max_z, 4),
            "tray_xy_err_m": round(xy, 4),
        }

    return BenchTaskDef(
        task_id="3d_07_bimanual_wrench_handover",
        modality="3d",
        robot_mode="aloha_bimanual",
        title_en="Side-by-Side ALOHA 2 Mid-Air Forged Wrench Handover & Industrial Tray Docking",
        title_zh="双臂并排协作空中传接世达扳手并精准入工业收纳盘",
        duration_s=13.5,
        build_entities=entities,
        sample_episode=sample_episode,
        num_variants=1,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="metal_2",
            mechanism="impact",
            prompt="Two robotic arms pass a forged steel wrench in mid-air with a crisp metallic click, and the receiving arm places the wrench neatly into a yellow-lined industrial tool tray.",
            mass_kg=0.22,
            damping_scale=0.65,
        ),
        contact_pairs=[
            ("wrench_tray", ("SteelWrench",), ("WrenchTray",)),
            ("wrench_table", ("SteelWrench",), ("Table",)),
        ],
        camera_eye=(1.30, 0.0, 0.56),
        camera_lookat=(0.44, 0.0, 0.13),
        camera_fov=50.0,
    )


def get_tasks() -> list[BenchTaskDef]:
    return [
        task_3d_01_buzz_wire(),
        task_3d_02_hang_mug(),
        task_3d_03_tulip_vase(),
        task_3d_04_transparent_cup_carrier(),
        task_3d_05_elevated_stack_blocks(),
        task_3d_06_book_bookshelf(),
        task_3d_07_bimanual_wrench_handover(),
    ]

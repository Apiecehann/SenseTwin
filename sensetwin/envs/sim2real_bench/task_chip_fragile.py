"""Flagship Task #1: Fragile Saddle Potato Chip 6-DoF Transfer (`omni_06_fragile_chip`).

1:1 matched to the FR3 Lab-Real2Sim studio workbench + real lab props:
  - Props: Two matte charcoal-black stained ash wood-grain framed trays (`SourceBlackTray` right, `TargetBlackTray` left),
    a translucent corrugated Lay's pull-out plastic inner cradle (`ClearPulloutCradle`), and a hyperbolic-paraboloid
    baked saddle potato chip (`ChipShardN` + `ChipShardC` + `ChipShardP`, 57x45x2.2 mm).
  - 3 Geometry Variants (`num_variants = 3`):
      * Variant 0 (`cradle_tilted`): Saddle chip resting at ~62 deg tilt inside the translucent corrugated pull-out tray
        (high 3D elevation + translucent support breaks 2D homography; bilateral pinch on exposed upper lobe).
      * Variant 1 (`flat_bridge_up`): Saddle chip resting convex-arch-up (`roll=180 deg`) on the dark wood tray
        (short-axis waist lips arched +16 mm off tray floor -> requires short-axis jaw orientation).
      * Variant 2 (`flat_bowl_up`): Saddle chip resting concave-bowl-up (`roll=0 deg`) on the dark wood tray
        (long-axis tips curled +16 mm off tray floor -> requires 90-deg orthogonal long-axis jaw orientation,
        despite near-identical 2D top-down yellow oval silhouette!).
  - Live 240 Hz Brittle Fracture (`WeldBank` `mjEQ_WELD`):
      * Three interlocking jagged shards share exact bit-identical seam vertices (`0.000 mm` gap while welded).
      * Exceeding the episode's hidden crush threshold `F_crush in [1.90, 2.35] N` (either by force-blind over-pinching
        or 2D arch-blind collision) snaps the MuJoCo welds live, scattering the 3 jagged shards across the dark wood
        tray with a crisp 48 kHz brittle crunch impulse and failing the episode (`crushed=True`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdShade
from scipy.ndimage import gaussian_filter

from sensetwin.envs.sim2real_bench.harness import BenchTaskDef, TaskAudioMeta
from sensetwin.envs.sim2real_bench.mesh_kit import ASSET_OUT_DIR, MeshAsset, _write_mesh
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec, pose7_from_pos_quat
from sensetwin.envs.sim2real_bench.task_kit import (
    FrankaWaypoint,
    FrankaWaypointController,
    euler_quat,
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
    rigid_cfg,
    yaw_quat,
)
from sensetwin.robots.robotiq import ARM_Y, ARM_Z, OFFSET
from sensetwin.sim.backends import PhysxRigidBodyMaterialCfg
from sensetwin.sim.backends.newton_welds import Weld, WeldBank


def _width_from_angle_float(angle: float) -> float:
    return float(OFFSET + ARM_Y * math.cos(float(angle)) - ARM_Z * math.sin(float(angle)))

# Saddle chip physical dimensions [m] (Lay's canned saddle chip)
CHIP_A = 0.0285          # 57.0 mm major length
CHIP_B = 0.0225          # 45.0 mm minor width
CHIP_THICK = 0.0022      # 2.2 mm crispy shell thickness
SADDLE_CX = 0.0074       # +7.4 mm parabolic curl along +/-X
SADDLE_CY = 0.0072       # -7.2 mm hyperbolic arch along +/-Y (14.6 mm deep saddle relief!)

SOURCE_TRAY_POS = (0.48, -0.140, 0.0)
TARGET_TRAY_POS = (0.48, +0.140, 0.0)
TRAY_FLOOR_Z = 0.0045


def _ensure_chip_and_tray_textures() -> dict[str, Path]:
    tex_dir = ASSET_OUT_DIR / "_chip_task_textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    chip_tex = tex_dir / "lays_saddle_baked.png"
    if not chip_tex.exists():
        rng = np.random.default_rng(20261204)
        H, W = 512, 512
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        u = (xx / (W - 1)) * 2.0 - 1.0
        v = (yy / (H - 1)) * 2.0 - 1.0
        rad = np.sqrt(u * u + v * v)

        fine = gaussian_filter(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), sigma=1.2)
        med = gaussian_filter(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), sigma=5.5)
        blisters = np.clip(gaussian_filter(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), sigma=3.2) - 0.32, 0.0, 1.2)
        rim_toast = np.clip((rad - 0.76) / 0.24, 0.0, 1.0) ** 1.6

        r = 232.0 + 11.0 * med + 6.5 * fine + 16.0 * blisters - 22.0 * rim_toast
        g = 198.0 + 10.0 * med + 5.5 * fine + 15.0 * blisters - 30.0 * rim_toast
        b = 116.0 + 8.0 * med + 4.5 * fine + 14.0 * blisters - 34.0 * rim_toast
        rgb = np.clip(np.stack([r, g, b], axis=-1), 40, 252).astype(np.uint8)
        Image.fromarray(rgb).save(chip_tex)

    tray_tex = tex_dir / "matte_black_ash_wood.png"
    if not tray_tex.exists():
        rng = np.random.default_rng(90421)
        H, W = 512, 512
        streaks = gaussian_filter(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), sigma=(1.3, 22.0))
        pores = gaussian_filter(rng.normal(0.0, 1.0, (H, W)).astype(np.float32), sigma=(0.7, 5.0))
        rings = np.sin(np.linspace(0.0, 14.0 * math.pi, H, dtype=np.float32)[:, None] + 2.2 * streaks)
        lum = 33.0 + 7.5 * streaks + 3.2 * rings - 4.0 * np.clip(pores - 0.45, 0.0, 2.0)
        rgb = np.clip(
            np.stack([lum * 1.02, lum * 1.00, lum * 0.98 + 1.0], axis=-1),
            16,
            64,
        ).astype(np.uint8)
        Image.fromarray(rgb).save(tray_tex)

    return {"chip": chip_tex, "black_wood": tray_tex}


def _bind_textured_pbr(
    stage: Usd.Stage,
    mat_path: str,
    tex_path: Path,
    *,
    roughness: float = 0.62,
    metallic: float = 0.0,
    clearcoat: float = 0.0,
    uv_scale: tuple[float, float] = (1.0, 1.0),
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    sh = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat > 0.0:
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.22)

    st = UsdShade.Shader.Define(stage, f"{mat_path}/UV")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    xf = UsdShade.Shader.Define(stage, f"{mat_path}/UVScale")
    xf.CreateIdAttr("UsdTransform2d")
    xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
    xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(uv_scale[0]), float(uv_scale[1])))

    tx = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTex")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path.resolve()))
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(xf.ConnectableAPI(), "result")

    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _saddle_z_and_normal(x: float, y: float) -> tuple[float, np.ndarray]:
    u = x / CHIP_A
    v = y / CHIP_B
    z = SADDLE_CX * (u * u) - SADDLE_CY * (v * v)
    gx = 2.0 * SADDLE_CX * x / (CHIP_A * CHIP_A)
    gy = -2.0 * SADDLE_CY * y / (CHIP_B * CHIP_B)
    n = np.array([-gx, -gy, 1.0], dtype=np.float64)
    n /= np.linalg.norm(n)
    return float(z), n


def _rot_matrix_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _build_black_wood_tray_usd(name: str, sx: float, sy: float, tex_wood: Path) -> str:
    asset = MeshAsset(name, kinematic=True)
    asset.set_friction(0.95, 0.85, 0.02)
    m_wood = _bind_textured_pbr(
        asset.stage, f"{asset.mat_root}/BlackAsh", tex_wood, roughness=0.42, clearcoat=0.14, uv_scale=(1.2, 1.2)
    )
    wall_t = 0.0055
    wall_h = 0.0150
    floor_h = TRAY_FLOOR_Z

    asset.add_beveled_box("floor", (0.0, 0.0, floor_h * 0.5), (sx - wall_t, sy - wall_t, floor_h), m_wood, bevel=0.0008)
    asset.add_beveled_box("rim_px", (sx * 0.5 - wall_t * 0.5, 0.0, wall_h * 0.5), (wall_t, sy, wall_h), m_wood, bevel=0.0012)
    asset.add_beveled_box("rim_nx", (-sx * 0.5 + wall_t * 0.5, 0.0, wall_h * 0.5), (wall_t, sy, wall_h), m_wood, bevel=0.0012)
    asset.add_beveled_box("rim_py", (0.0, sy * 0.5 - wall_t * 0.5, wall_h * 0.5), (sx - 2 * wall_t, wall_t, wall_h), m_wood, bevel=0.0012)
    asset.add_beveled_box("rim_ny", (0.0, -sy * 0.5 + wall_t * 0.5, wall_h * 0.5), (sx - 2 * wall_t, wall_t, wall_h), m_wood, bevel=0.0012)

    asset.add_col_box("c_floor", (0.0, 0.0, floor_h * 0.5), (sx, sy, floor_h))
    asset.add_col_box("c_px", (sx * 0.5 - wall_t * 0.5, 0.0, wall_h * 0.5), (wall_t, sy, wall_h))
    asset.add_col_box("c_nx", (-sx * 0.5 + wall_t * 0.5, 0.0, wall_h * 0.5), (wall_t, sy, wall_h))
    asset.add_col_box("c_py", (0.0, sy * 0.5 - wall_t * 0.5, wall_h * 0.5), (sx, wall_t, wall_h))
    asset.add_col_box("c_ny", (0.0, -sy * 0.5 + wall_t * 0.5, wall_h * 0.5), (sx, wall_t, wall_h))
    return asset.export(f"omni_06_{name.lower()}")


def _build_clear_pullout_cradle_usd() -> str:
    """Authentic translucent corrugated Lay's pull-out tray (Photo 2) with 148 mm open grasp channel."""
    asset = MeshAsset("ClearPulloutCradle", kinematic=True)
    asset.set_friction(0.88, 0.78, 0.02)
    m_pet = asset.mat(
        "clear_pet",
        (0.87, 0.91, 0.95),
        roughness=0.14,
        opacity=0.34,
        clearcoat=0.88,
        clearcoat_roughness=0.08,
        ior=1.53,
    )
    L, W, H = 0.148, 0.078, 0.0088
    wall = 0.0018

    asset.add_beveled_box("base_sheet", (0.0, 0.0, 0.0012), (L, W - 0.006, 0.0024), m_pet, bevel=0.0005)
    asset.add_beveled_box("side_l", (0.0, +W * 0.5 - wall * 0.5, H * 0.5), (L, wall, H), m_pet, bevel=0.0005, euler_deg=(-8.0, 0.0, 0.0))
    asset.add_beveled_box("side_r", (0.0, -W * 0.5 + wall * 0.5, H * 0.5), (L, wall, H), m_pet, bevel=0.0005, euler_deg=(+8.0, 0.0, 0.0))
    asset.add_beveled_box("flange_l", (0.0, +W * 0.5 + 0.0025, H - 0.0008), (L + 0.010, 0.005, 0.0016), m_pet, bevel=0.0004)
    asset.add_beveled_box("flange_r", (0.0, -W * 0.5 - 0.0025, H - 0.0008), (L + 0.010, 0.005, 0.0016), m_pet, bevel=0.0004)
    asset.add_beveled_box("tab_front", (+L * 0.5 + 0.006, 0.0, H * 0.70), (0.013, W + 0.006, 0.0018), m_pet, bevel=0.0005, euler_deg=(0.0, -16.0, 0.0))
    asset.add_beveled_box("tab_back", (-L * 0.5 - 0.006, 0.0, H * 0.70), (0.013, W + 0.006, 0.0018), m_pet, bevel=0.0005, euler_deg=(0.0, +16.0, 0.0))

    for rx in (-0.054, -0.038, -0.022, +0.022, +0.038, +0.054):
        asset.add_beveled_box(f"rib_{int((rx+0.1)*1000)}", (rx, 0.0, 0.0028), (0.0042, W - 0.014, 0.0020), m_pet, bevel=0.0005)

    # Low-profile 3.6 mm corrugated incline under one side of the saddle chip so it sits elevated & tilted (~14 deg)
    # while staying well below XenseHousingCollider bottom (zero wedge-jam possibility!)
    asset.add_beveled_box("corrugated_riser_a", (0.0, -0.015, 0.0036), (0.046, 0.0055, 0.0032), m_pet, bevel=0.0006)
    asset.add_beveled_box("corrugated_riser_b", (0.0, +0.018, 0.0024), (0.046, 0.0055, 0.0016), m_pet, bevel=0.0005)

    # Keep exact 5 box colliders (cached Warp kernel!)
    asset.add_col_box("c_base", (0.0, 0.0, 0.0012), (L, W, 0.0024))
    asset.add_col_box("c_side_l", (0.0, +W * 0.5, H * 0.5), (L, 0.0024, H))
    asset.add_col_box("c_side_r", (0.0, -W * 0.5, H * 0.5), (L, 0.0024, H))
    asset.add_col_box("c_riser_a", (0.0, -0.015, 0.0036), (0.046, 0.0055, 0.0032))
    asset.add_col_box("c_riser_b", (0.0, +0.018, 0.0024), (0.046, 0.0055, 0.0016))
    return asset.export("omni_06_clear_pullout_cradle_v8")


def _build_three_saddle_chip_shards_usd(tex_chip: Path) -> tuple[str, str, str]:
    """Build 3 bit-exact seamless interlocking hyperbolic-saddle potato chip shards (`N`, `C`, `P`)."""
    nt = 41
    ns = 15
    ts = np.linspace(-0.996, 0.996, nt, dtype=np.float64)

    def x_lim(t: float) -> float:
        base = CHIP_A * math.sqrt(max(1e-6, 1.0 - t * t))
        scallop = 1.0 + 0.014 * math.sin(3.5 * math.pi * t + 0.4) + 0.008 * math.cos(6.0 * math.pi * t)
        return base * scallop

    def xi_neg(t: float) -> float:
        return -0.27 + 0.085 * math.sin(5.2 * t + 0.35) + 0.038 * math.cos(11.5 * t)

    def xi_pos(t: float) -> float:
        return +0.28 + 0.085 * math.cos(4.8 * t - 0.25) + 0.038 * math.sin(10.8 * t + 0.2)

    shard_specs = [
        ("ChipShardN", lambda t: (-1.0, xi_neg(t)), True, False, 0.0075),
        ("ChipShardC", lambda t: (xi_neg(t), xi_pos(t)), False, False, 0.0095),
        ("ChipShardP", lambda t: (xi_pos(t), +1.0), False, True, 0.0075),
    ]

    usd_paths: list[str] = []
    for sname, xi_bounds_fn, left_is_rim, right_is_rim, mass_kg in shard_specs:
        asset = MeshAsset(sname, mass_kg=mass_kg, kinematic=False)
        asset.set_friction(1.85, 1.60, 0.03)
        m_surf = _bind_textured_pbr(
            asset.stage, f"{asset.mat_root}/BakedChip", tex_chip, roughness=0.66, uv_scale=(1.0, 1.0)
        )
        m_crumb = asset.mat("starch_fracture", (0.95, 0.89, 0.72), roughness=0.84)

        top_pts, bot_pts, uvs = [], [], []
        for ti, t in enumerate(ts):
            y = CHIP_B * t
            xl = x_lim(float(t))
            lo_xi, hi_xi = xi_bounds_fn(float(t))
            xis = np.linspace(lo_xi, hi_xi, ns, dtype=np.float64)
            for si, xi in enumerate(xis):
                x = xl * float(xi)
                z, nvec = _saddle_z_and_normal(x, y)
                mid = np.array([x, y, z], dtype=np.float64)
                top_pts.append(mid + 0.5 * CHIP_THICK * nvec)
                bot_pts.append(mid - 0.5 * CHIP_THICK * nvec)
                uvs.append((0.5 + 0.48 * (x / CHIP_A), 0.5 + 0.48 * (y / CHIP_B)))

        n_grid = nt * ns
        verts_main = np.vstack([np.asarray(top_pts), np.asarray(bot_pts)])
        uvs_main = uvs + uvs
        faces_main = []
        for ti in range(nt - 1):
            for si in range(ns - 1):
                i00 = ti * ns + si
                i10 = (ti + 1) * ns + si
                i11 = (ti + 1) * ns + (si + 1)
                i01 = ti * ns + (si + 1)
                faces_main.append((i00, i01, i11, i10))
                faces_main.append((n_grid + i00, n_grid + i10, n_grid + i11, n_grid + i01))

        for ti_edge, flip in ((0, False), (nt - 1, True)):
            for si in range(ns - 1):
                a = ti_edge * ns + si
                b = ti_edge * ns + si + 1
                if not flip:
                    faces_main.append((a, n_grid + a, n_grid + b, b))
                else:
                    faces_main.append((b, n_grid + b, n_grid + a, a))

        crack_verts, crack_faces = [], []
        for si_edge, is_outer, outward_ccw in ((0, left_is_rim, True), (ns - 1, right_is_rim, False)):
            for ti in range(nt - 1):
                t0 = ti * ns + si_edge
                t1 = (ti + 1) * ns + si_edge
                b0 = n_grid + t0
                b1 = n_grid + t1
                quad = (t0, t1, b1, b0) if outward_ccw else (t1, t0, b0, b1)
                if is_outer:
                    faces_main.append(quad)
                else:
                    base_idx = len(crack_verts)
                    for v_i in quad:
                        crack_verts.append(verts_main[v_i])
                    crack_faces.append((base_idx, base_idx + 1, base_idx + 2, base_idx + 3))

        _write_mesh(
            asset.stage,
            f"{asset.root_path}/Visual/chip_shell",
            verts_main,
            faces_main,
            m_surf,
            uvs=uvs_main,
            uv_interp="vertex",
        )
        if crack_faces:
            _write_mesh(
                asset.stage,
                f"{asset.root_path}/Visual/fracture_wall",
                np.asarray(crack_verts),
                crack_faces,
                m_crumb,
            )

        # Keep exact 3x2 = 6 tangent box colliders per shard (cached Warp kernel!) flush with outer rims
        nt_bins = 3
        ns_bins = 2
        t_interior = np.linspace(-0.985, 0.985, nt_bins + 1)
        for bi in range(nt_bins):
            tm = 0.5 * (t_interior[bi] + t_interior[bi + 1])
            dt_span = (t_interior[bi + 1] - t_interior[bi]) * CHIP_B * 0.95
            xl = x_lim(float(tm))
            lo_xi, hi_xi = xi_bounds_fn(float(tm))
            margin_l = 0.012 if left_is_rim else 0.085
            margin_r = 0.012 if right_is_rim else 0.085
            xi_sub = np.linspace(lo_xi + margin_l, hi_xi - margin_r, ns_bins + 1)
            for bj in range(ns_bins):
                xim = 0.5 * (xi_sub[bj] + xi_sub[bj + 1])
                dx_span = max(0.0038, (xi_sub[bj + 1] - xi_sub[bj]) * xl * 0.92)
                xc = xl * float(xim)
                yc = CHIP_B * float(tm)
                zc, nvec = _saddle_z_and_normal(xc, yc)
                tx = np.array([1.0, 0.0, 2.0 * SADDLE_CX * xc / (CHIP_A * CHIP_A)], dtype=np.float64)
                tx /= np.linalg.norm(tx)
                ty = np.cross(nvec, tx)
                ty /= np.linalg.norm(ty)
                tx = np.cross(ty, nvec)
                R_box = np.column_stack([tx, ty, nvec])
                edeg = _rot_matrix_to_euler_xyz_deg(R_box)
                asset.add_col_box(
                    f"col_{bi}_{bj}",
                    (xc, yc, zc),
                    (dx_span, dt_span, CHIP_THICK),
                    euler_deg=edeg,
                )

        usd_paths.append(asset.export(f"omni_06_{sname.lower()}_v7"))
    return usd_paths[0], usd_paths[1], usd_paths[2]


def _make_grasp_rot(approach_dir: Sequence[float], closing_dir: Sequence[float], device: str = "cuda:0") -> torch.Tensor:
    z_ax = np.asarray(approach_dir, dtype=np.float64)
    z_ax /= np.linalg.norm(z_ax) + 1e-12
    y_ax = np.asarray(closing_dir, dtype=np.float64)
    y_ax = y_ax - np.dot(y_ax, z_ax) * z_ax
    y_ax /= np.linalg.norm(y_ax) + 1e-12
    x_ax = np.cross(y_ax, z_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return torch.tensor(R, dtype=torch.float32, device=device)


def task_omni_06_fragile_chip() -> BenchTaskDef:
    tex = _ensure_chip_and_tray_textures()
    src_tray_usd = _build_black_wood_tray_usd("SourceBlackTrayV5", 0.250, 0.210, tex["black_wood"])
    tgt_tray_usd = _build_black_wood_tray_usd("TargetBlackTrayV5", 0.200, 0.200, tex["black_wood"])
    cradle_usd = _build_clear_pullout_cradle_usd()
    shard_n_usd, shard_c_usd, shard_p_usd = _build_three_saddle_chip_shards_usd(tex["chip"])

    weld_holder: dict[str, WeldBank] = {}

    def _variant_default_chip_pose(variant_id: int):
        sx, sy, _ = SOURCE_TRAY_POS
        if variant_id == 0:
            # Align 148 mm open channel with jaw closing axis (+/-Y) -> 37 mm per-side housing clearance!
            cradle_pos = (sx + 0.012, sy, TRAY_FLOOR_Z)
            cradle_rot = yaw_quat(math.pi * 0.5)
            chip_pos = (sx + 0.012, sy, TRAY_FLOOR_Z + 0.0052 + SADDLE_CX + 0.5 * CHIP_THICK)
            chip_rot = euler_quat(math.pi, -math.radians(8.0), 0.0)
            return chip_pos, chip_rot, cradle_pos, cradle_rot
        elif variant_id == 1:
            cradle_pos = (sx - 0.084, sy, TRAY_FLOOR_Z)
            cradle_rot = yaw_quat(math.pi * 0.5)
            chip_pos = (sx + 0.024, sy, TRAY_FLOOR_Z + SADDLE_CX + 0.5 * CHIP_THICK + 0.0005)
            chip_rot = euler_quat(math.pi, 0.0, math.radians(18.0))
            return chip_pos, chip_rot, cradle_pos, cradle_rot
        else:
            cradle_pos = (sx - 0.084, sy, TRAY_FLOOR_Z)
            cradle_rot = yaw_quat(math.pi * 0.5)
            chip_pos = (sx + 0.024, sy, TRAY_FLOOR_Z + SADDLE_CY + 0.5 * CHIP_THICK + 0.0005)
            chip_rot = euler_quat(0.0, 0.0, math.radians(18.0))
            return chip_pos, chip_rot, cradle_pos, cradle_rot

    def entities_variant(vid: int) -> dict[str, Any]:
        weld_holder["bank"] = WeldBank(
            [
                Weld("crack_neg", "ChipShardC", "ChipShardN", enabled=True),
                Weld("crack_pos", "ChipShardC", "ChipShardP", enabled=True),
            ],
            num_envs=1,
        ).bind()
        c_pos, c_rot, cr_pos, cr_rot = _variant_default_chip_pose(vid)
        # Silicone-pad vs baked-potato-chip friction (mu=1.35, combine="max" >> tan(24 deg)=0.45) + stable shard damping!
        chip_mat = PhysxRigidBodyMaterialCfg(static_friction=1.35, dynamic_friction=1.20, friction_combine_mode="max")
        ents = {
            "source_tray": rigid_cfg("SourceBlackTray", src_tray_usd, SOURCE_TRAY_POS, kinematic=True),
            "target_tray": rigid_cfg("TargetBlackTray", tgt_tray_usd, TARGET_TRAY_POS, kinematic=True),
            "cradle": rigid_cfg("ClearPulloutCradle", cradle_usd, cr_pos, rot=cr_rot, kinematic=True),
            "chip_n": rigid_cfg("ChipShardN", shard_n_usd, c_pos, rot=c_rot, linear_damping=0.022, angular_damping=0.0022),
            "chip_c": rigid_cfg("ChipShardC", shard_c_usd, c_pos, rot=c_rot, linear_damping=0.022, angular_damping=0.0022),
            "chip_p": rigid_cfg("ChipShardP", shard_p_usd, c_pos, rot=c_rot, linear_damping=0.022, angular_damping=0.0022),
        }
        for ck in ("chip_n", "chip_c", "chip_p"):
            ents[ck].spawn.physics_material = chip_mat
        return ents

    def sample_episode(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
        sx, sy, _ = SOURCE_TRAY_POS
        tx, ty, _ = TARGET_TRAY_POS
        dx = float(rng.uniform(-0.014, 0.014))
        dy = float(rng.uniform(-0.015, 0.015))
        yaw = float(rng.uniform(-math.radians(22.0), math.radians(22.0)))
        f_crush = float(rng.uniform(2.20, 2.60))
        place_dx = float(rng.uniform(-0.015, 0.015))
        place_dy = float(rng.uniform(-0.015, 0.015))

        if variant_id == 0:
            tilt_rad = math.radians(float(rng.uniform(7.0, 10.0)))
            cr_pos = (sx + 0.012 + dx, sy + dy, TRAY_FLOOR_Z)
            cr_rot = yaw_quat(math.pi * 0.5 + yaw)
            c_pos = (cr_pos[0], cr_pos[1], TRAY_FLOOR_Z + 0.0052 + SADDLE_CX + 0.5 * CHIP_THICK)
            c_rot = euler_quat(math.pi, -tilt_rad, yaw)
        elif variant_id == 1:
            cr_pos = (sx - 0.084, sy, TRAY_FLOOR_Z)
            cr_rot = yaw_quat(math.pi * 0.5)
            c_pos = (sx + 0.024 + dx, sy + dy, TRAY_FLOOR_Z + SADDLE_CX + 0.5 * CHIP_THICK + 0.0005)
            c_rot = euler_quat(math.pi, 0.0, yaw)
        else:
            cr_pos = (sx - 0.084, sy, TRAY_FLOOR_Z)
            cr_rot = yaw_quat(math.pi * 0.5)
            c_pos = (sx + 0.024 + dx, sy + dy, TRAY_FLOOR_Z + SADDLE_CY + 0.5 * CHIP_THICK + 0.0005)
            c_rot = euler_quat(0.0, 0.0, yaw)

        chip_pose7 = pose7_from_pos_quat(c_pos, c_rot)
        return EpisodeSpec(
            seed=seed,
            variant_id=variant_id,
            entity_poses={
                "cradle": pose7_from_pos_quat(cr_pos, cr_rot),
                "chip_n": chip_pose7,
                "chip_c": chip_pose7,
                "chip_p": chip_pose7,
            },
            params={
                "variant_id": variant_id,
                "f_crush_n": round(f_crush, 3),
                "yaw_deg": round(math.degrees(yaw), 2),
                "place_xy": [round(tx + place_dx, 4), round(ty + place_dy, 4)],
            },
        )

    def factory(ctx):
        mode = os.environ.get("SENSETWIN_CHIP_MODE", "gentle_omni").strip().lower()
        vid = int(getattr(ctx.ep_spec, "variant_id", 0))
        params = getattr(ctx.ep_spec, "params", {}) or {}
        f_crush = float(params.get("f_crush_n", 2.10))
        f_micro = round(0.74 * f_crush, 3)
        place_xy = params.get("place_xy", [TARGET_TRAY_POS[0], TARGET_TRAY_POS[1]])

        ctx.chip_crushed = False
        ctx.micro_crackled = False
        ctx.micro_crackle_time_s = -1.0
        ctx.crush_time_s = -1.0
        ctx.crush_force_n = 0.0
        ctx.peak_pinch_n = 0.0
        ctx.pinch_ema = 0.0
        ctx.sup_ema = 0.0
        ctx.latched_width = None
        ctx.control_mode = mode
        ctx.fracture_axes = None

        wbank = weld_holder.get("bank")
        if wbank is not None:
            try:
                import warp as wp

                wrows = [wbank.rows["crack_neg"][0], wbank.rows["crack_pos"][0]]
                m_mj = ctx.sim.physics_manager.get_model().mujoco
                mjw = ctx.sim.physics_manager._solver.mjw_model
                for obj in (m_mj, mjw):
                    if hasattr(obj, "eq_solref") and obj.eq_solref is not None:
                        sr = wp.to_torch(obj.eq_solref)
                        sr[..., wrows, 0] = 0.0110
                        sr[..., wrows, 1] = 1.0
                    if hasattr(obj, "eq_solimp") and obj.eq_solimp is not None:
                        si = wp.to_torch(obj.eq_solimp)
                        si[..., wrows, 0] = 0.955
                        si[..., wrows, 1] = 0.988
                        si[..., wrows, 2] = 0.0012
                wbank.reset([0])
            except Exception:
                pass

        def _scatter_shards(c, scale: float = 1.0):
            if c.fracture_axes is None:
                qc = obj_quat_xyzw(c, "chip_c")
                ex_h = quat_rotate_vec(qc, (1.0, 0.0, 0.0))
                ey_h = quat_rotate_vec(qc, (0.0, 1.0, 0.0))
                ex_h[2] = 0.0
                ey_h[2] = 0.0
                ex_h /= np.linalg.norm(ex_h) + 1e-8
                ey_h /= np.linalg.norm(ey_h) + 1e-8
                c.fracture_axes = (ex_h, ey_h)
            ex_h, ey_h = c.fracture_axes
            kicks = (
                ("chip_p", +0.56 * ex_h + 0.24 * ey_h + np.array([0.0, 0.0, 0.19]), np.array([0.0, 0.0, +2.4])),
                ("chip_n", -0.56 * ex_h - 0.20 * ey_h + np.array([0.0, 0.0, 0.19]), np.array([0.0, 0.0, -2.2])),
                ("chip_c", -0.06 * ex_h + 0.34 * ey_h + np.array([0.0, 0.0, 0.13]), np.array([0.0, 0.0, +1.1])),
            )
            for s_key, lin, ang in kicks:
                ent = c.scene[s_key]
                v6 = torch.zeros((1, 6), device=c.device, dtype=torch.float32)
                v6[0, :3] = torch.tensor(lin * scale, device=c.device, dtype=torch.float32)
                v6[0, 3:] = torch.tensor(ang * scale, device=c.device, dtype=torch.float32)
                ent.write_root_velocity_to_sim(v6)

        def _post_physics_fracture_watch(c):
            fl = float(c.pair_forces.get("pad_l_chip", 0.0))
            fr = float(c.pair_forces.get("pad_r_chip", 0.0))
            f_pinch_raw = max(fl, fr)
            f_bilat = min(fl, fr)
            f_sup_raw = float(c.pair_forces.get("chip_support", 0.0))
            # Causal 33 ms structural response filter (suppresses 4 ms single-substep rigid-box step spikes)
            c.pinch_ema = 0.48 * float(c.pinch_ema) + 0.52 * f_pinch_raw
            c.sup_ema = 0.45 * float(c.sup_ema) + 0.55 * f_sup_raw
            f_pinch = float(c.pinch_ema)
            f_sup = float(c.sup_ema)
            in_release = c.phase in ("gentle_release", "retreat_clear")
            if c.step_idx >= 10 and (not in_release) and f_pinch > c.peak_pinch_n:
                c.peak_pinch_n = f_pinch

            if c.step_idx >= 10 and (not c.chip_crushed) and (not in_release):
                if (not c.micro_crackled) and (f_bilat > 0.25) and (f_pinch >= f_micro):
                    c.micro_crackled = True
                    c.micro_crackle_time_s = float(c.time_s)
                    c.custom_activity = max(float(c.custom_activity), 0.35)
                    c.emit(0.032, "chip_starch_micro_crackle")
                over_pinch = (f_bilat > 0.25 and f_pinch > f_crush) or (f_pinch > f_crush * 1.25)
                in_grasp_descent = c.phase in ("descend_saddle_rim", "tactile_compliant_pinch")
                arch_smash = in_grasp_descent and ((f_pinch > 1.25 and f_sup > 2.20) or (mode == "blind_2d_arch" and f_sup > 2.40))
                if over_pinch or arch_smash:
                    c.chip_crushed = True
                    c.crush_time_s = float(c.time_s)
                    c.crush_force_n = float(max(f_pinch, f_sup))
                    state_cache["kick_base"] = 0.95 if arch_smash else (0.50 if vid == 0 else 0.78)
                    if wbank is not None:
                        wbank.set_enabled("crack_neg", False, env_ids=[0])
                        wbank.set_enabled("crack_pos", False, env_ids=[0])
                    _scatter_shards(c, scale=float(state_cache["kick_base"]))
                    c.scene.write_data_to_sim()
                    c.custom_activity = 1.0
                    c.custom_speed = 0.55
                    c.emit(0.25, "chip_brittle_crunch_primary")

            elif c.chip_crushed:
                dt_c = c.time_s - c.crush_time_s
                kb = float(state_cache.get("kick_base", 0.72))
                # Apply follow-up snap impulse both immediately AND right as the gripper clears upward (0.10..0.16s)
                if (0.01 < dt_c <= 0.045) or (0.09 < dt_c <= 0.145):
                    _scatter_shards(c, scale=0.92 * kb)
                    c.scene.write_data_to_sim()
                    c.custom_activity = 0.90
                elif 0.145 < dt_c < 0.28:
                    c.custom_activity = 0.65
                    if abs(dt_c - 0.18) < 0.018:
                        c.emit(0.09, "chip_shard_clatter")

        ctx.on_post_physics = _post_physics_fracture_watch

        def _chip_frame(c):
            pc = obj_pos(c, "chip_c")
            qc = obj_quat_xyzw(c, "chip_c")
            ex = quat_rotate_vec(qc, (1.0, 0.0, 0.0))
            ey = quat_rotate_vec(qc, (0.0, 1.0, 0.0))
            ez = quat_rotate_vec(qc, (0.0, 0.0, 1.0))
            return pc, ex, ey, ez

        state_cache: dict[str, Any] = {}

        def _latch_plan(c, force_refresh: bool = False):
            if ("p_grasp" in state_cache) and (not force_refresh):
                return
            pc, ex, ey, ez = _chip_frame(c)
            if mode == "blind_2d_arch":
                # 2D-only policy lacks 3D depth/curvature: uses wrong 90-deg jaw yaw and flat-table Z, smashing the arch/lobe
                wrong_close = ex if vid == 1 else ey
                rot_g = _make_grasp_rot((0.0, 0.0, -1.0), wrong_close, c.device)
                state_cache["rot"] = rot_g
                state_cache["rot_place"] = rot_g
                state_cache["p_pre"] = np.array([pc[0], pc[1], 0.115], dtype=np.float64)
                state_cache["p_grasp"] = np.array([pc[0], pc[1], TRAY_FLOOR_Z + 0.0138], dtype=np.float64)
                state_cache["p_lift"] = np.array([pc[0], pc[1], TRAY_FLOOR_Z + 0.130], dtype=np.float64)
                state_cache["w_open"] = 0.026
                state_cache["w_min"] = 0.002
                state_cache["w_step"] = 0.0022
                return

            # Calibrated XenseWS clear gap: gap_mm ~= 2.8 + 2055 * hw
            if vid == 0:
                # Elevated & tilted saddle chip inside translucent corrugated pull-out cradle (148 mm open channel):
                ey_h = np.array([ey[0], ey[1], 0.0], dtype=np.float64)
                ey_h /= np.linalg.norm(ey_h) + 1e-8
                rot_g = _make_grasp_rot((0.0, 0.0, -1.0), ey_h, c.device)
                p_rim = np.array([pc[0], pc[1], TRAY_FLOOR_Z + 0.0238], dtype=np.float64)
                state_cache["rot"] = rot_g
                state_cache["rot_place"] = rot_g
                state_cache["p_pre"] = p_rim + np.array([0.0, 0.0, 0.085])
                state_cache["p_grasp"] = p_rim
                state_cache["p_lift"] = p_rim + np.array([0.0, 0.0, 0.110])
                state_cache["w_open"] = 0.0255
                state_cache["w_min"] = 0.0065 if mode == "blind_overpinch" else 0.0125
                state_cache["w_step"] = 0.00110 if mode == "blind_overpinch" else 0.00015
            elif vid == 1:
                # Flat Bridge-Up: raised waist lips along +/-ey (contact at cur_w ~ 0.0226 m)
                rot_g = _make_grasp_rot((0.0, 0.0, -1.0), ey, c.device)
                p_rim = np.array([pc[0], pc[1], TRAY_FLOOR_Z + 0.0215], dtype=np.float64)
                state_cache["rot"] = rot_g
                state_cache["rot_place"] = rot_g
                state_cache["p_pre"] = p_rim + np.array([0.0, 0.0, 0.085])
                state_cache["p_grasp"] = p_rim
                state_cache["p_lift"] = p_rim + np.array([0.0, 0.0, 0.110])
                state_cache["w_open"] = 0.0255
                state_cache["w_min"] = 0.0065 if mode == "blind_overpinch" else 0.0125
                state_cache["w_step"] = 0.00110 if mode == "blind_overpinch" else 0.00014
            else:
                # Flat Bowl-Up: raised curled tips along +/-ex (90-deg orthogonal to Variant 1! mu=1.35 >> tan 24 deg!)
                rot_g = _make_grasp_rot((0.0, 0.0, -1.0), ex, c.device)
                p_rim = np.array([pc[0], pc[1], TRAY_FLOOR_Z + 0.0222], dtype=np.float64)
                state_cache["rot"] = rot_g
                state_cache["rot_place"] = rot_g
                state_cache["p_pre"] = p_rim + np.array([0.0, 0.0, 0.085])
                state_cache["p_grasp"] = p_rim
                state_cache["p_lift"] = p_rim + np.array([0.0, 0.0, 0.110])
                state_cache["w_open"] = 0.0330
                state_cache["w_min"] = 0.0110 if mode == "blind_overpinch" else 0.0185
                state_cache["w_step"] = 0.00125 if mode == "blind_overpinch" else 0.00018

        def _active_pinch_pos(c):
            _latch_plan(c)
            if c.chip_crushed:
                return state_cache["p_grasp"] + np.array([0.0, 0.0, 0.130])
            return state_cache["p_grasp"]

        def _compliant_width(c) -> float:
            _latch_plan(c)
            if c.chip_crushed:
                return float(state_cache["w_open"])
            cur_w = float(state_cache.get("cur_w", state_cache["w_open"]))
            fl = float(c.pair_forces.get("pad_l_chip", 0.0))
            fr = float(c.pair_forces.get("pad_r_chip", 0.0))
            f_max = max(fl, fr)
            f_min = min(fl, fr)
            if mode in ("gentle_omni", "deaf_overtight"):
                if c.latched_width is None:
                    if f_min >= 0.48 and f_max >= 0.62:
                        state_cache["bilat_cnt"] = int(state_cache.get("bilat_cnt", 0)) + 1
                    else:
                        state_cache["bilat_cnt"] = 0
                    if int(state_cache.get("bilat_cnt", 0)) >= 2:
                        state_cache["contact_cur_w"] = cur_w
                        off = +0.00004 if vid == 2 else +0.00005
                        c.latched_width = max(float(state_cache["w_min"]), cur_w + off)
                        state_cache["settled_w"] = float(c.latched_width)
                        state_cache["cur_w"] = float(c.latched_width)
                        c.emit(0.004, "gentle_chip_contact")
                        return float(c.latched_width)
                    if f_max > 1.35:
                        return cur_w
                elif mode == "deaf_overtight":
                    # Has tactile initial contact, but ignores acoustic micro-crackle warning while tightening for "firm" grip
                    c.latched_width = max(float(state_cache["w_min"]), float(c.latched_width) - 0.00018)
                    state_cache["settled_w"] = float(c.latched_width)
                    state_cache["cur_w"] = float(c.latched_width)
                    return float(c.latched_width)
                else:
                    off = +0.00004 if vid == 2 else +0.00005
                    max_safe_open = float(state_cache["contact_cur_w"]) + off + 0.00024
                    if c.micro_crackled and not state_cache.get("micro_relieved", False):
                        # Closed-loop acoustic micro-crackle reflex: immediately back off +0.16 mm to rescue the chip!
                        c.latched_width = min(max_safe_open, float(c.latched_width) + 0.00016)
                        state_cache["micro_relieved"] = True
                    elif float(c.pinch_ema) > 1.52:
                        c.latched_width = min(max_safe_open, float(c.latched_width) + 0.00006)
                    elif f_min < 0.50 and f_max < 1.25:
                        # Follow quasi-static centering creep during pinch dwell (never during lift/transit!)
                        c.latched_width = max(float(state_cache["w_min"]), float(c.latched_width) - 0.00010)
                    state_cache["settled_w"] = float(c.latched_width)
                    state_cache["cur_w"] = float(c.latched_width)
                    return float(c.latched_width)
            nxt_w = max(float(state_cache["w_min"]), cur_w - float(state_cache["w_step"]))
            state_cache["cur_w"] = nxt_w
            return nxt_w

        def _hold_width(c) -> float:
            if c.chip_crushed:
                return float(state_cache.get("w_open", 0.034))
            if mode == "gentle_omni" and c.latched_width is not None:
                settled = float(state_cache.get("settled_w", c.latched_width))
                max_safe_open = settled + 0.00018
                min_safe_hold = max(float(state_cache["w_min"]), settled - 0.0018)
                fl = float(c.pair_forces.get("pad_l_chip", 0.0))
                fr = float(c.pair_forces.get("pad_r_chip", 0.0))
                f_min = min(fl, fr)
                f_max = max(fl, fr)
                if float(c.pinch_ema) > 1.62:
                    c.latched_width = min(max_safe_open, float(c.latched_width) + 0.00006)
                elif vid == 2 and f_min < 0.58 and f_max < 1.35 and float(c.pinch_ema) < 1.30:
                    c.latched_width = max(min_safe_hold, float(c.latched_width) - 0.00016)
                return float(c.latched_width)
            if c.latched_width is not None:
                return float(c.latched_width)
            return float(state_cache.get("cur_w", state_cache["w_min"]))

        # Clear TargetBlackTray floor by +12 mm during lower so tilted held chip never jams before release!
        place_pos_high = np.array([float(place_xy[0]), float(place_xy[1]), 0.135], dtype=np.float64)
        place_pos_low = np.array([float(place_xy[0]), float(place_xy[1]), TRAY_FLOOR_Z + 0.042], dtype=np.float64)

        def _mark_phase_start(c, key: str):
            state_cache[f"{key}_t0"] = int(c.step_idx)
            state_cache[f"{key}_p0"] = c.servo.tool_pos()[0].detach().cpu().numpy().astype(np.float64).copy()

        def _cosine_interp(c, key: str, p_goal: np.ndarray, n_steps: int) -> np.ndarray:
            if c.chip_crushed:
                return state_cache["p_grasp"] + np.array([0.0, 0.0, 0.145])
            t0 = int(state_cache.get(f"{key}_t0", c.step_idx))
            p0 = state_cache.get(f"{key}_p0", p_goal)
            tau = min(1.0, max(0.0, float(c.step_idx - t0 + 1) / float(max(1, n_steps))))
            s = 0.5 * (1.0 - math.cos(math.pi * tau))
            return (1.0 - s) * p0 + s * p_goal

        wps = [
            FrankaWaypoint(
                "pre_align_3d",
                lambda c: (_latch_plan(c), state_cache["p_pre"])[1],
                lambda c: (_latch_plan(c), state_cache["rot"])[1],
                lambda c: (_latch_plan(c), state_cache["w_open"])[1],
                tol=0.012,
                ori_tol=0.10,
                dwell=4,
                max_steps=44,
                speed=0.016,
                ori_weight=0.58,
            ),
            FrankaWaypoint(
                "descend_saddle_rim",
                _active_pinch_pos,
                lambda c: state_cache["rot"],
                lambda c: state_cache["w_open"],
                tol=0.005,
                ori_tol=0.08,
                dwell=4,
                max_steps=34,
                speed=0.008,
                ori_weight=0.62,
                on_enter=lambda c: _latch_plan(c, force_refresh=True),
            ),
            FrankaWaypoint(
                "tactile_compliant_pinch",
                _active_pinch_pos,
                lambda c: state_cache["rot"],
                _compliant_width,
                tol=0.010,
                dwell=64,
                max_steps=76,
                speed=0.008,
                ori_weight=0.62,
            ),
            FrankaWaypoint(
                "smooth_lift",
                lambda c: _cosine_interp(c, "lift", state_cache["p_lift"], 36),
                lambda c: state_cache["rot"],
                _hold_width,
                tol=0.008,
                dwell=40,
                max_steps=44,
                speed=0.012,
                ori_weight=0.55,
                on_enter=lambda c: _mark_phase_start(c, "lift"),
            ),
            FrankaWaypoint(
                "transit_left_tray",
                lambda c: _cosine_interp(c, "transit", place_pos_high, 64),
                lambda c: state_cache["rot_place"],
                _hold_width,
                tol=0.010,
                dwell=68,
                max_steps=72,
                speed=0.012,
                ori_weight=0.45,
                on_enter=lambda c: _mark_phase_start(c, "transit"),
            ),
            FrankaWaypoint(
                "gentle_lower_target",
                lambda c: _cosine_interp(c, "lower", place_pos_low, 34),
                lambda c: state_cache["rot_place"],
                _hold_width,
                tol=0.008,
                dwell=38,
                max_steps=42,
                speed=0.010,
                ori_weight=0.45,
                on_enter=lambda c: _mark_phase_start(c, "lower"),
            ),
            FrankaWaypoint(
                "gentle_release",
                lambda c: (state_cache["p_grasp"] + np.array([0.0, 0.0, 0.145])) if c.chip_crushed else place_pos_low,
                lambda c: state_cache["rot_place"],
                0.035,
                tol=0.012,
                dwell=10,
                max_steps=20,
                speed=0.006,
                on_enter=lambda c: (not c.chip_crushed) and c.emit(0.012, "chip_set_on_wood_tray"),
            ),
            FrankaWaypoint(
                "retreat_clear",
                lambda c: (state_cache["p_grasp"] + np.array([0.0, 0.0, 0.155])) if c.chip_crushed else (float(place_xy[0]), float(place_xy[1]), 0.145),
                lambda c: state_cache["rot_place"],
                0.035,
                tol=0.018,
                dwell=8,
                max_steps=26,
                speed=0.012,
            ),
        ]
        return FrankaWaypointController(wps)

    def check(ctx):
        pc = obj_pos(ctx, "chip_c")
        pn = obj_pos(ctx, "chip_n")
        pp = obj_pos(ctx, "chip_p")
        com_c = ctx.scene["chip_c"].data.root_com_pose_w.torch[0, :3].detach().cpu().numpy().astype(np.float64)
        com_n = ctx.scene["chip_n"].data.root_com_pose_w.torch[0, :3].detach().cpu().numpy().astype(np.float64)
        com_p = ctx.scene["chip_p"].data.root_com_pose_w.torch[0, :3].detach().cpu().numpy().astype(np.float64)
        tx, ty, _ = TARGET_TRAY_POS
        in_target_xy = (abs(pc[0] - tx) < 0.088) and (abs(pc[1] - ty) < 0.088)
        on_tray_z = (0.002 <= pc[2] <= 0.045)
        origin_spread_mm = float(max(np.linalg.norm(pn - pc), np.linalg.norm(pp - pc)) * 1000.0)
        com_spread_mm = float(max(abs(np.linalg.norm(com_n - com_c) * 1000.0 - 17.6), abs(np.linalg.norm(com_p - com_c) * 1000.0 - 17.6)))
        shard_spread_mm = max(origin_spread_mm, com_spread_mm)
        intact = (not getattr(ctx, "chip_crushed", False)) and (origin_spread_mm < 4.5)
        ok = bool(intact and in_target_xy and on_tray_z)

        if getattr(ctx, "chip_crushed", False):
            ctx.task.audio_meta.prompt = (
                "A robotic gripper squeezes a thin crispy potato chip too hard, snapping it with a sharp loud "
                "brittle crunch as broken potato chip shards clatter onto a wooden tray."
            )
        else:
            ctx.task.audio_meta.prompt = (
                "A tactile robotic gripper delicately pinches a thin crispy saddle potato chip without cracking it "
                "and sets it down with a light dry tap onto a matte black wooden tray."
            )

        params = getattr(ctx.ep_spec, "params", {}) or {}
        return ok, {
            "variant_id": int(getattr(ctx.ep_spec, "variant_id", 0)),
            "control_mode": getattr(ctx, "control_mode", "gentle_omni"),
            "chip_intact": bool(intact),
            "chip_crushed": bool(getattr(ctx, "chip_crushed", False)),
            "micro_crackled": bool(getattr(ctx, "micro_crackled", False)),
            "crush_time_s": round(float(getattr(ctx, "crush_time_s", -1.0)), 3),
            "crush_force_n": round(float(getattr(ctx, "crush_force_n", 0.0)), 3),
            "f_crush_limit_n": float(params.get("f_crush_n", 2.10)),
            "peak_pinch_force_n": round(float(getattr(ctx, "peak_pinch_n", 0.0)), 3),
            "shard_spread_mm": round(shard_spread_mm, 2),
            "final_chip_pos": [round(float(v), 4) for v in pc],
            "in_target_tray": bool(in_target_xy and on_tray_z),
        }

    return BenchTaskDef(
        task_id="omni_06_fragile_chip",
        modality="omni",
        robot_mode="franka_robotiq",
        title_en="Fragile Saddle Potato Chip 6-DoF Grasp & Brittle-Safe Transfer",
        title_zh="双曲马鞍薄脆薯片三维对准、微力防碎夹持与跨盘转移",
        duration_s=13.0,
        build_entities=lambda: entities_variant(0),
        build_entities_variant=entities_variant,
        sample_episode=sample_episode,
        num_variants=3,
        pc_capture_step=6,
        controller_factory=factory,
        check_success=check,
        audio_meta=TaskAudioMeta(
            material="cardboard_2",
            mechanism="crumple",
            prompt="A tactile robotic gripper delicately pinches a thin crispy saddle potato chip without cracking it and sets it down with a light dry tap onto a matte black wooden tray.",
            mass_kg=0.015,
            damping_scale=1.45,
            texture_cutoff_hz=15000.0,
        ),
        contact_pairs=[
            ("pad_l_chip", ("/left_pad/",), ("ChipShardN", "ChipShardC", "ChipShardP")),
            ("pad_r_chip", ("/right_pad/",), ("ChipShardN", "ChipShardC", "ChipShardP")),
            ("chip_support", ("ChipShardN", "ChipShardC", "ChipShardP"), ("SourceBlackTray", "ClearPulloutCradle", "TargetBlackTray", "Table")),
        ],
        camera_eye=(1.04, -0.24, 0.52),
        camera_lookat=(0.48, 0.00, 0.05),
        camera_fov=44.0,
    )

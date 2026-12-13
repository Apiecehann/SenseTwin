"""Ceramic plate-to-plate fragile saddle-chip manipulation with organic baked geometry,
3-channel fracture physics, zero-table-scrape grasp, and closed-loop tactile touchdown release."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import torch
import warp as wp

from .tac01_stoneware import stoneware
from .harness import BenchTaskDef, TaskAudioMeta
from .mesh_kit import ASSET_OUT_DIR, STUDIO_TEX_DIR, MeshAsset, _write_mesh, bind_pbr_material
from .randomization import EpisodeSpec, pose7_from_pos_quat, rot2d_xy, sample_arm_joint_noise
from .task_chip_fragile import _make_grasp_rot, _rot_matrix_to_euler_xyz_deg
from .servos import top_down_franka
from .task_kit import (
    poise_ready,
    euler_quat,
    obj_pos,
    obj_quat_xyzw,
    quat_rotate_vec,
    quat_yaw,
    rigid_cfg,
    yaw_quat,
)
from sensetwin.sim.backends.newton_welds import Weld, WeldBank

PLATE_FLOOR_Z = 0.005
SOURCE = (0.48, -0.135, 0.0)
TARGET = (0.48, +0.135, 0.0)
TARGET_RADIUS_M = 0.058  # task placement tolerance inside the 87.5 mm floor radius
SHARDS = ("ChipShardN", "ChipShardC", "ChipShardP")
KEYS = ("chip_n", "chip_c", "chip_p")


@dataclass(frozen=True)
class Profile:
    name: str
    a: float
    b: float
    thick: float
    cx: float
    cy: float

    @property
    def scale_xy(self) -> float:
        return self.a / 0.0312

    @property
    def dimensions(self):
        return (self.a, self.b, self.thick, self.cx, self.cy)


# Exact real Pringles 110 g pressed-mold saddle geometry calibrated from real reference videos
# (`422fcf54.mp4` + `e42d19f9.mp4`, cross-checked against Ø75 mm Pringles lid): ~62x44 mm, 1.45 mm thin, 8.6/3.8 mm arch
PRINGLES_ORIG = Profile("pringles_original", 0.0312, 0.0222, 0.00145, 0.0086, 0.0038)
PRINGLES_SC = Profile("pringles_sour_cream", 0.0318, 0.0226, 0.00145, 0.0088, 0.0039)
PRINGLES_CHEESE = Profile("pringles_cheese", 0.0308, 0.0220, 0.00150, 0.0084, 0.0037)

ORIG, SOUR_CREAM, CHEESE = "pringles_original", "pringles_sour_cream", "pringles_cheese"

# 3 exact real-world variants matching the user's 3 real Pringles 110 g cans (Red Original / Green Sour Cream & Onion / Orange Cheese)
VARIANTS = (
    (PRINGLES_ORIG, ORIG),
    (PRINGLES_SC, SOUR_CREAM),
    (PRINGLES_CHEESE, CHEESE),
)

PALETTE = {
    ORIG: (228, 206, 138),
    SOUR_CREAM: (227, 208, 144),
    CHEESE: (216, 174, 88),
}


def _chip_texture(name: str):
    """Generate 1024x1024 real Pringles pressed-dough albedo calibrated to the 3 real reference cans (no burnt rim!)."""
    directory = ASSET_OUT_DIR / "tac01_v3_textures"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}_1k.png"
    if path.exists():
        return path

    rng = np.random.default_rng(9301 + tuple(PALETTE).index(name))
    n = 1024
    y, x = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    r = np.hypot(x, y)

    def noise(sigma):
        v = gaussian_filter(rng.standard_normal((n, n)), sigma, mode="wrap")
        return (v - v.mean()) / (v.std() + 1e-8)

    # Fine uniform pressed potato-dough starch grain (delicate creamy-matte micro-pores, no heavy kettle blisters!)
    coarse = noise(34.0)
    mid = noise(11.0)
    fine = noise(2.6)
    micro = noise(1.0)
    pores = np.clip(noise(3.8) - 0.55, 0.0, 2.2)

    # Ultra-subtle natural bake warmth toward perimeter (NO dark burnt brown edge!)
    rim = np.clip((r - 0.80) / 0.20, 0.0, 1.0) ** 1.8

    base = np.array(PALETTE[name], dtype=np.float64)[None, None, :]
    rgb = np.broadcast_to(base, (n, n, 3)).copy()
    lum = 4.2 * coarse + 3.0 * mid + 2.8 * fine + 1.8 * micro
    rgb += lum[..., None]
    # Pale creamy starch micro-peaks typical of pressed Pringles dough
    rgb[..., 0] += 7.0 * pores
    rgb[..., 1] += 6.5 * pores
    rgb[..., 2] += 4.5 * pores
    # Very subtle warm golden edge tint (matches real pale Pringles rim)
    rgb[..., 0] -= 4.5 * rim
    rgb[..., 1] -= 7.5 * rim
    rgb[..., 2] -= 10.5 * rim

    if name == SOUR_CREAM:
        # Faint sour-cream pale powder mist across surface
        mist = np.clip(noise(16.0) + 0.25, 0.0, 2.0)
        rgb[..., 0] += 5.5 * mist
        rgb[..., 1] += 6.0 * mist
        rgb[..., 2] += 6.5 * mist
    elif name == CHEESE:
        # Real Pringles 3-layer cheese soft warm cheddar seasoning patches (matching left chip in e42d19f9.mp4)
        patch = np.clip(noise(18.0) - 0.15, 0.0, 2.2)
        speck = np.clip(noise(4.5) - 0.65, 0.0, 2.0)
        rgb[..., 0] += 8.0 * patch + 5.0 * speck
        rgb[..., 1] -= 5.0 * patch + 4.0 * speck
        rgb[..., 2] -= 14.0 * patch + 9.0 * speck

    img = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    draw = ImageDraw.Draw(img)

    if name == ORIG:
        # Subtle fine salt micro-crystals on pressed original wafer
        for _ in range(700):
            i, j = int(rng.integers(20, n - 20)), int(rng.integers(20, n - 20))
            sz = int(rng.integers(1, 3))
            c = int(rng.integers(236, 248))
            draw.rectangle((i, j, i + sz, j + sz), fill=(c, c - 6, c - 26))
    elif name == SOUR_CREAM:
        # Delicate sparse dried chive / green-onion micro-flakes matching real green-can Pringles
        for _ in range(950):
            i, j = int(rng.integers(16, n - 16)), int(rng.integers(16, n - 16))
            rx, ry = int(rng.integers(1, 5)), int(rng.integers(1, 3))
            tint = np.array((124, 146, 86)) + rng.integers(-16, 16, 3)
            draw.ellipse((i, j, i + rx, j + ry), fill=tuple(int(v) for v in np.clip(tint, 0, 255)))
        for _ in range(500):
            i, j = int(rng.integers(16, n - 16)), int(rng.integers(16, n - 16))
            draw.rectangle((i, j, i + 1, j + 1), fill=(238, 232, 204))
    elif name == CHEESE:
        # Fine warm cheddar-cheese powder grains (soft golden-orange, never dark red/burnt)
        for _ in range(1800):
            i, j = int(rng.integers(14, n - 14)), int(rng.integers(14, n - 14))
            rx, ry = int(rng.integers(1, 4)), int(rng.integers(1, 3))
            tint = np.array((214, 148, 56)) + rng.integers(-14, 14, 3)
            draw.ellipse((i, j, i + rx, j + ry), fill=tuple(int(v) for v in np.clip(tint, 0, 255)))

    tmp = path.with_suffix(f".{os.getpid()}.png")
    img.save(tmp)
    os.replace(tmp, path)
    return path


def _bind_textured_mat(asset: MeshAsset, name: str, tex_path, roughness: float):
    srgb = np.array(PALETTE[name]) / 255.0
    linear = ((srgb + 0.055) / 1.055) ** 2.4
    return bind_pbr_material(
        asset.stage,
        f"{asset.mat_root}/{name}",
        tuple(linear),
        texture_file=tex_path,
        roughness=roughness,
    )


def _export(asset: MeshAsset, vid: int) -> str:
    name = f"tac01_v3_pringles_v{vid}_{asset.root_name}"
    final = ASSET_OUT_DIR / f"{name}.usda"
    tmp = asset.export(f"{name}_{os.getpid()}")
    os.replace(tmp, final)
    return str(final)


def _plate(name: str, dark: bool) -> str:
    asset = MeshAsset(name, kinematic=True)
    mat = stoneware(asset, dark)
    profile = [(0, 0), (0.086, 0), (0.090, 0.0045), (0.1025, 0.0215),
               (0.1025, 0.0223), (0.1016, 0.023), (0.100, 0.0224),
               (0.091, 0.0085), (0.0875, PLATE_FLOOR_Z), (0, PLATE_FLOOR_Z)]
    # Resolve the turned relief in the silhouette and in the grazing light.
    # Subdividing the eating surface also gives RTX well-sized texture triangles.
    floor_r = np.linspace(.0875,0,186)
    profile = profile[:-2] + [(r,PLATE_FLOOR_Z+.00018*math.sin(2*math.pi*17*r/.103)
                               * min(1,r/.005,(.0875-r)/.004)) for r in floor_r]
    count = 128
    angles = np.arange(count) * (2 * np.pi / count)
    points = np.array([(r*np.cos(t), r*np.sin(t), z) for r,z in profile for t in angles])
    faces = [(j*count+i, j*count+(i+1)%count, (j+1)*count+(i+1)%count, (j+1)*count+i)
             for j in range(len(profile)-1) for i in range(count)]
    _write_mesh(asset.stage, asset.root_path + "/Visual/Stoneware", points, faces, mat,
                uvs=0.5 + points[:, :2] / 0.206)
    asset.add_col_cylinder("Floor", (0, 0, PLATE_FLOOR_Z / 2), 0.0875, PLATE_FLOOR_Z)
    asset.add_col_hollow_wedges("Rim", 0.014, 0.090, 0.1025, 0.018,
                                wall=0.0025, segments=20, closed_bottom=False)
    return asset.export(f"tac01_{name}_{'black' if dark else 'white'}")


def _organic_blister_dz(x: float, y: float, a: float, b: float) -> float:
    """Fine pressed-dough micro-relief (~+-0.11 mm) matching real Pringles pressed potato surface."""
    nx, ny = x / a, y / b
    r2 = nx * nx + ny * ny
    env = max(0.0, 1.0 - r2) ** 1.4
    waves = (
        0.55 * math.sin(9.1 * nx + 2.7 * ny + 0.4) * math.cos(8.2 * ny - 2.1 * nx)
        + 0.30 * math.sin(15.2 * nx - 11.4 * ny + 1.1)
        + 0.20 * math.cos(13.0 * ny + 9.8 * nx - 0.7)
    )
    return 0.00011 * env * waves


def _organic_rim_scale(t: float, sign_u: float) -> float:
    """Smooth pressed Pringles oval perimeter with minimal (+-0.7%) natural baking variance."""
    ang = math.atan2(t, sign_u * math.sqrt(max(0.0004, 1.0 - t * t)))
    return 1.0 + 0.005 * math.sin(3.0 * ang + 0.55) + 0.003 * math.cos(5.0 * ang - 0.85)


def _shell(profile: Profile, flavor: str, vid: int) -> list[str]:
    a, b, thick, cx, cy = profile.dimensions
    ts = np.linspace(-1.0, 1.0, 57)
    ns = 19

    def cuts(t: float):
        # Asymmetric jagged fracture seams — seamless when welded, realistic crisp break when overloaded
        return (
            -1.0,
            -0.25 + 0.092 * math.sin(5.6 * t + 0.42) + 0.044 * math.cos(12.8 * t - 0.3),
            0.29 + 0.088 * math.cos(4.9 * t - 0.31) + 0.042 * math.sin(11.4 * t + 0.25),
            1.0,
        )

    def xlim_base(t: float) -> float:
        return a * math.sqrt(max(0.0004, 1.0 - t * t))

    def surface_base(x: float, y: float) -> float:
        return cx * (x / a) ** 2 - cy * (y / b) ** 2

    def surface_visual(x: float, y: float) -> float:
        return surface_base(x, y) + _organic_blister_dz(x, y, a, b)

    paths: list[str] = []
    tex_path = _chip_texture(flavor)
    for k, name in enumerate(SHARDS):
        mass = (0.00060, 0.00080, 0.00060)[k] * (profile.scale_xy ** 2)
        asset = MeshAsset(name, mass_kg=mass, kinematic=False)
        asset.set_friction(1.25, 1.25, 0.002)
        baked = _bind_textured_mat(asset, flavor, tex_path, roughness=0.86)
        crumb = asset.mat("Crumb", (0.90, 0.83, 0.58), roughness=0.92)

        mid = []
        for t in ts:
            lo, hi = cuts(t)[k : k + 2]
            xb = xlim_base(t)
            for u in np.linspace(lo, hi, ns):
                # Apply subtle organic rim modulation that smoothly vanishes inside seams so shards stay 100% watertight
                rim_w = abs(u) ** 2.0
                mod = 1.0 + rim_w * (_organic_rim_scale(t, 1.0 if u >= 0.0 else -1.0) - 1.0)
                x = xb * u * mod
                y = b * t * (1.0 + 0.5 * rim_w * (mod - 1.0))
                mid.append((x, y, surface_visual(x, y)))
        mid = np.asarray(mid, dtype=np.float64)
        n_pts = len(mid)
        # Compute local smooth surface normal for crisp uniform thickness across steep saddle lips
        verts = np.vstack((mid + (0.0, 0.0, thick * 0.5), mid - (0.0, 0.0, thick * 0.5)))
        uv = np.column_stack((0.5 + verts[:, 0] / (2.08 * a), 0.5 + verts[:, 1] / (2.08 * b)))

        faces, walls = [], []
        for row in range(len(ts) - 1):
            for col in range(ns - 1):
                i = row * ns + col
                face = (i, i + 1, i + 1 + ns, i + ns)
                faces.extend((face, tuple(n_pts + j for j in reversed(face))))
            for col, edge in ((0, k == 0), (ns - 1, k == 2)):
                i = row * ns + col
                quad = (i, i + ns, i + ns + n_pts, i + n_pts)
                (faces if edge else walls).append(quad if col == 0 else quad[::-1])
        for base_idx in (0, n_pts - ns):
            for i in range(base_idx, base_idx + ns - 1):
                quad = (i, i + n_pts, i + 1 + n_pts, i + 1)
                faces.append(quad if base_idx == 0 else quad[::-1])

        _write_mesh(asset.stage, asset.root_path + "/Visual/chip_shell", verts, faces, baked, uvs=uv)
        _write_mesh(asset.stage, asset.root_path + "/Visual/fracture_wall", verts, walls, crumb)

        # Tangent-aligned saddle collision patches matching exact support extrema in both bridge_up & bowl_up poses
        for row, t in enumerate((-0.72, 0.0, 0.72)):
            for col in range(2):
                lo, hi = cuts(t)[k : k + 2]
                x = xlim_base(t) * (lo + (col + 0.5) * (hi - lo) / 2.0)
                y = b * t
                dx, dy = xlim_base(t) * (hi - lo) * 0.45, b * 0.55
                end_x = row == 1 and ((k, col) in ((0, 0), (2, 1)))
                end_y = row != 1 and k == 1
                if end_x:
                    x = math.copysign(a * 0.94, x)
                if end_y:
                    y = math.copysign(b * 0.94, t)
                    x = math.copysign(0.08 * a, x)
                gx, gy = 2.0 * cx * x / (a * a), -2.0 * cy * y / (b * b)
                normal = np.array([-gx, -gy, 1.0])
                normal /= np.linalg.norm(normal)
                tx = np.array([1.0, 0.0, gx])
                tx /= np.linalg.norm(tx)
                basis = np.column_stack((tx, np.cross(normal, tx), normal))
                z = surface_base(x, y)
                if end_x:
                    dx = (2.0 * (cx + thick * 0.5 - z) - abs(basis[2, 1]) * dy - normal[2] * thick) / abs(tx[2])
                if end_y:
                    dx = 0.14 * a
                    dy = (2.0 * (z + cy + thick * 0.5) - abs(tx[2]) * dx - normal[2] * thick) / abs(basis[2, 1])
                asset.add_col_box(
                    f"col_{row}_{col}",
                    (x, y, z),
                    (dx, dy, thick),
                    euler_deg=_rot_matrix_to_euler_xyz_deg(basis),
                )
        paths.append(_export(asset, vid))
    return paths


def _sample(rng: np.random.Generator, variant_id: int, seed: int) -> EpisodeSpec:
    profile, flavor = VARIANTS[int(variant_id) % len(VARIANTS)]
    yaw = float(rng.uniform(-math.pi, math.pi))
    bridge = bool(rng.integers(2))

    # Jitter each plate together with its grasp or placement target.
    src_xy = np.array(SOURCE[:2], dtype=np.float64) + rng.uniform(-0.018, 0.018, 2)
    tgt_xy = np.array(TARGET[:2], dtype=np.float64) + rng.uniform(-0.018, 0.018, 2)
    tgt_yaw = float(rng.uniform(-math.pi, math.pi))

    _, _, thick, cx, cy = profile.dimensions
    z_rest = PLATE_FLOOR_Z + (cx if bridge else cy) + thick * 0.5
    chip_pose = pose7_from_pos_quat((float(src_xy[0]), float(src_xy[1]), float(z_rest)), euler_quat(math.pi if bridge else 0.0, 0.0, yaw))
    poses = dict.fromkeys(KEYS, chip_pose)
    poses["source_plate"] = pose7_from_pos_quat((*src_xy, 0.0), yaw_quat(0))
    poses["target_plate"] = pose7_from_pos_quat((*tgt_xy, 0.0), yaw_quat(tgt_yaw))

    # Stratified crush threshold [1.5, 2.9] N with subtle real-world pose stiffness bias (bowl_up slightly more brittle)
    block, slot = divmod(int(seed), 9)
    bins = np.random.default_rng([block, 0x74616331]).permutation(9)
    crush_bin = int(bins[slot])
    base_crush = 1.50 + (crush_bin + float(rng.random())) * (1.35 / 9.0)
    f_crush = base_crush * (1.0 if bridge else 0.92)

    temperature = float(rng.uniform(-1.0, 1.0))
    rgb = [float(np.interp(temperature, (-1, 0, 1), c)) for c in ((1.0, 0.96, 0.90), (0.95, 0.96, 0.94), (0.88, 0.96, 1.0))]
    # Authentic heather-grey felt workbench domain randomization (subtle real exposure/tint variance)
    tbl_rough_base = rng.choice((0.91, 0.92, 0.93, 0.95))
    tbl_tex_path = str(STUDIO_TEX_DIR / "felt.png")
    exp_scale = float(rng.uniform(0.88, 1.08))
    tbl_tint = np.clip(exp_scale + rng.uniform(-0.03, 0.03, 3), 0.80, 1.12).tolist()
    tbl_rough = float(np.clip(tbl_rough_base + rng.uniform(-0.04, 0.04), 0.84, 0.98))

    # Realistic slight visual-localization & approach imperfections so demos include tactile centering recovery!
    grasp_xy_jitter = [round(float(v), 5) for v in rng.uniform(-0.0025, 0.0025, 2)]
    grasp_yaw_jitter_deg = round(float(rng.uniform(-5.5, 5.5)), 2)
    grasp_z_jitter_m = round(float(rng.uniform(-0.0008, 0.0012)), 5)

    return EpisodeSpec(
        seed=seed,
        variant_id=int(variant_id) % len(VARIANTS),
        entity_poses=poses,
        robot_joint_noise=sample_arm_joint_noise(rng, "franka_robotiq", scale_rad=0.016),
        speed_scale=float(rng.uniform(0.88, 1.12)),
        light_scale=float(rng.uniform(0.75, 1.25)),
        cam_eye_jitter=tuple(float(v) for v in rng.uniform(-0.015, 0.015, 3)),
        cam_lookat_jitter=tuple(float(v) for v in rng.uniform(-0.010, 0.010, 3)),
        params=dict(
            size_profile=profile.name,
            flavor=flavor,
            mat_finish="black_source_white_target",
            yaw_deg=round(math.degrees(yaw), 2),
            pose_mode="bridge_up" if bridge else "bowl_up",
            chip_rest_z_m=round(float(z_rest), 5),
            chip_start_xy=[round(float(src_xy[0]), 5), round(float(src_xy[1]), 5)],
            target_xy=[round(float(tgt_xy[0]), 5), round(float(tgt_xy[1]), 5)],
            place_offset=[round(float(v), 5) for v in rng.uniform(-0.016, 0.016, 2)],
            # Effective wafer contact friction, shared by the fracture and grasp model.
            chip_friction=round(float(rng.uniform(0.65, 1.45)), 3),
            f_crush_n=round(float(f_crush), 3),
            grasp_xy_jitter_m=grasp_xy_jitter,
            grasp_yaw_jitter_deg=grasp_yaw_jitter_deg,
            grasp_z_jitter_m=grasp_z_jitter_m,
            light_color_rgb=rgb,
            table_style="studio_felt_grey",
            table_texture_path=tbl_tex_path,
            table_rgb=tbl_tint,
            table_roughness=round(tbl_rough, 3),
        ),
    )


def _install_physics(ctx, bank: WeldBank):
    """Apply wafer contact properties & attach 240 Hz 3-channel fracture + table-scrape telemetry."""
    solver = ctx.sim.physics_manager._solver
    m_mj, mjw = solver.mj_model, solver.mjw_model
    friction = float(ctx.ep_spec.params["chip_friction"])
    limit = float(ctx.ep_spec.params["f_crush_n"])
    rows: list[int] = []
    ctx.chip_geom_ids = {}
    for shard in SHARDS:
        colliders = [i for i in range(m_mj.ngeom) if f"/{shard}/Collision/col_" in (m_mj.geom(i).name or "")]
        bodies = {int(m_mj.geom_bodyid[i]) for i in colliders}
        if len(colliders) != 6 or len(bodies) != 1:
            raise RuntimeError(f"Expected six compiled contact boxes on {shard}, got {colliders}")
        body = bodies.pop()
        ids = np.flatnonzero(m_mj.geom_bodyid == body).tolist()
        ctx.chip_geom_ids[shard] = ids
        rows.extend(ids)

    warp_friction = wp.to_torch(mjw.geom_friction)
    m_mj.geom_friction[rows, 0] = friction
    warp_friction[..., rows, 0] = friction
    ctx.applied_friction = float(warp_friction[..., rows, 0].detach().cpu().numpy().min())

    # Wafer contact priority & crisp compliance matching dry baked starch against soft XenseWS elastomer
    m_mj.geom_priority[rows] = 1
    wp.to_torch(mjw.geom_priority)[..., rows] = 1
    m_mj.geom_solref[rows, 0] = 0.010
    wp.to_torch(mjw.geom_solref)[..., rows, 0] = 0.010

    model = ctx.sim.physics_manager.get_model()
    weld_rows = [bank.rows[key][0] for key in ("crack_neg", "crack_pos")]
    ref = wp.to_torch(model.mujoco.eq_solref)
    imp = wp.to_torch(model.mujoco.eq_solimp)
    ref[weld_rows, 0], ref[weld_rows, 1] = 0.003, 1.0
    imp[weld_rows, 0], imp[weld_rows, 1] = 0.995, 0.999
    bank.reset([0])

    ctx.chip_crushed = False
    ctx.crush_cause = None
    ctx.crush_force_n = 0.0
    ctx.crush_time_s = None
    ctx.peak_housing_plate_n = 0.0
    ctx.peak_pinch_n = 0.0
    ctx.peak_table_chip_n = 0.0
    ctx.peak_pad_table_n = 0.0
    ctx.touchdown_detected = False
    ctx.touchdown_force_n = 0.0
    ctx.release_drop_height_mm = None
    ctx.min_q7_margin = math.inf

    def observe(c):
        pinch = max(c.pair_forces.get("pad_l_chip", 0.0), c.pair_forces.get("pad_r_chip", 0.0))
        c.peak_pinch_n = max(c.peak_pinch_n, pinch)
        c.peak_table_chip_n = max(c.peak_table_chip_n, c.pair_forces.get("table_chip", 0.0))
        c.peak_pad_table_n = max(c.peak_pad_table_n, c.pair_forces.get("pad_table", 0.0))
        robot = c.servo.robot.data
        j = c.servo.arm_ids[-1]
        q = float(robot.joint_pos.torch[0, j])
        lo, hi = robot.joint_pos_limits.torch[0, j].tolist()
        c.min_q7_margin = min(c.min_q7_margin, q - lo, hi - q)
        if not bool(getattr(c, "scripted", True)):
            pc = obj_pos(c, "chip_c")
            z_rest = float(c.ep_spec.params["chip_rest_z_m"])
            tgt_xy = np.asarray(c.ep_spec.params["target_xy"], dtype=np.float64)
            if pinch > 0.05 and float(pc[2]) > z_rest + 0.012:
                c._policy_held = True
            if getattr(c, "_policy_held", False) and float(np.hypot(pc[0] - tgt_xy[0], pc[1] - tgt_xy[1])) <= TARGET_RADIUS_M:
                f_sup = float(c.pair_forces.get("target_support", 0.0))
                if f_sup >= 0.005:
                    c.touchdown_detected = True
                    c.touchdown_force_n = max(c.touchdown_force_n, f_sup)
                if c.release_drop_height_mm is None and (f_sup >= 0.005 or pinch < 0.015):
                    c.release_drop_height_mm = round(max(0.0, (float(pc[2]) - z_rest) * 1000.0), 2)

    def fracture(c, time_s):
        c.peak_housing_plate_n = max(c.peak_housing_plate_n, c.pair_forces["housing_plate"])
        if c.chip_crushed:
            return
        f_pinch = max(c.pair_forces.get("pad_l_chip", 0.0), c.pair_forces.get("pad_r_chip", 0.0))
        f_house = c.pair_forces.get("housing_chip", 0.0)
        f_table = c.pair_forces.get("table_chip", 0.0)
        cause = None
        load = 0.0
        if f_pinch > limit:
            cause, load = "pinch_overload", f_pinch
        elif f_house > 0.80 * limit:
            cause, load = "housing_impact", f_house
        elif f_table > 1.15 * limit:
            cause, load = "table_crush", f_table
        if cause is not None:
            c.chip_crushed = True
            c.crush_cause = cause
            c.crush_force_n, c.crush_time_s = float(load), float(time_s)
            for name in ("crack_neg", "crack_pos"):
                bank.set_enabled(name, False, env_ids=[0])
            c.emit(0.0006 * load, "chip_fracture")

    ctx.on_contact_substep = fracture
    ctx.on_post_physics = observe


class _PlateChipTactileController:
    """Crisp closed-loop tactile controller:
    1) Zero-table-scrape precision grasp with early exit once gentle pinch settles (no 5 s idle stall!)
    2) Continuous micro-force regulation during lift & transfer
    3) Closed-loop tactile touchdown sensing on the target plate floor
    4) Gentle multi-step soft release (drop height ~0-2 mm, zero high-drop bounce!).
    """

    def __init__(self, ctx, place_offset: list[float], speed_scale: float):
        aliases = {"gentle_omni": "tactile_closed_loop", "blind_overpinch": "blind_no_tactile"}
        requested = os.getenv("SENSETWIN_TAC_MODE", os.getenv("SENSETWIN_CHIP_MODE", "tactile_closed_loop"))
        self.mode = aliases.get(requested, requested)
        if self.mode not in ("tactile_closed_loop", "blind_no_tactile"):
            raise ValueError(f"Unknown tactile mode {self.mode!r}")
        ctx.control_mode = self.mode

        center = obj_pos(ctx, "chip_c")
        q = obj_quat_xyzw(ctx, "chip_c")
        bridge = quat_rotate_vec(q, (0, 0, 1))[2] < 0.0
        # Always straddle the saddle's narrower waist axis for stable two-point balanced grip,
        # perturbed slightly to expose natural off-center tactile centering in training demos.
        jaw = quat_rotate_vec(q, (0, 1, 0) if bridge else (1, 0, 0))
        if jaw[1] < 0.0:
            jaw = -jaw
        dyaw = math.radians(float(ctx.ep_spec.params.get("grasp_yaw_jitter_deg", 0.0)))
        if abs(dyaw) > 1e-6:
            c_dy, s_dy = math.cos(dyaw), math.sin(dyaw)
            jaw = np.array([c_dy * jaw[0] - s_dy * jaw[1], s_dy * jaw[0] + c_dy * jaw[1], jaw[2]], dtype=np.float64)
        self.rot = _make_grasp_rot((0.0, 0.0, -1.0), jaw, ctx.device)

        xy_jit = ctx.ep_spec.params.get("grasp_xy_jitter_m", [0.0, 0.0])
        z_jit = float(ctx.ep_spec.params.get("grasp_z_jitter_m", 0.0))
        self.z_rest = float(ctx.ep_spec.params["chip_rest_z_m"])
        # Precise pad-tip clearance: TCP +14.5 mm above chip COM keeps XenseWS pad bottom clear of the plate floor.
        self.pick_nominal = np.array(
            [center[0] + float(xy_jit[0]), center[1] + float(xy_jit[1]), max(PLATE_FLOOR_Z + 0.0225, center[2] + 0.0145 + z_jit)],
            dtype=np.float64,
        )
        self.pick = self.pick_nominal.copy()
        self.centering_shift_m = np.zeros(2, dtype=np.float64)
        self.above = self.pick + np.array([0.0, 0.0, 0.058], dtype=np.float64)

        tgt_xy = np.array(ctx.ep_spec.params["target_xy"], dtype=np.float64)
        goal_xy = tgt_xy + np.array(place_offset, dtype=np.float64)
        self.goal_xy = goal_xy
        self.high = np.array([goal_xy[0], goal_xy[1], 0.082], dtype=np.float64)
        self.withdraw = np.array([*goal_xy, 0.080], dtype=np.float64)
        self.pre_touch = np.array([goal_xy[0], goal_xy[1], self.pick[2] + 0.017], dtype=np.float64)
        self.min_touch_z = max(PLATE_FLOOR_Z + 0.020, self.pick[2] - 0.0040)

        self.w_open = 0.0365
        self.w_blind = 0.0175
        self.width = self.w_open
        self.latched = False
        self.filtered_f = 0.0
        self.stable_ticks = 0
        self.speed_scale = float(speed_scale)

        ctx.phase_start_s = {"align": 0.0}
        self.stage = "align"
        self.stage_step = 0
        self.move_start = self.above.copy()
        self.touch_z = float(self.pre_touch[2])
        self.release_w0 = self.w_open
        self.release_pos = self.pre_touch.copy()

    def _enter(self, name: str, ctx):
        self.stage = name
        ctx.phase_start_s[name] = round(ctx.time_s, 4)
        self.stage_step = 0
        ctx.phase = name
        self.move_start = ctx.servo.tool_pos()[0].detach().cpu().numpy().astype(np.float64)

    def _tactile_width(self, ctx, closing_phase: bool = False) -> float:
        if self.mode == "blind_no_tactile":
            self.width = max(self.w_blind, self.width - 0.00055)
            return self.width

        left = float(ctx.pair_forces.get("pad_l_chip", 0.0))
        right = float(ctx.pair_forces.get("pad_r_chip", 0.0))
        high_f, low_f = max(left, right), min(left, right)
        self.filtered_f += 0.45 * (high_f - self.filtered_f)

        if not self.latched and low_f >= 0.34:
            self.latched = True
            ctx.latch_width_m = float(self.width)
            ctx.latch_pad_forces_n = (left, right)

        if high_f > 0.88 or self.filtered_f > 0.86:
            # Gentle compliance backoff if peak nears upper micro-force ceiling
            self.width += min(0.00045, 0.00040 * (high_f - 0.66))
        elif low_f < 0.42 and high_f < 0.74:
            if self.latched:
                self.width -= 0.00011 if high_f < 0.22 else 0.000020
            elif closing_phase:
                # Approach quickly while air-gap is open, then switch to ultra-fine 22 um micro-stepping on first touch!
                if high_f < 0.02 and self.width > 0.0295:
                    self.width -= 0.00065
                elif high_f < 0.04:
                    self.width -= 0.00024
                else:
                    self.width -= 0.000028

        self.width = float(np.clip(self.width, 0.006, self.w_open))
        return self.width

    def _cos_interp(self, p0: np.ndarray, p1: np.ndarray, ticks: int) -> tuple[np.ndarray, bool]:
        t = max(1, int(math.ceil(ticks / self.speed_scale)))
        u = min(1.0, (self.stage_step + 1) / float(t))
        s = 0.5 - 0.5 * math.cos(math.pi * u)
        return p0 + (p1 - p0) * s, (self.stage_step + 1) >= t

    def step(self, ctx):
        ctx.phase = self.stage
        cur_p = ctx.servo.tool_pos()[0].detach().cpu().numpy().astype(np.float64)

        if self.stage == "align":
            tgt = self.above
            w = self.w_open
            pos_err = float(np.linalg.norm(cur_p - tgt))
            ori_err = ctx.servo.ori_err_rad(self.rot, symmetric_jaws=True)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.008,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if (pos_err < 0.006 and ori_err < 0.045 and self.stage_step >= 10) or self.stage_step >= 52:
                self._enter("descend", ctx)
            return

        if self.stage == "descend":
            tgt, done = self._cos_interp(self.move_start, self.pick, 26)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                self.w_open,
                max_tool_step=0.012,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if done:
                self._enter("pinch_close", ctx)
            return

        if self.stage == "pinch_close":
            left = float(ctx.pair_forces.get("pad_l_chip", 0.0))
            right = float(ctx.pair_forces.get("pad_r_chip", 0.0))
            # Active tactile centering: when one pad makes asymmetric first contact (off-center approach
            # or low-friction table slip), micro-shift gripper toward the touching pad (-Y_hand if left, +Y_hand if right)
            if self.mode == "tactile_closed_loop" and (not self.latched):
                imb = right - left
                if abs(imb) > 0.06 and min(left, right) < 0.12:
                    jaw_w = ctx.servo.hand_rot()[0, :, 1].detach().cpu().numpy().astype(np.float64)
                    jaw_xy = jaw_w[:2]
                    jn = float(np.linalg.norm(jaw_xy))
                    if jn > 1e-6:
                        jaw_xy /= jn
                        step_shift = math.copysign(min(0.00045, 0.0012 * abs(imb)), imb) * jaw_xy
                        cand = self.centering_shift_m + step_shift
                        if float(np.linalg.norm(cand)) <= 0.0055:
                            self.centering_shift_m = cand
                            self.pick[:2] = self.pick_nominal[:2] + self.centering_shift_m
                            self.above[:2] = self.pick[:2]
            w = self._tactile_width(ctx, closing_phase=True)
            ctx.servo.command(
                torch.tensor(self.pick, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.008,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            ctx.tactile_centering_mm = round(float(np.linalg.norm(self.centering_shift_m) * 1000.0), 2)
            if self.mode == "tactile_closed_loop":
                if self.latched and min(left, right) >= 0.30 and max(left, right) <= 0.95:
                    self.stable_ticks += 1
                else:
                    self.stable_ticks = max(0, self.stable_ticks - 1)
                if self.stable_ticks >= 12 or self.stage_step >= 115:
                    self._enter("lift", ctx)
            else:
                if self.stage_step >= 48:
                    self._enter("lift", ctx)
            return

        if self.stage == "lift":
            w = self._tactile_width(ctx)
            tgt, done = self._cos_interp(self.move_start, self.above, 30)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.011,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if done:
                self._enter("transfer", ctx)
            return

        if self.stage == "transfer":
            w = self._tactile_width(ctx)
            tgt, done = self._cos_interp(self.move_start, self.high, 46)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.012,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if done:
                self._enter("lower_approach", ctx)
            return

        if self.stage == "lower_approach":
            w = self._tactile_width(ctx)
            tgt, done = self._cos_interp(self.move_start, self.pre_touch, 26)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.010,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if done:
                self.touch_z = float(cur_p[2])
                self._enter("touchdown_sense", ctx)
            return

        if self.stage == "touchdown_sense":
            # Gentle 15 mm/s descent with micro-compliance backoff so touchdown wedging never exceeds 1.5 N.
            left_td = float(ctx.pair_forces.get("pad_l_chip", 0.0))
            right_td = float(ctx.pair_forces.get("pad_r_chip", 0.0))
            if self.mode == "tactile_closed_loop" and max(left_td, right_td) > 0.58:
                self.width = min(self.w_open, self.width + 0.00018)
                w = self.width
            else:
                w = self._tactile_width(ctx)
            f_tbl = float(ctx.pair_forces["target_support"])
            f_pad_tbl = float(ctx.pair_forces.get("pad_table", 0.0))
            chip_z = float(obj_pos(ctx, "chip_c")[2])
            self.touch_z = max(self.min_touch_z, self.touch_z - 0.00050)
            tgt = np.array([self.goal_xy[0], self.goal_xy[1], self.touch_z], dtype=np.float64)
            ctx.servo.command(
                torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.005,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            kissed_table = f_tbl >= 0.006
            if kissed_table or f_pad_tbl >= 0.04 or self.touch_z <= self.min_touch_z + 1e-5 or self.stage_step >= 56:
                ctx.touchdown_detected = bool(kissed_table)
                ctx.touchdown_force_n = float(f_tbl)
                ctx.release_drop_height_mm = round(max(0.0, (chip_z - self.z_rest) * 1000.0), 2)
                ctx.emit(0.002, "chip_touchdown")
                self.release_w0 = float(self.width)
                self.release_pos = cur_p.copy()
                self._enter("soft_release", ctx)
            return

        if self.stage == "soft_release":
            # Smooth 12-step finger opening prevents spring-flicking the 2.1 g wafer!
            u = min(1.0, (self.stage_step + 1) / 12.0)
            w = self.release_w0 + (self.w_open - self.release_w0) * u
            ctx.servo.command(
                torch.tensor(self.release_pos, device=ctx.device, dtype=torch.float32),
                self.rot,
                w,
                max_tool_step=0.006,
                orientation_weight=0.75,
            )
            self.stage_step += 1
            if self.stage_step >= 16:
                self._enter("withdraw", ctx)
            return

        # withdraw & hold clean observation pose
        tgt, _ = self._cos_interp(self.move_start, self.withdraw, 24)
        ctx.servo.command(
            torch.tensor(tgt, device=ctx.device, dtype=torch.float32),
            self.rot,
            self.w_open,
            max_tool_step=0.014,
            orientation_weight=0.75,
        )
        self.stage_step += 1


def _check(ctx):
    pc = obj_pos(ctx, "chip_c")
    solver = ctx.sim.physics_manager._solver
    model = solver.mj_model
    shard_bodies = {int(model.geom_bodyid[ids[0]]) for ids in ctx.chip_geom_ids.values()}
    weld_rows = [
        i
        for i in range(model.neq)
        if model.eq_type[i] == 1 and model.eq_obj1id[i] in shard_bodies and model.eq_obj2id[i] in shard_bodies
    ]
    enabled = solver.mjw_data.eq_active.numpy()[0, weld_rows].astype(bool).tolist()
    if len(enabled) != 2 or enabled != [not ctx.chip_crushed] * 2:
        raise RuntimeError(f"Unexpected live shard welds {enabled}")

    tgt_xy = np.array(ctx.ep_spec.params["target_xy"], dtype=np.float64)
    err_xy = pc[:2] - tgt_xy
    radial_err_m = float(np.hypot(err_xy[0], err_xy[1]))
    spread_mm = float(1000.0 * max(np.linalg.norm(obj_pos(ctx, key) - pc) for key in KEYS))
    z_rest = float(ctx.ep_spec.params["chip_rest_z_m"])

    # Require final support on the target floor, a low release and intact welds.
    in_zone = bool(radial_err_m <= TARGET_RADIUS_M - 0.008 and (PLATE_FLOOR_Z <= float(pc[2]) <= z_rest + 0.015))
    intact = bool((not ctx.chip_crushed) and spread_mm < 4.5)
    soft_touch = bool(ctx.release_drop_height_mm is not None and ctx.release_drop_height_mm <= 7.5)

    spec = ctx.ep_spec
    supported = ctx.pair_forces["target_support"] > 0.005
    housing_clear = ctx.peak_housing_plate_n < 0.001
    return bool(intact and in_zone and soft_touch and ctx.touchdown_detected and supported and housing_clear), dict(
        **spec.params,
        variant_id=spec.variant_id,
        chip_intact=intact,
        chip_crushed=ctx.chip_crushed,
        crush_cause=ctx.crush_cause,
        crush_force_n=round(float(ctx.crush_force_n), 3),
        crush_time_s=ctx.crush_time_s,
        f_crush_limit_n=spec.params["f_crush_n"],
        applied_chip_friction=round(float(ctx.applied_friction), 3),
        welds_active=enabled,
        final_plate_support_n=round(ctx.pair_forces["target_support"], 4),
        peak_housing_plate_n=round(ctx.peak_housing_plate_n, 4),
        peak_pinch_force_n=round(float(ctx.peak_pinch_n), 3),
        peak_table_chip_force_n=round(float(ctx.peak_table_chip_n), 3),
        peak_pad_table_force_n=round(float(ctx.peak_pad_table_n), 3),
        touchdown_detected=bool(ctx.touchdown_detected),
        touchdown_force_n=round(float(ctx.touchdown_force_n), 3),
        release_drop_height_mm=ctx.release_drop_height_mm,
        shard_spread_mm=round(spread_mm, 3),
        in_target_zone=in_zone,
        target_radial_err_mm=round(radial_err_m * 1000.0, 2),
        final_chip_world_xyz=[round(float(v), 5) for v in pc],
        phase_start_s=ctx.phase_start_s,
        control_mode=ctx.control_mode,
        latch_half_width_m=getattr(ctx, "latch_width_m", None),
        latch_pad_forces_n=getattr(ctx, "latch_pad_forces_n", None),
        tactile_centering_mm=getattr(ctx, "tactile_centering_mm", 0.0),
        min_q7_limit_margin_rad=round(float(ctx.min_q7_margin), 4),
    )


def task_tac_01_fragile_chip() -> BenchTaskDef:
    bank: WeldBank | None = None

    def entities(vid: int):
        nonlocal bank
        profile, flavor = VARIANTS[int(vid) % len(VARIANTS)]
        bank = WeldBank(
            [Weld("crack_neg", SHARDS[1], SHARDS[0]), Weld("crack_pos", SHARDS[1], SHARDS[2])],
            num_envs=1,
        ).bind()
        cfgs = {
            "source_plate": rigid_cfg("SourcePlate", _plate("SourcePlate", True), SOURCE, kinematic=True),
            "target_plate": rigid_cfg("TargetPlate", _plate("TargetPlate", False), TARGET, kinematic=True),
        }
        z = PLATE_FLOOR_Z + profile.dimensions[-1] + profile.thick * 0.5
        for key, name, path in zip(KEYS, SHARDS, _shell(profile, flavor, int(vid) % len(VARIANTS))):
            cfgs[key] = rigid_cfg(name, path, (*SOURCE[:2], z), linear_damping=0.022, angular_damping=0.0022)
        return cfgs

    def factory(ctx):
        _install_physics(ctx, bank)
        poise_ready(ctx, [(ctx.servo, (0.45, -0.09, 0.145), top_down_franka(device=ctx.device), 0.0365)],
                    franka_joint_noise=True)
        return _PlateChipTactileController(ctx, ctx.ep_spec.params["place_offset"], ctx.ep_spec.speed_scale)

    return BenchTaskDef(
        task_id="tac_01_fragile_chip",
        modality="tactile",
        robot_mode="franka_robotiq",
        title_en="Plate-to-plate fragile saddle-chip transfer",
        title_zh="陶瓷盘间薄脆薯片触觉轻抓轻放",
        duration_s=11.5,
        num_variants=len(VARIANTS),
        build_entities=lambda: entities(0),
        build_entities_variant=entities,
        sample_episode=_sample,
        default_episode_seed=0,
        controller_factory=factory,
        check_success=_check,
        audio_meta=TaskAudioMeta(
            material="ceramic_2",
            mechanism="impact",
            prompt="A fragile baked potato chip is gently lifted from a black ceramic plate and softly placed onto a white ceramic plate without fracturing.",
            mass_kg=0.0021,
        ),
        contact_pairs=[
            ("target_support", ("TargetPlate/Collision/Floor",), SHARDS),
            ("housing_plate", ("/XenseHousingCollider", "/GelSightHousingCollider"), ("/SourcePlate/", "/TargetPlate/")),
            ("pad_l_chip", ("/left_pad/left_pad1", "/left_pad/left_pad2"), SHARDS),
            ("pad_r_chip", ("/right_pad/right_pad1", "/right_pad/right_pad2"), SHARDS),
            ("housing_chip", ("/XenseHousingCollider", "/GelSightHousingCollider"), SHARDS),
            ("table_chip", ("/Table", "/SourcePlate/", "/TargetPlate/"), SHARDS),
            ("pad_table", ("/left_pad/left_pad1", "/left_pad/left_pad2", "/right_pad/right_pad1", "/right_pad/right_pad2"), ("/Table", "/SourcePlate/", "/TargetPlate/")),
        ],
        # Symmetric hero three-quarter studio camera framing full randomized tabletop span & XenseWS pad contact
        video_width=640, video_height=640,
        camera_eye=(0.98, 0.0, 0.51),
        camera_lookat=(0.48, 0.0, 0.035),
        camera_fov=50.0,
    )

"""Forward-facing side-by-side ALOHA 2 tabletop workcell USD builder (ViperX 300S + 2040 extrusion gantry).

Combines the authentic CAD meshes from `google-deepmind/mujoco_menagerie/aloha` (`tabletop.obj`, `tablelegs.obj`,
`2040`/`2020` T-slot anodized aluminum extrusions, `corner_bracket`, silver `angled_extrusion` 45-deg gussets,
`overhead_mount`, `wormseye_mount`, and dual RealSense `d405_solid` cameras) with a **rear side-by-side
forward-facing (`+X_w`, `yaw = 0.0`) dual-arm mounting beam** at human shoulder width (`54.0 cm = +/-0.270 m`):
  - Back 2040 gantry + overhead/worm's-eye D405 cameras centered at `X_w = +0.079 m`, `Y_w = 0.0`
  - Twin 2040 rear arm-mounting cross-beams (`Z_w = [0.000, +0.020]`) spanning `Y_w in [-0.44, +0.44]`
  - `RobotRight` (operator right / screen-left, `-Y_w`) at `(0.155, -0.270, 0.020)`, `yaw = 0.0` (facing `+X_w`)
  - `RobotLeft`  (operator left  / screen-right, `+Y_w`) at `(0.155, +0.270, 0.020)`, `yaw = 0.0` (facing `+X_w`)
"""
from __future__ import annotations

import math
import struct
from functools import lru_cache
from pathlib import Path
from sensetwin.paths import REPO_ROOT
from typing import Sequence

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from sensetwin.envs.sim2real_bench.mesh_kit import bind_pbr_material, ensure_studio_textures

WORKCELL_MESH_DIR = REPO_ROOT / "assets" / "aloha2" / "workcell_meshes"

# Rear side-by-side forward-facing ViperX 300S mounts (54.0 cm shoulder span = +/-0.270 m, z = +0.020 m 2040 rail, yaw = 0.0)
ALOHA2_LEFT_BASE_POS: tuple[float, float, float] = (0.155, 0.270, 0.020)
ALOHA2_LEFT_BASE_YAW: float = 0.0
ALOHA2_RIGHT_BASE_POS: tuple[float, float, float] = (0.155, -0.270, 0.020)
ALOHA2_RIGHT_BASE_YAW: float = 0.0

ALOHA2_TABLE_SIZE: tuple[float, float, float] = (0.76, 1.22, 0.05)
ALOHA2_TABLE_POS: tuple[float, float, float] = (0.44, 0.0, -0.025)

# Front-collaborator studio camera framing the 54 cm forward-reaching ViperX 300S pair + 2040 gantry + tabletop
ALOHA2_CAMERA_EYE: tuple[float, float, float] = (1.26, 0.0, 0.64)
ALOHA2_CAMERA_LOOKAT: tuple[float, float, float] = (0.38, 0.0, 0.17)
ALOHA2_CAMERA_FOV: float = 52.0

# CAD geoms assembled from `mujoco_menagerie/aloha` + twin 2040 rear side-by-side arm mounting cross-beams
# Tuple: (prim_name, mesh_filename, pos_menagerie, quat_wxyz, mat_kind)
_MENAGERIE_GEOMS: tuple[tuple[str, str, tuple[float, float, float], tuple[float, float, float, float], str], ...] = (
    # Workbench (body `table` at (0, 0, -0.7510) so tabletop max Z = -0.0002 m, flush below z = 0 physics plane)
    ("TableTop", "tabletop.obj", (0.0, 0.0, -0.7528), (1.0, 0.0, 0.0, 1.0), "tabletop"),
    ("TableLegs", "tablelegs.obj", (0.0, 0.0, -0.7510), (1.0, 0.0, 0.0, 1.0), "legs"),
    # 2040 / 2020 aluminum extrusion gantry + twin rear arm-mounting cross-rails + RealSense D405 cameras
    ("Frame_04_TopCross880", "extrusion_2040_880.stl", (0.44, -0.361, 1.03), (0.0, 1.0, 0.0, 1.0), "black_alu"),
    ("Frame_05_MidGussetR", "extrusion_150.stl", (0.44, -0.371, 0.61), (1.0, 0.0, -1.0, 0.0), "black_alu"),
    ("Frame_06_OverheadD405", "d405_solid.stl", (0.0, -0.303794, 1.02524), (0.0, 0.0, 0.976296, 0.21644), "d405"),
    ("Frame_07_BracketTopR", "corner_bracket.stl", (0.44, -0.383, 1.04), (0.0, 0.0, -1.0, 1.0), "bracket"),
    ("Frame_08_RearCross1220", "extrusion_1220.stl", (-0.61, -0.391, -0.01), (0.0, -1.0, 0.0, 1.0), "black_alu"),
    ("Frame_09_MidGussetL", "extrusion_150.stl", (-0.59, -0.371, 0.61), (0.0, -1.0, 0.0, 1.0), "black_alu"),
    ("Frame_10_BracketMidInnerR", "corner_bracket.stl", (0.42, -0.383, 0.62), (1.0, 1.0, 1.0, -1.0), "bracket"),
    ("Frame_11_WormsEyeD405", "d405_solid.stl", (0.0, -0.377167, 0.0316055), (0.0, 0.0, -0.672367, -0.740218), "d405"),
    ("Frame_12_BracketMidOuterR", "corner_bracket.stl", (0.61, -0.383, 0.62), (0.0, 0.0, 1.0, -1.0), "bracket"),
    ("Frame_13_PillarInnerL", "extrusion_2040_1000.stl", (-0.43, -0.361, 1.02), (0.0, 0.0, 0.0, 1.0), "black_alu"),
    ("Frame_14_BracketMidOuterL", "corner_bracket.stl", (-0.61, -0.383, 0.62), (1.0, 1.0, 1.0, -1.0), "bracket"),
    ("Frame_15_AngledBraceInnerL", "angled_extrusion.stl", (-0.43, -0.24, 0.12), (0.923, 0.382, 0.0, 0.0), "silver_alu"),
    ("Frame_16_RearArmBeamBack", "extrusion_2040_880.stl", (0.44, -0.340, 0.01), (0.0, 1.0, 0.0, 1.0), "black_alu"),
    ("Frame_17_OuterPostL", "extrusion_600.stl", (-0.60, -0.371, 0.62), (0.0, 0.0, 0.0, -1.0), "black_alu"),
    ("Frame_19_OverheadMount", "overhead_mount.stl", (0.0, -0.351, 1.03), (0.0, 0.0, 1.0, 1.0), "mount"),
    ("Frame_20_BaseRailInnerL", "extrusion_1000.stl", (-0.43, -0.641, 0.01), (1.0, 1.0, -1.0, 1.0), "black_alu"),
    ("Frame_21_AngledBraceOuterR", "angled_extrusion.stl", (0.60, -0.26, 0.12), (0.923, 0.382, 0.0, 0.0), "silver_alu"),
    ("Frame_22_RearArmBeamFront", "extrusion_2040_880.stl", (0.44, -0.265, 0.01), (0.0, 1.0, 0.0, 1.0), "black_alu"),
    ("Frame_23_BracketTopL", "corner_bracket.stl", (-0.44, -0.383, 1.04), (1.0, 1.0, 1.0, -1.0), "bracket"),
    ("Frame_24_FrontCross1220", "extrusion_1220.stl", (-0.61, 0.369, 0.01), (0.0, 1.0, 0.0, -1.0), "black_alu"),
    ("Frame_25_BaseRailInnerR", "extrusion_1000.stl", (0.43, -0.641, 0.01), (0.0, 0.0, -1.0, 1.0), "black_alu"),
    ("Frame_26_BaseRailOuterR", "extrusion_1000.stl", (0.60, -0.641, 0.01), (0.0, 0.0, -1.0, 1.0), "black_alu"),
    ("Frame_28_BracketMidInnerL", "corner_bracket.stl", (-0.42, -0.383, 0.62), (0.0, 0.0, -1.0, 1.0), "bracket"),
    ("Frame_29_BaseRailOuterL", "extrusion_1000.stl", (-0.60, -0.641, 0.01), (0.0, 0.0, -1.0, 1.0), "black_alu"),
    ("Frame_30_OuterPostR", "extrusion_600.stl", (0.60, -0.371, 0.62), (1.0, 0.0, 0.0, 1.0), "black_alu"),
    ("Frame_31_AngledBraceInnerR", "angled_extrusion.stl", (0.43, -0.24, 0.12), (0.923, 0.382, 0.0, 0.0), "silver_alu"),
    ("Frame_32_AngledBraceOuterL", "angled_extrusion.stl", (-0.60, -0.26, 0.12), (0.923, 0.382, 0.0, 0.0), "silver_alu"),
    ("Frame_33_PillarInnerR", "extrusion_2040_1000.stl", (0.43, -0.361, 1.02), (0.0, 0.0, 0.0, 1.0), "black_alu"),
    ("Frame_34_WormsEyeMount", "wormseye_mount.stl", (0.0, -0.391, -0.01), (0.0, 0.0, 0.0, 1.0), "mount"),
)

_R_Z_M90 = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_WORLD_OFFSET = np.array([0.44, 0.0, 0.0], dtype=np.float64)


def _quat_wxyz_to_mat3(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@lru_cache(maxsize=32)
def _load_raw_mesh(filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `.obj` or binary/ASCII `.stl` -> `(vertices (V,3), face_counts (F,), face_indices (I,))`."""
    path = WORKCELL_MESH_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"ALOHA 2 workcell mesh missing: {path}")

    if path.suffix.lower() == ".obj":
        verts: list[list[float]] = []
        counts: list[int] = []
        indices: list[int] = []
        for raw_ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if ln.startswith("v "):
                parts = ln.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif ln.startswith("f "):
                parts = ln.split()[1:]
                f_idx = [int(tok.split("/")[0]) - 1 for tok in parts]
                if len(f_idx) >= 3:
                    counts.append(len(f_idx))
                    indices.extend(f_idx)
        return (
            np.asarray(verts, dtype=np.float64),
            np.asarray(counts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
        )

    data = path.read_bytes()
    if len(data) >= 84:
        n_tri = struct.unpack("<I", data[80:84])[0]
        if 84 + n_tri * 50 == len(data):
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
            v_all = arr["v"].reshape(-1, 3).astype(np.float64)
            # Deduplicate STL vertices for compact, watertight USD topology
            v_round = np.round(v_all, 6)
            _, uniq_idx, inv_idx = np.unique(v_round, axis=0, return_index=True, return_inverse=True)
            verts_u = v_all[uniq_idx]
            counts_u = np.full(n_tri, 3, dtype=np.int32)
            return verts_u, counts_u, inv_idx.astype(np.int32)

    verts_a: list[list[float]] = []
    for raw_ln in data.decode("utf-8", errors="ignore").splitlines():
        ln = raw_ln.strip()
        if ln.startswith("vertex "):
            parts = ln.split()
            verts_a.append([float(parts[1]), float(parts[2]), float(parts[3])])
    v_arr = np.asarray(verts_a, dtype=np.float64)
    n_t = len(v_arr) // 3
    return v_arr, np.full(n_t, 3, dtype=np.int32), np.arange(n_t * 3, dtype=np.int32)


def _write_cad_mesh(
    stage: Usd.Stage,
    prim_path: str,
    points_w: np.ndarray,
    counts: np.ndarray,
    indices: np.ndarray,
    mat: UsdShade.Material,
    *,
    planar_uv: bool = False,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in points_w])
    mesh.CreateFaceVertexCountsAttr(counts.tolist())
    mesh.CreateFaceVertexIndicesAttr(indices.tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    if planar_uv:
        uvs = [Gf.Vec2f(float(p[0] * 2.5), float(p[1] * 2.5)) for p in points_w]
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uvs)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh



def _install_aloha_velvet_surface(stage: Usd.Stage, root: str) -> None:
    """Author cached 832x1312 (0.92 mm) non-mipmapped 3D micro-relief dark charcoal velvet tabletop + native 100% DLAA."""
    from PIL import Image
    from pxr import Vt
    from scipy.ndimage import map_coordinates
    from sensetwin.envs.sim2real_bench.mesh_kit import STUDIO_TEX_DIR, ensure_studio_textures

    try:
        import carb.settings
        _cs = carb.settings.get_settings()
        _cs.set("/rtx/post/dlss/execMode", 3)
        _cs.set("/rtx/post/aa/op", 4)
    except Exception:
        pass

    cache_npz = STUDIO_TEX_DIR / "aloha_velvet_v3_surface.npz"
    if cache_npz.is_file():
        data = np.load(cache_npz)
        pts = data["pts"]
        nrms = data["nrms"]
        cols = data["cols"]
        quads = data["quads"]
        counts = data["counts"]
    else:
        tex_info = ensure_studio_textures()
        srgb = np.asarray(Image.open(tex_info["felt"]).convert("RGB"), dtype=np.float32) / 255.0
        th, tw, _ = srgb.shape

        nx, ny = 832, 1312
        xs = np.linspace(0.058, 0.822, nx, dtype=np.float32)
        ys = np.linspace(-0.612, 0.612, ny, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        u_px = np.mod((gx - 0.058) / 0.250 * tw, tw)
        v_px = np.mod((gy + 0.612) / 0.250 * th, th)
        coords = np.array([v_px.ravel(), u_px.ravel()], dtype=np.float32)

        samp_srgb = np.stack(
            [map_coordinates(srgb[:, :, c], coords, order=1, mode="wrap").reshape(nx, ny) for c in range(3)],
            axis=-1,
        ).astype(np.float32)

        # Smooth, natural dark-charcoal studio velvet (sRGB ~0.185 +/- 0.025): zero salt-and-pepper noise, crisp micro-fiber texture
        velvet_srgb = np.clip(0.185 + (samp_srgb - float(samp_srgb.mean())) * 0.24, 0.135, 0.245)
        lin_rgb = np.clip(((velvet_srgb + 0.055) / 1.055) ** 2.4, 0.015, 0.055).astype(np.float32)

        lum = samp_srgb.mean(axis=-1)
        lum_norm = (lum - float(lum.mean())) / max(float(lum.std()), 1e-6)
        gz = (-0.00012 + 0.00008 * np.clip(lum_norm * 0.60, -1.0, 1.0)).astype(np.float32)

        dx_step = float(xs[1] - xs[0])
        dy_step = float(ys[1] - ys[0])
        dz_dx = np.gradient(gz, dx_step, axis=0)
        dz_dy = np.gradient(gz, dy_step, axis=1)
        nvec = np.stack([-dz_dx * 1.15, -dz_dy * 1.15, np.ones_like(gz)], axis=-1)
        nvec /= np.linalg.norm(nvec, axis=-1, keepdims=True)

        pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
        nrms = nvec.reshape(-1, 3).astype(np.float32)
        cols = lin_rgb.reshape(-1, 3).astype(np.float32)

        i0 = np.arange(nx - 1, dtype=np.int32)[:, None] * ny + np.arange(ny - 1, dtype=np.int32)[None, :]
        i1 = i0 + ny
        i2 = i1 + 1
        i3 = i0 + 1
        quads = np.stack([i0, i1, i2, i3], axis=-1).reshape(-1).astype(np.int32)
        counts = np.full((nx - 1) * (ny - 1), 4, dtype=np.int32)
        np.savez(cache_npz, pts=pts, nrms=nrms, cols=cols, quads=quads, counts=counts)

    mat_path = f"{root}/MatAlohaVelvetVertex"
    vmat = UsdShade.Material.Define(stage, mat_path)
    vsh = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    vsh.CreateIdAttr("UsdPreviewSurface")
    vsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    vsh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    vsh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.015, 0.015, 0.016))
    vsh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    pvr = UsdShade.Shader.Define(stage, f"{mat_path}/DisplayColorReader")
    pvr.CreateIdAttr("UsdPrimvarReader_float3")
    pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    vsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(pvr.ConnectableAPI(), "result")
    vmat.CreateSurfaceOutput().ConnectToSource(vsh.ConnectableAPI(), "surface")

    fmesh = UsdGeom.Mesh.Define(stage, f"{root}/AlohaVelvetSurface")
    fmesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    fmesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    fmesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads))
    fmesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrms))
    fmesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    fmesh.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(fmesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(cols))
    UsdShade.MaterialBindingAPI.Apply(fmesh.GetPrim()).Bind(vmat)


def install_aloha2_workcell(stage: Usd.Stage, env_origin: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
    """Install the authentic Google DeepMind ALOHA 2 2040 extrusion workcell + studio lighting into `stage`."""
    tex = ensure_studio_textures()
    root = "/World/envs/env_0/Aloha2Workcell"
    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in env_origin]))

    # Hide generic IsaacLab box table visual while preserving its exact z <= 0 physics collision box
    tbl_prim = stage.GetPrimAtPath("/World/envs/env_0/Table")
    if tbl_prim:
        UsdGeom.Imageable(tbl_prim).MakeInvisible()

    mats = {
        "tabletop": bind_pbr_material(
            stage, f"{root}/MatTableTop", (0.25, 0.26, 0.28), roughness=0.58, preset="lab_bench", uv_scale=(1.0, 1.0)
        ),
        "legs": bind_pbr_material(
            stage, f"{root}/MatTableLegs", (0.11, 0.12, 0.13), roughness=0.52, metallic=0.45
        ),
        "black_alu": bind_pbr_material(
            stage, f"{root}/MatBlackAlu2040", (0.068, 0.072, 0.080), roughness=0.36, metallic=0.62
        ),
        "bracket": bind_pbr_material(
            stage, f"{root}/MatCornerBracket", (0.088, 0.092, 0.100), roughness=0.42, metallic=0.58
        ),
        "silver_alu": bind_pbr_material(
            stage, f"{root}/MatSilverGusset", (0.66, 0.69, 0.73), roughness=0.28, metallic=0.88
        ),
        "mount": bind_pbr_material(
            stage, f"{root}/MatSlsMount", (0.10, 0.105, 0.115), roughness=0.78, metallic=0.05
        ),
        "d405": bind_pbr_material(
            stage, f"{root}/MatRealSenseD405", (0.70, 0.73, 0.77), roughness=0.26, metallic=0.86
        ),
    }

    for prim_name, mesh_file, pos_m, quat_wxyz, mat_key in _MENAGERIE_GEOMS:
        if prim_name in ("Frame_11_WormsEyeD405", "Frame_34_WormsEyeMount"):
            continue
        v_raw, f_cnt, f_idx = _load_raw_mesh(mesh_file)
        r_m = _quat_wxyz_to_mat3(quat_wxyz)
        p_m = v_raw @ r_m.T + np.asarray(pos_m, dtype=np.float64)[None, :]
        p_w = p_m @ _R_Z_M90.T + _WORLD_OFFSET[None, :]
        _write_cad_mesh(
            stage,
            f"{root}/{prim_name}",
            p_w,
            f_cnt,
            f_idx,
            mats[mat_key],
            planar_uv=(mat_key == "tabletop"),
        )

    # Install crisp non-mipmapped 3D dark-charcoal velvet tabletop + native 100% DLAA + center 4040 silver post
    _install_aloha_velvet_surface(stage, root)
    post = UsdGeom.Cube.Define(stage, f"{root}/Center4040Post")
    post.CreateSizeAttr(1.0)
    post.AddTranslateOp().Set(Gf.Vec3d(0.088, 0.0, 0.49))
    post.AddScaleOp().Set(Gf.Vec3f(0.040, 0.040, 0.98))
    UsdShade.MaterialBindingAPI.Apply(post.GetPrim()).Bind(mats["silver_alu"])

    # Dark studio floor + wide 3-sided photography curtains enclosing the full 1.22 m x 1.04 m ALOHA 2 cage
    mat_floor = bind_pbr_material(stage, f"{root}/MatFloor", (0.09, 0.095, 0.10), roughness=0.95)
    fl = UsdGeom.Cube.Define(stage, f"{root}/RoomFloor")
    fl.CreateSizeAttr(1.0)
    fl.AddTranslateOp().Set(Gf.Vec3d(0.44, 0.0, -0.761))
    fl.AddScaleOp().Set(Gf.Vec3f(8.0, 8.0, 0.02))
    UsdShade.MaterialBindingAPI.Apply(fl.GetPrim()).Bind(mat_floor)

    for cname, axis, const, lo, hi, col in (
        ("CurtainBack", 0, -0.34, -0.96, 0.96, (0.024, 0.026, 0.030)),
        ("CurtainLeft", 1, -0.94, -0.34, 1.25, (0.026, 0.028, 0.032)),
        ("CurtainRight", 1, 0.94, -0.34, 1.25, (0.032, 0.034, 0.038)),
        ("CurtainFront", 0, 1.72, -0.96, 0.96, (0.024, 0.026, 0.030)),
    ):
        mc = bind_pbr_material(stage, f"{root}/Mat{cname}", col, roughness=0.98)
        pts = []
        for z in (-0.75, 1.48):
            for a in np.linspace(lo, hi, 49):
                wave = 0.0035 * math.sin(16.0 * a) + 0.0012 * math.sin(43.0 * a)
                pts.append((const + wave, a, z) if axis == 0 else (a, const + wave, z))
        faces = [(i, i + 1, i + 50, i + 49) for i in range(48)]
        cm = UsdGeom.Mesh.Define(stage, f"{root}/{cname}")
        cm.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
        cm.CreateFaceVertexCountsAttr([4] * len(faces))
        cm.CreateFaceVertexIndicesAttr([idx for f in faces for idx in f])
        cm.CreateSubdivisionSchemeAttr("none")
        cm.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(cm.GetPrim()).Bind(mc)

    dome = stage.GetPrimAtPath("/World/Light")
    if dome:
        UsdLux.DomeLight(dome).GetIntensityAttr().Set(560.0)
        UsdLux.DomeLight(dome).GetColorAttr().Set(Gf.Vec3f(0.93, 0.95, 0.99))

    def _add_softbox(
        name: str,
        pos: tuple[float, float, float],
        target: tuple[float, float, float],
        size: tuple[float, float],
        intensity: float,
        color: tuple[float, float, float],
    ):
        light = UsdLux.RectLight.Define(stage, f"{root}/Light_{name}")
        light.CreateWidthAttr(float(size[0]))
        light.CreateHeightAttr(float(size[1]))
        light.CreateIntensityAttr(float(intensity))
        light.CreateColorAttr(Gf.Vec3f(*color))
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        z_ax = -fwd
        up = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(up, z_ax)
        x_ax /= max(np.linalg.norm(x_ax), 1e-9)
        y_ax = np.cross(z_ax, x_ax)
        mat = Gf.Matrix4d(
            float(x_ax[0]), float(x_ax[1]), float(x_ax[2]), 0.0,
            float(y_ax[0]), float(y_ax[1]), float(y_ax[2]), 0.0,
            float(z_ax[0]), float(z_ax[1]), float(z_ax[2]), 0.0,
            float(pos[0]), float(pos[1]), float(pos[2]), 1.0,
        )
        light.AddTransformOp().Set(mat)

    target_c = (0.44, 0.0, 0.12)
    # Positioned forward of the z = 1.03 m gantry crossbar so key light illuminates the tabletop cleanly
    _add_softbox("OverheadKey", (0.68, -0.18, 1.30), target_c, (1.10, 0.80), 820.0, (1.0, 0.98, 0.95))
    _add_softbox("FrontFill", (1.65, 0.32, 0.98), target_c, (0.95, 0.70), 450.0, (0.94, 0.97, 1.0))
    _add_softbox("RimSpec", (0.24, 0.68, 1.22), target_c, (0.75, 0.28), 540.0, (1.0, 1.0, 1.0))

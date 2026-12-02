"""Authentic Lab-Real2Sim workbench scenery for Observation-Scaling-Law.

Provides the real laboratory tabletop setup:
  - Speckled neutral-grey matte felt tabletop (0.96 m x 1.44 m, top flush at z = 0.0)
  - Brushed extruded aluminum frame rails, T-slot grooves, legs, and robot mounting plate(s)
  - Matte charcoal-black studio curtains and dark studio floor
  - Balanced softbox area lights + dome fill matching the real laboratory photometric distribution

Registered under ``scenery: lab-real2sim`` in :mod:`tasks.scenery`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from sensetwin.assets.cache import cache_root

__all__ = ["lab_real2sim_workbench", "ensure_lab_textures"]


def ensure_lab_textures(tex_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate deterministic neutral-grey matte felt & brushed aluminum textures."""
    out_dir = (cache_root() / "models" / "lab-real2sim-textures") if tex_dir is None else Path(tex_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    felt_path = out_dir / "lab_felt_grey.png"
    alu_path = out_dir / "lab_brushed_alu.png"

    if not felt_path.is_file():
        rng = np.random.default_rng(2026)
        H = W = 512
        base = np.full((H, W), 124.0, dtype=np.float32)
        fine = rng.normal(0.0, 9.0, (H, W)).astype(np.float32)
        coarse = np.repeat(np.repeat(rng.normal(0.0, 5.0, (64, 64)).astype(np.float32), 8, 0), 8, 1)
        yy, xx = np.mgrid[0:H, 0:W]
        weave = 2.0 * np.sin(xx * 0.45) + 1.5 * np.sin((xx + yy) * 0.25)
        img = np.clip(base + fine + coarse + weave, 82, 162).astype(np.uint8)
        rgb = np.stack([img, img, np.clip(img.astype(np.int16) + 2, 0, 255).astype(np.uint8)], axis=-1)
        Image.fromarray(rgb).save(felt_path)

    if not alu_path.is_file():
        rng = np.random.default_rng(2027)
        H = W = 512
        streak = rng.normal(0.0, 6.0, (H, 1)).astype(np.float32)
        micro = rng.normal(0.0, 2.0, (H, W)).astype(np.float32)
        img = np.clip(182.0 + streak + micro, 152, 210).astype(np.uint8)
        rgb = np.stack([img, img, np.clip(img.astype(np.int16) + 3, 0, 255).astype(np.uint8)], axis=-1)
        Image.fromarray(rgb).save(alu_path)

    return felt_path, alu_path


def _pbr_material(
    stage: Usd.Stage,
    path: str,
    color: tuple[float, float, float],
    *,
    roughness: float = 0.5,
    metallic: float = 0.0,
    texture: Path | None = None,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    if texture is not None:
        st_r = UsdShade.Shader.Define(stage, f"{path}/Primvar")
        st_r.CreateIdAttr("UsdPrimvarReader_float2")
        st_r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{path}/ColorTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture.resolve()))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_r.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _write_mesh(
    stage: Usd.Stage,
    path: str,
    pts: np.ndarray,
    faces: Sequence[Sequence[int]],
    mat: UsdShade.Material,
    *,
    uvs: Sequence[tuple[float, float]] | None = None,
    double_sided: bool = False,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
    counts = [len(f) for f in faces]
    indices = [int(i) for f in faces for i in f]
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    if double_sided:
        mesh.CreateDoubleSidedAttr(True)
    if uvs is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        pv.Set([Gf.Vec2f(float(u), float(v)) for u, v in uvs])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


def _studio_box(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: UsdShade.Material,
    *,
    tiled_uv: bool = False,
) -> None:
    if tiled_uv:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        pts = np.array(
            [
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            ],
            dtype=np.float64,
        ) + np.asarray(center, dtype=np.float64)
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        uvs = []
        for f in faces:
            p = pts[list(f)]
            u = float(np.linalg.norm(p[1] - p[0]) / 0.35)
            v = float(np.linalg.norm(p[-1] - p[0]) / 0.35)
            uvs.extend([(0.0, 0.0), (u, 0.0), (u, v), (0.0, v)])
        _write_mesh(stage, path, pts, faces, mat, uvs=uvs)
    else:
        cb = UsdGeom.Cube.Define(stage, path)
        cb.CreateSizeAttr(1.0)
        cb.AddTranslateOp().Set(Gf.Vec3d(*center))
        cb.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(mat)


def _add_softbox(
    stage: Usd.Stage,
    path: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    size: tuple[float, float],
    intensity: float,
    color: tuple[float, float, float],
) -> None:
    light = UsdLux.RectLight.Define(stage, path)
    light.CreateWidthAttr(float(size[0]))
    light.CreateHeightAttr(float(size[1]))
    light.CreateIntensityAttr(float(intensity))
    light.CreateColorAttr(Gf.Vec3f(*color))
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    z_ax = -fwd
    up = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x_ax = np.cross(up, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-9)
    y_ax = np.cross(z_ax, x_ax)
    mat = Gf.Matrix4d(
        float(x_ax[0]), float(x_ax[1]), float(x_ax[2]), 0.0,
        float(y_ax[0]), float(y_ax[1]), float(y_ax[2]), 0.0,
        float(z_ax[0]), float(z_ax[1]), float(z_ax[2]), 0.0,
        float(pos[0]), float(pos[1]), float(pos[2]), 1.0,
    )
    UsdGeom.Xformable(light.GetPrim()).MakeMatrixXform().Set(mat)


def install_lab_real2sim_world(
    stage: Usd.Stage,
    env_path: str,
    origin: Sequence[float],
    *,
    bimanual: bool = False,
) -> None:
    """Install visual-only Lab-Real2Sim workbench backdrop into one environment."""
    root = f"{env_path}/Scenery"
    xf = UsdGeom.Xform.Define(stage, root)
    # Subtract parent env prim's existing world translation so multi-env (num_envs > 1) never double-offsets Scenery!
    parent_pos = np.zeros(3, dtype=np.float64)
    env_prim = stage.GetPrimAtPath(env_path)
    if env_prim.IsValid():
        t_vec = UsdGeom.XformCache().GetLocalToWorldTransform(env_prim).ExtractTranslation()
        parent_pos = np.array([float(t_vec[0]), float(t_vec[1]), float(t_vec[2])], dtype=np.float64)
    rel = np.asarray(origin, dtype=np.float64) - parent_pos
    xf.AddTranslateOp().Set(Gf.Vec3d(float(rel[0]), float(rel[1]), float(rel[2])))

    # Hide default generic IsaacLab table visual while preserving its physics collider at z=0.
    tbl = stage.GetPrimAtPath(f"{env_path}/Table")
    if tbl.IsValid():
        UsdGeom.Imageable(tbl).MakeInvisible()

    felt_path, alu_path = ensure_lab_textures()
    mat_felt = _pbr_material(stage, f"{root}/MatFelt", (0.48, 0.48, 0.49), roughness=0.92, texture=felt_path)
    mat_alu = _pbr_material(stage, f"{root}/MatAlu", (0.72, 0.73, 0.75), roughness=0.28, metallic=0.88, texture=alu_path)
    mat_groove = _pbr_material(stage, f"{root}/MatGroove", (0.14, 0.14, 0.15), roughness=0.45, metallic=0.65)
    mat_plate = _pbr_material(stage, f"{root}/MatPlate", (0.28, 0.29, 0.31), roughness=0.35, metallic=0.82)
    mat_floor = _pbr_material(stage, f"{root}/MatFloor", (0.04, 0.04, 0.045), roughness=0.95)

    # 0.96 x 1.44 m neutral-grey felt lab bench (top strictly flush at z = 0.0)
    _studio_box(stage, f"{root}/FeltTop", (0.34, 0.0, -0.012), (0.96, 1.44, 0.024), mat_felt, tiled_uv=True)
    # Brushed extruded aluminum frame rails, T-slot grooves, and legs
    _studio_box(stage, f"{root}/FrontRail", (0.795, 0.0, -0.055), (0.04, 1.44, 0.06), mat_alu)
    _studio_box(stage, f"{root}/RearRail", (-0.115, 0.0, -0.055), (0.04, 1.44, 0.06), mat_alu)
    _studio_box(stage, f"{root}/LeftRail", (0.34, -0.695, -0.055), (0.87, 0.04, 0.06), mat_alu)
    _studio_box(stage, f"{root}/RightRail", (0.34, 0.695, -0.055), (0.87, 0.04, 0.06), mat_alu)
    for dy in (-0.012, 0.012):
        _studio_box(stage, f"{root}/Groove_{int((dy + 0.02) * 1000)}", (0.816, 0.0, -0.055 + dy), (0.001, 1.38, 0.002), mat_groove)
    for lx in (-0.115, 0.795):
        for ly in (-0.695, 0.695):
            lbl = f"Leg_{lx}_{ly}".replace("-", "m").replace(".", "p")
            _studio_box(stage, f"{root}/{lbl}", (lx, ly, -0.405), (0.04, 0.04, 0.75), mat_alu)

    if bimanual:
        _studio_box(stage, f"{root}/AlohaPlateLeft", (0.44, -0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)
        _studio_box(stage, f"{root}/AlohaPlateRight", (0.44, 0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)
    else:
        _studio_box(stage, f"{root}/RobotPlate", (0.0, 0.0, 0.002), (0.24, 0.34, 0.004), mat_plate)

    _studio_box(stage, f"{root}/RoomFloor", (0.34, 0.0, -0.791), (2.4, 2.4, 0.02), mat_floor)

    # Three wavy matte charcoal-black studio curtains
    for cname, axis, const, lo, hi, col in (
        ("CurtainBack", 0, -0.22, -0.86, 0.86, (0.010, 0.011, 0.012)),
        ("CurtainLeft", 1, -0.82, -0.22, 1.10, (0.012, 0.013, 0.014)),
        ("CurtainRight", 1, 0.82, -0.22, 1.10, (0.020, 0.021, 0.022)),
    ):
        mc = _pbr_material(stage, f"{root}/Mat{cname}", col, roughness=0.98)
        pts = []
        for z in (-0.76, 1.25):
            for a in np.linspace(lo, hi, 49):
                wave = 0.0035 * math.sin(18.0 * a) + 0.0012 * math.sin(47.0 * a)
                pts.append((const + wave, a, z) if axis == 0 else (a, const + wave, z))
        faces = [(i, i + 1, i + 50, i + 49) for i in range(48)]
        _write_mesh(stage, f"{root}/{cname}", np.asarray(pts), faces, mc, double_sided=True)

    # Balanced laboratory softbox lighting
    target = (0.46, 0.0, 0.08)
    _add_softbox(stage, f"{root}/Light_Key", (0.95, -0.75, 1.28), target, (0.78, 0.58), 1150.0, (1.00, 0.98, 0.95))
    _add_softbox(stage, f"{root}/Light_Fill", (0.88, 0.82, 1.10), target, (0.72, 0.56), 640.0, (0.93, 0.96, 1.00))
    _add_softbox(stage, f"{root}/Light_Top", (0.48, 0.0, 1.48), (0.48, 0.0, 0.02), (0.84, 0.96), 880.0, (0.99, 0.99, 1.00))
    _add_softbox(stage, f"{root}/Light_Rim", (0.12, -0.22, 0.92), target, (0.58, 0.28), 380.0, (0.96, 0.98, 1.00))


def lab_real2sim_workbench(env) -> None:
    """Install Lab-Real2Sim scenery across every environment in an OSL ManagerTaskEnv."""
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    robot_name = str(getattr(env.cfg, "robot", "franka_panda"))
    bimanual = "aloha" in robot_name.lower()
    for world in range(int(env.num_envs)):
        origin = env.scene.env_origins[world].tolist()
        install_lab_real2sim_world(stage, f"/World/envs/env_{world}", origin, bimanual=bimanual)

    dome = stage.GetPrimAtPath("/World/Light")
    if dome.IsValid():
        UsdLux.DomeLight(dome).GetIntensityAttr().Set(550.0)
        UsdLux.DomeLight(dome).GetColorAttr().Set(Gf.Vec3f(0.92, 0.94, 0.98))

    # Paint Newton Warp tracer Table shape color neutral lab-felt grey so newton-warp matches OVRTX
    try:
        from sensetwin.sim.backends import resolve_symbol
        nm = resolve_symbol('NewtonManager')[0]
        model = nm.get_model()
        if hasattr(model, 'shape_color') and model.shape_color is not None:
            s_labels = [str(k) for k in (getattr(model, 'shape_label', None) or getattr(model, 'shape_key', []) or [])]
            cols = model.shape_color.numpy()
            changed = False
            for idx, lbl in enumerate(s_labels):
                if 'Table' in lbl:
                    cols[idx] = (0.56, 0.57, 0.59)
                    changed = True
            if changed:
                model.shape_color.assign(cols)
    except Exception:
        pass

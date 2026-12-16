"""High-poly sculpted USD geometry builder + Lab-Real2Sim studio workbench backdrop (panel.mp4 style)."""
from __future__ import annotations

import math
import os
from pathlib import Path
from sensetwin.paths import REPO_ROOT
from typing import Sequence

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

ASSET_OUT_DIR = REPO_ROOT / "assets" / "models" / "sim2real_bench"
STUDIO_TEX_DIR = ASSET_OUT_DIR / "_studio_textures"
AMBIENTCG = Path(os.environ.get("SENSETWIN_AMBIENTCG_DIR", str(REPO_ROOT / "assets" / "workbench_materials")))

# Optional 2K AmbientCG PBR texture folders (falls back to procedural UsdPreviewSurface)
PBR_PRESETS: dict[str, Path] = {
    "walnut": AMBIENTCG / "p1-render/materials/Wood026",
    "birch": AMBIENTCG / "2K-PNG/Wood001",
    "oak": AMBIENTCG / "2K-PNG/Wood002",
    "dark_wood": AMBIENTCG / "2K-PNG/Wood093",
    "light_wood": AMBIENTCG / "2K-PNG/Wood095",
    "chrome": AMBIENTCG / "2K-PNG/Metal048C",
    "brass": AMBIENTCG / "2K-PNG/Metal027",
    "gunmetal": AMBIENTCG / "p1-render/materials/Metal055C",
    "cloth": AMBIENTCG / "2K-PNG/Fabric026",
    "plastic": AMBIENTCG / "2K-PNG/Plastic001",
    "slate": AMBIENTCG / "p1-render/materials/Concrete014",
    "lab_bench": STUDIO_TEX_DIR / "lab_felt_v4",
}


def ensure_studio_textures() -> dict[str, Path]:
    """Synthesize seamless 2048x2048 charcoal wool-felt PBR maps directly calibrated to real Franka `wrist.jpg` multi-scale spectrum."""
    import shutil
    from scipy.ndimage import gaussian_filter, zoom

    STUDIO_TEX_DIR.mkdir(parents=True, exist_ok=True)
    bench_dir = STUDIO_TEX_DIR / "lab_felt_v4"
    bench_dir.mkdir(parents=True, exist_ok=True)
    col_path = bench_dir / "LabFelt_Color.png"
    rough_path = bench_dir / "LabFelt_Roughness.png"
    norm_path = bench_dir / "LabFelt_NormalGL.png"
    if not (col_path.exists() and rough_path.exists() and norm_path.exists()):
        n = 2048  # Physical tile = 280 mm x 280 mm (uv_scale=1.5 on 0.42 m -> 7.3 px/mm, preserving 1..12 mm real wool tufts!)
        rng = np.random.default_rng(20261211)

        real_wrist = Path(__file__).resolve().parents[3] / "assets" / "franka_fr3" / "real_d405_cad" / "wrist.jpg"
        amp_from_real = None
        if real_wrist.is_file():
            raw = np.asarray(Image.open(real_wrist).convert("RGB"), dtype=np.float32)
            # Clean defect-free wool-felt region in wrist.jpg (1 px = 0.275 mm -> 256x256 = 70.4 mm x 70.4 mm)
            patch = raw[140:396, 176:432].mean(axis=2)
            # Remove vignetting / lighting gradient, keep true multi-scale wool tuft + fiber structure (0.5 mm .. 18 mm)
            patch_hp = patch - gaussian_filter(patch, sigma=28.0, mode="reflect")
            # Cosine edge apodization before upsampling/tiling spectrum to 2048x2048 (4x physical area = 280 mm)
            win1d = np.hanning(patch_hp.shape[0]).astype(np.float32)
            win2d = np.outer(win1d, win1d)
            # Resample clean patch to 512x512 (matching 2048 / 4 = 70 mm sub-tile at 7.3 px/mm) and embed in 2048x2048
            patch_512 = zoom(patch_hp * win2d, 2.0, order=3).astype(np.float32)
            canvas = np.zeros((n, n), dtype=np.float32)
            canvas[:512, :512] = patch_512
            amp_from_real = np.abs(np.fft.rfft2(canvas)).astype(np.float32)
            # Smooth spectral envelope slightly to remove finite-window ringing while preserving exact radial/angular wool tuft power!
            amp_from_real = gaussian_filter(amp_from_real, sigma=1.6, mode="nearest")
            amp_from_real[0, 0] = 0.0

        # Random-phase toroidal Gaussian field matching the exact real Franka wool-felt power spectrum
        white = rng.standard_normal((n, n)).astype(np.float32)
        w_fft = np.fft.rfft2(white)
        if amp_from_real is not None:
            real_tuft = np.fft.irfft2(amp_from_real * (w_fft / np.maximum(np.abs(w_fft), 1e-6)), s=(n, n)).astype(np.float32)
        else:
            real_tuft = gaussian_filter(white, sigma=4.5, mode="wrap") - gaussian_filter(white, sigma=36.0, mode="wrap")
        real_tuft /= max(float(real_tuft.std()), 1e-6)

        # Add crisp curved directional wool hairs (visible both in close-up wrist view and grazing third-person view!)
        fy = np.fft.fftfreq(n)[:, None].astype(np.float32)
        fx = np.fft.rfftfreq(n)[None, :].astype(np.float32)
        fr = np.sqrt(fx * fx + fy * fy)
        hair_acc = np.zeros((n, n), dtype=np.float32)
        for k in range(16):
            th = (k + 0.35 * rng.uniform(-0.4, 0.4)) * (np.pi / 16.0)
            ct, st = float(np.cos(th)), float(np.sin(th))
            fa = fx * ct + fy * st
            fc = -fx * st + fy * ct
            # Multi-scale wool strands (~0.4 mm thick x 4.5 mm long at 7.3 px/mm -> survives 640x640 mipmapping!)
            env = np.exp(-0.5 * ((fa * 30.0) ** 2 + (fc * 3.4) ** 2)) * (1.0 - np.exp(-0.5 * (fr / 0.006) ** 2))
            nk = rng.standard_normal((n, n)).astype(np.float32)
            lk = np.fft.irfft2(np.fft.rfft2(nk) * env, s=(n, n)).astype(np.float32)
            lk /= max(float(lk.std()), 1e-6)
            hair_acc += np.tanh(1.4 * lk) + 0.40 * np.maximum(lk - 1.0, 0.0) - 0.35 * np.maximum(-lk - 0.95, 0.0)
        hair_acc /= max(float(hair_acc.std()), 1e-6)

        # Combine real multi-scale wool tuft spectrum (1.5..15 mm) + crisp entangled heather strands (0.3..4 mm)
        felt_signal = 0.56 * real_tuft + 0.44 * hair_acc
        felt_signal /= max(float(felt_signal.std()), 1e-6)

        # Authentic neutral charcoal-grey heathered wool felt (matched to `tasks_montage.jpg` & `65ce838a.jpg`)
        base_rgb = np.array([108.0, 111.0, 115.0], dtype=np.float32)
        albedo = np.clip(
            base_rgb[None, None, :]
            + felt_signal[:, :, None] * np.array([23.5, 24.0, 24.8], dtype=np.float32)[None, None, :],
            38.0,
            196.0,
        ).astype(np.uint8)
        Image.fromarray(albedo).save(col_path)

        # Ultra-matte wool roughness (0.92..0.97)
        rough_img = np.clip(232.0 - 10.0 * felt_signal, 208.0, 252.0).astype(np.uint8)
        Image.fromarray(np.stack([rough_img, rough_img, rough_img], axis=-1)).save(rough_path)

        # Strong multi-scale wool tuft + strand normal map so low-angle D435i light reveals crisp 3D felt relief
        h_field = 0.55 * real_tuft + 0.45 * hair_acc
        dx = 0.5 * (np.roll(h_field, -1, axis=1) - np.roll(h_field, 1, axis=1))
        dy = 0.5 * (np.roll(h_field, -1, axis=0) - np.roll(h_field, 1, axis=0))
        strength = 0.75
        nx = -dx * strength
        ny = dy * strength
        nz = np.ones_like(nx)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        n_rgb = np.stack([
            np.clip((nx * inv_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
            np.clip((ny * inv_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
            np.clip((nz * inv_len * 0.5 + 0.5) * 255.0, 0.0, 255.0),
        ], axis=-1).astype(np.uint8)
        Image.fromarray(n_rgb).save(norm_path)

    felt_path = STUDIO_TEX_DIR / "felt_v4.png"
    if not felt_path.exists():
        shutil.copy2(col_path, felt_path)
    return {"felt": col_path, "bench_dir": bench_dir}

def _apply_euler_xform(prim_xf: UsdGeom.Xformable, pos: Sequence[float], euler_deg: Sequence[float] = (0.0, 0.0, 0.0)):
    if any(abs(float(v)) > 1e-9 for v in pos):
        prim_xf.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    rx, ry, rz = [float(a) for a in euler_deg]
    if abs(rz) > 1e-6 or abs(ry) > 1e-6 or abs(rx) > 1e-6:
        prim_xf.AddRotateXYZOp().Set(Gf.Vec3f(rx, ry, rz))


def bind_pbr_material(
    stage: Usd.Stage,
    mat_path: str,
    color: tuple[float, float, float] = (0.8, 0.8, 0.8),
    *,
    roughness: float = 0.45,
    metallic: float = 0.0,
    opacity: float = 1.0,
    clearcoat: float = 0.0,
    clearcoat_roughness: float = 0.15,
    ior: float = 1.5,
    preset: str | None = None,
    texture_file: Path | str | None = None,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    tint_color: tuple[float, float, float] | None = None,
) -> UsdShade.Material:
    """Create a rich UsdPreviewSurface material, optionally bound to verified AmbientCG 2K PBR maps."""
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if opacity < 0.999:
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(ior))
    if clearcoat > 0.0:
        shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(float(clearcoat_roughness))

    tex_dir = PBR_PRESETS.get(preset) if preset else None
    try:
        _has_tex = tex_dir is not None and tex_dir.is_dir()
    except OSError:
        _has_tex = False
    if _has_tex:
        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/UV")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv_xf = UsdShade.Shader.Define(stage, f"{mat_path}/UVTransform")
        uv_xf.CreateIdAttr("UsdTransform2d")
        uv_xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        uv_xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(uv_scale[0]), float(uv_scale[1])))

        def _find(suffix: str) -> Path | None:
            hits = sorted(tex_dir.glob(f"*_{suffix}.png"))
            return hits[0] if hits else None

        col_p = _find("Color")
        if col_p is not None:
            tex = UsdShade.Shader.Define(stage, f"{mat_path}/ColorTex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(col_p.resolve()))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_xf.ConnectableAPI(), "result")
            if tint_color is not None:
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                    Gf.Vec4f(float(tint_color[0]), float(tint_color[1]), float(tint_color[2]), 1.0)
                )
            shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")

        rough_p = _find("Roughness")
        if rough_p is not None:
            tex = UsdShade.Shader.Define(stage, f"{mat_path}/RoughTex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(rough_p.resolve()))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.65, 0.65, 0.65, 1.0))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(float(roughness) * 0.4, 0.0, 0.0, 0.0))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_xf.ConnectableAPI(), "result")
            shader.GetInput("roughness").ConnectToSource(tex.ConnectableAPI(), "r")

        norm_p = _find("NormalGL")
        if norm_p is not None:
            tex = UsdShade.Shader.Define(stage, f"{mat_path}/NormalTex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(norm_p.resolve()))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.6, 0.6, 2.0, 1.0))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-0.3, -0.3, -1.0, 0.0))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_xf.ConnectableAPI(), "result")
            shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(tex.ConnectableAPI(), "rgb")

    elif texture_file is not None:
        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/UV")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{mat_path}/ColorTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(Path(texture_file).resolve()))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")

    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _write_mesh(
    stage: Usd.Stage,
    path: str,
    points: np.ndarray,
    faces: Sequence[Sequence[int]],
    mat: UsdShade.Material | None = None,
    *,
    uvs: Sequence[tuple[float, float]] | None = None,
    uv_interp: str = "vertex",
    double_sided: bool = False,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts_arr = np.asarray(points, dtype=np.float64)
    mesh.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts_arr])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    if double_sided:
        mesh.CreateDoubleSidedAttr(True)
    if uvs is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, uv_interp).Set(
            [Gf.Vec2f(float(u), float(v)) for u, v in uvs]
        )
    else:
        # Clean automatic triplanar face-varying UVs so AmbientCG PBR textures render crisply
        fv_uv = []
        for f in faces:
            p0, p1, p2 = pts_arr[f[0]], pts_arr[f[1]], pts_arr[f[2]]
            n = np.cross(p1 - p0, p2 - p0)
            ax = int(np.argmax(np.abs(n)))
            i0, i1 = [k for k in range(3) if k != ax]
            for idx in f:
                fv_uv.append(Gf.Vec2f(float(pts_arr[idx][i0] * 3.5), float(pts_arr[idx][i1] * 3.5)))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(fv_uv)
    _apply_euler_xform(mesh, pos, euler_deg)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return mesh


class MeshAsset:
    """High-poly sculpted visual + separate invisible Newton collider USD builder."""

    def __init__(self, root_name: str, *, mass_kg: float = 0.15, kinematic: bool = False):
        self.root_name = root_name
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.root_path = f"/{root_name}"
        self.root = UsdGeom.Xform.Define(self.stage, self.root_path)
        self.stage.SetDefaultPrim(self.root.GetPrim())
        rb = UsdPhysics.RigidBodyAPI.Apply(self.root.GetPrim())
        rb.CreateKinematicEnabledAttr(bool(kinematic))
        if not kinematic:
            UsdPhysics.MassAPI.Apply(self.root.GetPrim()).CreateMassAttr(float(mass_kg))
        self.vis_root = UsdGeom.Xform.Define(self.stage, f"{self.root_path}/Visual")
        self.col_root = UsdGeom.Xform.Define(self.stage, f"{self.root_path}/Collision")
        self.mat_root = f"{self.root_path}/Materials"
        UsdGeom.Scope.Define(self.stage, self.mat_root)
        self._phys_mat: UsdShade.Material | None = None

    def set_friction(self, static: float = 0.85, dynamic: float = 0.75, restitution: float = 0.02):
        path = f"{self.mat_root}/PhysMat"
        mat = UsdShade.Material.Define(self.stage, path)
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(float(static))
        pm.CreateDynamicFrictionAttr(float(dynamic))
        pm.CreateRestitutionAttr(float(restitution))
        self._phys_mat = mat

    def _bind_phys(self, prim: Usd.Prim):
        if self._phys_mat is not None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                self._phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )

    def mat(
        self,
        name: str,
        color: tuple[float, float, float] = (0.8, 0.8, 0.8),
        *,
        roughness: float = 0.45,
        metallic: float = 0.0,
        opacity: float = 1.0,
        clearcoat: float = 0.0,
        clearcoat_roughness: float = 0.14,
        ior: float = 1.5,
        preset: str | None = None,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        tint_color: tuple[float, float, float] | None = None,
    ) -> UsdShade.Material:
        return bind_pbr_material(
            self.stage,
            f"{self.mat_root}/{name}",
            color,
            roughness=roughness,
            metallic=metallic,
            opacity=opacity,
            clearcoat=clearcoat,
            clearcoat_roughness=clearcoat_roughness,
            ior=ior,
            preset=preset,
            uv_scale=uv_scale,
            tint_color=tint_color,
        )

    # ---------------- HIGH-POLY SCULPTED VISUALS (collide=False) ----------------
    def add_lathe(
        self,
        name: str,
        profile_rz: Sequence[tuple[float, float]],
        mat: UsdShade.Material,
        *,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        segments: int = 64,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
        double_sided: bool = False,
    ) -> UsdGeom.Mesh:
        """Smooth revolved surface from ordered (radius, z) profile points."""
        prof = [(float(r), float(z)) for r, z in profile_rz]
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        pts = []
        uvs = []
        arc = [0.0]
        for j in range(1, len(prof)):
            arc.append(arc[-1] + math.hypot(prof[j][0] - prof[j - 1][0], prof[j][1] - prof[j - 1][1]))
        total_arc = max(arc[-1], 1e-6)
        for j, (r, z) in enumerate(prof):
            v_coord = arc[j] / total_arc
            for i, a in enumerate(angles):
                pts.append((r * math.cos(a), r * math.sin(a), z))
                uvs.append((i / float(segments), v_coord))
        faces = []
        for j in range(len(prof) - 1):
            for i in range(segments):
                k = (i + 1) % segments
                faces.append((j * segments + i, j * segments + k, (j + 1) * segments + k, (j + 1) * segments + i))
        return _write_mesh(
            self.stage,
            f"{self.root_path}/Visual/{name}",
            np.asarray(pts),
            faces,
            mat,
            uvs=uvs,
            uv_interp="vertex",
            double_sided=double_sided,
            pos=center,
            euler_deg=euler_deg,
        )

    def add_tube_sweep(
        self,
        name: str,
        centers_3d: Sequence[Sequence[float]],
        radii: float | Sequence[float],
        mat: UsdShade.Material,
        *,
        segments: int = 24,
        closed_loop: bool = False,
        cap_ends: bool = True,
    ) -> UsdGeom.Mesh:
        """Continuous smooth Bishop-frame circular tube swept along any 3D curve (zero twist kinks)."""
        pts_c = np.asarray(centers_3d, dtype=np.float64)
        n_c = len(pts_c)
        if np.ndim(radii) == 0:
            r_arr = np.full(n_c, float(radii), dtype=np.float64)
        else:
            r_arr = np.asarray(radii, dtype=np.float64)

        tangents = np.zeros_like(pts_c)
        for i in range(n_c):
            if closed_loop:
                t = pts_c[(i + 1) % n_c] - pts_c[(i - 1) % n_c]
            elif i == 0:
                t = pts_c[1] - pts_c[0]
            elif i == n_c - 1:
                t = pts_c[-1] - pts_c[-2]
            else:
                t = pts_c[i + 1] - pts_c[i - 1]
            norm = np.linalg.norm(t)
            tangents[i] = t / max(norm, 1e-9)

        # Parallel-transport (Bishop) normal frame
        ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n_vec = np.cross(tangents[0], ref)
        n_vec /= max(np.linalg.norm(n_vec), 1e-9)
        normals = [n_vec]
        for i in range(1, n_c):
            v = normals[-1] - np.dot(normals[-1], tangents[i]) * tangents[i]
            vn = np.linalg.norm(v)
            normals.append(v / vn if vn > 1e-9 else normals[-1])

        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        verts = []
        uvs = []
        for i in range(n_c):
            nv = normals[i]
            bv = np.cross(tangents[i], nv)
            r = r_arr[i]
            for j, a in enumerate(angles):
                verts.append(pts_c[i] + r * (math.cos(a) * nv + math.sin(a) * bv))
                uvs.append((j / float(segments), i / max(1.0, float(n_c - 1))))

        faces = []
        ring_pairs = n_c if closed_loop else n_c - 1
        for i in range(ring_pairs):
            i2 = (i + 1) % n_c
            for j in range(segments):
                j2 = (j + 1) % segments
                faces.append((i * segments + j, i2 * segments + j, i2 * segments + j2, i * segments + j2))

        if cap_ends and not closed_loop:
            c0_idx = len(verts)
            verts.append(pts_c[0])
            uvs.append((0.5, 0.0))
            c1_idx = len(verts)
            verts.append(pts_c[-1])
            uvs.append((0.5, 1.0))
            for j in range(segments):
                j2 = (j + 1) % segments
                faces.append((c0_idx, j2, j))
                faces.append((c1_idx, (n_c - 1) * segments + j, (n_c - 1) * segments + j2))

        return _write_mesh(
            self.stage,
            f"{self.root_path}/Visual/{name}",
            np.asarray(verts),
            faces,
            mat,
            uvs=uvs,
            uv_interp="vertex",
        )

    def add_beveled_box(
        self,
        name: str,
        center: Sequence[float],
        size: Sequence[float],
        mat: UsdShade.Material,
        *,
        bevel: float = 0.0025,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> UsdGeom.Mesh:
        """Crisp chamfered 3D box mesh (no razor-sharp CG edges) via exact convex hull of 24 inset corners."""
        hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5
        b = min(float(bevel), hx * 0.35, hy * 0.35, hz * 0.35)
        pts = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts.append((sx * (hx - b), sy * (hy - b), sz * hz))
                    pts.append((sx * (hx - b), sy * hy, sz * (hz - b)))
                    pts.append((sx * hx, sy * (hy - b), sz * (hz - b)))
        pts_arr = np.asarray(pts, dtype=np.float64)
        hull = ConvexHull(pts_arr)
        simplices = hull.simplices.copy()
        centroid = pts_arr.mean(axis=0)
        for k, f in enumerate(simplices):
            n = np.cross(pts_arr[f[1]] - pts_arr[f[0]], pts_arr[f[2]] - pts_arr[f[0]])
            if np.dot(n, pts_arr[f].mean(axis=0) - centroid) < 0.0:
                simplices[k] = f[::-1]
        return _write_mesh(
            self.stage,
            f"{self.root_path}/Visual/{name}",
            pts_arr,
            simplices.tolist(),
            mat,
            pos=center,
            euler_deg=euler_deg,
        )

    def add_extruded_polygon(
        self,
        name: str,
        xy_pts: Sequence[tuple[float, float]],
        z_lo: float,
        z_hi: float,
        mat: UsdShade.Material,
        *,
        bevel: float = 0.0010,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> UsdGeom.Mesh:
        """Extrude any CCW 2D polygon (even non-convex like an open-end wrench jaw!) with chamfered top/bottom lips."""
        poly = np.asarray(xy_pts, dtype=np.float64)
        n = len(poly)
        # Ensure CCW
        area = 0.5 * sum(poly[i, 0] * poly[(i + 1) % n, 1] - poly[(i + 1) % n, 0] * poly[i, 1] for i in range(n))
        if area < 0:
            poly = poly[::-1].copy()

        c_xy = poly.mean(axis=0)
        # Slightly inset inner ring for chamfer
        b = min(float(bevel), (z_hi - z_lo) * 0.3)
        scale_in = 0.96 if b > 0 else 1.0
        poly_in = c_xy + (poly - c_xy) * scale_in

        rings = [
            np.column_stack([poly_in, np.full(n, z_lo)]),
            np.column_stack([poly, np.full(n, z_lo + b)]),
            np.column_stack([poly, np.full(n, z_hi - b)]),
            np.column_stack([poly_in, np.full(n, z_hi)]),
        ]
        verts = np.vstack(rings)
        faces = []
        for r in range(3):
            for i in range(n):
                k = (i + 1) % n
                faces.append((r * n + i, r * n + k, (r + 1) * n + k, (r + 1) * n + i))
        # Ear-clipping triangulation for arbitrary simple (possibly non-convex) top & bottom caps
        def _triangulate(pts2d: np.ndarray) -> list[tuple[int, int, int]]:
            idxs = list(range(len(pts2d)))
            tris = []
            guard = 0
            while len(idxs) > 3 and guard < 2000:
                guard += 1
                clipped = False
                m = len(idxs)
                for ii in range(m):
                    a, b_i, c = idxs[(ii - 1) % m], idxs[ii], idxs[(ii + 1) % m]
                    pa, pb, pc = pts2d[a], pts2d[b_i], pts2d[c]
                    cross = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
                    if cross <= 1e-12:
                        continue
                    # Check no other vertex inside triangle (a, b_i, c)
                    inside = False
                    for d in idxs:
                        if d in (a, b_i, c):
                            continue
                        pd = pts2d[d]
                        c1 = (pb[0] - pa[0]) * (pd[1] - pa[1]) - (pb[1] - pa[1]) * (pd[0] - pa[0])
                        c2 = (pc[0] - pb[0]) * (pd[1] - pb[1]) - (pc[1] - pb[1]) * (pd[0] - pb[0])
                        c3 = (pa[0] - pc[0]) * (pd[1] - pc[1]) - (pa[1] - pc[1]) * (pd[0] - pc[0])
                        if c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12:
                            inside = True
                            break
                    if not inside:
                        tris.append((a, b_i, c))
                        idxs.pop(ii)
                        clipped = True
                        break
                if not clipped:
                    break
            if len(idxs) == 3:
                tris.append((idxs[0], idxs[1], idxs[2]))
            return tris

        cap_tris = _triangulate(poly_in)
        for a, b_i, c in cap_tris:
            faces.append((c, b_i, a))                      # bottom (-Z)
            faces.append((3 * n + a, 3 * n + b_i, 3 * n + c))  # top (+Z)

        return _write_mesh(
            self.stage,
            f"{self.root_path}/Visual/{name}",
            verts,
            faces,
            mat,
            pos=center,
            euler_deg=euler_deg,
        )

    def add_bezier_patch(
        self,
        name: str,
        ctrl_4x4: np.ndarray,
        mat: UsdShade.Material,
        *,
        nu: int = 12,
        nv: int = 12,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> UsdGeom.Mesh:
        """Bicubic Bezier surface patch (organic tulip petals, curving botanical leaves)."""
        c = np.asarray(ctrl_4x4, dtype=np.float64)
        us = np.linspace(0.0, 1.0, nu)
        vs = np.linspace(0.0, 1.0, nv)

        def bern(t: np.ndarray) -> np.ndarray:
            om = 1.0 - t
            return np.stack([om**3, 3.0 * t * om**2, 3.0 * t**2 * om, t**3], axis=-1)

        bu = bern(us)  # (nu, 4)
        bv = bern(vs)  # (nv, 4)
        pts = np.einsum("ui,vj,ijk->uvk", bu, bv, c).reshape(-1, 3)
        uvs = [(float(u), float(v)) for u in us for v in vs]
        faces = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                faces.append((i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1))
        return _write_mesh(
            self.stage,
            f"{self.root_path}/Visual/{name}",
            pts,
            faces,
            mat,
            uvs=uvs,
            uv_interp="vertex",
            double_sided=True,
            pos=center,
            euler_deg=euler_deg,
        )

    def add_vis_sphere(self, name: str, center: Sequence[float], radius: float, mat: UsdShade.Material):
        sp = UsdGeom.Sphere.Define(self.stage, f"{self.root_path}/Visual/{name}")
        sp.CreateRadiusAttr(float(radius))
        _apply_euler_xform(sp, center)
        UsdShade.MaterialBindingAPI.Apply(sp.GetPrim()).Bind(mat)
        return sp

    # ---------------- INVISIBLE PHYSICS COLLIDERS (clean convex primitives) ----------------
    def add_col_box(
        self,
        name: str,
        center: Sequence[float],
        size: Sequence[float],
        *,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    ):
        cube = UsdGeom.Cube.Define(self.stage, f"{self.root_path}/Collision/{name}")
        cube.CreateSizeAttr(1.0)
        _apply_euler_xform(cube, center, euler_deg)
        cube.AddScaleOp().Set(Gf.Vec3f(float(size[0]), float(size[1]), float(size[2])))
        cube.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        self._bind_phys(cube.GetPrim())
        return cube

    def add_col_cylinder(
        self,
        name: str,
        center: Sequence[float],
        radius: float,
        height: float,
        *,
        euler_deg: Sequence[float] = (0.0, 0.0, 0.0),
    ):
        cyl = UsdGeom.Cylinder.Define(self.stage, f"{self.root_path}/Collision/{name}")
        cyl.CreateRadiusAttr(float(radius))
        cyl.CreateHeightAttr(float(height))
        cyl.CreateAxisAttr("Z")
        _apply_euler_xform(cyl, center, euler_deg)
        cyl.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        self._bind_phys(cyl.GetPrim())
        return cyl

    def add_col_sphere(self, name: str, center: Sequence[float], radius: float):
        sph = UsdGeom.Sphere.Define(self.stage, f"{self.root_path}/Collision/{name}")
        sph.CreateRadiusAttr(float(radius))
        sph.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
        sph.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
        self._bind_phys(sph.GetPrim())
        return sph

    def add_col_capsule(self, name: str, p_a: Sequence[float], p_b: Sequence[float], radius: float):
        a = np.asarray(p_a, dtype=np.float64)
        b = np.asarray(p_b, dtype=np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return None
        cap = UsdGeom.Capsule.Define(self.stage, f"{self.root_path}/Collision/{name}")
        cap.CreateRadiusAttr(float(radius))
        cap.CreateHeightAttr(length)
        cap.CreateAxisAttr("Z")
        cap.AddTranslateOp().Set(Gf.Vec3d(*((a + b) * 0.5).tolist()))
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(d / length).tolist())).GetQuat()
        cap.AddOrientOp().Set(Gf.Quatf(q))
        cap.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        self._bind_phys(cap.GetPrim())
        return cap

    def add_col_hollow_wedges(
        self,
        prefix: str,
        z_center: float,
        r_bottom: float,
        r_top: float,
        height: float,
        *,
        wall: float = 0.004,
        segments: int = 16,
        closed_bottom: bool = True,
        bottom_thickness: float = 0.010,
    ):
        """Invisible 16-wedge hollow convex colliders matching lab_twin_geometry.vessel()."""
        h2 = height * 0.5
        if closed_bottom:
            self.add_col_cylinder(
                f"{prefix}_base",
                (0.0, 0.0, z_center - h2 + bottom_thickness * 0.5),
                r_bottom,
                bottom_thickness,
            )
        for i in range(segments):
            ang0 = 2.0 * math.pi * i / segments
            ang1 = 2.0 * math.pi * (i + 1) / segments
            pts = [
                (r * math.cos(a), r * math.sin(a), z_center + z)
                for z, r0 in ((-h2, r_bottom), (h2, r_top))
                for r in (max(0.002, r0 - wall), r0)
                for a in (ang0, ang1)
            ]
            faces = [
                (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3),
            ]
            m = UsdGeom.Mesh.Define(self.stage, f"{self.root_path}/Collision/{prefix}_w{i}")
            m.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
            m.CreateFaceVertexCountsAttr([4] * len(faces))
            m.CreateFaceVertexIndicesAttr([idx for f in faces for idx in f])
            m.CreateSubdivisionSchemeAttr("none")
            m.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(m.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
            self._bind_phys(m.GetPrim())

    def export(self, filename: str) -> str:
        ASSET_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = ASSET_OUT_DIR / (filename if filename.endswith(".usda") else f"{filename}.usda")
        self.stage.GetRootLayer().Export(str(out))
        return str(out)


# ---------------------------------------------------------------------------
# Exact Lab-Real2Sim Studio Workbench Backdrop (matching images/panel.mp4!)
# ---------------------------------------------------------------------------

def _install_felt_top_surface(stage: Usd.Stage, root: str) -> None:
    """Author cached 1024x1360 (0.93 mm) non-mipmapped 3D micro-relief wool-felt top sheet + native DLAA."""
    from pxr import Vt
    from scipy.ndimage import map_coordinates

    try:
        import carb.settings
        _cs = carb.settings.get_settings()
        # Override app.py's 50% DLSS Performance mode (execMode=0 -> 320x320) with 100% native-res DLAA!
        _cs.set("/rtx/post/dlss/execMode", 3)
        _cs.set("/rtx/post/aa/op", 4)
    except Exception:
        pass

    cache_npz = STUDIO_TEX_DIR / "lab_felt_v5_surface.npz"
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
        th, tw, _ = srgb.shape  # 2048 x 2048 covering 280 mm x 280 mm

        nx, ny = 1024, 1360
        xs = np.linspace(-0.145, 0.815, nx, dtype=np.float32)   # 0.96 m -> 0.938 mm spacing
        ys = np.linspace(-0.675, 0.675, ny, dtype=np.float32)   # 1.35 m -> 0.993 mm spacing
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        # Map physical meters to 280 mm toroidal wool-felt coordinates
        u_px = np.mod((gx + 0.145) / 0.280 * tw, tw)
        v_px = np.mod((gy + 0.675) / 0.280 * th, th)
        coords = np.array([v_px.ravel(), u_px.ravel()], dtype=np.float32)

        samp_srgb = np.stack(
            [map_coordinates(srgb[:, :, c], coords, order=1, mode="wrap").reshape(nx, ny) for c in range(3)],
            axis=-1,
        ).astype(np.float32)

        # Convert sRGB to linear RGB for UsdPreviewSurface diffuseColor
        lin_rgb = np.clip(((samp_srgb + 0.055) / 1.055) ** 2.4, 0.015, 0.75).astype(np.float32)

        # Subtle physical 3D needle-punched wool-felt tuft relief in [-0.30 mm, 0.00 mm] (never protrudes above z=0!)
        lum = samp_srgb.mean(axis=-1)
        lum_norm = (lum - float(lum.mean())) / max(float(lum.std()), 1e-6)
        gz = (-0.00015 + 0.00014 * np.clip(lum_norm * 0.65, -1.0, 1.0)).astype(np.float32)

        dx_step = float(xs[1] - xs[0])
        dy_step = float(ys[1] - ys[0])
        dz_dx = np.gradient(gz, dx_step, axis=0)
        dz_dy = np.gradient(gz, dy_step, axis=1)
        nvec = np.stack([-dz_dx * 1.35, -dz_dy * 1.35, np.ones_like(gz)], axis=-1)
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

    # Pure matte wool-felt material reading per-vertex displayColor directly (ZERO UsdUVTexture mipmap blur!)
    mat_path = f"{root}/MatFeltVertex"
    vmat = UsdShade.Material.Define(stage, mat_path)
    vsh = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
    vsh.CreateIdAttr("UsdPreviewSurface")
    vsh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    vsh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    vsh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.015, 0.015, 0.015))
    vsh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    pvr = UsdShade.Shader.Define(stage, f"{mat_path}/DisplayColorReader")
    pvr.CreateIdAttr("UsdPrimvarReader_float3")
    pvr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    vsh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(pvr.ConnectableAPI(), "result")
    vmat.CreateSurfaceOutput().ConnectToSource(vsh.ConnectableAPI(), "surface")

    fmesh = UsdGeom.Mesh.Define(stage, f"{root}/FeltTopSurface")
    fmesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    fmesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(counts))
    fmesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads))
    fmesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(nrms))
    fmesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    fmesh.CreateSubdivisionSchemeAttr("none")
    pv = UsdGeom.PrimvarsAPI(fmesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(cols))
    UsdShade.MaterialBindingAPI.Apply(fmesh.GetPrim()).Bind(vmat)


def install_lab_studio(
    stage: Usd.Stage, env_origin: Sequence[float] = (0.0, 0.0, 0.0), *,
    robot_mode: str = "franka_robotiq", dual_mounts: Sequence[Sequence[float]] | None = None,
):
    """Install matte-grey felt lab bench, aluminum extrusion rails, matte black curtains & studio lights."""
    tex = ensure_studio_textures()
    root = "/World/envs/env_0/LabStudio"
    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in env_origin]))

    # Hide default IsaacLab generic table visual (keep its physics collider active!)
    tbl_prim = stage.GetPrimAtPath("/World/envs/env_0/Table")
    if tbl_prim:
        UsdGeom.Imageable(tbl_prim).MakeInvisible()

    mat_felt = bind_pbr_material(
        stage, f"{root}/MatFelt", (0.22, 0.23, 0.24), roughness=0.94, preset="lab_bench", uv_scale=(1.5, 1.5)
    )
    mat_alu = bind_pbr_material(stage, f"{root}/MatAlu", (0.64, 0.67, 0.71), roughness=0.28, metallic=0.86)
    mat_dark_alu = bind_pbr_material(stage, f"{root}/MatDarkAlu", (0.14, 0.15, 0.17), roughness=0.38, metallic=0.68)
    mat_groove = bind_pbr_material(stage, f"{root}/MatGroove", (0.07, 0.08, 0.09), roughness=0.58, metallic=0.35)
    mat_plate = bind_pbr_material(stage, f"{root}/MatPlate", (0.52, 0.55, 0.59), roughness=0.40, metallic=0.42)
    mat_bolt = bind_pbr_material(stage, f"{root}/MatBolt", (0.32, 0.34, 0.38), roughness=0.24, metallic=0.92)
    mat_floor = bind_pbr_material(stage, f"{root}/MatFloor", (0.09, 0.095, 0.105), roughness=0.92)

    def _studio_box(name: str, c: tuple[float, float, float], s: tuple[float, float, float], m: UsdShade.Material, tiled_uv: bool = False):
        if tiled_uv:
            hx, hy, hz = s[0] * 0.5, s[1] * 0.5, s[2] * 0.5
            pts = np.array([
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
            ]) + np.array(c)
            faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
            uvs = []
            for f in faces:
                p = pts[list(f)]
                u = float(np.linalg.norm(p[1] - p[0]) / 0.42)
                v = float(np.linalg.norm(p[-1] - p[0]) / 0.42)
                uvs.extend([(0.0, 0.0), (u, 0.0), (u, v), (0.0, v)])
            _write_mesh(stage, f"{root}/{name}", pts, faces, m, uvs=uvs, uv_interp="faceVarying")
        else:
            cb = UsdGeom.Cube.Define(stage, f"{root}/{name}")
            cb.CreateSizeAttr(1.0)
            cb.AddTranslateOp().Set(Gf.Vec3d(*c))
            cb.AddScaleOp().Set(Gf.Vec3f(*s))
            UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(m)

    # Precision ESD matte lab workbench core (z in [-0.026, 0.0], x in [-0.145, 0.815], y in [-0.675, 0.675])
    _studio_box("FeltTop", (0.335, 0.0, -0.0133), (0.96, 1.35, 0.0254), mat_felt, tiled_uv=True)
    _install_felt_top_surface(stage, root)

    # Flush perimeter 40x40 mm brushed anodized aluminum T-slot frame rails (top at z = -0.0003 m -> visible in third-view, zero object interference)
    _studio_box("PerimeterFront", (0.835, 0.0, -0.0203), (0.040, 1.43, 0.040), mat_alu)
    _studio_box("PerimeterRear", (-0.165, 0.0, -0.0203), (0.040, 1.43, 0.040), mat_alu)
    _studio_box("PerimeterLeft", (0.335, -0.695, -0.0203), (0.96, 0.040, 0.040), mat_alu)
    _studio_box("PerimeterRight", (0.335, 0.695, -0.0203), (0.96, 0.040, 0.040), mat_alu)
    # Top T-slot recessed dark channels & corner die-cast gussets on the perimeter 4040 extrusion frame
    _studio_box("TopSlotFront", (0.835, 0.0, -0.0008), (0.008, 1.34, 0.0014), mat_groove)
    _studio_box("TopSlotRear", (-0.165, 0.0, -0.0008), (0.008, 1.34, 0.0014), mat_groove)
    _studio_box("TopSlotLeft", (0.335, -0.695, -0.0008), (0.94, 0.008, 0.0014), mat_groove)
    _studio_box("TopSlotRight", (0.335, 0.695, -0.0008), (0.94, 0.008, 0.0014), mat_groove)
    for cx_i, gx in enumerate((-0.165, 0.835)):
        for cy_i, gy in enumerate((-0.695, 0.695)):
            _studio_box(f"CornerCap_{cx_i}_{cy_i}", (gx, gy, -0.0201), (0.042, 0.042, 0.0404), mat_dark_alu)

    # Lower structural sub-frame & legs
    _studio_box("FrontRail", (0.835, 0.0, -0.062), (0.040, 1.43, 0.042), mat_alu)
    _studio_box("RearRail", (-0.165, 0.0, -0.062), (0.040, 1.43, 0.042), mat_alu)
    _studio_box("LeftRail", (0.335, -0.695, -0.062), (0.96, 0.040, 0.042), mat_alu)
    _studio_box("RightRail", (0.335, 0.695, -0.062), (0.96, 0.040, 0.042), mat_alu)
    for dy in (-0.010, 0.010):
        _studio_box(f"Groove_{int((dy+0.02)*1000)}", (0.8555, 0.0, -0.041 + dy), (0.0012, 1.36, 0.003), mat_groove)
    for lx in (-0.165, 0.835):
        for ly in (-0.695, 0.695):
            lbl = f"Leg_{lx}_{ly}".replace("-", "m").replace(".", "p")
            _studio_box(lbl, (lx, ly, -0.425), (0.040, 0.040, 0.72), mat_alu)

    # CNC-machined chamfered aluminum robot mounting plate + countersunk M8 socket bolts
    if robot_mode == "franka_robotiq":
        plate_xf = UsdGeom.Xform.Define(stage, f"{root}/RobotPlate")
        p_core = UsdGeom.Cube.Define(stage, f"{root}/RobotPlate/Core")
        p_core.CreateSizeAttr(1.0)
        p_core.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0020))
        p_core.AddScaleOp().Set(Gf.Vec3f(0.244, 0.344, 0.0040))
        UsdShade.MaterialBindingAPI.Apply(p_core.GetPrim()).Bind(mat_plate)
        p_rim = UsdGeom.Cube.Define(stage, f"{root}/RobotPlate/BevelBase")
        p_rim.CreateSizeAttr(1.0)
        p_rim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0008))
        p_rim.AddScaleOp().Set(Gf.Vec3f(0.252, 0.352, 0.0016))
        UsdShade.MaterialBindingAPI.Apply(p_rim.GetPrim()).Bind(mat_dark_alu)
        for bi, (bx, by) in enumerate([(-0.104, -0.150), (-0.104, 0.0), (-0.104, 0.150), (0.104, -0.150), (0.104, 0.0), (0.104, 0.150)]):
            cyl = UsdGeom.Cylinder.Define(stage, f"{root}/RobotPlate/Bolt_{bi}")
            cyl.CreateRadiusAttr(0.0055)
            cyl.CreateHeightAttr(0.0014)
            cyl.CreateAxisAttr("Z")
            cyl.AddTranslateOp().Set(Gf.Vec3d(bx, by, 0.0041))
            UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(mat_bolt)
    elif dual_mounts is not None:
        for side, (x, y, height) in zip(("Left", "Right"), dual_mounts, strict=True):
            _studio_box(f"AlohaPlate{side}", (x, y, height / 2), (0.18, 0.18, height), mat_plate)
    else:
        _studio_box("AlohaPlateLeft", (0.44, -0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)
        _studio_box("AlohaPlateRight", (0.44, 0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)

    # Dark matte studio floor
    _studio_box("RoomFloor", (0.34, 0.0, -0.791), (8.0, 8.0, 0.02), mat_floor)

    # Four matte dark-charcoal studio acoustic curtains (balanced luminance so black grippers keep crisp 3D edge contrast!)
    for cname, axis, const, lo, hi, col in (
        ("CurtainBack", 0, -0.24, -0.88, 0.88, (0.024, 0.026, 0.030)),
        ("CurtainFront", 0, 1.38, -0.88, 0.88, (0.024, 0.026, 0.030)),
        ("CurtainLeft", 1, -0.84, -0.24, 1.38, (0.026, 0.028, 0.032)),
        ("CurtainRight", 1, 0.84, -0.24, 1.38, (0.032, 0.034, 0.038)),
    ):
        mc = bind_pbr_material(stage, f"{root}/Mat{cname}", col, roughness=0.98)
        pts = []
        for z in (-0.76, 1.25):
            for a in np.linspace(lo, hi, 49):
                wave = 0.0035 * math.sin(18.0 * a) + 0.0012 * math.sin(47.0 * a)
                pts.append((const + wave, a, z) if axis == 0 else (a, const + wave, z))
        faces = [(i, i + 1, i + 50, i + 49) for i in range(48)]
        _write_mesh(stage, f"{root}/{cname}", np.asarray(pts), faces, mc, double_sided=True)

    # Balanced photography studio softbox lighting (crisp highlights on glass/ceramic/metal + soft shadows on felt)
    dome = stage.GetPrimAtPath("/World/Light")
    if dome:
        UsdLux.DomeLight(dome).GetIntensityAttr().Set(550.0)
        UsdLux.DomeLight(dome).GetColorAttr().Set(Gf.Vec3f(0.92, 0.94, 0.98))

    def _add_softbox(name: str, pos: tuple[float, float, float], target: tuple[float, float, float], size: tuple[float, float], intensity: float, color: tuple[float, float, float]):
        lp = f"{root}/Light_{name}"
        light = UsdLux.RectLight.Define(stage, lp)
        light.CreateWidthAttr(float(size[0]))
        light.CreateHeightAttr(float(size[1]))
        light.CreateIntensityAttr(float(intensity))
        light.CreateColorAttr(Gf.Vec3f(*color))
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        # Aim local -Z of RectLight from pos toward target (USD row-vector basis: v_world = v_local * M)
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

    target_c = (0.44, 0.0, 0.10)
    _add_softbox("OverheadKey", (0.52, -0.18, 1.22), target_c, (0.95, 0.75), 780.0, (1.0, 0.98, 0.95))
    _add_softbox("FrontFill", (1.55, 0.30, 0.98), target_c, (0.85, 0.65), 420.0, (0.94, 0.97, 1.0))
    _add_softbox("RimSpec", (0.12, 0.56, 1.12), target_c, (0.65, 0.22), 520.0, (1.0, 1.0, 1.0))

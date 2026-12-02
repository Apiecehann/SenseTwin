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
}


def ensure_studio_textures() -> dict[str, Path]:
    """Generate deterministic authored studio textures matching Lab-Real2Sim (panel.mp4)."""
    STUDIO_TEX_DIR.mkdir(parents=True, exist_ok=True)
    felt_path = STUDIO_TEX_DIR / "felt.png"
    if not felt_path.exists():
        rng = np.random.default_rng(5321)
        # Fine mottled neutral-grey matte lab bench felt (exact lab_twin_assets.py recipe)
        noise = rng.normal(0.0, 11.0, (512, 512))
        shade = np.clip(112.0 + noise, 65.0, 160.0)
        rgb = np.stack((shade * 0.99, shade, shade * 0.98), axis=-1).astype("uint8")
        Image.fromarray(rgb).save(felt_path)
    return {"felt": felt_path}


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
def install_lab_studio(stage: Usd.Stage, env_origin: Sequence[float] = (0.0, 0.0, 0.0), *, robot_mode: str = "franka_robotiq"):
    """Install matte-grey felt lab bench, aluminum extrusion rails, matte black curtains & studio lights."""
    tex = ensure_studio_textures()
    root = "/World/envs/env_0/LabStudio"
    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in env_origin]))

    # Hide default IsaacLab generic table visual (keep its physics collider active!)
    tbl_prim = stage.GetPrimAtPath("/World/envs/env_0/Table")
    if tbl_prim:
        UsdGeom.Imageable(tbl_prim).MakeInvisible()

    mat_felt = bind_pbr_material(stage, f"{root}/MatFelt", (0.18, 0.19, 0.19), roughness=0.92, texture_file=tex["felt"])
    mat_alu = bind_pbr_material(stage, f"{root}/MatAlu", (0.52, 0.55, 0.56), roughness=0.35, metallic=0.76)
    mat_groove = bind_pbr_material(stage, f"{root}/MatGroove", (0.12, 0.14, 0.15), roughness=0.55, metallic=0.4)
    mat_plate = bind_pbr_material(stage, f"{root}/MatPlate", (0.55, 0.57, 0.58), roughness=0.30, metallic=0.82)
    mat_floor = bind_pbr_material(stage, f"{root}/MatFloor", (0.10, 0.10, 0.10), roughness=0.95)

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
                u = float(np.linalg.norm(p[1] - p[0]) / 0.35)
                v = float(np.linalg.norm(p[-1] - p[0]) / 0.35)
                uvs.extend([(0.0, 0.0), (u, 0.0), (u, v), (0.0, v)])
            _write_mesh(stage, f"{root}/{name}", pts, faces, m, uvs=uvs, uv_interp="faceVarying")
        else:
            cb = UsdGeom.Cube.Define(stage, f"{root}/{name}")
            cb.CreateSizeAttr(1.0)
            cb.AddTranslateOp().Set(Gf.Vec3d(*c))
            cb.AddScaleOp().Set(Gf.Vec3f(*s))
            UsdShade.MaterialBindingAPI.Apply(cb.GetPrim()).Bind(m)

    # Wide 0.96 x 1.44 m speckled matte-grey felt bench (z in [-0.024, 0.0], x in [-0.14, 0.82], y in [-0.72, 0.72])
    _studio_box("FeltTop", (0.34, 0.0, -0.012), (0.96, 1.44, 0.024), mat_felt, tiled_uv=True)
    # Brushed extruded aluminum frame rails, grooves, and legs (exact lab_twin_assets.py aesthetic)
    _studio_box("FrontRail", (0.795, 0.0, -0.055), (0.04, 1.44, 0.06), mat_alu)
    _studio_box("RearRail", (-0.115, 0.0, -0.055), (0.04, 1.44, 0.06), mat_alu)
    _studio_box("LeftRail", (0.34, -0.695, -0.055), (0.87, 0.04, 0.06), mat_alu)
    _studio_box("RightRail", (0.34, 0.695, -0.055), (0.87, 0.04, 0.06), mat_alu)
    for dy in (-0.012, 0.012):
        _studio_box(f"Groove_{int((dy+0.02)*1000)}", (0.816, 0.0, -0.055 + dy), (0.001, 1.38, 0.002), mat_groove)
    for lx in (-0.115, 0.795):
        for ly in (-0.695, 0.695):
            lbl = f"Leg_{lx}_{ly}".replace("-", "m").replace(".", "p")
            _studio_box(lbl, (lx, ly, -0.405), (0.04, 0.04, 0.75), mat_alu)

    # Aluminum robot mounting plate(s)
    if robot_mode == "franka_robotiq":
        _studio_box("RobotPlate", (0.0, 0.0, 0.002), (0.24, 0.34, 0.004), mat_plate)
    else:
        _studio_box("AlohaPlateLeft", (0.44, -0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)
        _studio_box("AlohaPlateRight", (0.44, 0.38, 0.0015), (0.18, 0.18, 0.003), mat_plate)

    # Dark matte studio floor
    _studio_box("RoomFloor", (0.34, 0.0, -0.791), (8.0, 8.0, 0.02), mat_floor)

    # Three wavy matte charcoal-black studio curtains (Back, Left, Right — exact panel.mp4 studio look!)
    for cname, axis, const, lo, hi, col in (
        ("CurtainBack", 0, -0.22, -0.86, 0.86, (0.010, 0.011, 0.012)),
        ("CurtainLeft", 1, -0.82, -0.22, 1.10, (0.012, 0.013, 0.014)),
        ("CurtainRight", 1, 0.82, -0.22, 1.10, (0.020, 0.021, 0.022)),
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

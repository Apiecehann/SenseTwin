"""Matched visible/collision meshes and local PBR maps (tasks §18)."""

from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.stage_decor import _material
from sensetwin.sim.deps.stage_furniture import _cylinder


def material(stage, path, name):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0 if name.startswith("Metal") else 0.0)
    uv = UsdShade.Shader.Define(stage, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    for channel, target, output in (("Color", "diffuseColor", "rgb"),
                                    ("NormalGL", "normal", "rgb"),
                                    ("Roughness", "roughness", "r")):
        tex = UsdShade.Shader.Define(stage, path + "/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"../audio-materials/{name}_{channel}.png")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if channel == "Color" else "raw")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        if name.startswith("Metal") and channel == "Color":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.38, 0.40, 0.43, 0))
        if name.startswith("Metal") and channel == "Roughness":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.35, 0.35, 0.35, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.12, 0.12, 0.12, 0))
        if channel == "NormalGL":
            strength = 0.25 if name.startswith("Metal") else 0.6
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2*strength, 2*strength, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-strength, -strength, -1, 0))
        kind = Sdf.ValueTypeNames.Normal3f if target == "normal" else (
            Sdf.ValueTypeNames.Color3f if target == "diffuseColor" else Sdf.ValueTypeNames.Float)
        shader.CreateInput(target, kind).ConnectToSource(tex.ConnectableAPI(), output)
    if name.startswith("Metal"):
        tex = UsdShade.Shader.Define(stage, path + "/Metalness")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"../audio-materials/{name}_Metalness.png")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        shader.GetInput("metallic").ConnectToSource(tex.ConnectableAPI(), "r")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def new_stage(name):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/" + name).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    return stage, root


def write(stage, path):
    content = stage.GetRootLayer().ExportToString()
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8", newline="\n")
    return str(path)


def surface_mesh(stage, path, geometry, surface, smooth_cylinder=False):
    points, faces = geometry
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([tuple(p) for p in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    normals, uvs = [], []
    for face in faces:
        tri = points[face]
        normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
        normal /= np.linalg.norm(normal)
        if smooth_cylinder and abs(normal[2]) < 0.1:
            radial = tri.copy()
            radial[:, 2] = 0
            radial /= np.linalg.norm(radial, axis=1, keepdims=True)
            normals.extend(tuple(n) for n in radial)
        else:
            normals.extend([tuple(normal)] * 3)
        if smooth_cylinder and abs(normal[2]) < 0.9:
            angle = np.unwrap(np.arctan2(tri[:, 1], tri[:, 0]))
            uv = np.column_stack((angle * 0.025 / 0.15, tri[:, 2] / 0.15))
        else:
            axes = [i for i in range(3) if i != int(np.argmax(abs(normal)))]
            if surface.startswith("Wood") and axes == [0, 1]:
                axes = [1, 0]
            uv = tri[:, axes] / (0.3 if surface.startswith("Wood") else 0.15)
        uvs.extend(tuple(v) for v in uv)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("faceVarying")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(uvs)
    return mesh


def body_asset(name, geometry, props, surface, directory):
    mass, centre, inertia = props
    stage, root = new_stage(name)
    api = UsdPhysics.MassAPI.Apply(root)
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
    assert np.allclose(inertia, np.diag(np.diag(inertia)), atol=1e-10)
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(inertia)))
    mesh = surface_mesh(stage, f"/{name}/surface", geometry, surface, name == "AudioSpecimen")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material(stage, f"/{name}/Material", surface))
    return write(stage, directory / f"{name}.usda")


def build_assets(striker, board):
    directory = cache_root() / "models/audio-tap"
    directory.mkdir(parents=True, exist_ok=True)
    paths = [body_asset(name, mesh, props, surface, directory)
             for name, (mesh, props), surface in (
                 ("AudioSpecimen", striker, "Metal027"), ("AudioSupport", board, "Wood001"))]
    stage, root = new_stage("TapFixture")
    UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr(True)
    mat = material(stage, "/TapFixture/Material", "Metal027")
    graphite = _material(stage, "/TapFixture/Graphite", (0.055, 0.065, 0.075), 0.36, 0.75)
    from sensetwin.envs.audio_physical.tap_geometry import bevelled_box
    base = surface_mesh(stage, "/TapFixture/base",
                        bevelled_box((0.30, 0.23, 0.008), 0.0015), "Metal027")
    base.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.004))
    UsdShade.MaterialBindingAPI.Apply(base.GetPrim()).Bind(graphite)
    UsdPhysics.CollisionAPI.Apply(base.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(base.GetPrim()).CreateApproximationAttr("convexHull")
    for i, x in enumerate((-0.085, 0.085)):
        rail = _cylinder(stage, f"/TapFixture/rail_{i}", 0.008, 0.18)
        rail.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0.016))
        rail.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 0))
        UsdPhysics.CollisionAPI.Apply(rail.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(rail.GetPrim()).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(rail.GetPrim()).Bind(mat)
    for i, (x, y) in enumerate(((-0.132, -0.095), (-0.132, 0.095), (0.132, -0.095), (0.132, 0.095))):
        head = _cylinder(stage, f"/TapFixture/fastener_{i}", 0.005, 0.003, segments=32)
        head.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0095))
        UsdShade.MaterialBindingAPI.Apply(head.GetPrim()).Bind(mat)
        socket = _cylinder(stage, f"/TapFixture/socket_{i}", 0.0024, 0.0002, segments=6)
        socket.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0111))
        UsdShade.MaterialBindingAPI.Apply(socket.GetPrim()).Bind(graphite)
    paths.append(write(stage, directory / "TapFixture.usda"))
    return paths


def require_maps():
    directory = cache_root() / "models/audio-materials"
    required = [directory / f"{m}_{c}.png" for m in ("Metal027", "Wood001")
                for c in ("Color", "NormalGL", "Roughness")]
    required.append(directory / "Metal027_Metalness.png")
    if any(not p.is_file() for p in required):
        raise FileNotFoundError("Tap surface maps missing: run tools/import_audio_materials.py --help")

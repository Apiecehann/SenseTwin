"""USD mesh authoring for the lab marker and glasses. Geometry inputs are in millimetres."""

from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

HERE = Path(__file__).resolve().parent


def make_stage(name):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/" + name)
    stage.SetDefaultPrim(root.GetPrim())
    return stage, str(root.GetPath())


def rigid(stage, path, grams=None, static=False):
    link = UsdGeom.Xform.Define(stage, path)
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim()).CreateKinematicEnabledAttr(static)
    if grams is not None:
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(grams / 1000)
    return link


def material(stage, name, rgb, rough, metal=0, texture=None, normal=None):
    path = str(stage.GetDefaultPrim().GetPath()) + "/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/Surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    diffuse = surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(Gf.Vec3f(*rgb))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if texture:
        st = UsdShade.Shader.Define(stage, path + "/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for slot, filename in (("color", texture), ("normal", normal)):
            if filename is None:
                continue
            tex = UsdShade.Shader.Define(stage, path + "/" + slot)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + filename))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
                "sRGB" if slot == "color" else "raw"
            )
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            for axis in ("S", "T"):
                tex.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            if slot == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1, -1, -1, 0))
                dest = surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f)
            else:
                dest = diffuse
            dest.ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    return mat


def mesh(stage, path, pts, faces, mat=None, uv=None):
    pts = np.asarray(pts, dtype=float)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((pts * 0.001).astype("f")))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if mat:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    if uv is not None:
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype="f"))
        )
    return m


def hull(stage, path, pts, mat=None, collision=False):
    pts = np.asarray(pts, dtype=float)
    h = ConvexHull(pts)
    faces = h.simplices.copy()
    normal = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])
    flip = (normal * h.equations[:, :3]).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    m = mesh(stage, path, pts, faces, mat)
    if collision:
        m.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    return m


def loft(stage, path, loops, mat, uv=None, ends=False):
    n = len(loops[0])
    faces = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(len(loops) - 1)
        for i in range(n)
    ]
    if ends:
        faces.extend([tuple(reversed(range(n))), tuple(range((len(loops) - 1) * n, len(loops) * n))])
    return mesh(stage, path, np.vstack(loops), faces, mat, uv)


def box_points(center, size):
    return np.array(center) + 0.5 * np.array(size) * np.array(
        [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    )


def save(stage, basename):
    stage.GetRootLayer().Export(str(HERE / (basename + ".usdc")))

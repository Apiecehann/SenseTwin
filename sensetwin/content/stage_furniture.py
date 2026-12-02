"""Wood UVs on visual furniture, after physics construction (docs/02-tasks §14.5)."""

import math

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade


def _cylinder(stage, path, radius, height, segments=64):
    points = []
    for z in (-height / 2, height / 2):
        points.extend(
            (
                radius * math.cos(i * 2 * math.pi / segments),
                radius * math.sin(i * 2 * math.pi / segments),
                z,
            )
            for i in range(segments)
        )
    points.extend(((0, 0, -height / 2), (0, 0, height / 2)))
    faces, uv, normals = [], [], []
    circumference = 2 * math.pi * radius
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, j + segments, i + segments))
        uv.extend(
            (
                (i / segments * circumference / 0.4, 0),
                ((i + 1) / segments * circumference / 0.4, 0),
                ((i + 1) / segments * circumference / 0.4, height / 0.4),
                (i / segments * circumference / 0.4, height / 0.4),
            )
        )
        normals.extend(
            (
                math.cos(k * 2 * math.pi / segments),
                math.sin(k * 2 * math.pi / segments),
                0,
            )
            for k in (i, j, j, i)
        )
    for top in (False, True):
        start, centre = (segments, 2 * segments + 1) if top else (0, 2 * segments)
        for i in range(segments):
            j = (i + 1) % segments
            face = (
                (centre, start + i, start + j)
                if top
                else (centre, start + j, start + i)
            )
            faces.append(face)
            uv.extend(
                (0.5 + points[k][0] / 0.4, 0.5 + points[k][1] / 0.4) for k in face
            )
            normals.extend([(0, 0, 1 if top else -1)] * 3)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("faceVarying")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv)
    return mesh


def furniture_wood(stage, env_root, material, box_builder):
    """Replace only visible primitive surfaces; keep physics and metal parts."""
    slab = stage.GetPrimAtPath(env_root + "/TableTop/slab")
    if not slab:
        return
    size = float(UsdGeom.Cube(slab).GetSizeAttr().Get())
    visual = box_builder(
        stage, env_root + "/TableTop/WoodSurface", (0, 0, 0), (size,) * 3, material
    )
    visual.ClearXformOpOrder()
    visual.AddTransformOp().Set(UsdGeom.Xformable(slab).GetLocalTransformation())
    UsdGeom.Imageable(slab).MakeInvisible()
    for index in range(4):
        root = env_root + f"/Leg_{index}/factory_nut_loose"
        if not stage.GetPrimAtPath(root):
            # Thread-cycle scenes reuse one furniture leg; assembly scenes
            # carry all four. Texture the furniture that is actually present.
            continue
        prim = stage.GetPrimAtPath(root + "/shaft")
        source = UsdGeom.Cylinder(prim)
        if not source or source.GetAxisAttr().Get() != "Z":
            raise ValueError(f"expected the source furniture's Z-axis shaft: {root}")
        mesh = _cylinder(
            stage,
            root + "/WoodSurface",
            float(source.GetRadiusAttr().Get()),
            float(source.GetHeightAttr().Get()),
        )
        mesh.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        UsdGeom.Imageable(prim).MakeInvisible()
        hole = UsdGeom.Mesh(stage.GetPrimAtPath(root + "/shaft_hole"))
        if hole:
            vertices = np.asarray(hole.GetPointsAttr().Get())
            uv = np.column_stack(
                (
                    np.arctan2(vertices[:, 1], vertices[:, 0]) / (2 * math.pi),
                    vertices[:, 2] / 0.4,
                )
            )
            UsdGeom.PrimvarsAPI(hole).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set([Gf.Vec2f(float(p[0]), float(p[1])) for p in uv])
            UsdShade.MaterialBindingAPI.Apply(hole.GetPrim()).Bind(material)

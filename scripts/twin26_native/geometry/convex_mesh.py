"""Millimetre mesh helpers imported by the pitcher geometry module."""

import numpy as np
from scipy.spatial import ConvexHull
from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt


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

"""Furniture appearance preserves source transforms and colliders (docs/02-tasks §14.5)."""

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from deps.stage_furniture import furniture_wood


@pytest.mark.parametrize('leg_count',(1,4))
def test_furniture_uv_surfaces_keep_geometry_and_add_no_physics(leg_count):
    stage = Usd.Stage.CreateInMemory()
    root = "/World/envs/env_0"
    slab = UsdGeom.Cube.Define(stage, root + "/TableTop/slab")
    slab.CreateSizeAttr(1)
    slab.AddScaleOp().Set(Gf.Vec3f(0.55, 0.55, 0.05))
    UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
    for i in range(leg_count):
        parent = root + f"/Leg_{i}/factory_nut_loose"
        shaft = UsdGeom.Cylinder.Define(stage, parent + "/shaft")
        shaft.CreateRadiusAttr(0.02)
        shaft.CreateHeightAttr(0.25)
        shaft.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.165))
        UsdPhysics.CollisionAPI.Apply(shaft.GetPrim())
        hole = UsdGeom.Mesh.Define(stage, parent + "/shaft_hole")
        hole.CreatePointsAttr([(0.02, 0, -0.01), (0, 0.02, 0.04), (-0.02, 0, 0.04)])
        hole.CreateFaceVertexCountsAttr([3])
        hole.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdPhysics.CollisionAPI.Apply(hole.GetPrim())
    before = {
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
    }
    material = UsdShade.Material.Define(stage, "/Wood")
    from deps.stage_decor import _box

    furniture_wood(stage, root, material, _box)
    after = {
        str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
    }
    assert before == after
    cache = UsdGeom.XformCache()
    for parent, original in [(root + "/TableTop", "slab")] + [
        (root + f"/Leg_{i}/factory_nut_loose", "shaft") for i in range(leg_count)
    ]:
        source = stage.GetPrimAtPath(parent + "/" + original)
        visual = stage.GetPrimAtPath(parent + "/WoodSurface")
        assert cache.GetLocalToWorldTransform(source) == cache.GetLocalToWorldTransform(
            visual
        )
        assert UsdGeom.Imageable(source).ComputeVisibility() == "invisible"
        assert UsdGeom.Imageable(visual).ComputeVisibility() == "inherited"
        uv = UsdGeom.PrimvarsAPI(visual).GetPrimvar("st").Get()
        assert len(uv) and np.ptp(np.asarray(uv)[:, 0]) > 0.1
        assert (
            UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()[0].GetPath()
            == material.GetPath()
        )
    shaft_mesh = UsdGeom.Mesh(
        stage.GetPrimAtPath(root + "/Leg_0/factory_nut_loose/WoodSurface")
    )
    points = np.asarray(shaft_mesh.GetPointsAttr().Get())
    np.testing.assert_allclose(points.min(0), [-0.02, -0.02, -0.125], atol=1e-8)
    np.testing.assert_allclose(points.max(0), [0.02, 0.02, 0.125], atol=1e-8)

    hole = stage.GetPrimAtPath(root + "/Leg_0/factory_nut_loose/shaft_hole")
    uv = np.asarray(UsdGeom.PrimvarsAPI(hole).GetPrimvar("st").Get())
    np.testing.assert_allclose(uv, [[0, -0.025], [0.25, 0.1], [0.5, 0.1]], atol=1e-8)
    assert (
        UsdShade.MaterialBindingAPI(hole).ComputeBoundMaterial()[0].GetPath()
        == material.GetPath()
    )

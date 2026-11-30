"""An insertion path must remain empty in the actual USD colliders (docs/02-tasks §52)."""
import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics
from deps import charger_assets


def test_each_outlet_is_an_open_collision_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(charger_assets, 'cache_root', lambda: tmp_path)
    stage = Usd.Stage.Open(charger_assets.build_charger('power_strip'))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'], False, True)
    bounds = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            box = cache.ComputeWorldBound(prim).ComputeAlignedBox()
            bounds.append((np.array(box.GetMin()), np.array(box.GetMax())))

    def solid(point):
        return any(np.all(point > low) and np.all(point < high) for low, high in bounds)

    assert bounds
    for outlet_y in [-.075, 0., .075]:
        for pin_x in [-.012, .012]:
            # Sample the full rectangular prong, including its edges, through
            # the insertion depth. A visual hole over a solid slab fails here.
            for dx in [-.002, 0., .002]:
                for dy in [-.0035, 0., .0035]:
                    for z in [.010, .020, .031]:
                        assert not solid(np.array([pin_x+dx, outlet_y+dy, z]))
            assert solid(np.array([pin_x, outlet_y, .004]))
            assert solid(np.array([pin_x, outlet_y+.010, .020]))
            # 0.4 mm clearance on each side, checked against actual solids.
            for sign in (-1,1):
                assert not solid(np.array([pin_x+sign*.0023,outlet_y,.020]))
                assert solid(np.array([pin_x+sign*.0025,outlet_y,.020]))
                assert not solid(np.array([pin_x,outlet_y+sign*.0038,.020]))
                assert solid(np.array([pin_x,outlet_y+sign*.0040,.020]))
        assert solid(np.array([0., outlet_y, .031]))


def test_visible_outlets_do_not_cover_the_insertion_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(charger_assets, 'cache_root', lambda: tmp_path)
    stage = Usd.Stage.Open(charger_assets.build_charger('power_strip'))
    triangles = []
    xforms = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        surface = UsdGeom.Mesh(prim)
        points = np.asarray(surface.GetPointsAttr().Get(), dtype=float)
        matrix = np.asarray(xforms.GetLocalToWorldTransform(prim))
        points = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
        indices = np.asarray(surface.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        triangles.append(points[indices])
    triangles = np.concatenate(triangles)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    u, v = b-a, c-a
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    mask = abs(det) > 1e-14
    a,u,v,det = a[mask],u[mask],v[mask],det[mask]
    for y in [-.075, 0., .075]:
        for x in [-.012, .012]:
            for dx in [-.0018, 0., .0018]:
                for dy in [-.003, 0., .003]:
                    d = np.array([x+dx, y+dy])-a[:, :2]
                    s = (d[:, 0]*v[:, 1]-d[:, 1]*v[:, 0])/det
                    t = (u[:, 0]*d[:, 1]-u[:, 1]*d[:, 0])/det
                    z = a[:, 2]+s*u[:, 2]+t*v[:, 2]
                    hit = (s >= -1e-8)&(t >= -1e-8)&(s+t <= 1+1e-8)&(z > .009)&(z < .0321)
                    assert not hit.any(), (x+dx,y+dy,z[hit])

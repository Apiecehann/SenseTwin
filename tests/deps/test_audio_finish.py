"""Visual finishes retain the physical model and replay geometry (tasks §22)."""

from pathlib import Path
import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from deps.stage_audio import decorate_stage, materials
from deps.stage_audio_geometry import box_surface, vessel_shell
from deps.audio_surface_finish import surface_normals

ROOT = '/World/envs/env_0'


def physics(stage):
    return {str(p.GetPath()): {a.GetName(): str(a.Get()) for a in p.GetAttributes()
                             if a.GetName().startswith(('physics:', 'drive:'))}
            for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
            or p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)}


def test_scaled_box_has_world_sized_chamfers_and_inherits_body_motion():
    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, ROOT + '/AudioSpecimen')
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    box = UsdGeom.Cube.Define(stage, str(body.GetPath()) + '/shape')
    box.CreateSizeAttr(1)
    box.AddScaleOp().Set(Gf.Vec3f(.06, .04, .02))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    before = physics(stage)
    mat = materials(stage, ROOT + '/Materials')['Metal027']
    finish = box_surface(box.GetPrim(), mat, 'Metal027')
    assert physics(stage) == before
    assert finish.GetPrim().GetParent() == body.GetPrim()
    points = np.array(finish.GetPointsAttr().Get())
    transform = UsdGeom.Xformable(finish).GetLocalTransformation()
    actual = np.array([transform.Transform(Gf.Vec3d(*map(float, p))) for p in points])
    np.testing.assert_allclose(np.ptp(actual, axis=0), (.06, .04, .02), atol=1e-8)
    assert box.GetVisibilityAttr().Get() == 'invisible'
    assert not finish.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    body.AddTranslateOp().Set(Gf.Vec3d(.4, -.2, .1))
    world = UsdGeom.XformCache().GetLocalToWorldTransform(finish.GetPrim())
    np.testing.assert_allclose(world.Transform(Gf.Vec3d()), (.4, -.2, .1))


@pytest.mark.parametrize('asset,width', [('cup', .028), ('basin', .093)])
def test_vessel_has_open_mouth_and_preserves_all_original_colliders(asset, width):
    stage = Usd.Stage.CreateInMemory()
    root = ROOT + '/AudioSpecimen'
    body = UsdGeom.Xform.Define(stage, root)
    path = Path(__file__).resolve().parents[2] / f'assets/wrappers/audio_{asset}.usda'
    body.GetPrim().GetReferences().AddReference(str(path))
    before = physics(stage)
    mats = materials(stage, ROOT + '/Materials')
    vessel_shell(stage, root, width, mats['Enamel'], mats['Steel'])
    assert physics(stage) == before
    mesh = UsdGeom.Mesh.Get(stage, root + '/VesselFinish')
    points = np.array(mesh.GetPointsAttr().Get())
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    centers = points[faces].mean(axis=1)
    mouth = (abs(centers[:, 0]) < width-.0031) & (abs(centers[:, 1]) < width-.0031)
    assert np.all(centers[mouth, 2] < -.036)
    assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)


def test_mechanism_decoration_keeps_joint_limits_and_mass():
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, ROOT + '/Hinge')
    path = Path(__file__).resolve().parents[2] / 'assets/wrappers/audio_hinge.usda'
    root.GetPrim().GetReferences().AddReference(str(path))
    before = physics(stage)
    decorate_stage(stage, ROOT, 'hinge')
    assert physics(stage) == before
    assert stage.GetPrimAtPath(ROOT + '/Hinge/panel/door_finish')


def test_particle_normals_follow_deformation_without_changing_vertices():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    original = points.copy()
    triangles = np.array([[0, 1, 2]])
    np.testing.assert_allclose(surface_normals(points, triangles), [[0, 0, 1]] * 3)
    points[2, 2] = 1
    normals = surface_normals(points, triangles)
    np.testing.assert_allclose(normals, [[0, -2**-.5, 2**-.5]] * 3, atol=1e-7)
    np.testing.assert_array_equal(triangles, [[0, 1, 2]])
    assert original[2, 2] == 0 and points[2, 2] == 1


def test_hidden_collision_proxy_does_not_become_a_visible_finish():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, ROOT + '/Leg_0')
    hidden = UsdGeom.Cube.Define(stage, ROOT + '/Leg_0/Collision')
    hidden.CreateSizeAttr(.02)
    UsdPhysics.CollisionAPI.Apply(hidden.GetPrim())
    hidden.MakeInvisible()
    before = physics(stage)
    decorate_stage(stage, ROOT, 'screw')
    assert not stage.GetPrimAtPath(ROOT + '/Leg_0/Collision_finish')
    assert hidden.GetVisibilityAttr().Get() == 'invisible'
    assert physics(stage) == before


@pytest.mark.parametrize('interaction', ['shake', 'granular_pour'])
def test_clear_granular_vessels_preserve_beads_colliders_and_body_transforms(interaction):
    stage = Usd.Stage.CreateInMemory()
    for name, asset in [('AudioSpecimen', 'cup'), ('AudioSupport', 'basin')]:
        body = UsdGeom.Xform.Define(stage, ROOT + '/' + name)
        path = Path(__file__).resolve().parents[2] / f'assets/wrappers/audio_{asset}.usda'
        body.GetPrim().GetReferences().AddReference(str(path))
    bead_body = UsdGeom.Xform.Define(stage, ROOT + '/AudioBead_0')
    UsdPhysics.RigidBodyAPI.Apply(bead_body.GetPrim())
    bead = UsdGeom.Sphere.Define(stage, ROOT + '/AudioBead_0/sphere')
    bead.CreateRadiusAttr(.006)
    UsdPhysics.CollisionAPI.Apply(bead.GetPrim())
    before = physics(stage)
    decorate_stage(stage, ROOT, interaction)
    assert physics(stage) == before
    for name in ('AudioSpecimen', 'AudioSupport'):
        mesh = stage.GetPrimAtPath(ROOT + '/' + name + '/VesselFinish')
        mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        source = mat.GetSurfaceOutput('mdl').GetConnectedSource()[0]
        shader = UsdShade.Shader(source.GetPrim())
        assert shader.GetSourceAssetSubIdentifier('mdl') == 'OmniGlass'
        assert shader.GetInput('thin_walled').Get() is False
        assert shader.GetInput('glass_ior').Get() > 1
        assert mesh.GetParent().GetName() == name
    bead_mat, _ = UsdShade.MaterialBindingAPI(bead).ComputeBoundMaterial()
    assert bead_mat.GetPrim().GetName() == 'Amber'
    assert not bead_mat.GetSurfaceOutput('mdl')
    assert bead.GetRadiusAttr().Get() == .006

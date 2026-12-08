import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.evidence_geometry import (
    apply_scene_geometry,
    scene_bodies,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    compile_two_body_impact_plan,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material
from sensetwin.sensors.audio.pbr_engine.usd_geometry import read_asset


_SURFACE_USDA = '''#usda 1.0
(metersPerUnit = 0.01)
def Xform "Root" {
    float physics:mass = 0.4
    bool physics:kinematicEnabled = true
    float3 physics:diagonalInertia = (3, 4, 5)
    def Mesh "floor" {
        point3f[] points = [(-1,-2,-0.25), (1,2,0.25)]
    }
    def Material "Metal027" {}
    matrix4d xformOp:transform = ((2,0,0,0),
        (0,1,0,0), (0,0,1,0), (1,2,3,1))
    uniform token[] xformOpOrder = ["xformOp:transform"]
}'''


def _authored_surface(tmp_path):
    """One authored surface in centimetre units, stretched in x."""
    path = tmp_path / "surface.usda"
    path.write_text(_SURFACE_USDA)
    return path


def _support_bodies(tmp_path):
    """The support body spawned from that surface at scale (2, 1, 1)."""
    surface = str(_authored_surface(tmp_path))
    scene = {
        "specimen": {"spawn": {"size": [.1, .2, .3], "material": "hardwood"}},
        "support": {"spawn": {"usd_path": surface, "scale": [2, 1, 1]}},
    }
    return scene_bodies(scene, tmp_path)


def test_read_asset_maps_authored_surface_to_si_geometry(tmp_path):
    data = read_asset(_authored_surface(tmp_path))
    np.testing.assert_allclose(data["dims_m"], (.04, .04, .005))
    np.testing.assert_allclose(
        data["inertia_kg_m2"], np.array([3, 4, 5]) * 1e-4)
    assert data["floor_dims_m"] == data["dims_m"]


@pytest.mark.parametrize(
    "mu,kd", [(.35, 320), (.56, 576)], ids=["mu-0.35", "mu-0.56"])
def test_scene_geometry_projects_authored_support(tmp_path, mu, kd):
    obs = CausalSceneObservation("planar_guided_slide", 0, 0, 0)
    entries = {"*/AudioSupport/*": {"mu": mu, "kd": kd}}
    apply_scene_geometry(obs, _support_bodies(tmp_path), entries, {})
    assert obs.contact_mu == mu and obs.contact_kd == kd
    assert obs.secondary_is_static and obs.target_mass_kg == .4
    assert obs.secondary_material == "steel"
    np.testing.assert_allclose(obs.secondary_dims_m, (.08, .04, .005))


def test_impact_plan_without_events_has_no_contacts():
    mat = resolve_si_material("hardwood")
    face = BodyGeometrySpec(
        mat.name, "flat_plate", .4, (.2, .1, .02), is_static=True)
    plan = compile_two_body_impact_plan(
        mat, mat, face, face, [], resolved_geometry=True)
    assert not plan.contacts

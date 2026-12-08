"""Materials, USD parsing, evidence geometry, sim bridge and release hints."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg
from sensetwin.sensors.audio.pbr_engine import sim_bridge as sb
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.si_materials import SI_MATERIALS, _ALIASES, SIMaterialPrior, resolve_si_material
from sensetwin.sensors.audio.pbr_engine.usd_geometry import read_asset
from sensetwin.sensors.audio.pbr_engine import release_materials


def test_every_registered_material_survives_the_evidence_resolver():
    """Every canonical SI material and alias resolves identically through evidence_geometry.material_name."""
    for key in list(SI_MATERIALS) + list(_ALIASES):
        expected = resolve_si_material(key).name
        got = eg.material_name(key)
        assert got == expected, f"{key!r}: expected {expected!r}, got {got!r}"


def test_evidence_resolver_only_resolves_unambiguous_descriptive_names():
    assert eg.material_name("Metal027") == "steel"
    assert eg.material_name("Wood001") == "wood_medium"
    assert eg.material_name("Stainless Steel") == "stainless_steel"
    assert eg.material_name("Oak and Brass") is None


def test_unknown_spawn_material_does_not_suppress_semantic_tag(tmp_path):
    scene = {
        "specimen": {
            "spawn": {
                "size": [0.05, 0.05, 0.02],
                "material": "custom_unknown_mat_xyz",
                "semantic_tags": "hardwood",
            }
        }
    }
    bodies = eg.scene_bodies(scene, tmp_path)
    assert bodies["specimen"]["material"] == "hardwood"


def test_dual_panel_seam_preserves_both_interfaces(tmp_path):
    usda = tmp_path / "AudioSupport.usda"
    usda.write_text(
        '''#usda 1.0
(
    metersPerUnit = 1
)
def Xform "AudioSupport" {
    float physics:mass = 5
    def Mesh "WoodPlate" {
        rel material:binding = </AudioSupport/Wood001>
        point3f[] points = [(0,0,0), (0.2,0.1,0.02)]
    }
    def Mesh "MetalPlate" {
        rel material:binding = </AudioSupport/Metal027>
        point3f[] points = [(0.2,0,0), (0.4,0.1,0.02)]
    }
}
''',
        encoding="utf-8",
    )
    scene = {
        "specimen": {"spawn": {"size": [0.05, 0.05, 0.02], "material": "hardwood"}},
        "support": {"prim_path": "/World/AudioSupport", "spawn": {"usd_path": str(usda)}},
    }
    entries = {
        "*/AudioSupport/MetalPlate": {"kd": 320.0, "mu": 0.65, "priority": 3},
        "*/AudioSupport/WoodPlate": {"kd": 320.0, "mu": 0.35, "priority": 3},
    }
    obs = CausalSceneObservation("planar_guided_slide", 1.0, SR, 1, slide_submode="seam_cross")
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), entries, {})
    assert obs.seam_panel_materials == ("wood_medium", "steel")
    assert obs.seam_panel_mu == pytest.approx((0.35, 0.65))
    assert obs.seam_panel_kd == (320.0, 320.0)
    assert obs.contact_kd == 320.0
    assert obs.contact_mu == pytest.approx(0.35)


def test_contact_selectors_match_the_terminal_prim():
    bodies = {
        "specimen": {"prim": "FracturePlaten"},
        "support": {"prim": "AudioSupport"},
    }
    assert eg.contact_parameters({"*/AudioSupport": {"mu": 0.42, "kd": 120.0}}, ("specimen", "support"), bodies) == {
        "contact_mu": 0.42,
        "contact_kd": 120.0,
    }
    assert eg.contact_parameters({"*/Audio*": {"mu": 0.45}}, ("specimen", "support"), bodies) == {"contact_mu": 0.45}


def test_contact_selectors_ignore_unrelated_intermediate_hierarchy():
    bodies = {
        "specimen": {"prim": "FracturePlaten"},
        "support": {"prim": "AudioSupport"},
    }
    # Unrelated intermediate hierarchy must not match.
    assert eg.contact_parameters({"*/Else/AudioSupport/foot": {"mu": 0.9}}, ("specimen", "support"), bodies) == {}


def test_body_wide_selector_beats_a_higher_priority_child_handle():
    bodies = {
        "specimen": {"prim": "FracturePlaten"},
        "support": {"prim": "AudioSupport"},
    }
    # Body-wide selector beats higher-priority child handle selector.
    entries = {
        "*/Fracture*": {"mu": 0.4, "priority": 2},
        "*/FracturePlaten/handle": {"mu": 0.9, "kd": 1000.0, "priority": 3},
    }
    got = eg.contact_parameters(entries, ("specimen", None), bodies)
    assert got["contact_mu"] == pytest.approx(0.4)


def test_rigid_fields_prefer_selector_contact_kd_over_the_top_level_value():
    spec = {
        "specimen": {"material": "steel", "mass_kg": 0.1, "role": "sphere", "characteristic_radius_m": 0.01},
        "support": {"material": "porcelain", "mass_kg": None, "role": "porcelain_plate", "characteristic_radius_m": 0.1},
    }
    proto = {"contact_materials": {"*/Plate/*": {"kd": 320.0}}, "contact_kd": 10.0}
    fields = eg.rigid_fields(spec, "A", proto)
    assert fields["contact_kd"] == pytest.approx(320.0)


def test_rigid_fields_fall_back_to_the_top_level_contact_kd():
    spec = {
        "specimen": {"material": "steel", "mass_kg": 0.1, "role": "sphere", "characteristic_radius_m": 0.01},
        "support": {"material": "porcelain", "mass_kg": None, "role": "porcelain_plate", "characteristic_radius_m": 0.1},
    }
    fields_fb = eg.rigid_fields(spec, "A", {"contact_materials": {}, "contact_kd": 10.0})
    assert fields_fb["contact_kd"] == pytest.approx(10.0)


def test_release_hints_name_only_the_target_when_there_is_no_source():
    h1 = release_materials.material_hints("A tool hits a steel block")
    assert h1.get("target") == "steel" and "source" not in h1


def test_release_hints_distinguish_source_from_target_material():
    h2 = release_materials.material_hints("an oak block hits a stainless steel target")
    assert h2["source"] == "hardwood" and h2["target"] == "stainless_steel"


def test_release_hints_report_a_liquid_without_a_source():
    h3 = release_materials.material_hints("A water cup strikes a ceramic target")
    assert h3.get("liquid") == "water_coffee"
    assert h3.get("target") == "ceramic"
    assert "source" not in h3


def test_tight_plug_resolves_the_socket_rather_than_the_fixture():
    bodies = {
        "plug": {"prim": "TightPlug"},
        "mechanism": {"prim": "TightSocket"},
        "fixture": {"prim": "MechanismFixture"},
    }
    assert eg.contact_pair_names(bodies) == ("plug", "mechanism")
    entries = {
        "*/TightPlug/*": {"mu": 0.8, "priority": 2},
        "*/TightPlug/cap": {"mu": 0.9, "kd": 1000.0, "priority": 3},
        "*/TightSocket/*": {"mu": 0.8, "priority": 2},
    }
    params = eg.contact_parameters(entries, ("plug", "mechanism"), bodies)
    assert params["contact_mu"] == pytest.approx(0.8)


def test_rolling_radius_comes_from_the_specimen_spawn_radius(tmp_path):
    scene = {
        "specimen": {"spawn": {"radius": 0.005, "mass_props": {"mass": 0.01}, "material": "steel"}},
        "support": {"spawn": {"radius": 0.075, "material": "wood"}},
        "target": {"spawn": {"radius": 0.01, "mass_props": {"density": 1000.0}, "material": "steel"}},
    }
    obs = CausalSceneObservation(
        "solid_sphere_roll_collide", 1.0, SR, 1,
        events=[DiscreteStrikeEvent(0.2, 0.01, event_role="target_hit", contact_kd=150.0)],
    )
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    assert obs.rolling_radius_m == pytest.approx(0.005)


def test_target_spawn_radius_becomes_a_solid_sphere(tmp_path):
    scene = {
        "specimen": {"spawn": {"radius": 0.005, "mass_props": {"mass": 0.01}, "material": "steel"}},
        "support": {"spawn": {"radius": 0.075, "material": "wood"}},
        "target": {"spawn": {"radius": 0.01, "mass_props": {"density": 1000.0}, "material": "steel"}},
    }
    obs = CausalSceneObservation(
        "solid_sphere_roll_collide", 1.0, SR, 1,
        events=[DiscreteStrikeEvent(0.2, 0.01, event_role="target_hit", contact_kd=150.0)],
    )
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    assert obs.secondary_shape == "solid_sphere"
    assert obs.secondary_radius_m == pytest.approx(0.01)
    assert obs.secondary_dims_m == pytest.approx((0.01, 0.01, 0.01))


def test_target_mass_is_derived_from_its_density(tmp_path):
    scene = {
        "specimen": {"spawn": {"radius": 0.005, "mass_props": {"mass": 0.01}, "material": "steel"}},
        "support": {"spawn": {"radius": 0.075, "material": "wood"}},
        "target": {"spawn": {"radius": 0.01, "mass_props": {"density": 1000.0}, "material": "steel"}},
    }
    obs = CausalSceneObservation(
        "solid_sphere_roll_collide", 1.0, SR, 1,
        events=[DiscreteStrikeEvent(0.2, 0.01, event_role="target_hit", contact_kd=150.0)],
    )
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    assert obs.target_mass_kg == pytest.approx(1000.0 * (4.0 / 3.0) * math.pi * (0.01 ** 3))


def test_existing_target_hit_contact_kd_is_preserved(tmp_path):
    scene = {
        "specimen": {"spawn": {"radius": 0.005, "mass_props": {"mass": 0.01}, "material": "steel"}},
        "support": {"spawn": {"radius": 0.075, "material": "wood"}},
        "target": {"spawn": {"radius": 0.01, "mass_props": {"density": 1000.0}, "material": "steel"}},
    }
    obs = CausalSceneObservation(
        "solid_sphere_roll_collide", 1.0, SR, 1,
        events=[DiscreteStrikeEvent(0.2, 0.01, event_role="target_hit", contact_kd=150.0)],
    )
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    # Existing target_hit contact_kd preserved when target has no override selector.
    assert obs.events[0].contact_kd == pytest.approx(150.0)


def test_a_flat_mesh_does_not_gain_dims(tmp_path):
    usda = tmp_path / "flat.usda"
    usda.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Mesh "sheet" {
    point3f[] points = [(0,0,0), (0.1,0.2,0)]
}
''',
        encoding="utf-8",
    )
    scene = {
        "specimen": {"spawn": {"usd_path": str(usda), "material": "paper"}},
        "support": {"spawn": {"size": [0.2, 0.2, 0.01], "scale": [1.0, 1.0, 0.0]}},
    }
    obs = CausalSceneObservation("planar_guided_slide", 1.0, SR, 1)
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    assert "dims_m" not in obs.scene_bodies["specimen"]


def test_a_zero_scale_support_does_not_gain_dims(tmp_path):
    usda = tmp_path / "flat.usda"
    usda.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Mesh "sheet" {
    point3f[] points = [(0,0,0), (0.1,0.2,0)]
}
''',
        encoding="utf-8",
    )
    scene = {
        "specimen": {"spawn": {"usd_path": str(usda), "material": "paper"}},
        "support": {"spawn": {"size": [0.2, 0.2, 0.01], "scale": [1.0, 1.0, 0.0]}},
    }
    obs = CausalSceneObservation("planar_guided_slide", 1.0, SR, 1)
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    assert "dims_m" not in obs.scene_bodies["support"]


def test_support_dims_follow_the_support_material_density():
    spec = {
        "specimen": {"material": "steel", "mass_kg": 0.78, "role": "block"},
        "support": {"material": "hardwood", "mass_kg": 0.72, "role": "block"},
    }
    fields = eg.rigid_fields(spec, "A", {"source_density_kg_m3": 7800.0})
    # Support equal-volume side uses hardwood 720 kg/m^3 -> 0.1 m, NOT specimen 7800.
    assert fields["secondary_dims_m"] == pytest.approx((0.1, 0.1, 0.1))


def test_authored_support_dims_are_used_verbatim():
    spec_rail = {
        "specimen": {"material": "steel", "mass_kg": 0.1, "role": "sphere", "characteristic_radius_m": 0.01},
        "support": {"material": "hardwood", "mass_kg": 0.5, "role": "rail_supported", "dims_m": [0.2, 0.3, 0.02]},
    }
    assert eg.rigid_fields(spec_rail, "A", {})["secondary_dims_m"] == (0.2, 0.3, 0.02)


def test_usd_reader_ignores_comments_and_custom_metadata(tmp_path):
    meta_path = tmp_path / "meta.usda"
    meta_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Sphere "ball" (
    customData = {
        string tag = "x"
    }
) {
    # float physics:mass = 75
    float physics:mass = 1
    double radius = 3
}
''',
        encoding="utf-8",
    )
    meta = read_asset(meta_path)
    assert meta["mass_kg"] == pytest.approx(1.0)
    assert meta["dims_m"] == pytest.approx((6.0, 6.0, 6.0))


def test_usd_reader_keeps_only_active_geometry_of_the_selected_variant(tmp_path):
    variant_path = tmp_path / "var.usda"
    variant_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Xform "Root" (
    variants = {
        string sz = "small"
    }
) {
    def Material "UnboundMat" {}
    def Material "BoundWood" {}
    def Cube "inactive_big" (active = false) { double size = 10 }
    variantSet "sz" = {
        "small" {
            def Cube "c1" {
                double size = 1
                rel material:binding = </Root/BoundWood>
            }
        }
        "large" {
            def Cube "c2" { double size = 10 }
        }
    }
}
''',
        encoding="utf-8",
    )
    variant = read_asset(variant_path)
    assert variant["dims_m"] == pytest.approx((1.0, 1.0, 1.0))
    assert variant["materials"] == ("BoundWood",)


def test_unordered_scale_op_does_not_resize_a_cube(tmp_path):
    unordered_path = tmp_path / "xform.usda"
    unordered_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Cube "unordered" {
    double size = 2
    float3 xformOp:scale = (2, 3, 4)
}
''',
        encoding="utf-8",
    )
    assert read_asset(unordered_path)["dims_m"] == pytest.approx((2.0, 2.0, 2.0))


def test_ordered_scale_x_op_stretches_only_the_x_axis(tmp_path):
    scale_x_path = tmp_path / "xform_sx.usda"
    scale_x_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Cube "ordered" {
    double size = 2
    float xformOp:scaleX = 2
    uniform token[] xformOpOrder = ["xformOp:scaleX"]
}
''',
        encoding="utf-8",
    )
    assert read_asset(scale_x_path)["dims_m"] == pytest.approx((4.0, 2.0, 2.0))


def test_rotation_does_not_change_sphere_dimensions(tmp_path):
    rotated_path = tmp_path / "sphere_rot.usda"
    rotated_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Sphere "s" {
    double radius = 1
    float xformOp:rotateZ = 45
    uniform token[] xformOpOrder = ["xformOp:rotateZ"]
}
''',
        encoding="utf-8",
    )
    assert read_asset(rotated_path)["dims_m"] == pytest.approx((2.0, 2.0, 2.0))


def test_capsule_without_attribute_overrides_uses_default_dimensions(tmp_path):
    capsule_path = tmp_path / "capsule.usda"
    capsule_path.write_text('#usda 1.0\n(metersPerUnit = 1)\ndef Capsule "c" {}\n', encoding="utf-8")
    assert read_asset(capsule_path)["dims_m"] == pytest.approx((1.0, 1.0, 2.0))


def test_x_axis_cylinder_keeps_its_authored_geometry(tmp_path):
    cylinder_path = tmp_path / "cyl_x.usda"
    cylinder_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Cylinder "rod" {
    uniform token axis = "X"
    double radius = 0.01
    double height = 0.10
    float physics:density = 1000
}
''',
        encoding="utf-8",
    )
    obs = CausalSceneObservation("solid_block_slide_impact", 1.0, SR, 1)
    eg.apply_scene_geometry(obs, eg.scene_bodies({"specimen": {"spawn": {"usd_path": str(cylinder_path)}}}, tmp_path), {}, {})
    assert obs.primary_shape == "solid_cylinder"
    assert obs.primary_dims_m == pytest.approx((0.01, 0.10, 0.01))


def test_cylinder_mass_is_derived_from_physics_density(tmp_path):
    cylinder_path = tmp_path / "cyl_x.usda"
    cylinder_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Cylinder "rod" {
    uniform token axis = "X"
    double radius = 0.01
    double height = 0.10
    float physics:density = 1000
}
''',
        encoding="utf-8",
    )
    obs = CausalSceneObservation("solid_block_slide_impact", 1.0, SR, 1)
    eg.apply_scene_geometry(obs, eg.scene_bodies({"specimen": {"spawn": {"usd_path": str(cylinder_path)}}}, tmp_path), {}, {})
    assert obs.mass_kg == pytest.approx(1000.0 * math.pi * (0.01 ** 2) * 0.10)


def test_acceleration_drive_is_not_reported_as_force_stiffness(tmp_path):
    joint_path = tmp_path / "accel_drive.usda"
    joint_path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def PhysicsPrismaticJoint "bend_joint" {
    uniform token drive:linear:physics:type = "acceleration"
    float drive:linear:physics:stiffness = 3
    float drive:linear:physics:damping = 0.5
}
''',
        encoding="utf-8",
    )
    joint = read_asset(joint_path)
    assert "beam_stiffness_n_m" not in joint
    assert joint["beam_accel_stiffness_s2"] == pytest.approx(3.0)


def test_scientific_meters_per_unit_scales_floor_dimensions(tmp_path):
    floor = tmp_path / "floor.usda"
    floor.write_text(
        '''#usda 1.0
(metersPerUnit = 1e-3)
def Cube "base" {
    double size = 2
    float3 xformOp:scale = (1, 1, 0.1)
    uniform token[] xformOpOrder = ["xformOp:scale"]
}
''',
        encoding="utf-8",
    )
    assert eg.receiver_floor_dims({"usd_path": str(floor)}) == pytest.approx((0.002, 0.002, 0.0002))


def test_rotated_rail_bounds_report_their_lane_spacing():
    geom = {"secondary_dims_m": (0.20, 0.30, 0.02)}
    bodies_y = {
        "fix": {
            "rail_bounds_m": (
                ((-0.10, -0.06, 0.0), (0.10, -0.04, 0.02)),
                ((-0.10, 0.04, 0.0), (0.10, 0.06, 0.02)),
            ),
            "floor_dims_m": (0.20, 0.20, 0.01),
        }
    }
    rf = eg.rail_fixture_fields(geom, bodies_y, None)
    assert rf["rail_spacing_m"] == pytest.approx(0.10)


def test_rotated_funnel_panel_reports_its_world_height():
    bodies_f = {
        "funnel_0": {
            "dims_m": (1.0, 0.1, 0.01),
            "center_m": (0.0, 0.0, 1.0),
            "rot_wxyz": (math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0),
        },
        "support": {"dims_m": (0.1, 0.1, 0.1), "center_m": (0.0, 0.0, 0.0)},
    }
    assert eg.funnel_head(bodies_f) == pytest.approx(1.45)


def test_slosh_geometry_comes_from_the_source_vessel():
    obs_slosh = CausalSceneObservation("fluid_basin_stir", 1.0, SR, 1, fluid_submode="slosh", vessel_floor_thickness_m=0.003)
    bodies_slosh = {
        "specimen": {"dims_m": (0.08, 0.08, 0.12), "material": "glass", "prim": "Cup", "basis": "config"},
        "support": {"dims_m": (0.4, 0.4, 0.02), "floor_dims_m": (0.4, 0.4, 0.007), "material": "steel", "prim": "Table", "basis": "config"},
    }
    eg.apply_scene_geometry(obs_slosh, bodies_slosh, {}, {})
    assert obs_slosh.secondary_material == "glass"
    assert obs_slosh.vessel_floor_thickness_m == pytest.approx(0.003)


def test_jet_fall_is_preserved_when_scene_geometry_is_empty():
    obs_fill = CausalSceneObservation("fluid_basin_stir", 1.0, SR, 1, fluid_submode="fill", jet_fall_m=0.8)
    eg.apply_scene_geometry(obs_fill, {}, {}, {})
    assert obs_fill.jet_fall_m == pytest.approx(0.8)


def test_hollowness_rejects_a_nan_aspect_ratio():
    with pytest.raises(ValueError):
        SIMaterialPrior.hollowness_for_aspect_ratio(float("nan"))


def test_wake_viscosity_rejects_an_unbounded_value():
    with pytest.raises(ValueError):
        sb._wake_viscosity(0.5)


def test_coarse_dem_rate_scale_rejects_extreme_inputs():
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e308, 1e-10)
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e105, 1.0)
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e-200, 1.0)


def test_fluid_viscosity_metadata_rejects_extreme_inputs():
    with pytest.raises(ValueError):
        sb.fluid_viscosity_from_metadata({"kinematic_viscosity_m2_s": 1e303})


def test_fluid_viscosity_metadata_ignores_booleans():
    assert sb.fluid_viscosity_from_metadata({"kinematic_viscosity_m2_s": True}) is None


def test_fluid_viscosity_metadata_accepts_centistokes():
    assert sb.fluid_viscosity_from_metadata({"viscosity_cst": 200.0}) == pytest.approx(200.0)


def test_wildcard_child_selector_matches_one_bound_part():
    from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg

    bodies_sel = {
        "support": {
            "prim": "AudioSupport", "prim_path": "{ENV_REGEX_NS}/AudioSupport",
            "panel_materials": ("hardwood", "aluminum"),
            "bound_parts": ({"name": "LeftPlate", "material": "hardwood"}, {"name": "RightPlate", "material": "aluminum"}),
        }
    }

    _, child_m = eg._classify_body_selectors({"*/AudioSupport/*/*": {"kd": 55.0}}, "support", bodies_sel)
    assert len(child_m) == 1


def test_wildcard_seam_selector_reads_the_left_plate_stiffness():
    from sensetwin.sensors.audio.pbr_engine import evidence_geometry as eg

    bodies_sel = {
        "support": {
            "prim": "AudioSupport", "prim_path": "{ENV_REGEX_NS}/AudioSupport",
            "panel_materials": ("hardwood", "aluminum"),
            "bound_parts": ({"name": "LeftPlate", "material": "hardwood"}, {"name": "RightPlate", "material": "aluminum"}),
        }
    }

    _, _, kds = eg._seam_panel_interfaces({"*/AudioSupport/Left*/*": {"kd": 123.0}}, "support", bodies_sel)
    assert kds[0] == pytest.approx(123.0)

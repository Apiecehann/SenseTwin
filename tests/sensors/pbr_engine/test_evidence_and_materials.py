"""Materials, USD parsing, evidence geometry, sim bridge and release hints."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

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
from sensetwin.sensors.audio.pbr_engine.evidence.warnings import (
    GeometryFallbackWarning,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.material.preset.library import (
    PBRAcousticLibrary, _StripCache,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    SI_MATERIALS,
    _ALIASES,
    SIMaterialPrior,
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.usd_geometry import read_asset
from sensetwin.sensors.audio.pbr_engine import release_materials


def _write_strip(directory, name, offset=0.0):
    values = np.concatenate(
        [[1.5 + offset], np.sin(np.linspace(0., 20., 1023) + offset) * 1.e-5]
    ).astype("<f8")
    path = directory / f"{name}.bytes"
    path.write_bytes(values.tobytes())
    return path, values


def _strip_fixture(tmp_path, count=4):
    directory = tmp_path / "strips"
    directory.mkdir()
    expected = {}
    for index in range(count):
        path, values = _write_strip(directory, f"strip_{index}", index * .1)
        expected[path.stem] = values
    return directory, expected


def test_strip_lru_count_eviction_preserves_raw_and_grain_parity(tmp_path):
    directory, expected = _strip_fixture(tmp_path)
    library = PBRAcousticLibrary(scrape_materials_dir=directory)
    library._strip_cache = _StripCache(max_entries=2)
    library._strip_grain_cache = _StripCache(max_entries=2)
    positions = np.linspace(0., .01, 32)
    reference = PBRAcousticLibrary(scrape_materials_dir=directory)
    for name in ("strip_0", "strip_1", "strip_0", "strip_2"):
        heights, _, _ = library.load_scrape_strip(name)
        np.testing.assert_array_equal(heights, expected[name][1:])
        envelope = library.eval_scrape_grain_envelope(
            name, positions, seed=3, depth=.2)
        expected_envelope = reference.eval_scrape_grain_envelope(
            name, positions, seed=3, depth=.2)
        np.testing.assert_array_equal(envelope, expected_envelope)
    assert len(library._strip_cache) == len(library._strip_grain_cache) == 2
    assert "strip_1" not in library._strip_cache
    assert "strip_1" not in library._strip_grain_cache


def test_strip_byte_eviction_and_oversized_entry_keep_results(tmp_path):
    directory, expected = _strip_fixture(tmp_path, count=2)
    library = PBRAcousticLibrary(scrape_materials_dir=directory)
    payload = expected["strip_0"][1:].nbytes
    library._strip_cache = _StripCache(max_bytes=payload)
    for name in ("strip_0", "strip_1"):
        heights, _, _ = library.load_scrape_strip(name)
        np.testing.assert_array_equal(heights, expected[name][1:])
        assert len(library._strip_cache) == 1
    assert "strip_0" not in library._strip_cache
    assert library._strip_cache._bytes == payload
    library._strip_cache = _StripCache(max_bytes=1)
    positions = np.linspace(0., .01, 32)
    envelope = library.eval_scrape_grain_envelope(
        "strip_0", positions, seed=3)
    reference = PBRAcousticLibrary(scrape_materials_dir=directory)
    expected = reference.eval_scrape_grain_envelope(
        "strip_0", positions, seed=3)
    np.testing.assert_array_equal(envelope, expected)
    assert not library._strip_cache


def test_strip_cache_clear_releases_arrays_and_is_idempotent(tmp_path):
    directory, _ = _strip_fixture(tmp_path, count=1)
    library = PBRAcousticLibrary(scrape_materials_dir=directory)
    positions = np.linspace(0., .01, 32)
    expected = library.eval_scrape_grain_envelope("strip_0", positions, seed=3)
    library.clear_cache()
    library.clear_cache()
    assert not library._strip_cache and not library._strip_grain_cache
    assert library._strip_cache._bytes == 0
    assert library._strip_grain_cache._bytes == 0
    np.testing.assert_array_equal(expected, library.eval_scrape_grain_envelope(
        "strip_0", positions, seed=3))


def _registered_material_keys():
    """Every canonical SI material and alias the resolver must honour."""
    return [(key, resolve_si_material(key).name)
            for key in list(SI_MATERIALS) + list(_ALIASES)]


def _descriptive_material_names():
    """Unambiguous descriptive names resolve to their SI material."""
    return [
        ("Metal027", "steel"),
        ("Wood001", "wood_medium"),
        ("Stainless Steel", "stainless_steel"),
    ]


def _ambiguous_material_name():
    """A phrase naming two materials resolves to nothing."""
    return [("Oak and Brass", None)]


@pytest.mark.parametrize(
    "probes",
    [_registered_material_keys, _descriptive_material_names,
     _ambiguous_material_name],
    ids=["registered-keys", "descriptive-names", "ambiguous-name"],
)
def test_evidence_resolver_maps_material_names(probes):
    for key, expected in probes():
        got = eg.material_name(key)
        assert got == expected, f"{key!r}: expected {expected!r}, got {got!r}"


def test_scene_bodies_fall_back_to_semantic_tags(tmp_path):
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


def test_scene_declared_shape_precedes_asset_geometry(tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.evidence import assets

    monkeypatch.setattr(assets, '_resolve_body_asset', lambda *args: {
        'shape': 'solid_cylinder',
        'primitives': ('Cylinder',),
        'primitive_radius_m': 0.02,
    })
    scene = {'specimen': {
        'shape': 'solid_sphere',
        'spawn': {'size': [0.04, 0.04, 0.04], 'scale': [2., 2., 2.]},
    }}

    body = eg.scene_bodies(scene, tmp_path)['specimen']

    assert body['shape'] == 'solid_sphere'
    assert body['primitive_radius_m'] == pytest.approx(0.04)


def test_inertia_equivalent_box_preserves_declared_shape(tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.evidence import assets

    monkeypatch.setattr(assets, '_resolve_body_asset', lambda *args: {
        'inertia_kg_m2': (0.02, 0.02, 0.02),
    })
    scene = {'specimen': {
        'shape': 'flat_plate',
        'spawn': {'mass_props': {'mass': 2.0}},
    }}

    body = eg.scene_bodies(scene, tmp_path)['specimen']

    assert body['shape'] == 'flat_plate'
    assert body['basis'] == 'inertia_equivalent_box'


def test_seam_geometry_preserves_panel_interfaces(tmp_path):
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
        "specimen": {"spawn": {"size": [0.05, 0.05, 0.02],
                               "material": "hardwood"}},
        "support": {"prim_path": "/World/AudioSupport",
                    "spawn": {"usd_path": str(usda)}},
    }
    entries = {
        "*/AudioSupport/MetalPlate": {"kd": 320.0, "mu": 0.65, "priority": 3},
        "*/AudioSupport/WoodPlate": {"kd": 320.0, "mu": 0.35, "priority": 3},
    }
    obs = CausalSceneObservation("planar_guided_slide", 1.0, SR, 1,
                                 slide_submode="seam_cross")
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), entries, {})
    assert obs.seam_panel_materials == ("wood_medium", "steel")
    assert obs.seam_panel_mu == pytest.approx((0.35, 0.65))
    assert obs.seam_panel_kd == (320.0, 320.0)
    assert obs.contact_kd == 320.0
    assert obs.contact_mu == pytest.approx(0.35)


_SELECTOR_BODIES = {
    "specimen": {"prim": "FracturePlaten"},
    "support": {"prim": "AudioSupport"},
}


def _terminal_prim_selector():
    """A selector naming the receiver's terminal prim."""
    return ({"*/AudioSupport": {"mu": 0.42, "kd": 120.0}},
            {"contact_mu": 0.42, "contact_kd": 120.0})


def _terminal_wildcard_selector():
    """A wildcard over the receiver's terminal prim."""
    return {"*/Audio*": {"mu": 0.45}}, {"contact_mu": 0.45}


def _unrelated_prefix_selector():
    """A child selector under an unrelated intermediate hierarchy."""
    return {"*/Else/AudioSupport/foot": {"mu": 0.9}}, {}


@pytest.mark.parametrize(
    "selector",
    [_terminal_prim_selector, _terminal_wildcard_selector,
     _unrelated_prefix_selector],
    ids=["terminal-prim", "terminal-wildcard", "unrelated-prefix"],
)
def test_contact_parameters_match_body_selectors(selector):
    entries, expected = selector()
    got = eg.contact_parameters(entries, ("specimen", "support"),
                                _SELECTOR_BODIES)
    assert got == expected


def test_contact_parameters_prefer_body_wide_selectors():
    # Body-wide selector beats higher-priority child handle selector.
    entries = {
        "*/Fracture*": {"mu": 0.4, "priority": 2},
        "*/FracturePlaten/handle": {"mu": 0.9, "kd": 1000.0, "priority": 3},
    }
    got = eg.contact_parameters(entries, ("specimen", None), _SELECTOR_BODIES)
    assert got["contact_mu"] == pytest.approx(0.4)


_SPEC_BLOCK = {
    "specimen": {
        "material": "steel", "mass_kg": 0.1, "role": "sphere",
        "characteristic_radius_m": 0.01,
    },
    "support": {
        "material": "porcelain", "mass_kg": None,
        "role": "porcelain_plate", "characteristic_radius_m": 0.1,
    },
}


def _selector_dashpot():
    """A catch-collider selector owns the landing dashpot."""
    return ({"contact_materials": {"*/Plate/*": {"kd": 320.0}},
             "contact_kd": 10.0}, 320.0)


def _fallback_dashpot():
    """Without a selector the top-level dashpot is the fallback."""
    return {"contact_materials": {}, "contact_kd": 10.0}, 10.0


@pytest.mark.parametrize("protocol", [_selector_dashpot, _fallback_dashpot],
                         ids=["selector", "fallback"])
def test_rigid_fields_resolve_contact_kd(protocol):
    proto, expected = protocol()
    fields = eg.rigid_fields(_SPEC_BLOCK, "A", proto)
    assert fields["contact_kd"] == pytest.approx(expected)


def _target_only_description():
    """A tool striking a steel block names the target and no source."""
    return "A tool hits a steel block", {"target": "steel"}, ("source",)


def _source_and_target_description():
    """Source and target materials are distinct roles."""
    return ("an oak block hits a stainless steel target",
            {"source": "hardwood", "target": "stainless_steel"}, ())


def _liquid_and_target_description():
    """A water cup striking a ceramic target has a liquid but no source."""
    return ("A water cup strikes a ceramic target",
            {"liquid": "water_coffee", "target": "ceramic"}, ("source",))


@pytest.mark.parametrize(
    "description",
    [_target_only_description, _source_and_target_description,
     _liquid_and_target_description],
    ids=["target-only", "source-and-target", "liquid-and-target"],
)
def test_release_hints_label_material_roles(description):
    text, expected, absent = description()
    hints = release_materials.material_hints(text)
    for key, value in expected.items():
        assert hints.get(key) == value
    for key in absent:
        assert key not in hints


def test_contact_pair_names_prefer_the_socket():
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


def _rolling_target_observation(tmp_path):
    """A rolling specimen whose target spawns as a steel sphere."""
    scene = {
        "specimen": {"spawn": {"radius": 0.005,
                               "mass_props": {"mass": 0.01},
                               "material": "steel"}},
        "support": {"spawn": {"radius": 0.075, "material": "wood"}},
        "target": {"spawn": {"radius": 0.01,
                             "mass_props": {"density": 1000.0},
                             "material": "steel"}},
    }
    obs = CausalSceneObservation(
        "solid_sphere_roll_collide", 1.0, SR, 1,
        events=[DiscreteStrikeEvent(
            0.2, 0.01, event_role="target_hit", contact_kd=150.0)],
    )
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    return obs


def test_rolling_radius_uses_specimen_spawn_radius(tmp_path):
    obs = _rolling_target_observation(tmp_path)
    assert obs.rolling_radius_m == pytest.approx(0.005)


def test_target_spawn_radius_becomes_a_solid_sphere(tmp_path):
    obs = _rolling_target_observation(tmp_path)
    assert obs.secondary_shape == "solid_sphere"
    assert obs.secondary_radius_m == pytest.approx(0.01)
    assert obs.secondary_dims_m == pytest.approx((0.01, 0.01, 0.01))


def test_target_mass_is_derived_from_density(tmp_path):
    obs = _rolling_target_observation(tmp_path)
    assert obs.target_mass_kg == pytest.approx(
        1000.0 * (4.0 / 3.0) * math.pi * (0.01 ** 3))


def test_existing_target_hit_contact_kd_is_preserved(tmp_path):
    obs = _rolling_target_observation(tmp_path)
    # Existing target_hit contact_kd preserved when target has no override
    # selector.
    assert obs.events[0].contact_kd == pytest.approx(150.0)


def _flat_mesh_scene(tmp_path):
    """Scene whose specimen reads a zero-thickness USD mesh."""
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
    return {
        "specimen": {"shape": "solid_block",
                     "spawn": {"usd_path": str(usda), "material": "paper"}},
        "support": {"shape": "solid_block",
                    "spawn": {"size": [0.2, 0.2, 0.01],
                              "scale": [1.0, 1.0, 0.0]}},
    }


def test_scene_geometry_omits_degenerate_dims(tmp_path):
    obs = CausalSceneObservation("planar_guided_slide", 1.0, SR, 1)
    bodies = eg.scene_bodies(_flat_mesh_scene(tmp_path), tmp_path)
    eg.apply_scene_geometry(obs, bodies, {}, {})
    assert "dims_m" not in obs.scene_bodies["specimen"]
    assert "dims_m" not in obs.scene_bodies["support"]


def _density_derived_support():
    """Equal-volume support side from the support's own density."""
    spec = {
        "specimen": {"material": "steel", "mass_kg": 0.78, "role": "block"},
        "support": {"material": "hardwood", "mass_kg": 0.72,
                    "role": "block"},
    }
    # Support equal-volume side uses hardwood 720 kg/m^3 -> 0.1 m,
    # NOT specimen 7800.
    return (spec, {"source_density_kg_m3": 7800.0},
            pytest.approx((0.1, 0.1, 0.1)))


def _authored_support():
    """An authored support envelope is used verbatim."""
    spec = {
        "specimen": {"material": "steel", "mass_kg": 0.1, "role": "sphere",
                     "characteristic_radius_m": 0.01},
        "support": {"material": "hardwood", "mass_kg": 0.5,
                    "role": "rail_supported", "dims_m": [0.2, 0.3, 0.02]},
    }
    return spec, {}, (0.2, 0.3, 0.02)


@pytest.mark.parametrize("support", [_density_derived_support,
                                     _authored_support],
                         ids=["density-derived", "authored"])
def test_rigid_fields_report_support_dims(support):
    spec, protocol, expected = support()
    fields = eg.rigid_fields(spec, "A", protocol)
    assert fields["secondary_dims_m"] == expected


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


def test_usd_reader_reads_only_the_active_variant(tmp_path):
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


def _unordered_scale(tmp_path):
    """A scale op outside xformOpOrder must not resize the cube."""
    path = tmp_path / "xform.usda"
    path.write_text(
        '''#usda 1.0
(metersPerUnit = 1)
def Cube "unordered" {
    double size = 2
    float3 xformOp:scale = (2, 3, 4)
}
''',
        encoding="utf-8",
    )
    return path, (2.0, 2.0, 2.0)


def _ordered_scale_x(tmp_path):
    """xformOpOrder applies the authored scaleX alone."""
    path = tmp_path / "xform_sx.usda"
    path.write_text(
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
    return path, (4.0, 2.0, 2.0)


def _rotation(tmp_path):
    """A rotation op leaves the sphere's bounds unchanged."""
    path = tmp_path / "sphere_rot.usda"
    path.write_text(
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
    return path, (2.0, 2.0, 2.0)


@pytest.mark.parametrize(
    "asset",
    [_unordered_scale, _ordered_scale_x, _rotation],
    ids=["unordered-scale", "ordered-scale-x", "rotation"],
)
def test_usd_reader_dims_follow_ordered_xform_ops(tmp_path, asset):
    path, expected = asset(tmp_path)
    assert read_asset(path)["dims_m"] == pytest.approx(expected)


def test_usd_reader_applies_capsule_default_dims(tmp_path):
    capsule_path = tmp_path / "capsule.usda"
    capsule_path.write_text(
        '#usda 1.0\n(metersPerUnit = 1)\ndef Capsule "c" {}\n',
        encoding="utf-8")
    assert read_asset(capsule_path)["dims_m"] == pytest.approx(
        (1.0, 1.0, 2.0))


def _cylinder_geometry(tmp_path):
    """An X-axis cylinder read through the evidence geometry."""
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
    scene = {"specimen": {"shape": "solid_cylinder",
                          "spawn": {"usd_path": str(cylinder_path)}},
             "support": {"shape": "solid_block", "spawn": {}}}
    eg.apply_scene_geometry(obs, eg.scene_bodies(scene, tmp_path), {}, {})
    return obs


def test_cylinder_geometry_follows_the_authored_axis(tmp_path):
    obs = _cylinder_geometry(tmp_path)
    assert obs.primary_shape == "solid_cylinder"
    assert obs.primary_dims_m == pytest.approx((0.01, 0.10, 0.01))


def test_cylinder_mass_follows_physics_density(tmp_path):
    obs = _cylinder_geometry(tmp_path)
    assert obs.mass_kg == pytest.approx(
        1000.0 * math.pi * (0.01 ** 2) * 0.10)


def test_acceleration_drive_sets_accel_stiffness(tmp_path):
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


def test_receiver_floor_dims_follow_meters_per_unit(tmp_path):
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
    assert eg.receiver_floor_dims({"usd_path": str(floor)}) == pytest.approx(
        (0.002, 0.002, 0.0002))


def test_rail_fixture_fields_report_lane_spacing():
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


def test_funnel_head_reports_world_height():
    bodies_f = {
        "funnel_0": {
            "dims_m": (1.0, 0.1, 0.01),
            "center_m": (0.0, 0.0, 1.0),
            "rot_wxyz": (math.cos(math.pi / 4.0), 0.0,
                         math.sin(math.pi / 4.0), 0.0),
        },
        "support": {"dims_m": (0.1, 0.1, 0.1), "center_m": (0.0, 0.0, 0.0)},
    }
    assert eg.funnel_head(bodies_f) == pytest.approx(1.45)


def test_slosh_geometry_comes_from_the_source_vessel():
    obs_slosh = CausalSceneObservation(
        "fluid_basin_stir", 1.0, SR, 1, fluid_submode="slosh",
        vessel_floor_thickness_m=0.003)
    bodies_slosh = {
        "specimen": {"shape": "solid_block",
                     "dims_m": (0.08, 0.08, 0.12), "material": "glass",
                     "prim": "Cup", "basis": "config"},
        "support": {"shape": "solid_block",
                    "dims_m": (0.4, 0.4, 0.02),
                    "floor_dims_m": (0.4, 0.4, 0.007),
                    "material": "steel", "prim": "Table", "basis": "config"},
    }
    eg.apply_scene_geometry(obs_slosh, bodies_slosh, {}, {})
    assert obs_slosh.secondary_material == "glass"
    assert obs_slosh.vessel_floor_thickness_m == pytest.approx(0.003)


def test_jet_fall_survives_empty_scene_geometry():
    obs_fill = CausalSceneObservation(
        "fluid_basin_stir", 1.0, SR, 1, fluid_submode="fill",
        jet_fall_m=0.8)
    with pytest.warns(GeometryFallbackWarning):
        eg.apply_scene_geometry(obs_fill, {}, {}, {})
    assert obs_fill.jet_fall_m == pytest.approx(0.8)


def test_hollowness_rejects_nan_aspect_ratio():
    with pytest.raises(ValueError):
        SIMaterialPrior.hollowness_for_aspect_ratio(float("nan"))


def test_wake_viscosity_rejects_out_of_range():
    with pytest.raises(ValueError):
        sb._wake_viscosity(0.5)


def test_coarse_dem_rate_scale_rejects_extremes():
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e308, 1e-10)
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e105, 1.0)
    with pytest.raises(ValueError):
        sb.infer_coarse_dem_rate_scale(1e-200, 1.0)


def test_fluid_viscosity_metadata_rejects_extremes():
    with pytest.raises(ValueError):
        sb.fluid_viscosity_from_metadata({"kinematic_viscosity_m2_s": 1e303})


def test_fluid_viscosity_metadata_ignores_booleans():
    assert sb.fluid_viscosity_from_metadata(
        {"kinematic_viscosity_m2_s": True}) is None


def test_fluid_viscosity_metadata_accepts_centistokes():
    assert sb.fluid_viscosity_from_metadata(
        {"viscosity_cst": 200.0}) == pytest.approx(200.0)


def _bound_support_bodies():
    """A support with two material-bound panel parts."""
    return {
        "support": {
            "prim": "AudioSupport",
            "prim_path": "{ENV_REGEX_NS}/AudioSupport",
            "panel_materials": ("hardwood", "aluminum"),
            "bound_parts": (
                {"name": "LeftPlate", "material": "hardwood"},
                {"name": "RightPlate", "material": "aluminum"},
            ),
        }
    }


def test_child_selector_matches_one_bound_part():
    bodies_sel = _bound_support_bodies()
    _, child_m = eg._classify_body_selectors(
        {"*/AudioSupport/*/*": {"kd": 55.0}}, "support", bodies_sel)
    assert len(child_m) == 1


def test_seam_selector_reads_the_panel_stiffness():
    bodies_sel = _bound_support_bodies()
    _, _, kds = eg._seam_panel_interfaces(
        {"*/AudioSupport/Left*/*": {"kd": 123.0}}, "support", bodies_sel)
    assert kds[0] == pytest.approx(123.0)

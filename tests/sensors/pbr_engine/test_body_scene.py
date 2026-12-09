"""The scene-rule table covers every shape bucket in the legacy order."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.shapes import SHAPES
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import (
    BodyGeometrySpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
    MIGRATED,
    RULES,
    BodyContext,
    SceneUnavailable,
    body_spec,
    contact_points,
    match_rule,
)

_LOAD = BodyGeometrySpec(
    "hardwood", "solid_block", 0.10, (0.05, 0.04, 0.03), 0.03, "free",
)


def _context(geom, load=None, resolved=False):
    return BodyContext(
        geom=geom,
        mat=resolve_si_material(geom.material),
        points=contact_points(geom, None),
        contact_load=load,
        resolved_contact=resolved,
    )


def _body(shape, material, dims, wall=0.0, boundary="free", **extra):
    return BodyGeometrySpec(
        material, shape, 0.12, dims, wall, boundary, **extra,
    )


_CASES = {
    "solid_block": _body("solid_block", "hardwood", (0.05, 0.04, 0.03),
                         wall=0.03),
    "solid_sphere": _body("solid_sphere", "hardwood", (0.08, 0.08, 0.08),
                          wall=0.08),
    "closed_hollow_box": _body(
        "closed_hollow_box", "hardwood", (0.12, 0.10, 0.06), wall=0.006),
    "open_cyl_vessel": _body(
        "open_cyl_vessel", "aluminum", (0.036, 0.12, 0.0005), wall=0.001,
        boundary="table_resting"),
    "thin_bowl_shell": _body(
        "thin_bowl_shell", "porcelain", (0.06, 0.03, 0.004), wall=0.004),
    "porous_mat": _body(
        "porous_mat", "open_cell_foam", (0.20, 0.20, 0.012), wall=0.012,
        boundary="table_resting"),
    "flat_table": _body("flat_table", "hardwood", (0.30, 0.20, 0.02),
                        wall=0.02, boundary="table_resting"),
    "flat_plate": _body("flat_plate", "hardwood", (0.20, 0.15, 0.004),
                        wall=0.004),
    "isotropic_plate": _body("isotropic_plate", "hardwood",
                             (0.20, 0.15, 0.004), wall=0.004),
    "orthotropic_plate": _body("orthotropic_plate", "hardwood",
                               (0.20, 0.15, 0.004), wall=0.004),
    "stair_tread": _body("stair_tread", "mineral_stone", (0.30, 0.25, 0.03),
                         wall=0.03, boundary="fixed_static"),
    "wire_rack": _body("wire_rack", "steel", (0.30, 0.004, 0.004),
                       wall=0.004, boundary="wire_rack"),
    "solid_cylinder": _body("solid_cylinder", "steel", (0.004, 0.30, 0.004),
                            wall=0.004),
    "fixed_wall": _body("fixed_wall", "hardwood", (0.60, 0.40, 0.02),
                        wall=0.02, boundary="fixed_static"),
}

_EXPECTED = {
    "solid_block": "solid_block",
    "solid_sphere": "solid_sphere",
    "closed_hollow_box": "closed_hollow_box",
    "open_cyl_vessel": "open_cyl_vessel",
    "thin_bowl_shell": "thin_bowl_shell",
    "porous_mat": "porous",
    "flat_table": "table",
    "flat_plate": "flat_plate",
    "isotropic_plate": "table",
    "orthotropic_plate": "table",
    "stair_tread": "stair_tread",
    "wire_rack": "wire_rack",
    "solid_cylinder": "solid_cylinder",
    "fixed_wall": "fixed_wall",
}


def test_the_cases_cover_every_shape_bucket():
    assert set(_CASES) == set(SHAPES)


@pytest.mark.parametrize("shape", sorted(_CASES))
def test_each_shape_resolves_to_its_bucket(shape):
    rule = match_rule(_context(_CASES[shape]))
    assert rule.name == _EXPECTED[shape]


@pytest.mark.parametrize("shape", sorted(_CASES))
def test_each_bucket_builds_a_compilable_spec(shape):
    spec = body_spec(_context(_CASES[shape]))
    compiled = compile_assembly(spec)
    assert len(compiled.bank.frequency_hz) > 0


@pytest.mark.parametrize("shape", sorted(_CASES))
def test_a_spec_is_hashable_and_reusable(shape):
    context = _context(_CASES[shape])
    first = body_spec(context)
    assert hash(first) == hash(body_spec(context))


def test_a_loaded_pad_uses_the_loaded_template():
    geom = _CASES["porous_mat"]
    rule = match_rule(_context(geom, load=(_LOAD, resolve_si_material(
        _LOAD.material))))
    assert rule.name == "porous"
    spec = body_spec(_context(geom, load=(_LOAD, resolve_si_material(
        _LOAD.material))))
    assert spec.name == "loaded_porous"


def test_a_soft_elastomer_on_a_backing_is_its_own_bucket():
    geom = _body("flat_plate", "silicone", (0.10, 0.10, 0.005),
                 wall=0.005, boundary="table_resting")
    load = (_LOAD, resolve_si_material(_LOAD.material))
    rule = match_rule(_context(geom, load=load))
    assert rule.name == "backed_rubber"
    assert body_spec(_context(geom, load=load)).name == "backed_rubber"


def test_a_rail_supported_plate_is_its_own_bucket():
    geom = _body("flat_plate", "hardwood", (0.24, 0.16, 0.018),
                 wall=0.018, boundary="rail_supported",
                 rail_spacing_m=0.17, rail_radius_m=0.008)
    rule = match_rule(_context(geom, resolved=True))
    assert rule.name == "rail_supported"
    assert body_spec(_context(geom, resolved=True)).name == "rail_supported"


def test_an_unaccepted_body_raises_instead_of_falling_back():
    unknown = SimpleNamespace(shape="unknown_body", support_boundary="free")
    context = BodyContext(
        geom=unknown, mat=resolve_si_material("hardwood"),
        points=((0.0, 0.0, 0.0),))
    with pytest.raises(SceneUnavailable):
        match_rule(context)


def test_the_rule_names_are_unique():
    names = [rule.name for rule in RULES]
    assert len(set(names)) == len(names)


def test_the_migrated_set_names_only_rule_names():
    assert MIGRATED <= {rule.name for rule in RULES}


def test_the_plate_family_is_the_first_migrated_rule():
    """A migration is deliberate: this list changes with each family's commit."""
    assert MIGRATED == frozenset({"flat_plate"})


def test_every_row_scene_states_a_face_and_a_mass():
    """A row-calibrated family cannot leave the body a faceless mode."""
    load = (_LOAD, resolve_si_material(_LOAD.material))
    contexts = [_context(geom) for geom in _CASES.values()]
    backed = _body(
        "flat_plate", "silicone", (0.10, 0.10, 0.005),
        wall=0.005, boundary="table_resting",
    )
    contexts.append(_context(backed, load=load))
    for context in contexts:
        rule = match_rule(context)
        compiled = compile_assembly(rule.build(context))
        assert compiled.mode_mass_kg is not None, rule.name
        assert np.all(np.isfinite(compiled.mode_mass_kg)), rule.name
        assert np.all(compiled.mode_mass_kg > 0.0), rule.name
        if not rule.whole_bank:
            assert all(face is not None for face in compiled.mode_faces), (
                rule.name
            )


def test_contact_points_leave_as_plain_tuples():
    points = contact_points(_CASES["solid_block"], [(0, 0, 0.01), (1, 2, 3)])
    assert points == ((0.0, 0.0, 0.01), (1.0, 2.0, 3.0))
    assert all(isinstance(value, float) for row in points for value in row)


def test_a_shell_with_no_strike_point_defaults_to_its_lip():
    geom = _CASES["thin_bowl_shell"]
    assert contact_points(geom, None) == ((geom.radius_m, 0.0,
                                           geom.dims_m[1]),)

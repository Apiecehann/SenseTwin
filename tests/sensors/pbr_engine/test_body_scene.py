"""The scene-rule table covers every shape bucket in the legacy order."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.shapes import SHAPES
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.graph_source import (
    plate_contact,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.pipeline import (
    _legacy_modes,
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
from body_cases import BACKED, CASES as _CASES, LOAD as _LOAD, RAIL


def _context(geom, load=None, resolved=False):
    return BodyContext(
        geom=geom,
        mat=resolve_si_material(geom.material),
        points=contact_points(geom, None),
        contact_load=load,
        resolved_contact=resolved,
    )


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
    load = (_LOAD, resolve_si_material(_LOAD.material))
    rule = match_rule(_context(BACKED, load=load))
    assert rule.name == "backed_rubber"
    assert body_spec(_context(BACKED, load=load)).name == "backed_rubber"


def test_a_rail_supported_plate_is_its_own_bucket():
    rule = match_rule(_context(RAIL, resolved=True))
    assert rule.name == "rail_supported"
    assert body_spec(_context(RAIL, resolved=True)).name == "rail_supported"


def test_the_box_bucket_is_the_six_panel_scene():
    """The box is six panels sharing one cavity, not a lid with a frame.

    Every panel radiates and the trapped air joins them; a strike enters
    through the top panel's contact ports.
    """
    spec = body_spec(_context(_CASES["closed_hollow_box"]))
    assert spec.name == "closed_box"
    assert [element.id for element in spec.elements] == [
        "top", "bottom", "left", "right", "front", "back",
    ]
    assert [junction.kind for junction in spec.junctions] == ["fluid"]
    assert spec.contact_ports == ("top.p0",)


def test_the_box_bucket_states_its_own_contact_receptance():
    """A plate point port states the body's drive at that point.

    The box's panels are plate elements of its own scene, so a strike needs
    no second flexure model: the compiled bank already says how strongly the
    point drives each mode, and the contact reads the compliance from it. A
    wall states its contact on a wall element, which carries no such port.
    """
    box = compile_assembly(body_spec(_context(_CASES["closed_hollow_box"])))
    wall = compile_assembly(body_spec(_context(_CASES["fixed_wall"])))
    assert plate_contact(box)
    assert not plate_contact(wall)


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


def test_the_plate_family_is_migrated():
    """A migration is deliberate: this list changes with each family's commit."""
    assert "flat_plate" in MIGRATED


def test_the_legacy_route_serves_exactly_the_unmigrated_rules():
    """The legacy chain is a phase-1 boundary, not a quiet second table.

    Moving a family must delete its legacy route and update this line; the
    rail and the vessel stay because their inputs are object bindings.
    """
    unmigrated = {rule.name for rule in RULES} - MIGRATED
    assert unmigrated == {"rail_supported", "open_cyl_vessel"}


def test_a_migrated_rule_can_not_take_the_legacy_route():
    """The fixed wall's legacy branch was deleted, not shadowed."""
    rule = next(rule for rule in RULES if rule.name == "fixed_wall")
    with pytest.raises(AssertionError, match="legacy route"):
        _legacy_modes(SimpleNamespace(rule_name=rule.name), None, rule)


def test_every_row_scene_states_a_face_and_a_mass():
    """A row-calibrated family cannot leave the body a faceless mode."""
    load = (_LOAD, resolve_si_material(_LOAD.material))
    contexts = [_context(geom) for geom in _CASES.values()]
    contexts.append(_context(BACKED, load=load))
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


def test_a_shell_rule_states_its_closed_section_and_foot():
    """The loss stages ask the matched rule, not the shape name."""
    vessel = match_rule(_context(_CASES["open_cyl_vessel"]))
    bowl = match_rule(_context(_CASES["thin_bowl_shell"]))
    plate = match_rule(_context(_CASES["flat_plate"]))
    assert vessel.shell_section and vessel.wall_base_foot
    assert bowl.shell_section and not bowl.wall_base_foot
    assert not plate.shell_section and not plate.wall_base_foot


_BODY_DIR = (Path(__file__).resolve().parents[3] / "sensetwin" / "sensors"
             / "audio" / "pbr_engine" / "physics" / "body")
# The coherence weight of a circumferential half-wave still asks what the
# *other* body is. That is an object-to-object binding, and it is recorded
# debt rather than a fact the body may read about itself.
_SHAPE_READER = "body_modes_shapes.py"


def test_the_body_stages_never_read_a_shape_name():
    for path in sorted(_BODY_DIR.glob("*.py")):
        if path.name == _SHAPE_READER:
            continue
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\.shape\b", source), path.name
        assert "SHELLS" not in source, path.name

"""Every shape's scene move matches its recorded bank fingerprint."""
from __future__ import annotations

import numpy as np
import pytest

from body_cases import CASES, RAIL
from scene_records import AFTER, BEFORE, REASON, REPAY, fingerprint
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    body_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
    BodyContext,
    contact_points,
)

_FLOATS = (
    "first_hz", "last_hz", "first_mass", "max_rt60", "pickup_max",
    "gain_max",
)


def _bank(shape: str):
    geom = CASES[shape]
    return compile_body_resonator(resolve_si_material(geom.material), geom)


def _assert_fingerprint(actual: dict, expected: dict) -> None:
    assert actual["modes"] == expected["modes"]
    assert actual["labels"] == expected["labels"]
    for key in _FLOATS:
        assert actual[key] == pytest.approx(
            expected[key], rel=1.0e-6, abs=1.0e-12
        ), key


@pytest.mark.parametrize("shape", sorted(CASES))
def test_current_bank_matches_the_recorded_fingerprint(shape):
    expected = AFTER.get(shape, BEFORE[shape])
    _assert_fingerprint(fingerprint(_bank(shape)), expected)


def test_every_after_entry_is_a_recorded_decision():
    for shape, after in AFTER.items():
        assert shape in BEFORE
        if after == BEFORE[shape]:
            continue
        assert REASON.get(shape), shape
        assert REPAY.get(shape) == "S2", shape


def test_the_rail_family_stays_on_its_coupled_resonator():
    """A rail slab is carried by rail lines, a baseplate and a bench.

    Those are separate objects, and the assembly layer does not bind objects
    to each other yet. The scene resolves one free plate on line supports,
    which cannot carry the bench coordinates the family's resonator couples
    into the slab. The family therefore keeps its resonator until the
    coupling is expressible as an assembly.
    """
    mat = resolve_si_material(RAIL.material)
    context = BodyContext(
        geom=RAIL, mat=mat, points=contact_points(RAIL, None),
        resolved_contact=True,
    )
    rule = body_scene.match_rule(context)
    assert rule.name == "rail_supported" and rule.name not in body_scene.MIGRATED
    table = BodyGeometrySpec(mat.name, "flat_table", 34.56, (1.2, .8, .05))
    coupled = compile_body_resonator(mat, RAIL, table, resolved_contact=True)
    scene = compile_assembly(body_scene.body_spec(context)).bank
    assert "rail_bench" in coupled.labels
    assert len(coupled.labels) > len(scene.labels)

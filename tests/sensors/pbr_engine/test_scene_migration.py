"""Every shape's scene move matches its recorded bank fingerprint."""
from __future__ import annotations

import numpy as np
import pytest

from body_cases import CASES, RAIL
from scene_records import AFTER, BEFORE, REASON, REPAY, fingerprint
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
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


def test_the_rail_slab_scene_no_longer_grounds_its_own_lines():
    """A rail slab is carried by its fixture, so its scene states the lines
    and no foundation: the group's line contact is the only support."""
    mat = resolve_si_material(RAIL.material)
    context = BodyContext(
        geom=RAIL, mat=mat, points=contact_points(RAIL, None),
        resolved_contact=True,
    )
    rule = body_scene.match_rule(context)
    assert rule.name == "rail_supported"
    spec = body_scene.body_spec(context)
    assert all(junction.kind == "glue" for junction in spec.junctions)
    assert all(junction.ports[0] == junction.ports[1]
               for junction in spec.junctions)
    assert spec.name == "rail_supported"
    bank = compile_assembly(spec).bank
    assert bank.frequency_hz.size > 0
    assert np.all(np.isfinite(bank.frequency_hz))

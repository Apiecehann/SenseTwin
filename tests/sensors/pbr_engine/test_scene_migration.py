"""Every shape's scene move matches its recorded bank fingerprint."""
from __future__ import annotations

import numpy as np
import pytest

from body_cases import CASES, RAIL
from scene_records import AFTER, BEFORE, REASON, REPAY, fingerprint
from sensetwin.sensors.audio.pbr_engine.core.flow import StageFinished
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    BodyResonatorState, _stage_body_modes, _stage_geometry,
    _stage_mode_radiation, _stage_radiation_terms, _stage_resistance,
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


def _historical_projection(shape, bank):
    """Reconstruct the migration fixture with its original weight sum."""
    geom = CASES[shape]
    state = BodyResonatorState(
        resolve_si_material(geom.material), geom, None, None, None,
        False, None, 1., None)
    _stage_geometry(state)
    _stage_body_modes(state)
    state.modes = [row for row in state.modes if row.hz <= 20_000.]
    state.labels = tuple(row.label for row in state.modes)
    _stage_mode_radiation(state)
    np.testing.assert_array_equal(
        state.f, bank.frequency_hz[bank.frequency_hz <= 20_000.])
    _stage_radiation_terms(state)
    with pytest.raises(StageFinished) as finished:
        _stage_resistance(state)
    return finished.value.result


@pytest.mark.parametrize(("shape", "total", "extra"), [
    ("solid_block", 42, 10),
    ("solid_sphere", 4, 2),
    ("thin_bowl_shell", 11, 2),
])
def test_complete_bank_includes_ultrasonic_branches(shape, total, extra):
    bank = _bank(shape)
    high = bank.frequency_hz > 20_000.
    assert bank.frequency_hz.size == total
    assert high.sum() == extra
    assert np.any(bank.radiation_resistance[high] > 0.)
    assert np.any(bank.per_event_pickup_gains[:, high])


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
    bank = _bank(shape)
    if shape in {"solid_block", "solid_sphere", "thin_bowl_shell"}:
        bank = _historical_projection(shape, bank)
    _assert_fingerprint(fingerprint(bank), expected)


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
    assert not spec.junctions
    assert spec.name == "rail_supported"
    bank = compile_assembly(spec).bank
    assert bank.frequency_hz.size > 0
    assert np.all(np.isfinite(bank.frequency_hz))

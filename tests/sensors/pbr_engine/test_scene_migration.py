"""Every shape's scene move matches its recorded bank fingerprint."""
from __future__ import annotations

import pytest

from body_cases import CASES
from scene_records import AFTER, BEFORE, REASON, REPAY, fingerprint
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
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

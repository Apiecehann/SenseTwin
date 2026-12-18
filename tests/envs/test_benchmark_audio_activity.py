"""CPU contracts for measured and scripted Bench activity authority."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.sim2real_bench import collector_entities, harness_capture
from sensetwin.envs.sim2real_bench.audio_activity import (
    CONTACT_FORCE_N,
    ROLL_ACTIVITY_RAD_S,
    ROLL_ACTIVITY_SCALE_RAD_S,
    SLIP_ACTIVITY_M_S,
    ContactPairSample,
    activity_score,
)
from sensetwin.envs.sim2real_bench.audio_impact import ContactImpactDetector

ACTIVITY_FUNCTIONS = (
    collector_entities.activity,
    harness_capture.activity,
)


def _sample(*, slip=0.0, rolling=0.0, force=5.0, occupied=True, valid=True):
    return ContactPairSample(
        0.0, "pair", force, 0.0, slip, occupied, valid, rolling,
    )


@pytest.mark.parametrize("detector", (False, True), ids=("pure", "detector"))
@pytest.mark.parametrize(
    ("slip", "rolling", "expected"),
    (
        (0.0, 0.008, 0.2),
        (0.0, 0.0, 0.0),
        (0.03, 0.0, 0.2),
        (0.03, 0.008, 0.2),
        (0.06, 0.008, 0.4),
        (0.0, 0.002, 0.0),
        (0.0, 0.04, 1.0),
        (0.0, 1.0, 1.0),
    ),
)
def test_contact_activity_is_max_of_slip_and_rolling(
    detector, slip, rolling, expected,
) -> None:
    sample = _sample(slip=slip, rolling=rolling)

    score = (
        ContactImpactDetector().activity(sample)
        if detector else activity_score(sample)
    )

    assert score == pytest.approx(expected)


@pytest.mark.parametrize("detector", (False, True), ids=("pure", "detector"))
@pytest.mark.parametrize("rolling", (-0.001, float("nan"), float("inf")))
def test_invalid_rolling_fails_closed(detector, rolling: float) -> None:
    sample = _sample(rolling=rolling)

    score = (
        ContactImpactDetector().activity(sample)
        if detector else activity_score(sample)
    )

    assert score == 0.0
    if detector:
        assert ContactImpactDetector().observe(sample) is None


@pytest.mark.parametrize("detector", (False, True), ids=("pure", "detector"))
@pytest.mark.parametrize(
    "changes",
    (
        {"force": 0.2},
        {"occupied": False},
        {"valid": False},
    ),
)
def test_activity_requires_valid_positive_contact(detector, changes) -> None:
    sample = _sample(rolling=0.008, **changes)

    score = (
        ContactImpactDetector().activity(sample)
        if detector else activity_score(sample)
    )

    assert score == 0.0


def test_stable_held_sample_is_silent() -> None:
    detector = ContactImpactDetector()

    assert detector.observe(_sample(rolling=0.0)) is None
    assert detector.activity(_sample(rolling=0.0)) == 0.0


def test_rolling_constants_and_default_field_match_contract() -> None:
    positional = ContactPairSample(0.0, "pair", 5.0, 0.0, 0.0, True)

    assert CONTACT_FORCE_N == 0.25
    assert SLIP_ACTIVITY_M_S == 0.025
    assert ROLL_ACTIVITY_RAD_S == 0.002
    assert ROLL_ACTIVITY_SCALE_RAD_S == 0.04
    assert positional.rolling_speed_rad_s == 0.0


@pytest.mark.parametrize(
    "activity",
    ACTIVITY_FUNCTIONS,
    ids=("collector_entities", "harness_capture"),
)
@pytest.mark.parametrize(
    ("custom_activity", "measured", "expected"),
    (
        (0.55, 0.0, 0.0),
        (0.55, 0.2, 0.55),
        (0.1, 0.6, 0.6),
        (0.0, 0.2, 0.2),
        (0.0, 0.0, 0.0),
        (0.55, -0.2, 0.0),
        (0.55, 1.4, 1.0),
        (1.4, 0.2, 1.0),
    ),
)
def test_activity_requires_measured_motion_and_clamps(
    activity,
    custom_activity: float,
    measured: float,
    expected: float,
) -> None:
    ctx = SimpleNamespace(custom_activity=custom_activity)

    score = activity(ctx, force=123.0, speed=9.0, slip=measured)

    assert score == pytest.approx(expected)


@pytest.mark.parametrize(
    "activity",
    ACTIVITY_FUNCTIONS,
    ids=("collector_entities", "harness_capture"),
)
def test_activity_ignores_force_and_speed_diagnostics(activity) -> None:
    ctx = SimpleNamespace(custom_activity=0.55)

    quiet = activity(ctx, force=0.0, speed=0.0, slip=0.2)
    diagnostic = activity(ctx, force=1e9, speed=1e9, slip=0.2)

    assert quiet == pytest.approx(0.55)
    assert diagnostic == pytest.approx(quiet)

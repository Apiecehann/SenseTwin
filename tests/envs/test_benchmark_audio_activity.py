"""CPU contracts for measured and scripted Bench activity authority."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.sim2real_bench import collector_entities, harness_capture

ACTIVITY_FUNCTIONS = (
    collector_entities.activity,
    harness_capture.activity,
)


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

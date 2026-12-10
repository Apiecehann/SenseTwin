"""The robot source slot records provenance without changing observations."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
    RobotSourceSlot,
)


def _slot(**overrides) -> RobotSourceSlot:
    values = dict(
        source_id="robot-1",
        object_id="arm",
        port="arm.wrist",
        time_s=0.25,
        provenance="authored_pose",
    )
    values.update(overrides)
    return RobotSourceSlot(**values)


def _assert_same_observation_fields(before, after) -> None:
    for item in fields(before):
        if item.name != "robot_source":
            _assert_field_value(getattr(before, item.name),
                                getattr(after, item.name))


def _assert_field_value(expected, actual) -> None:
    if isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def test_an_observation_has_no_robot_source_by_default():
    observation = CausalSceneObservation("impact", 1.0, 48000, 1)
    assert observation.robot_source is None


def test_a_valid_robot_source_slot_is_retained():
    slot = _slot()
    observation = CausalSceneObservation("impact", 1.0, 48000, 1,
                                         robot_source=slot)
    assert observation.robot_source is slot
    assert observation.robot_source.source_id == "robot-1"
    assert observation.robot_source.object_id == "arm"
    assert observation.robot_source.port == "arm.wrist"
    assert observation.robot_source.time_s == 0.25
    assert observation.robot_source.provenance == "authored_pose"


@pytest.mark.parametrize("name", (
    "source_id", "object_id", "port", "provenance",
))
@pytest.mark.parametrize("value", ("", "   ", None, 7))
def test_a_robot_source_identity_must_be_non_empty(name, value):
    with pytest.raises(ValueError, match=name):
        _slot(**{name: value})


@pytest.mark.parametrize("time_s", (-0.01, float("nan"), float("inf"),
                                    float("-inf")))
def test_a_robot_source_time_must_be_finite_and_non_negative(time_s):
    with pytest.raises(ValueError, match="time"):
        _slot(time_s=time_s)


def test_a_robot_source_slot_is_frozen():
    with pytest.raises(FrozenInstanceError):
        _slot().source_id = "robot-2"


def test_a_robot_source_does_not_change_existing_observation_fields():
    observation = CausalSceneObservation(
        "impact", 1.0, 8, 3,
        load_n_48k=np.array([0.0, 1.0, 0.0]),
        events=[DiscreteStrikeEvent(0.1, 0.01)],
        provenance_note="telemetry",
    )
    with_source = replace(observation, robot_source=_slot())
    _assert_same_observation_fields(observation, with_source)

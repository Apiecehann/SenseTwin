"""Computed-effort safety and optional contact-ceiling regressions."""

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.cfg_manipulation import ManipulationTaskCfg
from sensetwin.envs.controllers.scripted_grip import (
    GRIP_FAILURE_EFFORT,
    GRIP_FAILURE_INVALID,
)
from test_scripted_grip_safety import FakeEnv, FakeRobot, _controller, _step


def _computed_robot(load, effort, limits=(100.0, 100.0)):
    robot = FakeRobot([350.0, 0.0], load, efforts=limits)
    robot.data.computed_torque = SimpleNamespace(
        torch=torch.tensor(effort, dtype=torch.float32).reshape(1, -1)
    )
    return robot


@pytest.mark.parametrize("computed", [True, False], ids=["computed", "legacy"])
def test_effort_trip_uses_computed_or_legacy_load(computed):
    robot = (
        _computed_robot([0.36, 0.0], [101.0, 0.0])
        if computed
        else FakeRobot([350.0, 0.0], [101.0, 0.0])
    )
    env = FakeEnv(robot, [2.0, 2.0])
    controller = _controller(env)
    assert _step(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_failed.tolist() == [True]
    assert controller._grip_reason.tolist() == [GRIP_FAILURE_EFFORT]


@pytest.mark.parametrize("effort", [float("nan"), float("inf")])
def test_nonfinite_computed_effort_fails_closed(effort):
    env = FakeEnv(
        _computed_robot([0.36, 0.0], [effort, 0.0]), [2.0, 2.0]
    )
    controller = _controller(env)
    assert _step(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_reason.tolist() == [GRIP_FAILURE_INVALID]


def test_contact_ceiling_config_is_optional_float():
    field = ManipulationTaskCfg.__dataclass_fields__[
        "grasp_contact_force_max"
    ]
    assert ManipulationTaskCfg().grasp_contact_force_max is None
    assert field.type == "float | None"

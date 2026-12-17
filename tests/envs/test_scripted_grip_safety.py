"""Bare-finger grip hysteresis, safety trips, and pad-path regressions."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.envs.controllers.scripted_grip import (
    GRIP_FAILURE_CONTACT,
    GRIP_FAILURE_EFFORT,
    GRIP_FAILURE_INVALID,
    contact_hysteresis_step,
    grip_safety_trip,
)
from sensetwin.envs.controllers.scripted_phases import _Gripper, _Phase


def _view(value: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(torch=value)


class FakeRobot:
    def __init__(self, stiffness, loads, efforts=(100.0, 100.0)) -> None:
        self.stiffness = torch.tensor(
            stiffness, dtype=torch.float32
        ).reshape(1, -1)
        self.efforts = torch.tensor(efforts, dtype=torch.float32).reshape(1, -1)
        self.loads = torch.tensor(loads, dtype=torch.float32).reshape(1, -1)
        self.data = SimpleNamespace(
            joint_stiffness=_view(self.stiffness),
            joint_effort_limits=_view(self.efforts),
            joint_pos=_view(torch.zeros((1, self.stiffness.shape[-1]))),
        )


class FakeEnv:
    def __init__(self, robot, contact, pad=None, contact_max=None) -> None:
        self.num_envs = 1
        self.device = "cpu"
        self.scene = {"robot": robot}
        self.finger_joint_ids = tuple(range(robot.stiffness.shape[-1]))
        self.cfg = SimpleNamespace(
            grasp_press=0.002,
            grasp_fraction=0.5,
            grasp_contact_force_max=contact_max,
        )
        self.contact = torch.tensor(contact, dtype=torch.float32).reshape(1, -1)
        self.pad = None if pad is None else torch.tensor(pad).reshape(1, -1)

    def jaw_forces(self):
        return self.contact

    def hand_forces(self):
        return torch.zeros((self.num_envs, 1))

    def pad_presses(self):
        return self.pad


def _controller(env: FakeEnv) -> PickPlaceScriptedController:
    controller = PickPlaceScriptedController()
    count = env.num_envs
    jaws = len(env.finger_joint_ids)
    controller._finger_joint_ids = env.finger_joint_ids
    controller._gripper_width = torch.full((count,), 0.0)
    controller.gripper_action = SimpleNamespace(
        open_width=0.04, closed_width=0.0
    )
    controller._grasped = torch.zeros(count, dtype=torch.bool)
    controller._grip_failed = torch.zeros(count, dtype=torch.bool)
    controller._grip_reason = torch.zeros(count, dtype=torch.int32)
    controller._contact_entered = torch.zeros((count, jaws), dtype=torch.bool)
    controller._contact_steps = torch.zeros((count, jaws), dtype=torch.int32)
    controller._contact_seen = torch.zeros((count, jaws), dtype=torch.bool)
    controller._centering_direction = torch.zeros(count, dtype=torch.int8)
    controller._centering_bias = torch.zeros(count)
    controller._close_complete = torch.zeros(count, dtype=torch.bool)
    controller._grasp_steps = torch.zeros(count, dtype=torch.int32)
    controller._touched = torch.zeros(count, dtype=torch.bool)
    controller._resolve_grip_criterion(env, env.scene["robot"])
    _apply_loads(controller, env)
    return controller


def _apply_loads(controller, env) -> None:
    robot = env.scene["robot"]
    stiffness = env.scene["robot"].stiffness
    safe = torch.where(stiffness > 0, stiffness, torch.ones_like(stiffness))
    realised = controller._gripper_width[:, None] + robot.loads / safe
    env.scene["robot"].data.joint_pos.torch = realised


def _step(controller, env):
    phase = _Phase("close", "current", _Gripper.CLOSE, hold_steps=1)
    return controller._gripper_channel(phase, env)


def test_contact_hysteresis_is_independent_and_non_mutating():
    force = torch.tensor([[1.0, 0.4]])
    entered = torch.tensor([[False, True]])
    steps = torch.tensor([[2, 2]])
    new_entered, new_steps = contact_hysteresis_step(force, entered, steps)
    assert new_entered.tolist() == [[True, False]]
    assert new_steps.tolist() == [[3, 0]]
    assert entered.tolist() == [[False, True]]
    held = contact_hysteresis_step(torch.tensor([[0.75, 0.0]]),
                                   new_entered, new_steps)
    assert held[0].tolist() == [[True, False]]


def test_safety_trip_distinguishes_contact_effort_and_invalid():
    contact = torch.tensor([[2.0, 101.0], [2.0, 2.0], [2.0, 2.0]])
    load = torch.tensor([[2.0, 2.0], [101.0, 2.0], [float("nan"), 2.0]])
    trip, reason = grip_safety_trip(
        contact, load, torch.full((3, 2), 100.0), None, load=load
    )
    assert trip.tolist() == [True, True, True]
    assert reason.tolist() == [
        GRIP_FAILURE_CONTACT,
        GRIP_FAILURE_EFFORT,
        GRIP_FAILURE_INVALID,
    ]


def test_passive_mimic_does_not_halve_the_active_threshold():
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.36, 0.0]), [2.0, 2.0])
    controller = _controller(env)
    assert controller.grasp_force == pytest.approx(0.35)
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grasped.tolist() == [True]


def test_passive_zero_effort_limit_does_not_trip_the_driven_grip():
    robot = FakeRobot([350.0, 0.0], [0.36, 0.0], efforts=(100.0, 0.0))
    env = FakeEnv(robot, [2.0, 2.0])
    controller = _controller(env)
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grip_failed.tolist() == [False]
    assert controller._grasped.tolist() == [True]


@pytest.mark.parametrize("contact", [[0.0, 2.0], [2.0, 0.0]])
def test_one_sided_contact_never_verifies(contact):
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.35, 0.0]), contact)
    controller = _controller(env)
    for _ in range(5):
        _step(controller, env)
    assert controller._grasped.tolist() == [False]


def test_two_driven_fingers_require_both_active_loads():
    robot = FakeRobot([350.0, 350.0], [0.36, 0.0])
    env = FakeEnv(robot, [2.0, 2.0])
    controller = _controller(env)
    for _ in range(3):
        _step(controller, env)
    assert controller._grasped.tolist() == [False]
    robot.loads[:] = torch.tensor([[0.36, 0.71]])
    controller._grasp_steps.zero_()
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grasped.tolist() == [True]


def test_active_load_is_not_mirrored_or_averaged():
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.71, 0.0]), [2.0, 2.0])
    controller = _controller(env)
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grasped.tolist() == [True]


@pytest.mark.parametrize(
    "contact,load,reason",
    [
        ([101.0, 2.0], [0.35, 0.0], GRIP_FAILURE_CONTACT),
        ([2.0, 2.0], [101.0, 0.0], GRIP_FAILURE_EFFORT),
        ([float("nan"), 2.0], [0.35, 0.0], GRIP_FAILURE_INVALID),
        ([float("inf"), 2.0], [0.35, 0.0], GRIP_FAILURE_INVALID),
        ([2.0, 2.0], [float("inf"), 0.0], GRIP_FAILURE_INVALID),
        ([2.0, 2.0], [float("nan"), 0.0], GRIP_FAILURE_INVALID),
    ],
)
def test_trip_opens_immediately_and_latches(contact, load, reason):
    env = FakeEnv(FakeRobot([350.0, 0.0], load), contact)
    controller = _controller(env)
    assert _step(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_failed.tolist() == [True]
    assert controller._grip_reason.tolist() == [reason]
    assert controller._close_complete.tolist() == [True]
    assert controller.finished
    env.contact = torch.tensor([[2.0, 2.0]])
    assert _step(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_reason.tolist() == [reason]


@pytest.mark.parametrize("maximum", [float("nan"), float("inf"), 0.35, -1.0])
def test_configured_contact_ceiling_must_be_finite_and_above_enter(maximum):
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.35, 0.0]),
                  [2.0, 2.0], contact_max=maximum)
    with pytest.raises(ValueError, match="grasp_contact_force_max"):
        _controller(env)


def test_configured_contact_ceiling_overrides_effort_fallback():
    env = FakeEnv(
        FakeRobot([350.0, 0.0], [0.36, 0.0]),
        [8.0, 2.0],
        contact_max=10.0,
    )
    controller = _controller(env)
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grasped.tolist() == [True]
    env.contact = torch.tensor([[11.0, 2.0]])
    assert _step(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_reason.tolist() == [GRIP_FAILURE_CONTACT]


def test_pad_path_ignores_bare_finger_safety_and_keeps_depth_criterion():
    env = FakeEnv(
        FakeRobot([350.0, 0.0], [1000.0, 0.0]),
        [float("nan"), float("inf")],
        pad=[0.0001, 0.0001],
    )
    controller = _controller(env)
    for _ in range(3):
        _step(controller, env)
    assert controller._grip_failed.tolist() == [False]
    assert controller._grasped.tolist() == [True]


def test_single_pad_still_cannot_verify_a_two_sided_grip():
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.35, 0.0]),
                  [2.0, 2.0], pad=[0.0001])
    controller = _controller(env)
    for _ in range(3):
        _step(controller, env)
    assert controller._grasped.tolist() == [False]


def test_reset_clears_failure_and_contact_history():
    env = FakeEnv(FakeRobot([350.0, 0.0], [101.0, 0.0]), [2.0, 2.0])
    controller = _controller(env)
    controller.tool = object()
    _step(controller, env)
    controller.reset()
    assert controller._grip_failed is None
    assert controller._contact_steps is controller._contact_seen is None
    assert controller.grasp_contact_force_max is None
    fresh = FakeEnv(FakeRobot([350.0, 0.0], [0.36, 0.0]), [2.0, 2.0])
    controller = _controller(fresh)
    for _ in range(3):
        _apply_loads(controller, fresh)
        _step(controller, fresh)
    assert controller._grasped.tolist() == [True]


def test_all_failed_close_is_terminal_but_mixed_batch_can_advance():
    robot = FakeRobot([350.0, 350.0], [0.36, 0.36])
    robot.stiffness = robot.stiffness.repeat(2, 1)
    robot.efforts = robot.efforts.repeat(2, 1)
    robot.loads = robot.loads.repeat(2, 1)
    robot.data.joint_stiffness.torch = robot.stiffness
    robot.data.joint_effort_limits.torch = robot.efforts
    env = FakeEnv(robot, [2.0, 2.0])
    env.num_envs = 2
    env.contact = torch.tensor([[2.0, 2.0], [200.0, 2.0]])
    controller = _controller(env)
    for _ in range(3):
        _apply_loads(controller, env)
        _step(controller, env)
    assert controller._grip_failed.tolist() == [False, True]
    controller._phase_index = 2
    controller._phase_goal = torch.zeros((2, 3))
    phase = _Phase("close", "current", _Gripper.CLOSE,
                   hold_steps=1, until_grasped=True)
    controller._advance_if_done(phase, torch.zeros((2, 3)))
    assert controller.phase == "lift"
    env.contact[0] = 200.0
    robot.loads[1] = 101.0
    controller._phase_index = 2
    controller._phase_steps = 0
    controller._grip_failed.zero_()
    controller._close_complete.zero_()
    _apply_loads(controller, env)
    _step(controller, env)
    assert controller.finished
    controller._advance_if_done(phase, torch.zeros((2, 3)))
    assert controller.phase == "close"

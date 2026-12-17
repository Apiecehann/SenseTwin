"""Contact-limit debounce and gripper-specific safety fallback regressions."""

from types import SimpleNamespace

import torch

from sensetwin.envs.controllers.scripted_grip import (
    GRIP_FAILURE_CONTACT,
    GRIP_FAILURE_EFFORT,
    GRIP_FAILURE_INVALID,
    GRIP_FAILURE_NONE,
    GRIPPER_CONTACT_LIMIT_STEPS,
    grip_safety_trip,
)
from test_scripted_grip_safety import FakeEnv, FakeRobot, _controller


def _trip(contact, effort, count, *, fallback=True, maximum=10.0):
    return grip_safety_trip(
        torch.tensor([contact], dtype=torch.float32),
        torch.tensor([effort], dtype=torch.float32),
        torch.tensor([[100.0]], dtype=torch.float32),
        maximum,
        count,
        contact_effort_fallback=fallback,
    )


def test_contact_limit_requires_three_consecutive_steps():
    count = torch.zeros(1, dtype=torch.int32)
    for expected in range(1, GRIPPER_CONTACT_LIMIT_STEPS + 1):
        trip, reason, count = _trip([11.0], [0.0], count)
        assert count.item() == expected
        assert trip.item() == (expected == GRIPPER_CONTACT_LIMIT_STEPS)
        assert reason.item() == (
            GRIP_FAILURE_CONTACT
            if expected == GRIPPER_CONTACT_LIMIT_STEPS
            else GRIP_FAILURE_NONE
        )


def test_safe_contact_step_resets_debounce_count():
    count = torch.zeros(1, dtype=torch.int32)
    for _ in range(GRIPPER_CONTACT_LIMIT_STEPS - 1):
        _, _, count = _trip([11.0], [0.0], count)
    trip, _, count = _trip([2.0], [0.0], count)
    assert not trip.item()
    assert count.item() == 0
    for _ in range(GRIPPER_CONTACT_LIMIT_STEPS - 1):
        trip, _, count = _trip([11.0], [0.0], count)
        assert not trip.item()
    trip, reason, count = _trip([11.0], [0.0], count)
    assert trip.item()
    assert reason.item() == GRIP_FAILURE_CONTACT


def test_alternating_jaw_violations_do_not_share_debounce_counts():
    count = torch.zeros((1, 2), dtype=torch.int32)
    for contact in ([11.0, 2.0], [2.0, 11.0], [11.0, 2.0]):
        trip, _, count = _trip(contact, [0.0, 0.0], count)
        assert not trip.item()
    assert count.tolist() == [[1, 0]]
    trip, _, count = _trip([2.0, 11.0], [0.0, 0.0], count)
    assert not trip.item()
    assert count.tolist() == [[0, 1]]


def test_effort_and_invalid_trips_remain_immediate():
    count = torch.zeros(1, dtype=torch.int32)
    trip, reason, count = _trip([11.0], [101.0], count)
    assert trip.item()
    assert reason.item() == GRIP_FAILURE_EFFORT
    assert count.item() == 1
    trip, reason, _ = _trip([11.0], [float("nan")], count)
    assert trip.item()
    assert reason.item() == GRIP_FAILURE_INVALID


def test_disabled_contact_fallback_counts_no_contact_violation():
    count = torch.zeros(1, dtype=torch.int32)
    trip, reason, count = _trip(
        [101.0], [0.0], count, fallback=False, maximum=None
    )
    assert not trip.item()
    assert reason.item() == GRIP_FAILURE_NONE
    assert count.item() == 0


def test_safety_trip_distinguishes_contact_effort_and_invalid():
    contact = torch.tensor([[2.0, 101.0], [2.0, 2.0], [2.0, 2.0]])
    load = torch.tensor([[2.0, 2.0], [101.0, 2.0], [float("nan"), 2.0]])
    trip, reason, count = grip_safety_trip(
        contact,
        load,
        torch.full((3, 2), 100.0),
        None,
        torch.zeros((3, 2), dtype=torch.int32),
        load=load,
    )
    assert trip.tolist() == [False, True, True]
    assert reason.tolist() == [
        GRIP_FAILURE_NONE,
        GRIP_FAILURE_EFFORT,
        GRIP_FAILURE_INVALID,
    ]
    assert count.tolist() == [[0, 1], [0, 0], [0, 0]]


def test_controller_uses_robotiq_specific_contact_fallback():
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.36, 0.0]), [2.0, 2.0])
    controller = _controller(env)
    env.robot_profile = SimpleNamespace(gripper_kind="robotiq")
    forces = torch.tensor([[101.0, 2.0]])
    load = torch.tensor([[0.36, 0.0]])
    for _ in range(GRIPPER_CONTACT_LIMIT_STEPS):
        controller._update_bare_grip(env, forces, load)
    assert not controller._grip_failed.item()
    assert controller._contact_over_steps.max().item() == 0


def test_controller_retains_panda_effort_contact_fallback():
    env = FakeEnv(FakeRobot([350.0, 0.0], [0.36, 0.0]), [2.0, 2.0])
    controller = _controller(env)
    forces = torch.tensor([[101.0, 2.0]])
    load = torch.tensor([[0.36, 0.0]])
    for _ in range(GRIPPER_CONTACT_LIMIT_STEPS):
        controller._update_bare_grip(env, forces, load)
    assert controller._grip_failed.item()
    assert controller._grip_reason.item() == GRIP_FAILURE_CONTACT

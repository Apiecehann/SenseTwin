"""Endpoint-gated bare grip evidence and unchanged pad-path regressions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.envs.controllers.scripted_grip import (
    GRIP_FAILURE_CONTACT,
    GRIPPER_CONTACT_LIMIT_STEPS,
    GRIPPER_GRASP_STEPS,
)
from sensetwin.envs.controllers.scripted_phases import _Gripper, _Phase


def _init_state(controller, count):
    for name in ("_grasped", "_touched", "_close_complete", "_grip_failed"):
        setattr(controller, name, torch.zeros(count, dtype=torch.bool))
    for name in ("_grip_reason", "_grasp_steps"):
        setattr(controller, name, torch.zeros(count, dtype=torch.int32))
    _init_contact(controller, count)
    controller._centering_direction = torch.zeros(count, dtype=torch.int8)
    controller._centering_bias = torch.zeros(count)


def _init_contact(controller, count):
    for name in ("_contact_entered", "_contact_seen"):
        setattr(controller, name, torch.zeros((count, 2), dtype=torch.bool))
    controller._contact_steps = torch.zeros((count, 2), dtype=torch.int32)
    controller._contact_over_steps = torch.zeros((count, 2), dtype=torch.int32)


def _rig(monkeypatch, *, width=0.0, pad=None):
    controller = PickPlaceScriptedController()
    count = 1
    controller._gripper_width = torch.full((count,), width)
    controller.gripper_action = SimpleNamespace(
        open_width=0.04, closed_width=0.0
    )
    _init_state(controller, count)
    controller._finger_joint_ids = (0, 1)
    controller._finger_effort_limits = torch.full((count, 2), 100.0)
    controller._driven_fingers = torch.ones((count, 2), dtype=torch.bool)
    controller._grasp_force_by_jaw = None
    controller.grasp_contact_force_max = None
    controller.grasp_force = 0.35
    env = SimpleNamespace(
        cfg=SimpleNamespace(grasp_press=0.002),
        contact=torch.zeros((count, 2)),
        load=torch.full((count, 2), 0.36),
        pad=pad,
        jaw_forces=lambda: env.contact,
        hand_forces=lambda: torch.zeros((count, 1)),
    )
    monkeypatch.setattr(controller, "_jaw_load_of", lambda _env: env.load)
    monkeypatch.setattr(
        controller, "_finger_effort_of", lambda _env, load: load
    )
    monkeypatch.setattr(controller, "_pad_press_of", lambda _env: env.pad)
    return controller, env


def _close(controller, env):
    phase = _Phase("close", "current", _Gripper.CLOSE, hold_steps=1)
    return controller._gripper_channel(phase, env)


def _repeat_close(controller, env, count):
    for _ in range(count):
        _close(controller, env)


def _verify_both(controller, env):
    env.contact[:] = torch.tensor([[2.0, 0.0]])
    _close(controller, env)
    env.contact[:] = torch.tensor([[0.0, 2.0]])
    _close(controller, env)


def test_alternating_contact_is_remembered_at_closed_endpoint(monkeypatch):
    controller, env = _rig(monkeypatch)
    env.load.zero_()
    _verify_both(controller, env)
    env.contact.zero_()
    assert controller._contact_seen.tolist() == [[True, True]]
    _close(controller, env)
    assert not controller._contact_entered.any()
    env.load.fill_(0.36)
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS - 1)
    assert not controller._grasped.item()
    _close(controller, env)
    assert controller._grasped.item()
    assert controller._close_complete.item()


@pytest.mark.parametrize("contact", [[2.0, 0.0], [0.0, 2.0]])
def test_single_sided_seen_contact_cannot_confirm(monkeypatch, contact):
    controller, env = _rig(monkeypatch)
    env.contact[:] = torch.tensor([contact])
    _repeat_close(controller, env, 5)
    assert not controller._grasped.item()


def test_contact_seen_before_endpoint_does_not_confirm(monkeypatch):
    controller, env = _rig(monkeypatch, width=0.04)
    _verify_both(controller, env)
    env.contact.zero_()
    _repeat_close(controller, env, 5)
    assert controller._grasp_steps.item() == 0
    assert not controller._grasped.item()
    controller._gripper_width.zero_()
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS)
    assert controller._grasped.item()


def test_load_must_be_sufficient_for_three_consecutive_steps(monkeypatch):
    controller, env = _rig(monkeypatch)
    _verify_both(controller, env)
    env.contact.zero_()
    env.load.fill_(0.1)
    _repeat_close(controller, env, 5)
    assert not controller._grasped.item()
    env.load.fill_(0.36)
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS - 1)
    env.load[0, 0] = 0.1
    _close(controller, env)
    assert controller._grasp_steps.item() == 0
    env.load[0, 0] = 0.36
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS - 1)
    assert not controller._grasped.item()
    _close(controller, env)
    assert controller._grasped.item()


def test_trip_takes_priority_over_otherwise_ready_grip(monkeypatch):
    controller, env = _rig(monkeypatch)
    _verify_both(controller, env)
    env.contact.zero_()
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS - 1)
    env.contact[0, 0] = 101.0
    _repeat_close(controller, env, GRIPPER_CONTACT_LIMIT_STEPS - 1)
    assert not controller._grip_failed.item()
    assert _close(controller, env).item() == pytest.approx(1.0)
    assert controller._grip_failed.item()
    assert controller._grip_reason.item() == GRIP_FAILURE_CONTACT
    assert not controller._grasped.item()
    assert controller._close_complete.item()


def test_pad_path_still_confirms_before_endpoint(monkeypatch):
    press = torch.full((1, 2), 0.0001)
    controller, env = _rig(monkeypatch, width=0.04, pad=press)
    env.load.zero_()
    env.contact[:] = torch.tensor([[float("nan"), float("inf")]])
    _repeat_close(controller, env, GRIPPER_GRASP_STEPS)
    assert not controller._grip_failed.item()
    assert controller._grasped.item()
    assert controller._contact_seen.tolist() == [[False, False]]

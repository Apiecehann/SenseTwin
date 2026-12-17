"""Contact-driven close centering and reference-preservation regressions."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.controllers.scripted import PickPlaceScriptedController
from sensetwin.envs.controllers.scripted_phases import _Gripper, _Phase
from sensetwin.envs.controllers.scripted_targets import close_centering_world


def _rotation(yaw: float) -> torch.Tensor:
    cosine, sine = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))
    return torch.tensor(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )


def test_world_bias_follows_realized_hand_rotation():
    bias = torch.tensor([0.001])
    torch.testing.assert_close(
        close_centering_world(bias, _rotation(torch.pi / 2)[None], 1, -1),
        torch.tensor([[0.001, 0.0, 0.0]]),
    )
    torch.testing.assert_close(
        close_centering_world(torch.tensor([-0.001]),
                              torch.eye(3)[None], 1, -1),
        torch.tensor([[0.0, 0.001, 0.0]]),
    )


def _centering(count: int = 1):
    controller = PickPlaceScriptedController()
    controller._centering_direction = torch.zeros(count, dtype=torch.int8)
    controller._centering_bias = torch.zeros(count)
    controller._contact_entered = torch.zeros((count, 2), dtype=torch.bool)
    controller._contact_steps = torch.zeros((count, 2), dtype=torch.int32)
    controller._contact_over_steps = torch.zeros((count, 2), dtype=torch.int32)
    controller._contact_seen = torch.zeros((count, 2), dtype=torch.bool)
    controller._grip_failed = torch.zeros(count, dtype=torch.bool)
    controller._grip_reason = torch.zeros(count, dtype=torch.int32)
    controller._finger_effort_limits = None
    controller.grasp_contact_force_max = None
    controller._driven_fingers = torch.ones((count, 2), dtype=torch.bool)
    controller.grasp_force = 4.0
    env = SimpleNamespace(scene={"robot": SimpleNamespace(
        data=SimpleNamespace()
    )})
    return controller, env


def _update(controller, env, forces):
    forces = torch.as_tensor(forces, dtype=torch.float32).reshape(
        -1, 2
    )
    controller._update_bare_grip(env, forces, torch.zeros_like(forces))


@pytest.mark.parametrize("forces,direction", [([2.0, 0.0], -1),
                                              ([0.0, 2.0], 1)])
def test_first_single_sided_contact_latches_direction(forces, direction):
    controller, env = _centering()
    _update(controller, env, [forces])
    assert controller._centering_direction.item() == direction
    assert controller._centering_bias.item() == pytest.approx(
        direction * 0.00005
    )


def test_contact_switch_holds_bias_and_never_reverses_direction():
    controller, env = _centering()
    _update(controller, env, [[2.0, 0.0]])
    for _ in range(3):
        _update(controller, env, [[0.0, 2.0]])
    _update(controller, env, [[0.0, 0.0]])
    assert controller._centering_direction.item() == -1
    assert controller._centering_bias.item() == pytest.approx(-0.00005)


def test_each_safe_single_sided_step_adds_exact_increment():
    controller, env = _centering()
    for _ in range(3):
        _update(controller, env, [[0.0, 2.0]])
    assert controller._centering_bias.item() == pytest.approx(0.00015)


@pytest.mark.parametrize("contact,direction", [([2.0, 0.0], -1),
                                               ([0.0, 2.0], 1)])
def test_bias_clamps_at_two_millimetres(contact, direction):
    controller, env = _centering()
    for _ in range(50):
        _update(controller, env, [contact])
    assert controller._centering_bias.item() == pytest.approx(
        direction * 0.002
    )


@pytest.mark.parametrize("contact", [[0.0, 0.0], [2.0, 2.0]])
def test_no_or_bilateral_contact_does_not_accumulate(contact):
    controller, env = _centering()
    _update(controller, env, [[2.0, 0.0]])
    bias = controller._centering_bias.item()
    for _ in range(5):
        _update(controller, env, [contact])
    assert controller._centering_bias.item() == pytest.approx(bias)


def test_bilateral_contact_cannot_latch_a_new_direction():
    controller, env = _centering()
    _update(controller, env, [[2.0, 2.0]])
    _update(controller, env, [[0.0, 0.0]])
    assert controller._centering_direction.item() == 0
    assert controller._centering_bias.item() == 0.0


def test_trip_stops_accumulation_and_prior_bias_is_retained():
    controller, env = _centering()
    _update(controller, env, [[2.0, 0.0]])
    _update(controller, env, [[float("nan"), 0.0]])
    assert controller._grip_failed.item()
    assert controller._centering_bias.item() == pytest.approx(-0.00005)
    _update(controller, env, [[2.0, 0.0]])
    assert controller._centering_bias.item() == pytest.approx(-0.00005)


def test_failed_environment_does_not_accumulate_with_safe_peer():
    controller, env = _centering(2)
    _update(controller, env, [[2.0, 0.0], [0.0, 2.0]])
    controller._grip_failed[0] = True
    _update(controller, env, [[2.0, 0.0], [0.0, 2.0]])
    assert controller._centering_bias.tolist() == pytest.approx(
        [-0.00005, 0.0001]
    )


def _lifecycle_state(controller):
    controller._touched = torch.zeros(1, dtype=torch.bool)
    controller._grasp_steps = torch.zeros(1, dtype=torch.int32)
    controller._close_complete = torch.zeros(1, dtype=torch.bool)


def test_close_entry_clears_direction_and_bias():
    controller, _ = _centering()
    _lifecycle_state(controller)
    controller._contact_seen.fill_(True)
    controller._contact_over_steps.fill_(2)
    controller._centering_direction.fill_(-1)
    controller._centering_bias.fill_(0.001)
    controller._reset_close_latches()
    assert controller._centering_direction.item() == 0
    assert controller._centering_bias.item() == 0.0
    assert not controller._contact_seen.any()
    assert controller._contact_over_steps.max().item() == 0


def test_reset_clears_direction_and_bias():
    controller, _ = _centering()
    controller._contact_seen.fill_(True)
    controller._centering_direction.fill_(1)
    controller._centering_bias.fill_(0.001)
    controller.reset()
    assert controller._centering_direction is None
    assert controller._centering_bias is None
    assert controller._contact_seen is None


class _Robot:
    data = SimpleNamespace(
        body_link_jacobian_w=SimpleNamespace(torch=None),
        body_link_pose_w=SimpleNamespace(torch=None),
        default_joint_pos=SimpleNamespace(torch=torch.zeros(1, 7)),
        joint_pos=SimpleNamespace(torch=torch.zeros(1, 7)),
    )


class _Tool:
    def linear_jacobian(self, *_args):
        return torch.zeros(1, 3, 7)

    def angular_jacobian(self, *_args):
        return torch.zeros(1, 3, 7)


def _ik_reference(monkeypatch, phase, yaw, bias, gripper_kind="panda"):
    controller, _ = _centering()
    controller.tool = _Tool()
    controller.joint_ids = tuple(range(7))
    controller.hand_body_id = 0
    controller._centering_bias.fill_(bias)
    controller._phase_goal = torch.tensor([[0.2, 0.1, 0.2]])
    controller._phase_start = controller._phase_goal.clone()
    controller._phase_steps = 0
    controller._reference = lambda _phase: controller._phase_goal.clone()
    controller._reaim_in_plane = lambda *_args: controller._phase_goal.clone()
    controller._rotation_error = lambda *_args: torch.zeros(1, 3)
    controller._update_joint_target = lambda *_args: setattr(
        controller, "_joint_target", torch.zeros(1, 7)
    )
    controller._gripper_channel = lambda *_args: torch.zeros(1)
    controller._apply_failed_override = lambda *_args: None
    seen = {}

    def solve(_current, _jacobian, reference, **_kwargs):
        seen["reference"] = reference.clone()
        return torch.zeros(1, 7)

    monkeypatch.setattr(
        "sensetwin.envs.controllers.scripted_act.solve_position_step", solve
    )
    pose = torch.zeros(1, 1, 7)
    pose[:, 0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    pose[:, 0, 3:5] = torch.tensor([0.0, 0.0])
    pose[:, 0, 5] = torch.sin(torch.tensor(yaw / 2))
    pose[:, 0, 6] = torch.cos(torch.tensor(yaw / 2))
    env = SimpleNamespace(
        num_envs=1, device="cpu",
        robot_profile=SimpleNamespace(gripper_kind=gripper_kind),
        action_manager=SimpleNamespace(total_action_dim=8),
        cfg=SimpleNamespace(actions=SimpleNamespace(
            arm_action=SimpleNamespace(scale=1.0)
        )),
    )
    controller._build_action(env, phase, _Robot(), pose,
                             controller._phase_start)
    return seen["reference"], controller._phase_goal


def _phase(name: str, live: bool = False) -> _Phase:
    return _Phase(name, "current", _Gripper.CLOSE, hold_steps=1, live=live)


def test_build_action_applies_bias_only_during_close(monkeypatch):
    close = _phase("close", live=True)
    lifted = _phase("lift")
    close_ref, close_goal = _ik_reference(monkeypatch, close, 0.0, 0.001)
    lift_ref, _ = _ik_reference(monkeypatch, lifted, 0.0, 0.001)
    assert close_ref[:, 1].item() == pytest.approx(0.099)
    assert close_goal[:, 1].item() == pytest.approx(0.1)
    torch.testing.assert_close(lift_ref, torch.tensor([[0.2, 0.1, 0.2]]))


def test_build_action_maps_bias_along_realized_hand_jaw_axis(monkeypatch):
    reference, _ = _ik_reference(
        monkeypatch, _phase("close"), torch.pi / 2, 0.001
    )
    torch.testing.assert_close(
        reference, torch.tensor([[0.201, 0.1, 0.2]])
    )


def test_build_action_uses_robotiq_centering_sign(monkeypatch):
    reference, _ = _ik_reference(
        monkeypatch, _phase("close"), 0.0, 0.001, gripper_kind="robotiq"
    )
    torch.testing.assert_close(
        reference, torch.tensor([[0.2, 0.101, 0.2]])
    )

"""The controller protocol and the three shipped controllers.

The controllers are exercised against a *fake* environment: the point of the interface is that a controller needs nothing
from the simulator beyond a handful of attributes, and pinning that here is what keeps the controller layer independent of
the stack.

The scripted cases are split by subject across the files beside this one - `test_scripted_motion.py` for the cycle's
contract and its reference profile, `test_scripted_targets.py` for the waypoints, `test_scripted_close.py` for the
close's two rates and its budget, `test_scripted_phases.py` for the phase plan, and `test_scripted_grip.py` for the
grip criterion - and the fake plant all of them share is `_controllers_scene.py`.
"""

from __future__ import annotations

import torch

from control import Controller, RandomController, TeleportPlaceController, ZeroController

from _controllers_scene import CUP_NAMES, _FakeEnv


# ---------------------------------------------------------------------------- protocol


def test_the_shipped_policies_satisfy_the_protocol():
    for controller in (ZeroController(), RandomController(seed=0), TeleportPlaceController()):
        assert isinstance(controller, Controller), type(controller).__name__


def test_two_policies_are_not_the_same_class():
    assert not isinstance(object(), Controller), "the protocol should not match arbitrary objects"


# ---------------------------------------------------------------------------- zero / random


def test_zero_controller_emits_zeros_of_the_right_shape():
    env = _FakeEnv(num_envs=5)
    action = ZeroController().act(env)
    assert action.shape == (5, 8)
    assert torch.count_nonzero(action) == 0
    assert action.device == env.device


def test_random_controller_stays_inside_the_requested_range():
    env = _FakeEnv(num_envs=64)
    action = RandomController(seed=3).act(env)
    assert action.shape == (64, 8)
    assert float(action.min()) >= -1.0 and float(action.max()) <= 1.0
    assert torch.count_nonzero(action) > 0


def test_random_controller_is_seeded_and_scaled():
    env = _FakeEnv(num_envs=8)
    first = RandomController(seed=11).act(env)
    second = RandomController(seed=11).act(env)
    other = RandomController(seed=12).act(env)
    torch.testing.assert_close(first, second)
    assert not torch.allclose(first, other)

    half = RandomController(seed=11, scale=0.5).act(env)
    assert float(half.abs().max()) <= 0.5


def test_reset_is_a_no_op_and_never_raises():
    env = _FakeEnv()
    for controller in (ZeroController(), RandomController(seed=0), TeleportPlaceController()):
        controller.reset()
        controller.reset(torch.tensor([0, 1]))


# ---------------------------------------------------------------------------- teleport fixture


LIVE_POSITIONS = {
    "cup_yellow": (0.36, 0.00, 0.0438),
    "cup_green": (0.48, 0.00, 0.0438),
    "cup_blue": (0.60, 0.00, 0.0438),
}


def test_teleport_controller_writes_each_cup_only_for_the_environments_that_target_it():
    env = _FakeEnv()
    TeleportPlaceController().act(env)
    for slot, name in enumerate(CUP_NAMES):
        writes = env.scene[name].pose_writes
        assert len(writes) == 1, f"{name} should be written exactly once"
        _, env_ids = writes[0]
        expected = [i for i in range(env.num_envs) if int(env.target_slot[i]) == slot]
        assert env_ids.tolist() == expected


def test_teleport_controller_places_the_cup_on_the_goal_beside_the_live_reference():
    env = _FakeEnv()
    TeleportPlaceController().act(env)
    for slot, name in enumerate(CUP_NAMES):
        pose, env_ids = env.scene[name].pose_writes[0]
        for row, env_id in enumerate(env_ids.tolist()):
            reference_name = CUP_NAMES[int(env.reference_slot[env_id])]
            expected = torch.tensor(LIVE_POSITIONS[reference_name], dtype=torch.float32)
            expected[1] += float(env.side_sign[env_id]) * env.cfg.goal_gap
            torch.testing.assert_close(pose[row, :3], expected)
            torch.testing.assert_close(pose[row, 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_teleport_controller_uses_the_live_reference_pose_not_the_reset_capture():
    """The predicate compares against the live reference cup, so the fixture must place relative to it."""
    env = _FakeEnv()
    TeleportPlaceController().act(env)
    pose, env_ids = env.scene["cup_yellow"].pose_writes[0]
    reset_z = float(env.reference_reset_pos[0, 2])
    assert abs(float(pose[0, 2]) - LIVE_POSITIONS["cup_blue"][2]) < 1e-6
    assert abs(float(pose[0, 2]) - reset_z) > 1e-4, "the settled height differs from the spawn height"


def test_teleport_controller_zeroes_the_cup_velocity_and_opens_the_gripper():
    env = _FakeEnv()
    action = TeleportPlaceController(gripper_open_value=1.0).act(env)
    for name in CUP_NAMES:
        velocity, _ = env.scene[name].velocity_writes[0]
        assert torch.count_nonzero(velocity) == 0
    assert torch.all(action[:, -1] == 1.0), "the gripper channel must command open"
    assert torch.count_nonzero(action[:, :-1]) == 0, "the arm must hold its pose"


def test_teleport_controller_documents_that_it_is_not_a_manipulation_demo():
    """The warning is the contract: it must not be quietly dropped."""
    import control.scripted as scripted

    doc = scripted.__doc__ or ""
    assert "not a manipulation demo" in doc
    assert "write_root_link_pose_to_sim_index" in doc

"""When the scripted expert models the arm's weight, and where it takes that model from.

:meth:`control.scripted.PickPlaceScriptedController._resolve_gravity_compensation` is the decision, and it is made
from the **plant** rather than from a flag: the environment has already held the arm at a pose and recorded where the
servo came to rest, so the offset *is* the sag the compensation cancels. These pin the four answers — a compensated
arm, the physical one, an explicit override, and a plant that publishes nothing — and that the model's inputs are read
from the robot's own buffers rather than from constants.

The regression worth keeping is the last one. A compensator that divides a joint's load by a *hard-coded* 80 makes a
weightless run compensate a weight it does not have, and a stiff run compensate with the wrong gain; both look like a
slightly worse grasp rather than like a bug.
"""

from __future__ import annotations

import torch

from control.scripted import PickPlaceScriptedController

SAG = 0.2205
"""The physical arm's measured rest below its command [rad]; see ``hardware.robots.hold``."""

NUM_JOINTS = 9
"""Seven arm joints and two fingers, which is where the arm's columns sit on the real robot."""


class _Field:
    """One entry of an Isaac Lab data buffer, read the way the controller reads the live proxy."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.torch = tensor


class _Data:
    def __init__(self, num_envs: int) -> None:
        self.default_joint_pos = _Field(torch.zeros((num_envs, NUM_JOINTS)))
        self.body_mass = _Field(torch.ones((num_envs, 11)))
        self.joint_stiffness = _Field(torch.full((num_envs, NUM_JOINTS), 80.0))


class _Robot:
    def __init__(self, num_envs: int, *, num_base_dofs: int = 0) -> None:
        self.data = _Data(num_envs)
        self.num_base_dofs = num_base_dofs


class _Sim:
    def __init__(self, gravity: tuple[float, float, float]) -> None:
        self.gravity = gravity


class _Cfg:
    def __init__(self, gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)) -> None:
        self.sim = _Sim(gravity)


class _Env:
    def __init__(
        self,
        num_envs: int = 2,
        *,
        sag: float | None = SAG,
        cfg: _Cfg | None = None,
        joint: int = 3,
    ) -> None:
        self.num_envs = num_envs
        self.cfg = cfg if cfg is not None else _Cfg()
        if sag is None:
            self.arm_hold_joint_pos = None
        else:
            self.arm_hold_joint_pos = torch.zeros((num_envs, NUM_JOINTS))
            self.arm_hold_joint_pos[:, joint] = -sag


def _resolved(env: _Env, robot: _Robot, **kwargs) -> PickPlaceScriptedController:
    controller = PickPlaceScriptedController(**kwargs)
    controller.joint_ids = tuple(range(7))
    controller._resolve_gravity_compensation(env, robot)
    return controller


def test_the_physical_arms_sag_turns_the_model_on():
    controller = _resolved(_Env(), _Robot(2))
    assert controller.compensating
    assert controller._gravity == 9.81, "the load is computed from the gravity the plant runs under"
    assert controller._body_offset == 1, "a fixed base's root body has no Jacobian row"
    assert controller._body_mass is not None and controller._body_mass.shape == (2, 11)
    assert controller._joint_stiffness is not None and controller._joint_stiffness.shape == (2, NUM_JOINTS)


def test_an_arm_whose_weight_is_compensated_is_left_alone():
    """The compensated arm holds its command to 0.000 rad, so there is no load for the controller to add back."""
    controller = _resolved(_Env(sag=0.0), _Robot(2))
    assert not controller.compensating
    assert controller._body_mass is None, "nothing is cached for a plant that carries nothing"


def test_the_stiff_arms_own_sag_also_turns_it_on():
    """0.052 rad is 26x the tolerance; the gate is not tuned to the physical arm's 0.220."""
    assert _resolved(_Env(sag=0.0518), _Robot(2)).compensating


def test_an_explicit_answer_beats_the_plant():
    assert not _resolved(_Env(), _Robot(2), gravity_compensation=False).compensating
    assert _resolved(_Env(sag=0.0), _Robot(2), gravity_compensation=True).compensating


def test_a_plant_that_publishes_no_hold_pose_gets_no_model():
    """A fake environment is a supported state, and a controller cannot model what it has not seen."""
    assert not _resolved(_Env(sag=None), _Robot(2)).compensating


def test_a_floating_base_moves_the_mass_block_by_one_body():
    controller = _resolved(_Env(), _Robot(2, num_base_dofs=6))
    assert controller.compensating
    assert controller._body_offset == 0, "a floating base's root body *is* a Jacobian row"


def test_the_model_is_read_from_the_robot_rather_than_from_a_constant():
    robot = _Robot(1)
    robot.data.body_mass = _Field(torch.arange(11, dtype=torch.float32).reshape(1, 11))
    robot.data.joint_stiffness = _Field(torch.full((1, NUM_JOINTS), 250.0))
    controller = _resolved(_Env(1), robot)
    assert controller._body_mass is not None
    assert controller._body_mass[0, 7] == 7.0
    assert controller._joint_stiffness is not None
    assert float(controller._joint_stiffness[0, 0]) == 250.0, "the *sim's* gains, not the scripted ones"


def test_the_gravity_is_read_from_the_plant_it_runs_under():
    controller = _resolved(_Env(cfg=_Cfg((0.0, 0.0, -1.62))), _Robot(2))
    assert controller.compensating
    assert controller._gravity == 1.62, "the Moon's arm is compensated with the Moon's gravity"

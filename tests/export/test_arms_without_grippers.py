"""A robot the exporter describes as it is: an arm whose gripper is not there, and one whose gripper is passive.

**Why this file exists.** A space is the coordinate vocabulary of a *robot*, and the layout it builds has to be the
robot's own: one block per run of channels that exists, in the order the task composes its action terms in. An arm with
no gripper has no gripper channels, and an arm with a measured gripper and no command channel has state on that side
and nothing on the action side - both are robots this exporter is asked to describe rather than to refuse, and both are
the shape a bimanual or a fixed-finger platform arrives in.

**What a missing block means.** Nothing in the layout is a placeholder: the state vector's width is the sum of the
blocks that are there, so an arm without a gripper simply contributes fewer channels and every offset after it follows.
A block with no channels is not an empty run of columns but a layout that cannot describe a vector at all, which is why
the two are not the same statement.
"""

from __future__ import annotations

import numpy as np
import pytest

from export import ActionSpace, ArmSpec, Episode, RobotSpec, build_channels


def _episode(*, joints: int, gripper_joints: int, gripper_commands: int, arms: int = 1) -> Episode:
    """Returns an episode whose channel widths match a robot of the given shape.

    The three widths are **totals across the arms**, which is what an episode carries: the robot describes one count per
    channel family, and an arm without a gripper simply contributes nothing to the total.
    """
    steps = 5
    rng = np.random.default_rng(7)
    poses = np.zeros((steps, arms, 7), dtype=np.float32)
    poses[..., 3] = 1.0
    return Episode(
        index=0,
        arm_count=arms,
        state_joint=rng.normal(0.0, 0.1, (steps, joints)).astype(np.float32),
        state_gripper=rng.normal(0.0, 0.01, (steps, gripper_joints)).astype(np.float32),
        action_joint=rng.normal(0.0, 0.1, (steps, joints)).astype(np.float32),
        action_gripper=np.zeros((steps, gripper_commands), dtype=np.float32),
        fps=30.0,
        ee_state=poses,
        ee_action=poses.copy(),
    )


def _robot(*arms: ArmSpec) -> RobotSpec:
    """Returns a robot with the given arms."""
    return RobotSpec(name="test_bot", arms=arms)


def _arm(name: str, *, gripper_joints: int, gripper_commands: int) -> ArmSpec:
    """Returns one arm with the given gripper channels."""
    return ArmSpec(
        name=name,
        joint_names=("j0", "j1"),
        gripper_joint_names=tuple(f"finger{index}" for index in range(gripper_joints)),
        gripper_command_names=tuple(f"gripper{index}" for index in range(gripper_commands)),
        ee_body=f"{name}_hand",
    )


def test_an_arm_without_a_gripper_has_no_gripper_blocks() -> None:
    """The layout is the robot's: an arm with no gripper contributes joint channels and nothing else."""
    robot = _robot(_arm("arm", gripper_joints=0, gripper_commands=0))
    channels = build_channels(_episode(joints=2, gripper_joints=0, gripper_commands=0), ActionSpace.JOINT, robot)

    assert channels.state_layout.names == ("arm.joints",)
    assert channels.action_layout.names == ("arm.joints",)
    assert channels.state.shape == (5, 2)
    assert channels.state_layout.channel_names == ("arm.j0", "arm.j1")


def test_a_measured_gripper_with_no_command_channel_is_state_only() -> None:
    """A passive gripper is measured and not commanded, so the two sides are not required to match."""
    robot = _robot(_arm("arm", gripper_joints=2, gripper_commands=0))
    channels = build_channels(
        _episode(joints=2, gripper_joints=2, gripper_commands=0), ActionSpace.JOINT, robot
    )

    assert channels.state_layout.names == ("arm.joints", "arm.gripper")
    assert channels.action_layout.names == ("arm.joints",)
    assert channels.state.shape[1] == 4 and channels.action.shape[1] == 2


def test_a_gripper_with_no_measured_channels_is_command_only() -> None:
    """The other half of the same statement: a commanded width with no joint sensor under it."""
    robot = _robot(_arm("arm", gripper_joints=0, gripper_commands=1))
    channels = build_channels(
        _episode(joints=2, gripper_joints=0, gripper_commands=1), ActionSpace.JOINT, robot
    )

    assert channels.state_layout.names == ("arm.joints",)
    assert channels.action_layout.names == ("arm.joints", "arm.gripper")
    assert channels.state.shape[1] == 2 and channels.action.shape[1] == 3


def test_each_arm_contributes_what_it_has() -> None:
    """A bimanual robot's two arms need not have the same channels, and the offsets follow the blocks that exist."""
    robot = _robot(
        _arm("left", gripper_joints=2, gripper_commands=1),
        _arm("right", gripper_joints=0, gripper_commands=0),
    )
    channels = build_channels(
        _episode(joints=4, gripper_joints=2, gripper_commands=1, arms=2), ActionSpace.JOINT, robot
    )

    assert channels.state_layout.names == ("left.joints", "left.gripper", "right.joints")
    assert channels.action_layout.names == ("left.joints", "left.gripper", "right.joints")
    assert channels.state.shape == (5, 6), "two joints, two fingers and two joints again"
    assert channels.action.shape == (5, 5), "two joints, one command, two joints again"


def test_the_end_effector_space_describes_it_the_same_way() -> None:
    """The gripper rule is the space's, not the joint space's: both build the state from the same blocks."""
    robot = _robot(_arm("arm", gripper_joints=0, gripper_commands=0))
    channels = build_channels(_episode(joints=2, gripper_joints=0, gripper_commands=0), ActionSpace.EE, robot)

    assert channels.state_layout.names == ("arm.ee_position", "arm.ee_rotation")
    assert channels.action_layout.names == ("arm.ee_position", "arm.ee_rotation")
    assert channels.state.shape[1] == 7


@pytest.mark.parametrize("space", [ActionSpace.JOINT, ActionSpace.EE])
def test_an_arm_with_a_gripper_is_unchanged(space: ActionSpace) -> None:
    """The blocks that were there before are still there, in the same order, for a robot that has a gripper."""
    robot = _robot(_arm("arm", gripper_joints=2, gripper_commands=1))
    channels = build_channels(_episode(joints=2, gripper_joints=2, gripper_commands=1), space, robot)

    expected = ("arm.joints", "arm.gripper") if space is ActionSpace.JOINT else (
        "arm.ee_position",
        "arm.ee_rotation",
        "arm.gripper",
    )
    assert channels.state_layout.names == expected
    assert channels.state_layout.names[-1] == "arm.gripper"

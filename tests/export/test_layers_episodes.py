"""The episode container and the robot spec: the layouts whose disagreement has to be refused before a writer runs.

Every case here asserts a refusal and the ``setting`` it names, because a mislabelled recording that is accepted is a
dataset that trains on the wrong numbers rather than a crash."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from export import (
    ArmSpec,
    ExportError,
    RobotSpec,
)

from _layers_scene import _episode


# ---------------------------------------------------------------------------- episode container


def test_an_episode_whose_arrays_disagree_on_length_is_refused():
    """A step index means one instant for every channel; an episode whose arrays disagree cannot be indexed at all."""
    episode = _episode()
    with pytest.raises(ExportError) as excinfo:
        replace(episode, action_joint=episode.action_joint[:-1])
    assert excinfo.value.setting == "episode[0]"
    assert "same number of steps" in str(excinfo.value)
    assert "action_joint" in str(excinfo.value)


def test_an_episode_with_no_steps_is_refused():
    """An empty episode is not a short one: every derived count and every writer loop would be quietly vacuous.

    Every array has to be empty for this to be the emptiness check rather than the length check, so the second half
    asserts the partial case separately: one empty array among four full ones is a disagreement, not an empty episode.
    """
    empty = np.zeros((0, 6), dtype=np.float32)
    joint_only = _episode(with_ee=False)
    with pytest.raises(ExportError) as excinfo:
        replace(joint_only, state_joint=empty, action_joint=empty,
                state_gripper=np.zeros((0, 4), dtype=np.float32), action_gripper=np.zeros((0, 2), dtype=np.float32))
    assert excinfo.value.setting == "episode[0]"
    assert "no steps" in str(excinfo.value)
    with pytest.raises(ExportError) as excinfo:
        replace(joint_only, action_joint=empty)
    assert "same number of steps" in str(excinfo.value)


def test_a_tool_pose_array_with_the_wrong_arm_count_is_refused():
    """The arm axis of a pose array is checked against the robot, so a pose cannot be read as another arm's."""
    episode = _episode()
    assert episode.ee_state is not None
    wrong = np.zeros((episode.length, episode.arm_count + 1, 7), dtype=np.float32)
    with pytest.raises(ExportError) as excinfo:
        replace(episode, ee_state=wrong)
    assert excinfo.value.setting == "episode[0].ee_state"
    assert "carries 3 arm(s)" in str(excinfo.value)
    assert "the robot has 2" in str(excinfo.value)


def test_a_robot_with_two_arms_of_the_same_name_is_refused():
    """The arm name prefixes every channel name, so a repeated arm name makes two different joints indistinguishable."""
    arm = ArmSpec(name="left", joint_names=("j0",))
    with pytest.raises(ExportError) as excinfo:
        RobotSpec(name="test_bot", arms=(arm, arm))
    assert excinfo.value.setting == "robot.arms"
    assert "arm names repeat" in str(excinfo.value)


@pytest.mark.parametrize(
    ("field", "names"),
    [
        ("joint_names", {"joint_names": ("j0", "j0")}),
        ("gripper_joint_names", {"joint_names": ("j0",), "gripper_joint_names": ("finger", "finger")}),
        ("gripper_command_names", {"joint_names": ("j0",), "gripper_command_names": ("grip", "grip")}),
    ],
)
def test_an_arm_that_repeats_a_channel_name_is_refused(field, names):
    """Channel names are how a reader finds a column, so a duplicate makes one of the two unreachable by name.

    Each case duplicates exactly one list and leaves the others unique, so the refusal being asserted is the one the
    parametrized field names rather than whichever list happens to be checked first.
    """
    with pytest.raises(ExportError) as excinfo:
        ArmSpec(name="left", **names)
    assert excinfo.value.setting == f"robot.arms[left].{field}"
    assert "unique names" in str(excinfo.value)


def test_an_arm_with_no_joints_is_refused():
    """Every array is (steps, joints) per arm, so a jointless arm is a zero-width block rather than an arm."""
    with pytest.raises(ExportError) as excinfo:
        ArmSpec(name="left", joint_names=())
    assert excinfo.value.setting == "robot.arms[left].joint_names"
    assert "at least one joint" in str(excinfo.value)


def test_a_robot_with_no_arms_at_all_is_refused():
    """The empty tuple is the one case that would make every downstream layout zero-wide and every writer silent."""
    with pytest.raises(ExportError) as excinfo:
        RobotSpec(name="test_bot", arms=())
    assert excinfo.value.setting == "robot.arms"
    assert "at least one arm" in str(excinfo.value)

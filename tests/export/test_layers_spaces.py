"""Layer 2's channel layouts: how many columns each space holds, in which order, and under which names.

The width arithmetic is checked against the robot's own counts and the names against uniqueness, so a file's ``names``
field can be read column by column instead of through a lookup table."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from export import (
    ActionSpace,
    ChannelKind,
    ExportError,
    build_channels,
)

from _layers_scene import _episode, _robot


# ---------------------------------------------------------------------------- spaces


@pytest.mark.parametrize(("arms", "expected_state"), [(1, 5), (2, 10)])
def test_the_joint_space_stacks_arm_major_state_blocks(arms, expected_state):
    """Joint space is the concatenation per arm of joints then measured gripper, and the width arithmetic proves it.

    Arm-major order is what lets a recorded channel index map to a joint by arithmetic instead of a lookup table, so
    the counts and the block order are asserted together rather than each on its own.
    """
    robot = _robot(arms)
    channels = build_channels(_episode(arms=arms), ActionSpace.JOINT, robot)
    assert channels.state.shape[1] == expected_state == robot.joint_count + robot.gripper_joint_count
    assert channels.action.shape[1] == robot.joint_count + robot.gripper_command_count
    expected_names = tuple(f"{arm.name}.{part}" for arm in robot.arms for part in ("joints", "gripper"))
    assert channels.state_layout.names == expected_names
    assert channels.action_layout.names == expected_names
    offsets = [block.offset for block in channels.state_layout.blocks]
    assert offsets == [0] + list(np.cumsum([block.width for block in channels.state_layout.blocks])[:-1])
    assert [block.width for block in channels.state_layout.blocks] == ([3, 2, 3, 2] if arms == 2 else [3, 2])


@pytest.mark.parametrize(("arms", "expected_state"), [(1, 9), (2, 18)])
def test_the_ee_space_stacks_pose_and_gripper_blocks_arm_major(arms, expected_state):
    """End-effector space is a 7-number pose per arm plus the gripper, and the quaternion stays four channels here.

    The rotation block narrowing to three is layer 2's job (a tangent-space representation), not this layer's, so the
    width is asserted as four and the block order as position, rotation, gripper for arm 0 and then for arm 1.
    """
    robot = _robot(arms)
    channels = build_channels(_episode(arms=arms), ActionSpace.EE, robot)
    assert channels.state.shape[1] == expected_state == robot.num_arms * (3 + 4 + 2)
    assert channels.action.shape[1] == robot.num_arms * (3 + 4 + 1)
    expected_names = tuple(
        f"{arm.name}.{part}" for arm in robot.arms for part in ("ee_position", "ee_rotation", "gripper")
    )
    assert channels.state_layout.names == expected_names
    assert channels.action_layout.names == expected_names
    for arm in robot.arms:
        assert channels.action_layout.block(f"{arm.name}.ee_rotation").width == 4
        assert channels.action_layout.block(f"{arm.name}.ee_rotation").kind is ChannelKind.ROTATION


@pytest.mark.parametrize("space", list(ActionSpace))
@pytest.mark.parametrize("arms", [1, 2])
def test_channel_names_are_one_per_channel_and_unique(space, arms):
    """A file's ``names`` field is read column by column, so one name per channel is a format requirement, not a nicety.

    Uniqueness matters for the same reason: two columns called ``left.j0`` cannot be told apart by a reader, and a
    block name repeated once per channel (``"joints"`` seven times) tells a reader nothing at all.
    """
    channels = build_channels(_episode(arms=arms), space, _robot(arms))
    for layout, values in ((channels.state_layout, channels.state), (channels.action_layout, channels.action)):
        names = layout.channel_names
        assert len(names) == layout.dimension == values.shape[1]
        assert len(set(names)) == len(names)
        assert all("." in name for name in names)


@pytest.mark.parametrize("missing", ["ee_state", "ee_action"])
def test_the_ee_space_is_refused_when_the_episode_has_no_tool_poses(missing):
    """Without forward kinematics the only pose available is the measured one, and exporting it as the target is a lag.

    The message has to say *why* rather than merely that a field is missing: a reader who sees "None" will otherwise
    fill it with the measured pose, which is exactly the mistake the refusal exists to prevent.
    """
    episode = replace(_episode(), **{missing: None})
    with pytest.raises(ExportError) as excinfo:
        build_channels(episode, ActionSpace.EE, _robot())
    assert excinfo.value.setting == "space"
    assert "forward kinematics" in str(excinfo.value)
    assert missing in str(excinfo.value)


@pytest.mark.parametrize(
    ("field", "width", "expected"),
    [("state_joint", 5, 6), ("state_gripper", 1, 4), ("action_joint", 5, 6), ("action_gripper", 3, 2)],
)
def test_an_episode_whose_channel_count_disagrees_with_the_robot_is_refused_naming_both_numbers(field, width, expected):
    """A mismatch here is a mislabelled recording, and the message has to name both widths so it can be diagnosed."""
    episode = _episode()
    broken = replace(episode, **{field: np.zeros((episode.length, width), dtype=np.float32)})
    with pytest.raises(ExportError) as excinfo:
        build_channels(broken, ActionSpace.JOINT, _robot())
    message = str(excinfo.value)
    assert excinfo.value.setting == f"episode[0].{field}"
    assert f"carries {width} channel(s)" in message
    assert f"describes {expected}" in message

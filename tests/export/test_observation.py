"""The observation a recording carries: extra state blocks, and nothing else moved.

**Why this file exists.** A dataset that holds only the robot's own state cannot train a policy on this task: the arm's
joint positions say nothing about where the cup is, where it has to go, or which side it goes to, so the task is
unobservable from them. The fix is a second array beside the robot's - the *task's* observation, recorded as the
controller saw it - and the risk in adding it is that it silently changes the numbers that were already right. So both
halves are pinned here: the observation arrives as named blocks after the robot's channels, and the action vector, the
representations, the residual and every existing dataset are bit-for-bit what they were without it.

**The blocks are per term, not per group.** The environment declares its groups as terms, one of which is a
four-channel quaternion, so the vocabulary recorded is ``privileged.cup_quat_in_base.x`` ... ``.w`` rather than sixteen
numbers in a row. A reader that wants to drop a term addresses it by name; a reader that wants the whole group takes the
columns whose names start with that group's. Both are stated as assertions below rather than left to a convention.
"""

from __future__ import annotations

import numpy as np
import pytest

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Episode,
    ExportError,
    ObservationBlock,
    RobotSpec,
    build_channels,
    build_dataset,
    code,
)
from export.record import BatchStep, TrajectoryRecorder

_STEPS = 12
_ARM = "arm"
_OBSERVATION = np.arange(_STEPS * 7, dtype=np.float32).reshape(_STEPS, 7) / 10.0
"""A 7-wide observation whose every column is a different ramp, so a transposed or shifted block is visible."""
_BLOCKS = (
    ObservationBlock(name="policy.joint_pos_rel", channels=tuple(f"policy.joint_pos_rel.{i}" for i in range(3))),
    ObservationBlock(
        name="privileged.cup_quat_in_base",
        channels=tuple(f"privileged.cup_quat_in_base.{axis}" for axis in ("x", "y", "z", "w")),
    ),
)


def _robot() -> RobotSpec:
    """Returns a one-armed robot with three joints, two gripper joints and one gripper command."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name=_ARM,
                joint_names=("j0", "j1", "j2"),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body="hand",
            ),
        ),
    )


def _episode(*, observation: np.ndarray | None = None, blocks: tuple[ObservationBlock, ...] = ()) -> Episode:
    """Builds one synthetic episode, with an observation when one is given."""
    rng = np.random.default_rng(4)
    steps = _STEPS
    state = (np.cumsum(rng.normal(0.0, 0.01, (steps, 3)), axis=0) + 0.3).astype(np.float32)
    fingers = np.full((steps, 2), 0.02, dtype=np.float32)
    action = (state + 0.001).astype(np.float32)
    poses = np.zeros((steps, 1, 7), dtype=np.float32)
    poses[..., 3] = 1.0
    return Episode(
        index=0,
        arm_count=1,
        state_joint=state,
        state_gripper=fingers,
        action_joint=action,
        action_gripper=np.zeros((steps, 1), dtype=np.float32),
        fps=30.0,
        ee_state=poses,
        ee_action=poses.copy(),
        observation=observation,
        observation_blocks=blocks,
        task="move cup",
    )


def _recorded(episode: Episode):
    """Returns the episode's channels in the requested space."""
    return build_channels(episode, ActionSpace.JOINT, _robot())


def test_an_observation_becomes_named_state_blocks_after_the_robots() -> None:
    """The state vector grows by the observation's channels, as blocks named by the task's own terms."""
    channels = _recorded(_episode(observation=_OBSERVATION, blocks=_BLOCKS))

    assert channels.state_layout.names == (
        "arm.joints",
        "arm.gripper",
        "policy.joint_pos_rel",
        "privileged.cup_quat_in_base",
    ), "the observation arrives after the robot's channels, one block per observation term"
    assert channels.state.shape == (_STEPS, 5 + 7), "three joints, two fingers, and the observation's seven"
    assert channels.state_layout.channel_names[-4:] == (
        "privileged.cup_quat_in_base.x",
        "privileged.cup_quat_in_base.y",
        "privileged.cup_quat_in_base.z",
        "privileged.cup_quat_in_base.w",
    ), "a four-wide term is named one channel per column rather than repeated"
    for block in _BLOCKS:
        start, stop = channels.offsets(block.name)
        offset = sum(other.width for other in _BLOCKS[: _BLOCKS.index(block)])
        assert np.array_equal(
            channels.state[:, start:stop], _OBSERVATION[:, offset : offset + block.width]
        ), f"block {block.name} must hold the columns it names"


def test_the_observation_does_not_touch_the_action_vector() -> None:
    """The action layout and every coded action are identical with and without a recorded observation."""
    without = _recorded(_episode())
    with_it = _recorded(_episode(observation=_OBSERVATION, blocks=_BLOCKS))

    assert with_it.action_layout == without.action_layout, "an observation is state, so the action channels cannot move"
    assert np.array_equal(with_it.action, without.action)
    for representation in ActionRepresentation:
        left = code(without, representation, chunk_size=4)
        right = code(with_it, representation, chunk_size=4)
        assert left.layout == right.layout
        assert np.array_equal(left.action, right.action), f"{representation} codes the same actions either way"


def test_both_spaces_carry_the_observation() -> None:
    """The End-Effector space carries it as well, after the tool poses it replaces the joints with."""
    episode = _episode(observation=_OBSERVATION, blocks=_BLOCKS)
    channels = build_channels(episode, ActionSpace.EE, _robot())

    assert channels.state_layout.names == (
        "arm.ee_position",
        "arm.ee_rotation",
        "arm.gripper",
        "policy.joint_pos_rel",
        "privileged.cup_quat_in_base",
    )
    start, stop = channels.offsets("privileged.cup_quat_in_base")
    assert np.array_equal(channels.state[:, start:stop], _OBSERVATION[:, 3:7])


def test_a_whole_group_is_addressable_by_its_prefix() -> None:
    """The columns of one group are the ones whose names start with that group's name, which is what a trainer reads.

    Two groups in one state vector, as a task has: the prefix is what tells them apart, and each has to select *its own*
    width rather than the whole observation - a trainer that selected by width alone would take the probe's columns for
    the policy's, which is the mistake the object's pose in a group named ``policy`` used to make possible.
    """
    channels = _recorded(_episode(observation=_OBSERVATION, blocks=_BLOCKS))
    names = channels.state_layout.channel_names
    policy = [index for index, name in enumerate(names) if name.startswith("policy.")]
    privileged = [index for index, name in enumerate(names) if name.startswith("privileged.")]

    assert len(policy) == 3 and len(privileged) == 4, "each prefix takes its own group's columns"
    assert np.array_equal(channels.state[:, policy], _OBSERVATION[:, :3])
    assert np.array_equal(channels.state[:, privileged], _OBSERVATION[:, 3:])


def test_a_dataset_reports_the_observation_columns_in_its_manifest() -> None:
    """``build_dataset`` measures nothing new: the width and the names travel, the residual stays the action's."""
    episode = _episode(observation=_OBSERVATION, blocks=_BLOCKS)
    dataset = build_dataset([episode], _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE)

    assert dataset.state_dim == 12, "three joints, two fingers and the seven observation channels"
    assert "policy.joint_pos_rel.0" in dataset.state_layout.channel_names
    assert set(dataset.reconstruction) == {
        f"{block.name}:abs" for block in dataset.action_layout.blocks
    }, "the round-trip residual is measured over the action channels, which the observation is not part of"


@pytest.mark.parametrize(
    ("observation", "blocks", "problem"),
    [
        (_OBSERVATION, (), "blocks"),
        (None, _BLOCKS, "blocks"),
        (_OBSERVATION[:, :5], _BLOCKS, "describe"),
        (
            _OBSERVATION,
            (
                ObservationBlock(name="policy.a", channels=("policy.a.0", "policy.a.1", "policy.a.2")),
                ObservationBlock(
                    name="policy.a", channels=("policy.a.3", "policy.a.4", "policy.a.5", "policy.a.6")
                ),
            ),
            "repeat",
        ),
        (_OBSERVATION[: _STEPS - 1], _BLOCKS, "same number of steps"),
    ],
)
def test_an_observation_that_does_not_describe_itself_is_refused(
    observation: np.ndarray | None, blocks: tuple[ObservationBlock, ...], problem: str
) -> None:
    """Every way an observation can disagree with its own blocks is a refusal naming the disagreement."""
    with pytest.raises(ExportError) as caught:
        _episode(observation=observation, blocks=blocks)

    assert problem in str(caught.value)


def test_an_observation_block_needs_a_name_and_at_least_one_channel() -> None:
    """A block is the vocabulary of a run of columns; an unnamed or empty one describes nothing."""
    with pytest.raises(ExportError):
        ObservationBlock(name="", channels=("a",))
    with pytest.raises(ExportError):
        ObservationBlock(name="policy.a", channels=())


def test_a_recorder_stores_the_observation_it_was_told_to_expect() -> None:
    """The trajectory recorder buffers the observation per environment and writes it into the episode."""
    recorder = TrajectoryRecorder(_robot(), fps=30.0, task="move cup", observation_blocks=_BLOCKS)
    for step in range(_STEPS):
        recorder.observe(
            BatchStep(
                env_ids=np.array([0, 1]),
                joint_position=np.zeros((2, 3), dtype=np.float32),
                gripper_position=np.zeros((2, 2), dtype=np.float32),
                action_joint=np.zeros((2, 3), dtype=np.float32),
                action_gripper=np.zeros((2, 1), dtype=np.float32),
                observation=np.stack([_OBSERVATION[step], _OBSERVATION[step] + 1.0]),
                observation_blocks=_BLOCKS,
            )
        )
    episode = recorder.close(0, success=True)

    assert episode is not None
    assert episode.observation_blocks == _BLOCKS
    assert np.array_equal(episode.observation, _OBSERVATION), "environment 0's own columns, in step order"
    assert recorder.close(1, success=True).observation[0, 0] == _OBSERVATION[0, 0] + 1.0


def test_a_recorder_refuses_an_observation_described_by_other_blocks() -> None:
    """One task's names on another task's numbers is the failure that a width check alone would not catch."""
    recorder = TrajectoryRecorder(_robot(), fps=30.0, observation_blocks=_BLOCKS)
    other = (
        ObservationBlock(name="policy.joint_pos_rel", channels=tuple(f"policy.joint_pos_rel.{i}" for i in range(3))),
        ObservationBlock(name="privileged.goal_pos_in_base", channels=tuple(f"privileged.goal_pos_in_base.{i}" for i in range(4))),
    )
    with pytest.raises(ExportError) as caught:
        recorder.observe(
            BatchStep(
                env_ids=np.array([0]),
                joint_position=np.zeros((1, 3), dtype=np.float32),
                gripper_position=np.zeros((1, 2), dtype=np.float32),
                action_joint=np.zeros((1, 3), dtype=np.float32),
                action_gripper=np.zeros((1, 1), dtype=np.float32),
                observation=np.zeros((1, 7), dtype=np.float32),
                observation_blocks=other,
            )
        )

    assert "privileged.goal_pos_in_base" in str(caught.value)


def test_a_snapshot_cannot_carry_an_observation_nobody_named() -> None:
    """The array and its blocks travel together, at the snapshot as much as at the episode."""
    with pytest.raises(ExportError) as caught:
        BatchStep(
            env_ids=np.array([0]),
            joint_position=np.zeros((1, 3), dtype=np.float32),
            gripper_position=np.zeros((1, 2), dtype=np.float32),
            action_joint=np.zeros((1, 3), dtype=np.float32),
            action_gripper=np.zeros((1, 1), dtype=np.float32),
            observation=np.zeros((1, 7), dtype=np.float32),
        )

    assert "blocks" in str(caught.value)

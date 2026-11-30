"""The hand-built fixtures every ``policy.data`` case states the same way.

The frame labels (``_labels``), the synthetic robot and episode (``_robot``, ``_episode``), the dataset of chosen
episode lengths (``_dataset``) and the hand-written :class:`Samples` whose rows say which frame, episode and step
they are (``_samples``) are what the files beside this one share; a case with a scene of its own writes it there.
"""

from __future__ import annotations

import numpy as np
import torch

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Dataset,
    Episode,
    ObservationBlock,
    RobotSpec,
    build_dataset,
)
from policy.data import Samples


_JOINTS = ("j0", "j1")
_OBSERVATION_BLOCKS = (
    ObservationBlock(name="policy.b", channels=("policy.b",)),
    ObservationBlock(name="policy.c", channels=("policy.c.0", "policy.c.1")),
    ObservationBlock(name="policy.a", channels=("policy.a",)),
)
_POLICY_COLUMNS = (4, 5, 6, 7)
"""The state columns the three observation blocks occupy: arm.joints and arm.gripper take the first four."""

_LENGTHS = (5, 4, 3)
"""The episode lengths the hand-built fixtures use, chosen so that the tails differ."""


def _robot() -> RobotSpec:
    """Returns a one-armed robot with two joints, two measured gripper joints and one gripper command."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=_JOINTS,
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("grip",),
            ),
        ),
    )


def _episode(index: int, length: int, seed: int) -> Episode:
    """Builds one episode whose state ends in the three observation terms, in file order b, c, a."""
    rng = np.random.default_rng(seed)
    state_joint = rng.uniform(-1.0, 1.0, (length, len(_JOINTS))).astype(np.float32)
    return Episode(
        index=index,
        arm_count=1,
        state_joint=state_joint,
        state_gripper=np.abs(rng.uniform(0.0, 0.04, (length, 2))).astype(np.float32),
        action_joint=(state_joint + 0.25).astype(np.float32),
        action_gripper=rng.uniform(-1.0, 1.0, (length, 1)).astype(np.float32),
        observation=rng.uniform(-2.0, 2.0, (length, 4)).astype(np.float32),
        observation_blocks=_OBSERVATION_BLOCKS,
        task="move cup",
    )


def _dataset(lengths: tuple[int, ...] = (6, 5, 4), *, chunk_size: int = 3, seed: int = 0) -> Dataset:
    """Builds an absolute joint-space dataset of episodes of the given lengths."""
    episodes = [_episode(index, length, seed + index) for index, length in enumerate(lengths)]
    return build_dataset(episodes, _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE, chunk_size=chunk_size)


def _labels(lengths: tuple[int, ...]) -> tuple[list[int], list[int], list[int]]:
    """Returns the episode, the step and the episode's first row for every frame of *lengths*."""
    episodes: list[int] = []
    steps: list[int] = []
    starts: list[int] = []
    for index, length in enumerate(lengths):
        starts.append(len(episodes))
        episodes.extend([index] * length)
        steps.extend(range(length))
    return episodes, steps, starts


def _samples(
    lengths: tuple[int, ...] = _LENGTHS,
    *,
    chunk_size: int = 3,
    per_episode: tuple[float, ...] | None = None,
) -> Samples:
    """Builds a hand-written :class:`Samples` whose rows say which frame, episode and step they are.

    ``per_episode`` appends one further observation channel holding that episode's own value, which is what makes a
    fixture whose halves must have different statistics. The action of frame ``r`` is ``10 * r + c`` on channel ``c``,
    so a chunk's frame indices can be read back out of the returned values.
    """
    episodes, steps, starts = _labels(lengths)
    rows = len(episodes)
    columns = [
        [float(row), float(episodes[row]), float(steps[row])]
        + ([] if per_episode is None else [float(per_episode[episodes[row]])])
        for row in range(rows)
    ]
    actions = [[float(row * 10 + channel) for channel in range(2)] for row in range(rows)]
    return Samples(
        observation=torch.tensor(columns, dtype=torch.float32),
        action=torch.tensor(actions, dtype=torch.float32),
        episode=torch.tensor(episodes, dtype=torch.int64),
        step=torch.tensor(steps, dtype=torch.int64),
        length=torch.tensor(lengths, dtype=torch.int64),
        start=torch.tensor(starts, dtype=torch.int64),
        observation_names=tuple(f"obs.{index}" for index in range(len(columns[0]))),
        action_names=("act.0", "act.1"),
        fps=30.0,
        space="joint",
        representation="absolute",
        chunk_size=chunk_size,
        tasks=("hold",),
    )

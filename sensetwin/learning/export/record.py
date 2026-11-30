"""Collection: per-step snapshots in, per-episode arrays out.

This is the step before layer 1 and it is deliberately the dumbest of the four: it holds one small list of rows per
environment and stacks them when an episode ends. No simulator, no torch, no policy - a *snapshot* is whatever the
caller managed to read off the environment, and the only thing this module knows about the environment is that
environments finish at different times and therefore need one buffer each.

The one rule worth stating is the pairing that makes the dataset meaningful: the snapshot taken **before** a step
carries the state that step started from, and the action applied **at** that step is the action whose target it is. So
an episode's ``T`` rows are ``T`` (state, action) pairs, and the last row's state is the state the episode ended in.
Getting the pairing off by one step turns every ``relative`` action into a small lie, which is exactly the kind of
error that trains a policy to lag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.export.episode import Episode, ExportError, ObservationBlock, RobotSpec

__all__ = ["BatchStep", "TrajectoryRecorder"]


@dataclass(frozen=True, slots=True)
class BatchStep:
    """One control step's snapshot for every environment at once.

    Attributes:
        env_ids: ``(E,)`` int64 environment indices, in the order the arrays' first axis is in.
        joint_position: ``(E, J)`` measured arm joint positions [rad], arm-major.
        gripper_position: ``(E, G)`` measured gripper joint positions [m or rad].
        action_joint: ``(E, J)`` commanded arm joint targets [rad].
        action_gripper: ``(E, C)`` commanded gripper channels [-1, 1].
        ee_state: ``(E, A, 7)`` measured tool poses, or ``None`` when they were not read.
        ee_action: ``(E, A, 7)`` tool poses of the commanded joint targets, or ``None``.
        observation: ``(E, D)`` task observation the action was chosen from, or ``None``.
        observation_blocks: What the observation's columns are; required with it and refused without it.
        scene_pose: Body name to ``(E, 7)`` world pose — three position components [m] then ``xyzw`` — or ``None``.
            Where the scene's own bodies are: the robot's root and every rigid object's. The recording takes it and the
            dataset does not, which is why :meth:`for_row` leaves it out: a trained policy is handed the observation,
            and a replayed *renderer* is handed this. ``None`` for a step read off an environment whose scene was not
            asked for one.
    """

    env_ids: np.ndarray
    joint_position: np.ndarray
    gripper_position: np.ndarray
    action_joint: np.ndarray
    action_gripper: np.ndarray
    ee_state: np.ndarray | None = None
    ee_action: np.ndarray | None = None
    observation: np.ndarray | None = None
    observation_blocks: tuple[ObservationBlock, ...] = ()
    scene_pose: Mapping[str, np.ndarray] | None = None
    scene_joint: Mapping[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        count = len(self.env_ids)
        for name in ("joint_position", "gripper_position", "action_joint", "action_gripper"):
            array = getattr(self, name)
            if array.ndim != 2 or array.shape[0] != count:
                raise ExportError(f"snapshot.{name}", f"is {array.shape} where there are {count} environments")
        for name in ("ee_state", "ee_action"):
            array = getattr(self, name)
            if array is not None and (array.ndim != 3 or array.shape[0] != count):
                raise ExportError(f"snapshot.{name}", f"is {array.shape} where there are {count} environments")
        if self.scene_pose is not None:
            # The widths a pose has are the recording's business, not this container's: it holds one array per
            # environment and leaves what the columns mean to the reader that declares them.
            for body, pose in self.scene_pose.items():
                pose = np.asarray(pose)
                if pose.ndim != 2 or pose.shape[0] != count:
                    raise ExportError(
                        f"snapshot.scene_pose[{body!r}]", f"is {pose.shape} where there are {count} environments"
                    )
        for body, joints in (self.scene_joint or {}).items():
            if joints.ndim != 2 or joints.shape[0] != count:
                raise ExportError(f"snapshot.scene_joint[{body!r}]",f"invalid shape {joints.shape}")
        if self.observation is None or not self.observation_blocks:
            if self.observation is not None or self.observation_blocks:
                raise ExportError(
                    "snapshot.observation",
                    "the observation and its blocks are present or absent together, as in an episode",
                )
            return
        if self.observation.ndim != 2 or self.observation.shape[0] != count:
            raise ExportError(
                "snapshot.observation", f"is {self.observation.shape} where there are {count} environments"
            )
        described = sum(block.width for block in self.observation_blocks)
        if described != self.observation.shape[1]:
            raise ExportError(
                "snapshot.observation",
                f"is {self.observation.shape[1]} channel(s) wide and its blocks describe {described}",
            )

    def for_row(self, row: int) -> dict[str, np.ndarray | None]:
        """Returns one environment's slice of the snapshot.

        Args:
            row: Row index into the arrays.

        Returns:
            The eight channels for that environment.
        """
        return {
            "env_id": np.asarray([self.env_ids[row]]),
            "joint_position": self.joint_position[row],
            "gripper_position": self.gripper_position[row],
            "action_joint": self.action_joint[row],
            "action_gripper": self.action_gripper[row],
            "ee_state": None if self.ee_state is None else self.ee_state[row],
            "ee_action": None if self.ee_action is None else self.ee_action[row],
            "observation": None if self.observation is None else self.observation[row],
        }


@dataclass(slots=True)
class _Buffer:
    """One environment's in-progress episode."""

    joint_position: list[np.ndarray] = field(default_factory=list)
    gripper_position: list[np.ndarray] = field(default_factory=list)
    action_joint: list[np.ndarray] = field(default_factory=list)
    action_gripper: list[np.ndarray] = field(default_factory=list)
    ee_state: list[np.ndarray] = field(default_factory=list)
    ee_action: list[np.ndarray] = field(default_factory=list)
    observation: list[np.ndarray] = field(default_factory=list)

    def append(self, row: Mapping[str, Any]) -> None:
        """Appends one step's channels."""
        self.joint_position.append(row["joint_position"])
        self.gripper_position.append(row["gripper_position"])
        self.action_joint.append(row["action_joint"])
        self.action_gripper.append(row["action_gripper"])
        if row["ee_state"] is not None:
            self.ee_state.append(row["ee_state"])
        if row["ee_action"] is not None:
            self.ee_action.append(row["ee_action"])
        if row["observation"] is not None:
            self.observation.append(row["observation"])

    @property
    def length(self) -> int:
        """Steps buffered [-]. """
        return len(self.joint_position)


class TrajectoryRecorder:
    """Buffers steps per environment and closes finished episodes.

    Args:
        robot: The robot the steps are read from, so a closed episode can be checked against it.
        fps: Control rate of the steps [Hz].
        task: Task description written into every episode.
        observation_blocks: What the observed columns are, when the steps carry an observation. Fixed for the whole
            recording, because it is the *task's* vocabulary and a recording whose columns changed meaning halfway
            through would produce a dataset nothing could be trained on.
    """

    def __init__(
        self,
        robot: RobotSpec,
        *,
        fps: float,
        task: str = "",
        observation_blocks: Sequence[ObservationBlock] = (),
    ) -> None:
        self.robot = robot
        self.fps = float(fps)
        self.task = task
        self.observation_blocks: tuple[ObservationBlock, ...] = tuple(observation_blocks)
        self._buffers: dict[int, _Buffer] = {}
        self._episodes: list[Episode] = []
        self._next_index = 0

    @property
    def episodes(self) -> tuple[Episode, ...]:
        """Episodes closed so far, in the order they finished."""
        return tuple(self._episodes)

    @property
    def pending(self) -> dict[int, int]:
        """Environment index to the number of steps buffered for it [-]. """
        return {env_id: buffer.length for env_id, buffer in self._buffers.items()}

    def observe(self, snapshot: BatchStep) -> None:
        """Buffers one step for every environment in the snapshot.

        Args:
            snapshot: The step's channels.

        Raises:
            ExportError: If the snapshot's observation is described by different blocks than this recorder's, which
                would put one task's names on another task's numbers.
        """
        if snapshot.observation is not None and tuple(snapshot.observation_blocks) != self.observation_blocks:
            raise ExportError(
                "snapshot.observation_blocks",
                f"describe {[block.name for block in snapshot.observation_blocks]} where this recording's are "
                f"{[block.name for block in self.observation_blocks]}",
            )
        for row, env_id in enumerate(np.asarray(snapshot.env_ids).reshape(-1).tolist()):
            self._buffers.setdefault(int(env_id), _Buffer()).append(snapshot.for_row(row))

    def close(self, env_id: int, *, success: bool, extra: Mapping[str, Any] | None = None) -> Episode | None:
        """Closes an environment's episode and records it.

        A step count is not taken on trust: the episode's length is the number of steps that were observed for it, and
        an environment that is closed with nothing buffered - a reset that happened before its first observed step -
        produces no episode rather than an empty one.

        Args:
            env_id: Environment index.
            success: Whether the task's own predicate latched.
            extra: Anything else worth keeping per episode, JSON-serializable.

        Returns:
            The closed episode, or ``None`` when there was nothing buffered.
        """
        buffer = self._buffers.pop(int(env_id), None)
        if buffer is None or buffer.length == 0:
            return None
        episode = Episode(
            index=self._next_index,
            arm_count=self.robot.num_arms,
            state_joint=np.stack(buffer.joint_position).astype(np.float32),
            state_gripper=np.stack(buffer.gripper_position).astype(np.float32),
            action_joint=np.stack(buffer.action_joint).astype(np.float32),
            action_gripper=np.stack(buffer.action_gripper).astype(np.float32),
            fps=self.fps,
            ee_state=np.stack(buffer.ee_state).astype(np.float32) if buffer.ee_state else None,
            ee_action=np.stack(buffer.ee_action).astype(np.float32) if buffer.ee_action else None,
            observation=np.stack(buffer.observation).astype(np.float32) if buffer.observation else None,
            observation_blocks=self.observation_blocks if buffer.observation else (),
            task=self.task,
            success=bool(success),
            extra=dict(extra or {}),
        )
        self._next_index += 1
        self._episodes.append(episode)
        return episode

    def discard(self, env_id: int) -> None:
        """Throws away an environment's buffer without recording an episode.

        Used when an episode ends for a reason that makes it unusable - the settle window at a scene build, a reset
        between waves - where keeping it would put a fragment of a trajectory in a training set.

        Args:
            env_id: Environment index.
        """
        self._buffers.pop(int(env_id), None)

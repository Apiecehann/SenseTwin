"""The neutral container the exporter speaks in: a robot's arms, and one demonstration as arrays.

Two decisions shape everything below.

**A robot is a tuple of arms, not an arm.** ``RobotSpec.arms`` has one element today and two for a bimanual robot, and
every array is laid out so that the second arm is a second *block* rather than a second code path. Channel order is
per arm - arm 0's joints, arm 0's gripper, arm 1's joints, arm 1's gripper - which is the order a task composes its own
action terms in, so a recorded channel index maps to a joint name by arithmetic instead of by a lookup table that
somebody has to keep in step.

**One episode is arrays and nothing else.** No simulator, no torch, no config object: numpy in, numpy out. That is what
makes the whole export path - conversions, three file formats, the round trips that prove them - testable in
milliseconds on a machine with no GPU, which is the only way a data format stays correct.

The arrays come in three sizes and two kinds:

* ``(T, J)`` **joint** channels: the measured arm joint positions and the commanded arm joint targets, both in radians.
  ``J`` is the sum over arms, arm-major.
* ``(T, G)`` **gripper** channels. These are split on purpose, because the measured and commanded sides do not even
  have the same width and are not in the same unit: the measured side is one joint position per finger in metres, the
  commanded side is one channel per gripper in ``[-1, 1]``, a *width* command that the action term expands to joint
  targets. A representation that subtracted one from the other would be subtracting a command from a length.
* ``(T, A, 7)`` **tool poses**, position then ``(x, y, z, w)`` quaternion. ``A`` is the number of arms. Two of these
  exist and the difference is the whole of the End-Effector space: the *measured* pose the simulator reports, and the
  *commanded* pose, which only exists if the recorder could evaluate forward kinematics - so it is ``None`` on a
  dataset that was recorded without it and the End-Effector space then refuses to be built rather than silently
  exporting the measured pose twice.

**One more array, and it is not the robot's.** A dataset meant to train a policy has to carry the *observation the
policy is handed*, and that is a task's own vector - this task's ``policy`` group holds the cup's pose, the goal and the
side command, none of which is proprioception and none of which is derivable from the robot's joints. So an episode may
also carry ``observation``, ``(T, D)`` per-column values named by the task's own observation terms
(:class:`ObservationBlock`). It travels beside the robot state rather than replacing it, as a final run of blocks in
the state vector, because the two answer different questions: the robot state is what the *space* layer needs - the
End-Effector space cannot be computed without the joint positions - and the observation is what a *model* needs. A
recording without one is a recording no policy can be trained on, which is what ``docs/09-policy`` §7 states as the
reason this array exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

__all__ = ["ArmSpec", "Episode", "ExportError", "ObservationBlock", "RobotSpec"]

_FLOAT = np.float32


class ExportError(ValueError):
    """Raised when a dataset cannot be built as asked.

    Attributes:
        setting: Dotted name of whatever could not be built, e.g. ``"space"`` or ``"episode[3].action_joint"``.
        problem: What is wrong with it.
    """

    def __init__(self, setting: str, problem: str) -> None:
        super().__init__(f"{setting}: {problem}")
        self.setting = setting
        self.problem = problem


@dataclass(frozen=True, slots=True)
class ArmSpec:
    """One arm of a robot, and the channels that address it.

    Attributes:
        name: Short name used as the channel prefix, e.g. ``"arm"``, ``"left"``, ``"right"``. Channel names are
            ``<name>.<joint>``, so this has to be unique within a :class:`RobotSpec`.
        joint_names: Arm joint names, in the order the arm's channels are laid out [rad].
        gripper_joint_names: Measured gripper joint names, in order [m or rad]. Two on a parallel jaw, and the width the
            jaws are actually at is derived from them rather than read from one of them.
        gripper_command_names: Gripper *command* channels, in order [-1, 1]. Not the same list as
            :attr:`gripper_joint_names`, and not the same length: one width channel drives both jaws on a parallel
            gripper, so a two-joint gripper has one command channel.
        ee_body: Body name whose pose is the arm's tool point, e.g. ``"panda_hand"``. Empty when the arm has no
            tool pose, which is what makes the End-Effector space unavailable rather than wrong.
    """

    name: str
    joint_names: tuple[str, ...]
    gripper_joint_names: tuple[str, ...] = ()
    gripper_command_names: tuple[str, ...] = ()
    ee_body: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ExportError("robot.arms[].name", "an arm needs a name; it is the prefix of every channel it owns")
        if not self.joint_names:
            raise ExportError(f"robot.arms[{self.name}].joint_names", "an arm needs at least one joint")
        for label, names in (
            ("joint_names", self.joint_names),
            ("gripper_joint_names", self.gripper_joint_names),
            ("gripper_command_names", self.gripper_command_names),
        ):
            if len(set(names)) != len(names):
                raise ExportError(
                    f"robot.arms[{self.name}].{label}",
                    f"names repeat in {list(names)}; a channel addressed by name needs unique names",
                )

    @property
    def joint_count(self) -> int:
        """Number of arm joint channels [-]. """
        return len(self.joint_names)

    @property
    def gripper_joint_count(self) -> int:
        """Number of measured gripper channels [-]. """
        return len(self.gripper_joint_names)

    @property
    def gripper_command_count(self) -> int:
        """Number of commanded gripper channels [-]. """
        return len(self.gripper_command_names)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "name": self.name,
            "joint_names": list(self.joint_names),
            "gripper_joint_names": list(self.gripper_joint_names),
            "gripper_command_names": list(self.gripper_command_names),
            "ee_body": self.ee_body,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArmSpec":
        """Rebuilds an arm from :meth:`to_dict` output."""
        return cls(
            name=str(payload["name"]),
            joint_names=tuple(payload["joint_names"]),
            gripper_joint_names=tuple(payload.get("gripper_joint_names", ())),
            gripper_command_names=tuple(payload.get("gripper_command_names", ())),
            ee_body=str(payload.get("ee_body", "")),
        )


@dataclass(frozen=True, slots=True)
class RobotSpec:
    """A robot as the exporter sees it: a name and a tuple of arms.

    Attributes:
        name: Robot name, e.g. ``"franka_panda"``.
        arms: One entry per arm. Everything downstream loops over this, so a bimanual robot is this tuple having two
            elements and nothing else.
    """

    name: str
    arms: tuple[ArmSpec, ...]

    def __post_init__(self) -> None:
        if not self.arms:
            raise ExportError("robot.arms", "a robot needs at least one arm")
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ExportError("robot.arms", f"arm names repeat in {names}; the name prefixes every channel of the arm")

    @property
    def num_arms(self) -> int:
        """Number of arms [-]. """
        return len(self.arms)

    @property
    def joint_count(self) -> int:
        """Total arm joint channels across every arm [-]. """
        return sum(arm.joint_count for arm in self.arms)

    @property
    def gripper_joint_count(self) -> int:
        """Total measured gripper channels across every arm [-]. """
        return sum(arm.gripper_joint_count for arm in self.arms)

    @property
    def gripper_command_count(self) -> int:
        """Total commanded gripper channels across every arm [-]. """
        return sum(arm.gripper_command_count for arm in self.arms)

    def arm(self, name: str) -> ArmSpec:
        """Returns the arm called *name*.

        Raises:
            ExportError: If there is no such arm.
        """
        for candidate in self.arms:
            if candidate.name == name:
                return candidate
        raise ExportError("robot.arms", f"no arm named {name!r}; the robot has {[a.name for a in self.arms]}")

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {"name": self.name, "arms": [arm.to_dict() for arm in self.arms]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RobotSpec":
        """Rebuilds a robot from :meth:`to_dict` output."""
        return cls(name=str(payload["name"]), arms=tuple(ArmSpec.from_dict(a) for a in payload["arms"]))


@dataclass(frozen=True, slots=True)
class ObservationBlock:
    """One named run of observation channels: one term of a task's observation group.

    The block structure is the *task's*, not this module's: the environment's observation manager declares a group as
    an ordered list of terms, each with its own width, and this carries exactly that shape so a dataset's observation
    columns can be addressed by the name the task calls them. A flat list of 27 names would be 27 names with no way to
    say that four of them are one quaternion.

    Attributes:
        name: Block name, e.g. ``"privileged.cup_quat_in_base"``.
        channels: Per-channel names, one per channel; a term of width one names itself, a wider one appends an index.
    """

    name: str
    channels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise ExportError("observation.name", "an observation block needs a name; it prefixes every channel of it")
        if not self.channels:
            raise ExportError(f"observation[{self.name}].channels", "a block needs at least one channel")
        if len(set(self.channels)) != len(self.channels):
            raise ExportError(
                f"observation[{self.name}].channels",
                f"names repeat in {list(self.channels)}; a channel addressed by name needs unique names",
            )

    @property
    def width(self) -> int:
        """Number of channels [-]. """
        return len(self.channels)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {"name": self.name, "channels": list(self.channels), "width": self.width}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ObservationBlock":
        """Rebuilds a block from :meth:`to_dict` output."""
        return cls(name=str(payload["name"]), channels=tuple(str(name) for name in payload["channels"]))


@dataclass(frozen=True, slots=True)
class Episode:
    """One demonstration, as arrays.

    Every array's leading axis is the control step, and every float array is ``float32`` - the dtype the simulation
    holds, so no export silently widens the data and no file format has to choose.

    Attributes:
        index: Position of this episode in the dataset [-].
        arm_count: Number of arms the tool-pose arrays carry; checked against the robot's.
        fps: Control rate the steps are at [Hz]. Recorded per episode rather than per dataset because a dataset built
            from two runs at different rates is a real thing and a single number would be a lie.
        state_joint: ``(T, J)`` measured arm joint positions [rad], arm-major.
        state_gripper: ``(T, G)`` measured gripper joint positions [m or rad], arm-major.
        action_joint: ``(T, J)`` commanded arm joint targets [rad], arm-major. The *resolved* target - what the action
            term wrote to the articulation - not the raw policy channel, which is an offset from the default pose
            scaled by the term's ``scale``.
        action_gripper: ``(T, C)`` commanded gripper channels [-1, 1], arm-major.
        ee_state: ``(T, A, 7)`` measured tool poses, position then ``xyzw`` quaternion, or ``None`` when the recorder
            did not read them.
        ee_action: ``(T, A, 7)`` tool poses of the *commanded* joint targets, from forward kinematics of the target,
            or ``None`` when the recorder could not evaluate it. The End-Effector space needs this and refuses to be
            built without it.
        observation: ``(T, D)`` task observation the controller was handed, or ``None`` when the recording did not
            read one. Concatenated in :attr:`observation_blocks` order.
        observation_blocks: What those columns are, one block per observation term.
        video: View name to that view's frames as ``(T, H, W, 3)`` uint8, or ``None`` for an episode with no picture.
            The one array that is not a number, and the reason it is here rather than in a writer: a camera frame is a
            *recording* of the task (`docs/11-recording`), and whether a dataset carries it is a decision the format
            makes, not the recorder.
        task: Task description, one per episode.
        success: Whether the task's own predicate latched.
        extra: Anything else worth keeping, JSON-serializable.
    """

    index: int
    arm_count: int
    state_joint: np.ndarray
    state_gripper: np.ndarray
    action_joint: np.ndarray
    action_gripper: np.ndarray
    fps: float = 30.0
    ee_state: np.ndarray | None = None
    ee_action: np.ndarray | None = None
    observation: np.ndarray | None = None
    observation_blocks: tuple[ObservationBlock, ...] = ()
    video: Mapping[str, np.ndarray] | None = None
    task: str = ""
    success: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)
    sensed: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        lengths = {
            "state_joint": len(self.state_joint),
            "state_gripper": len(self.state_gripper),
            "action_joint": len(self.action_joint),
            "action_gripper": len(self.action_gripper),
        }
        for name, array in (("ee_state", self.ee_state), ("ee_action", self.ee_action)):
            if array is not None:
                lengths[name] = len(array)
        if self.observation is not None:
            lengths["observation"] = len(self.observation)
        if self.video is not None:
            lengths.update({f"video[{view}]": len(frames) for view, frames in self.video.items()})
        lengths.update({f"sensed[{key}]": len(value) for key, value in self.sensed.items()})
        if len(set(lengths.values())) != 1:
            raise ExportError(
                f"episode[{self.index}]",
                f"every channel must have the same number of steps, got {lengths}",
            )
        if not lengths["state_joint"]:
            raise ExportError(f"episode[{self.index}]", "an episode with no steps is not an episode")
        if self.fps <= 0.0:
            raise ExportError(f"episode[{self.index}].fps", f"must be positive, got {self.fps}")
        for name in ("ee_state", "ee_action"):
            array = getattr(self, name)
            if array is not None and array.ndim != 3:
                raise ExportError(
                    f"episode[{self.index}].{name}",
                    f"tool poses are (steps, arms, 7), got shape {array.shape}",
                )
            if array is not None and array.shape[1] != self.arm_count:
                raise ExportError(
                    f"episode[{self.index}].{name}",
                    f"carries {array.shape[1]} arm(s) and the robot has {self.arm_count}",
                )
        self._check_observation()
        self._check_video()

    def _check_video(self) -> None:
        """Refuses frames that cannot be a video of this episode.

        Raises:
            ExportError: If a view's name cannot be a directory, or its frames are not ``(steps, height, width, 3)``
                uint8 of this episode's length. Two views of one size are two videos, which is the shipped task's own
                case at 480x270 each: a view is a feature and a directory of its own, so nothing here compares them.
        """
        if not self.video:
            return
        for view, frames in self.video.items():
            if not view or "/" in view or view != view.strip():
                raise ExportError(
                    f"episode[{self.index}].video[{view!r}]",
                    "a view name becomes a directory in a dataset, so it must be non-empty, trimmed and free of '/'",
                )
            array = np.asarray(frames)
            if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
                raise ExportError(
                    f"episode[{self.index}].video[{view}]",
                    f"frames are (steps, height, width, 3) uint8, got {array.shape} {array.dtype}",
                )
            if array.shape[0] != self.length:
                raise ExportError(
                    f"episode[{self.index}].video[{view}]",
                    f"holds {array.shape[0]} frame(s) for an episode of {self.length} step(s)",
                )

    def _check_observation(self) -> None:
        """Refuses an observation whose blocks do not describe the array beside them.

        Raises:
            ExportError: If the array and its blocks do not agree, or one is present without the other.
        """
        if self.observation is None or not self.observation_blocks:
            if self.observation is not None or self.observation_blocks:
                raise ExportError(
                    f"episode[{self.index}].observation",
                    "the array and its blocks are present or absent together; a vector nobody can name is not "
                    "trainable and a name list with no vector is not a recording",
                )
            return
        if self.observation.ndim != 2:
            raise ExportError(
                f"episode[{self.index}].observation",
                f"an observation is (steps, channels), got shape {self.observation.shape}",
            )
        described = sum(block.width for block in self.observation_blocks)
        if described != self.observation.shape[1]:
            raise ExportError(
                f"episode[{self.index}].observation",
                f"is {self.observation.shape[1]} channel(s) wide and its blocks describe {described}",
            )
        names = [block.name for block in self.observation_blocks]
        if len(set(names)) != len(names):
            raise ExportError(
                f"episode[{self.index}].observation_blocks",
                f"block names repeat in {names}; the blocks are the columns' vocabulary",
            )

    @property
    def length(self) -> int:
        """Number of control steps [-]. """
        return int(self.state_joint.shape[0])

    @property
    def has_ee(self) -> bool:
        """Whether both tool-pose arrays are present, i.e. whether End-Effector space can be built."""
        return self.ee_state is not None and self.ee_action is not None

    @property
    def has_observation(self) -> bool:
        """Whether a task observation was recorded, i.e. whether a policy could be trained on this episode."""
        return self.observation is not None

    @property
    def has_video(self) -> bool:
        """Whether the episode carries pictures [-]. """
        return bool(self.video)

    def state(self) -> tuple[np.ndarray, ...]:
        """Returns the measured arrays, in the order a writer stores them."""
        return (self.state_joint, self.state_gripper)

    def to_meta(self) -> dict[str, Any]:
        """Returns the single-valued facts about this episode, as a JSON-serializable dictionary."""
        return {
            "index": self.index,
            "length": self.length,
            "fps": float(self.fps),
            "task": self.task,
            "success": bool(self.success),
            **dict(self.extra),
        }

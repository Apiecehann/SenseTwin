"""Layer 1 of 3: the coordinate space an action is expressed in - joint, or end-effector.

A *space* answers one question: which numbers describe the robot, and which of them are a pose. It is deliberately not
aware of absolute/relative/delta - that is layer 2 - and not aware of any file - that is layer 3. The only thing it
hands on is a state vector, an action vector, and a layout saying what each channel *is*, because a representation
cannot be applied to a bag of floats: subtracting a normalised gripper command from a measured finger position is a
unit error, and offsetting a quaternion needs to know it is a rotation rather than four independent numbers.

Three channel kinds cover every channel either space produces:

``POSITION``
    A vector in a metric space: joint angles [rad], a tool position [m]. Offsets are subtractions.
``ROTATION``
    Four consecutive channels holding an ``(x, y, z, w)`` quaternion, or three holding a rotation vector once a
    tangent-space representation has coded it. Offsets are rotations of the reference, not subtractions.
``COMMAND``
    A bounded command with no metric meaning - the gripper's ``[-1, 1]`` width channel. **Never offset.** The rule is
    not a convenience: the gripper's *measured* coordinate is in metres (Panda) or radians (Robotiq), so ``command - position`` is a subtraction
    between a fraction and a length, and a dataset built that way trains on noise that looks like a signal.

The two spaces:

* **Joint** - the measured arm joint positions against the commanded ones, plus the measured gripper joints against the
  gripper command. This is LeRobot's default and needs no kinematic model.
* **End-Effector** - the tool pose of each arm. The state side is the pose the simulator reports; the action side is
  :func:`forward-kinematic <deps.fk.ForwardKinematics>` pose of the *commanded joint target*, which is a different
  number from the pose the arm reached - a position servo realises about a sixth of a commanded step at this stack's
  gains (see :func:`hardware.kinematics.servo_lead_factor`). It is ``None`` on a recording that did not evaluate it,
  and this layer then refuses the space rather than exporting the measured pose under the action's name.

Both spaces also carry the episode's **task observation**, when it has one, as further state blocks. It is not part of
either space - a space is about the robot - but it is part of the state vector, and the state vector is what a dataset's
``observation.state`` holds; see :func:`_observation_parts` for why it sits beside the robot's channels rather than
replacing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from sensetwin.learning.export.episode import Episode, ExportError, RobotSpec

__all__ = [
    "ActionSpace",
    "Block",
    "ChannelKind",
    "ChannelLayout",
    "Channels",
    "build_channels",
]


class ActionSpace(StrEnum):
    """Coordinate space an action is expressed in."""

    JOINT = "joint"
    """One channel per joint, in radians. Needs no kinematic model."""
    EE = "ee"
    """A tool pose per arm: position [m] and orientation. Needs forward kinematics."""


class ChannelKind(StrEnum):
    """What a block of channels is, and therefore how a representation may offset it."""

    POSITION = "position"
    ROTATION = "rotation"
    COMMAND = "command"


@dataclass(frozen=True, slots=True)
class Block:
    """One named run of channels, and where it starts.

    Attributes:
        name: Block name, e.g. ``"arm.ee_position"``. Two blocks with the same name in the state and the action
            vectors are each other's reference - that pairing *is* how a representation finds what to offset against.
        kind: What it is.
        channels: Per-channel names, one per channel, e.g. ``("arm.ee_position.x", ...)``. This is what a file's
            ``names`` field holds, so it has to be one name per column rather than one per block: a joint block of
            seven channels is seven named joints, and a dataset whose columns are called ``"joints"`` seven times tells
            a reader nothing.
        offset: Index of its first channel in the vector it belongs to [-].
    """

    name: str
    kind: ChannelKind
    channels: tuple[str, ...]
    offset: int

    def __post_init__(self) -> None:
        if not self.channels:
            raise ExportError("layout", f"block {self.name!r} has no channels")
        if len(set(self.channels)) != len(self.channels):
            raise ExportError("layout", f"block {self.name!r} repeats a channel name in {list(self.channels)}")

    @property
    def width(self) -> int:
        """Number of channels [-]. """
        return len(self.channels)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "name": self.name,
            "kind": str(self.kind),
            "channels": list(self.channels),
            "width": self.width,
            "offset": self.offset,
        }


@dataclass(frozen=True, slots=True)
class ChannelLayout:
    """The channel vocabulary of one vector, as an ordered tuple of blocks.

    Attributes:
        blocks: The blocks, in channel order; their offsets are contiguous from zero.
    """

    blocks: tuple[Block, ...]

    def __post_init__(self) -> None:
        expected = 0
        for block in self.blocks:
            if block.offset != expected:
                raise ExportError(
                    "layout",
                    f"block {block.name!r} claims offset {block.offset} where {expected} is next; offsets are contiguous",
                )
            if block.width <= 0:
                raise ExportError("layout", f"block {block.name!r} has width {block.width}")
            expected += block.width

    @property
    def dimension(self) -> int:
        """Total number of channels [-]. """
        return sum(block.width for block in self.blocks)

    @property
    def names(self) -> tuple[str, ...]:
        """Block names, in channel order."""
        return tuple(block.name for block in self.blocks)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """One name per channel, in channel order."""
        return tuple(name for block in self.blocks for name in block.channels)

    def find(self, name: str) -> Block | None:
        """Returns the block called *name*, or ``None``.

        Args:
            name: Block name.

        Returns:
            The block, or ``None`` when this layout has no such name.
        """
        for block in self.blocks:
            if block.name == name:
                return block
        return None

    def block(self, name: str) -> Block:
        """Returns the block called *name*.

        Raises:
            ExportError: If there is no such block, naming the ones there are.
        """
        found = self.find(name)
        if found is None:
            raise ExportError("layout", f"no block named {name!r}; this layout has {list(self.names)}")
        return found

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {"dimension": self.dimension, "blocks": [block.to_dict() for block in self.blocks]}

    @staticmethod
    def of(blocks: list[tuple[str, ChannelKind, tuple[str, ...]]]) -> "ChannelLayout":
        """Builds a layout from ``(name, kind, channels)`` triples, assigning offsets in order.

        Args:
            blocks: Name, kind and per-channel names of each block, in channel order.

        Returns:
            The layout.
        """
        out: list[Block] = []
        offset = 0
        for name, kind, channels in blocks:
            out.append(Block(name=name, kind=kind, channels=tuple(channels), offset=offset))
            offset += len(channels)
        return ChannelLayout(blocks=tuple(out))


@dataclass(frozen=True, slots=True)
class Channels:
    """One episode seen through one space: the state vector and the action vector.

    Attributes:
        state: ``(T, D_state)`` float32 measured channels; the policy's observation.
        action: ``(T, D_action)`` float32 commanded channels; the target.
        state_layout: What the state's channels are.
        action_layout: What the action's channels are.
    """

    state: np.ndarray
    action: np.ndarray
    state_layout: ChannelLayout
    action_layout: ChannelLayout

    def __post_init__(self) -> None:
        if self.state.ndim != 2 or self.action.ndim != 2:
            raise ExportError("channels", f"state and action are (T, D), got {self.state.shape} and {self.action.shape}")
        if self.state.shape[0] != self.action.shape[0]:
            raise ExportError(
                "channels", f"state has {self.state.shape[0]} steps and action {self.action.shape[0]}"
            )
        if self.state.shape[1] != self.state_layout.dimension:
            raise ExportError(
                "channels", f"state is {self.state.shape[1]} wide and its layout describes {self.state_layout.dimension}"
            )
        if self.action.shape[1] != self.action_layout.dimension:
            raise ExportError(
                "channels",
                f"action is {self.action.shape[1]} wide and its layout describes {self.action_layout.dimension}",
            )

    def offsets(self, name: str) -> tuple[int, int]:
        """Returns the ``(start, stop)`` channel range of a block of the state vector.

        Args:
            name: State block name.

        Returns:
            Half-open channel range.
        """
        block = self.state_layout.block(name)
        return block.offset, block.offset + block.width


def _stack(parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]]) -> tuple[np.ndarray, ChannelLayout]:
    """Concatenates named blocks into one vector and its layout.

    Args:
        parts: ``(name, kind, channels, array)`` tuples in channel order; each array is ``(T, len(channels))``.

    Returns:
        The ``(T, D)`` float32 vector and its layout.

    Raises:
        ExportError: If a block's channel names do not match its array's width.
    """
    for name, _, channels, array in parts:
        if len(channels) != int(array.shape[1]):
            raise ExportError(
                "layout", f"block {name!r} names {len(channels)} channel(s) and the array is {array.shape[1]} wide"
            )
    layout = ChannelLayout.of([(name, kind, channels) for name, kind, channels, _ in parts])
    if not parts:
        return np.zeros((0, 0), dtype=np.float32), layout
    vector = np.concatenate([array.astype(np.float32, copy=False) for _, _, _, array in parts], axis=1)
    return vector, layout


def _check_width(episode: Episode, robot: RobotSpec, name: str, width: int, expected: int) -> None:
    """Refuses an episode whose channel count does not match the robot it claims to be from.

    Args:
        episode: The episode.
        robot: The robot.
        name: Channel family, for the message.
        width: Width the episode carries [-].
        expected: Width the robot describes [-].

    Raises:
        ExportError: If the two disagree, naming both.
    """
    if width != expected:
        raise ExportError(
            f"episode[{episode.index}].{name}",
            f"carries {width} channel(s) where robot {robot.name!r} describes {expected}",
        )


def build_channels(episode: Episode, space: ActionSpace, robot: RobotSpec) -> Channels:
    """Builds one episode's state and action vectors in the requested space.

    Args:
        episode: The episode.
        space: Which coordinate space.
        robot: The robot the episode came from.

    Returns:
        The two vectors and their layouts.

    Raises:
        ExportError: If the episode's widths do not match the robot, or the End-Effector space was asked for on a
            recording with no tool poses.
    """
    _check_width(episode, robot, "state_joint", episode.state_joint.shape[1], robot.joint_count)
    _check_width(episode, robot, "state_gripper", episode.state_gripper.shape[1], robot.gripper_joint_count)
    _check_width(episode, robot, "action_joint", episode.action_joint.shape[1], robot.joint_count)
    _check_width(episode, robot, "action_gripper", episode.action_gripper.shape[1], robot.gripper_command_count)
    if episode.arm_count != robot.num_arms:
        raise ExportError(
            f"episode[{episode.index}].arm_count",
            f"is {episode.arm_count} where robot {robot.name!r} has {robot.num_arms} arm(s)",
        )
    if space is ActionSpace.JOINT:
        return _joint_channels(episode, robot)
    if space is ActionSpace.EE:
        return _ee_channels(episode, robot)
    raise ExportError("space", f"unknown space {space!r}; known: {[str(s) for s in ActionSpace]}")


def _observation_parts(episode: Episode) -> list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]]:
    """Returns the episode's task observation as state blocks, or nothing when it has none.

    The observation travels as extra **state** channels - after the robot's, never instead of them - for two reasons
    that are worth stating because the alternative looks tidier:

    * the End-Effector space *needs* the joint positions, so a state vector that had been replaced by a task's
      observation could not compute it;
    * which group a policy reads is this study's independent variable, so the observation is a recording's own
      vocabulary rather than a replacement for the robot's state.

    It is labelled :attr:`~export.spaces.ChannelKind.POSITION` whatever it holds. That is not a claim about the
    columns - one of this task's terms is a quaternion - but a statement about what the label is used for: a
    representation offsets *action* channels and looks its counterpart up **by block name** among the state's, and an
    observation block has no counterpart in the action vector, so no representation ever reads this kind. The per-term
    structure survives in the block names, which is where a reader picks the columns they want.

    Args:
        episode: The episode.

    Returns:
        One ``(name, kind, channels, array)`` per observation term, in order.
    """
    if episode.observation is None:
        return []
    parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    offset = 0
    for block in episode.observation_blocks:
        values = episode.observation[:, offset : offset + block.width]
        parts.append((block.name, ChannelKind.POSITION, block.channels, values))
        offset += block.width
    return parts


def _joint_channels(episode: Episode, robot: RobotSpec) -> Channels:
    """Builds joint-space channels: every measured joint against every commanded one.

    Names are the arm's own joint names with the arm's name prefixed, so the vector says which joint each number is
    without a separate table. The gripper's *command* block is named from
    :attr:`~export.episode.ArmSpec.gripper_command_names` and is therefore deliberately **not** the same block name as
    the measured gripper joints: same width would be a coincidence, and the two are not in the same unit.

    Args:
        episode: The episode.
        robot: The robot.

    Returns:
        Joint-space channels.
    """
    state_parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    action_parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    joint_at = gripper_at = command_at = 0
    for arm in robot.arms:
        joints = slice(joint_at, joint_at + arm.joint_count)
        joint_names = tuple(f"{arm.name}.{name}" for name in arm.joint_names)
        state_parts.append((arm.name + ".joints", ChannelKind.POSITION, joint_names, episode.state_joint[:, joints]))
        action_parts.append((arm.name + ".joints", ChannelKind.POSITION, joint_names, episode.action_joint[:, joints]))
        joint_at += arm.joint_count

        # An arm with no gripper contributes no gripper channels, in either direction. Emitting the block anyway is not
        # a harmless empty run of columns: a block with no channels is a layout that cannot describe a vector, so the
        # arm would be refused outright - and a fixed-finger hand, or a base, is a robot this exporter has no business
        # turning away. The two sides are separate because a gripper need not have a command channel (a passive one).
        fingers = slice(gripper_at, gripper_at + arm.gripper_joint_count)
        if arm.gripper_joint_count:
            finger_names = tuple(f"{arm.name}.{name}" for name in arm.gripper_joint_names)
            state_parts.append(
                (arm.name + ".gripper", ChannelKind.POSITION, finger_names, episode.state_gripper[:, fingers])
            )
        gripper_at += arm.gripper_joint_count

        commands = slice(command_at, command_at + arm.gripper_command_count)
        if arm.gripper_command_count:
            command_names = tuple(f"{arm.name}.{name}" for name in arm.gripper_command_names)
            action_parts.append(
                (arm.name + ".gripper", ChannelKind.COMMAND, command_names, episode.action_gripper[:, commands])
            )
        command_at += arm.gripper_command_count

    state_parts.extend(_observation_parts(episode))
    state, state_layout = _stack(state_parts)
    action, action_layout = _stack(action_parts)
    return Channels(state=state, action=action, state_layout=state_layout, action_layout=action_layout)


def _ee_channels(episode: Episode, robot: RobotSpec) -> Channels:
    """Builds end-effector channels: each arm's tool pose against the pose of its commanded joint target.

    The orientation block is four channels - a quaternion - because that is what a pose is. A tangent-space
    representation narrows it to three (a rotation vector) in layer 2, which is where the dimension of an EE action
    legitimately depends on the representation rather than on the space.

    Args:
        episode: The episode.
        robot: The robot.

    Returns:
        End-effector channels.

    Raises:
        ExportError: If the recording has no tool poses, or an arm declares no tool body.
    """
    if not episode.has_ee:
        missing = [
            name
            for name, value in (("ee_state", episode.ee_state), ("ee_action", episode.ee_action))
            if value is None
        ]
        raise ExportError(
            "space",
            f"the '{ActionSpace.EE}' space needs tool poses and episode {episode.index} has none "
            f"({missing} is None); it was recorded without forward kinematics, and exporting the measured pose under "
            f"the action's name would put a lag into the target",
        )
    assert episode.ee_state is not None and episode.ee_action is not None

    state_parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    action_parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    gripper_at = command_at = 0
    for index, arm in enumerate(robot.arms):
        if not arm.ee_body:
            raise ExportError(
                f"robot.arms[{arm.name}].ee_body",
                f"is empty, so the '{ActionSpace.EE}' space has no tool pose for this arm",
            )
        position_names = tuple(f"{arm.name}.ee_position.{axis}" for axis in "xyz")
        rotation_names = tuple(f"{arm.name}.ee_rotation.{axis}" for axis in ("x", "y", "z", "w"))
        state_parts.append(
            (arm.name + ".ee_position", ChannelKind.POSITION, position_names, episode.ee_state[:, index, :3])
        )
        state_parts.append(
            (arm.name + ".ee_rotation", ChannelKind.ROTATION, rotation_names, episode.ee_state[:, index, 3:7])
        )
        action_parts.append(
            (arm.name + ".ee_position", ChannelKind.POSITION, position_names, episode.ee_action[:, index, :3])
        )
        action_parts.append(
            (arm.name + ".ee_rotation", ChannelKind.ROTATION, rotation_names, episode.ee_action[:, index, 3:7])
        )

        fingers = slice(gripper_at, gripper_at + arm.gripper_joint_count)
        if arm.gripper_joint_count:
            finger_names = tuple(f"{arm.name}.{name}" for name in arm.gripper_joint_names)
            state_parts.append(
                (arm.name + ".gripper", ChannelKind.POSITION, finger_names, episode.state_gripper[:, fingers])
            )
        gripper_at += arm.gripper_joint_count

        commands = slice(command_at, command_at + arm.gripper_command_count)
        if arm.gripper_command_count:
            command_names = tuple(f"{arm.name}.{name}" for name in arm.gripper_command_names)
            action_parts.append(
                (arm.name + ".gripper", ChannelKind.COMMAND, command_names, episode.action_gripper[:, commands])
            )
        command_at += arm.gripper_command_count

    state_parts.extend(_observation_parts(episode))
    state, state_layout = _stack(state_parts)
    action, action_layout = _stack(action_parts)
    return Channels(state=state, action=action, state_layout=state_layout, action_layout=action_layout)

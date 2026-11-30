"""Layer 2 of 3: how an action is expressed against a reference - absolute, relative, or delta.

The three answers to one question: *relative to what is this action written down?* They are UMI's and LeRobot's
definitions, and the differences are not stylistic - each buys something and pays for it somewhere else.

======================  ==========================================  ==========================================
Representation          Reference for the action at step ``t``      What it costs
======================  ==========================================  ==========================================
``absolute``            none - the target itself                    the global frame has to be consistent
``relative``            the **state at the start of the chunk**     nothing across chunks; needs a chunk length
``delta``               the **previous action**                     error accumulates over the episode
======================  ==========================================  ==========================================

``relative`` is the one with a parameter, and it is the reason this layer needs a chunk at all: UMI's definition is
that *all actions in a chunk share the same reference*, which is what makes the offsets centre around zero (the
training-friendly property OpenPI/pi0 is after) **and** what keeps the error from accumulating - each chunk re-anchors
on the measured state, so a hundred chunks are a hundred exact reconstructions rather than one 660-step sum. With
``chunk_size=1`` it degenerates to ``action - state`` at every step, which is the familiar form.

``delta`` has no chunk: the offset is from the previous action, and the first step of an episode has no previous
action so it references the state. Recovering an absolute action means summing every delta before it, and in float32
that sum is the error this module measures rather than argues about.

Two things this layer does that a naive implementation does not:

* **It offsets only channels that can be offset.** A ``COMMAND`` channel - the gripper's ``[-1, 1]`` width command -
  is carried through unchanged in all three representations, because its *state* counterpart is a finger position in
  metres. The subtraction is available and meaningless; see :mod:`export.spaces`.
* **It rotates orientations instead of subtracting them.** A ``ROTATION`` block is four quaternion channels, and its
  coded form is **three** channels holding a rotation vector: ``log(R_ref^T R_target)``. Subtracting four quaternion
  components would be an offset in no space at all, and the dimension change is real - an absolute EE action is seven
  numbers per arm, a relative or delta one is six.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.rotations import quat_multiply, quat_to_matrix, rotation_vector, rotation_vector_to_quat
from sensetwin.learning.export.spaces import ChannelKind, ChannelLayout, Channels

__all__ = ["ActionRepresentation", "CodedActions", "code", "decode"]


class ActionRepresentation(StrEnum):
    """How an action is written relative to a reference."""

    ABSOLUTE = "absolute"
    """The target itself, in the global frame."""
    RELATIVE = "relative"
    """Offset from the state at the start of the chunk; the reference is shared by the whole chunk."""
    DELTA = "delta"
    """Offset from the previous action; the first step of an episode references the state."""


@dataclass(frozen=True, slots=True)
class CodedActions:
    """An action vector after a representation has been applied.

    Attributes:
        action: ``(T, D)`` float32 coded actions. ``D`` is the space's action dimension except for the orientation
            blocks, which are three channels wide here instead of four.
        layout: What the coded channels are.
        representation: Which representation produced them.
        chunk_size: Chunk length the coder used [steps]; only ``relative`` reads it, and it is recorded either way
            because a dataset that cannot say how its actions were anchored cannot be decoded.
        reference: ``(T,)`` index of the state step each action was coded against. For ``delta`` it is ``max(t-1, 0)``
            and is the state only at ``t = 0``; kept so a reader does not have to re-derive the rule.
    """

    action: np.ndarray
    layout: ChannelLayout
    representation: ActionRepresentation
    chunk_size: int
    reference: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view of everything but the data."""
        return {
            "representation": str(self.representation),
            "chunk_size": int(self.chunk_size),
            "dimension": self.layout.dimension,
            "layout": self.layout.to_dict(),
        }


def _reference_index(length: int, representation: ActionRepresentation, chunk_size: int) -> np.ndarray:
    """Returns the state step each action is coded against.

    Args:
        length: Number of steps in the episode [-].
        representation: Which representation.
        chunk_size: Chunk length [steps].

    Returns:
        ``(length,)`` ``int64`` indices into the state vector.
    """
    steps = np.arange(length, dtype=np.int64)
    if representation is ActionRepresentation.RELATIVE:
        return (steps // chunk_size) * chunk_size
    if representation is ActionRepresentation.DELTA:
        return np.maximum(steps - 1, 0)
    return steps


def code(channels: Channels, representation: ActionRepresentation, chunk_size: int = 1) -> CodedActions:
    """Codes an episode's actions in the requested representation.

    Args:
        channels: One episode in one space, from :func:`export.spaces.build_channels`.
        representation: Which representation.
        chunk_size: Chunk length for ``relative`` [steps]; must be positive. Ignored by the other two, and recorded
            by all three.

    Returns:
        The coded actions.

    Raises:
        ExportError: If the chunk length is not positive.
    """
    if chunk_size < 1:
        raise ExportError("chunk_size", f"must be at least 1 step, got {chunk_size}")
    length = int(channels.action.shape[0])
    reference = _reference_index(length, representation, chunk_size)
    referential = representation is not ActionRepresentation.ABSOLUTE

    parts: list[tuple[str, ChannelKind, tuple[str, ...], np.ndarray]] = []
    for block in channels.action_layout.blocks:
        action = channels.action[:, block.offset : block.offset + block.width].astype(np.float64, copy=False)
        counterpart = channels.state_layout.find(block.name)
        if not referential or block.kind is ChannelKind.COMMAND or counterpart is None:
            parts.append((block.name, block.kind, block.channels, action))
            continue

        anchor = channels.state[reference, counterpart.offset : counterpart.offset + counterpart.width].astype(
            np.float64, copy=False
        )
        if representation is ActionRepresentation.DELTA and length > 1:
            # The reference sequence is [state_0, action_0, action_1, ...]: there is no action before the first.
            anchor = np.concatenate([anchor[:1], action[:-1]], axis=0)

        if block.kind is ChannelKind.POSITION:
            parts.append((block.name, block.kind, block.channels, action - anchor))
        elif block.kind is ChannelKind.ROTATION:
            relative = quat_to_matrix(anchor).transpose(0, 2, 1) @ quat_to_matrix(action)
            # Three channels, and the channel names follow: the coded block holds a rotation *vector*, so the fourth
            # name - the quaternion's scalar part - does not exist in it.
            parts.append((block.name, block.kind, block.channels[:3], rotation_vector(relative)))
        else:  # pragma: no cover - every kind is handled above
            raise ExportError("representation", f"cannot code a {block.kind!r} block")

    layout = ChannelLayout.of([(name, kind, channels) for name, kind, channels, _ in parts])
    coded = np.concatenate([array for _, _, _, array in parts], axis=1).astype(np.float32)
    return CodedActions(
        action=coded, layout=layout, representation=representation, chunk_size=int(chunk_size), reference=reference
    )


def decode(coded: CodedActions, channels: Channels) -> np.ndarray:
    """Recovers the absolute actions from coded ones.

    The inverse of :func:`code`, and the instrument the representations are checked with: a dataset that round-trips
    is one whose definition is consistent, and the size of the residual is the price of the representation.

    Args:
        coded: The coded actions.
        channels: The same episode and space the coding was made from; its state is the reference, and its action
            layout says how wide each block was before coding.

    Returns:
        ``(T, D)`` float32 actions in the space's own layout - the orientation blocks four channels wide again.

    Raises:
        ExportError: If the coded actions do not correspond to this episode's action layout.
    """
    length = int(coded.action.shape[0])
    if length != channels.action.shape[0]:
        raise ExportError(
            "decode", f"coded actions have {length} steps and the episode has {channels.action.shape[0]}"
        )

    parts: list[np.ndarray] = []
    for block in coded.layout.blocks:
        values = coded.action[:, block.offset : block.offset + block.width].astype(np.float64, copy=False)
        original = channels.action_layout.find(block.name)
        if original is None:
            raise ExportError(
                "decode",
                f"coded block {block.name!r} is not in this episode's action layout {list(channels.action_layout.names)}",
            )
        if coded.representation is ActionRepresentation.ABSOLUTE or block.kind is ChannelKind.COMMAND:
            parts.append(values)
            continue

        state_block = channels.state_layout.block(block.name)
        anchor = channels.state[
            coded.reference, state_block.offset : state_block.offset + state_block.width
        ].astype(np.float64, copy=False)

        if block.kind is ChannelKind.POSITION:
            if coded.representation is ActionRepresentation.DELTA:
                parts.append(anchor[:1] + np.cumsum(values, axis=0))
            else:
                parts.append(values + anchor)
        elif block.kind is ChannelKind.ROTATION:
            rotation = rotation_vector_to_quat(values)
            if coded.representation is ActionRepresentation.DELTA:
                # q_t = q_{t-1} * exp(v_t), anchored on the state's orientation at the first step.
                out = np.empty_like(rotation)
                running = anchor[:1]
                for step in range(length):
                    running = quat_multiply(running, rotation[step : step + 1])
                    out[step] = running[0]
                parts.append(out)
            else:
                parts.append(quat_multiply(anchor, rotation))
        else:  # pragma: no cover - every kind is handled above
            raise ExportError("decode", f"cannot decode a {block.kind!r} block")

    return np.concatenate(parts, axis=1).astype(np.float32)

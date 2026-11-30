"""The recorder's own constants: the application name, libjpeg's range and where a channel's values come from.

``APPLICATION_ID`` names the stream every recording is logged under, the two quality bounds are what a caller's
``jpeg_quality`` is checked against, and ``ROW_SOURCES`` is the map from an entity path to the attribute of a step
snapshot that carries it. They are here rather than in ``recording/recorder.py`` so a sibling that writes rows can read
one without importing the face. Every name is re-exported by ``recording/recorder.py``.
"""

from __future__ import annotations

from recording.schema import (
    ACTION_GRIPPER,
    ACTION_JOINT,
    ACTION_POSE,
    STATE_GRIPPER,
    STATE_JOINT,
    STATE_POSE,
)

APPLICATION_ID: str = "open_scaling_law"
"""Application name every recording of this repository is logged under [-]. It is what a viewer's recording list shows."""

MIN_QUALITY: int = 1
"""Lowest libjpeg quality a frame may be encoded at [-]. """

MAX_QUALITY: int = 100
"""Highest libjpeg quality a frame may be encoded at [-]. """

ROW_SOURCES: dict[str, str] = {
    STATE_JOINT: "joint_position",
    STATE_GRIPPER: "gripper_position",
    STATE_POSE: "ee_state",
    ACTION_JOINT: "action_joint",
    ACTION_GRIPPER: "action_gripper",
    ACTION_POSE: "ee_action",
}
"""Entity path to the attribute of a step snapshot it carries, for every channel that is not an observation.

The observation channels are not here: they are slices of one vector whose widths come from the task's own blocks, so
they are addressed by offset rather than by an attribute name.
"""

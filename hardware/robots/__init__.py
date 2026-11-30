"""Robot definitions.

Each module here answers "what is this robot": the names its joints and bodies are addressed by, its articulation
config, and any named configurations (a grasp-ready pose, a home pose) that tasks share. Nothing here knows about a
task, a scene layout, or where a USD file lives — the caller passes the USD path in.
"""

from __future__ import annotations

from hardware.robots.franka import (
    FRANKA_ARM_JOINT_EXPR,
    FRANKA_EE_BODY,
    FRANKA_GRASP_READY_JOINT_POS,
    FRANKA_GRIPPER_JOINT_EXPR,
    FRANKA_GRIPPER_OPEN_Q,
    franka_panda_cfg,
)

__all__ = [
    "FRANKA_ARM_JOINT_EXPR",
    "FRANKA_EE_BODY",
    "FRANKA_GRASP_READY_JOINT_POS",
    "FRANKA_GRIPPER_JOINT_EXPR",
    "FRANKA_GRIPPER_OPEN_Q",
    "franka_panda_cfg",
]

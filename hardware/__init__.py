"""Module 04 — Hardware: robots, sensors and planners.

The first slice is the **robot definition** (:mod:`hardware.robots`): what a Franka Panda *is* — its joint and body
names, its grasp-ready configuration, and its articulation config — independent of any task. A task then says where
the robot stands and what it must do; :mod:`tasks.move_cup` no longer hard-codes Panda joint names.

Still to come, and deliberately not stubbed here because a stub would overstate progress:

* **The frame transformer and the head camera** — an end-effector pose still comes from a body index rather than from a
  named frame, and the reference task's *head* camera has no measured mount and is not written down. The two mounts this
  project carries (:data:`hardware.sensors.camera.camera_cfg` turns each into a ``CameraCfg`` that renders) are **data a
  task config states** now, in one ``sensors:`` block per sheet (`docs/02-tasks` §13): a camera's name, the frame it is
  bolted to, where it stands and its lens, with the measured pair in the sheet that ships them
  (``docs/04-hardware`` §13.1). ``docs/04-hardware`` §4 is where the mounts, the lens, the renderer and a frame's own
  contract come from. A camera is the reason Newton's Warp tracer is the renderer at all: a task states what it must see.
* **Motion planning** — the *planning* half only: :mod:`hardware.planning` solves inverse kinematics, and a
  collision-aware trajectory planner (cuRobo's trajopt / motion planner) is still unwritten. Nothing consumes the
  planner yet; :mod:`control.scripted` keeps its damped-least-squares servo per tick because a cuRobo solve costs
  7.6 ms against an 8.3 ms control period.

Design: ``docs/04-hardware``.
"""

from __future__ import annotations

from hardware.kinematics import (
    ToolPoint,
    finger_tool_point,
    resolve_jacobian_rows,
    servo_lead_factor,
    solve_position_step,
)
from hardware.planning.curobo_planner import (
    CUROBO_ROBOT,
    CUROBO_TOOL_FRAME,
    CuRoboPlanner,
    IkSolution,
    LinkPose,
)
from hardware.robots.franka import (
    FRANKA_ARM_JOINT_EXPR,
    FRANKA_EE_BODY,
    FRANKA_GRASP_READY_JOINT_POS,
    FRANKA_GRIPPER_CLOSED_Q,
    FRANKA_GRIPPER_JOINT_EXPR,
    FRANKA_GRIPPER_OPEN_Q,
    FRANKA_SCRIPTED_DAMPING,
    FRANKA_SCRIPTED_GRAVCOMP,
    FRANKA_SCRIPTED_STIFFNESS,
    franka_joint_summary,
    franka_panda_cfg,
    franka_panda_scripted_cfg,
)
from hardware.robots.hold import (
    HOLD_SETTLE_STEPS,
    HOLD_TOLERANCE,
    HOLD_WINDOW_STEPS,
    settle_pose,
)
from hardware.robots.gravity import (
    GRAVITY_LOAD_TOLERANCE,
    carries_its_own_weight,
    gravity_command_offset,
    gravity_joint_torque,
)
from hardware.sensors.camera import (
    CAMERA_KIND,
    CameraKind,
    CameraMount,
    CameraPose,
    camera_mounts,
)
from hardware.sensors.contact import (
    CONTACT_KIND,
    FINGER_BODIES,
    FINGER_BODY_EXPR,
    FINGER_COUNT,
    HAND_BODY_EXPR,
    HAND_COUNT,
    ContactKind,
    body_contact_cfg,
    finger_contact_cfg,
    hand_contact_cfg,
)
from hardware.sensors.kinds import SensorCfg, SensorKind, kind_names, sensor_kind

__all__ = [
    "CAMERA_KIND",
    "CONTACT_KIND",
    "CUROBO_ROBOT",
    "CUROBO_TOOL_FRAME",
    "CameraKind",
    "CameraMount",
    "CameraPose",
    "ContactKind",
    "CuRoboPlanner",
    "FINGER_BODIES",
    "FINGER_BODY_EXPR",
    "FINGER_COUNT",
    "FRANKA_ARM_JOINT_EXPR",
    "FRANKA_EE_BODY",
    "FRANKA_FINGER_MIDPOINT_HAND_Z",
    "FRANKA_GRASP_READY_JOINT_POS",
    "FRANKA_GRIPPER_CLOSED_Q",
    "FRANKA_GRIPPER_JOINT_EXPR",
    "FRANKA_GRIPPER_OPEN_Q",
    "FRANKA_SCRIPTED_DAMPING",
    "FRANKA_SCRIPTED_GRAVCOMP",
    "FRANKA_SCRIPTED_STIFFNESS",
    "GRAVITY_LOAD_TOLERANCE",
    "HAND_BODY_EXPR",
    "HAND_COUNT",
    "HOLD_SETTLE_STEPS",
    "HOLD_TOLERANCE",
    "HOLD_WINDOW_STEPS",
    "IkSolution",
    "LinkPose",
    "SensorCfg",
    "SensorKind",
    "ToolPoint",
    "body_contact_cfg",
    "camera_mounts",
    "carries_its_own_weight",
    "finger_contact_cfg",
    "finger_tool_point",
    "franka_joint_summary",
    "franka_panda_cfg",
    "franka_panda_scripted_cfg",
    "gravity_command_offset",
    "gravity_joint_torque",
    "hand_contact_cfg",
    "kind_names",
    "resolve_jacobian_rows",
    "sensor_kind",
    "servo_lead_factor",
    "settle_pose",
    "solve_position_step",
]

"""Resolve the robot-specific recording layout from a live environment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sensetwin.robots.forward_kinematics import ForwardKinematics
from sensetwin.robots.kinematics import ToolPoint
from sensetwin.runtime.record_schema import ORIENTATION_BODY, TOOL_BODIES


@dataclass(frozen=True, slots=True)
class RobotLayout:
    """Robot names, joints, tool point, commands, and kinematics."""

    robot_name: str
    robot: Any
    arm_ids: tuple[int, ...]
    finger_ids: tuple[int, ...]
    arm_names: tuple[str, ...]
    finger_names: tuple[str, ...]
    tool_rows: tuple[int, ...]
    orientation_row: int
    orientation_body: str
    tool_point: ToolPoint
    command_columns: tuple[int, ...]
    command_names: tuple[str, ...]
    fk: ForwardKinematics | None


def bind_robot(
    env: Any,
    *,
    robot_name: str,
    tool_bodies: Sequence[str],
    orientation_body: str,
    record_ee: bool,
) -> RobotLayout:
    """Binds recording names and frames to the built robot."""
    robot = env.scene["robot"]
    profile = getattr(env, "robot_profile", None)
    robot_name = _profile_name(profile, robot_name)
    tool_bodies, tool_offset = _tool_config(profile, tool_bodies)
    orientation_body = _profile_body(
        profile,
        orientation_body,
        ORIENTATION_BODY,
        "hand_body",
    )
    joint_names = list(robot.root_view.joint_names)
    arm_ids = tuple(int(i) for i in env.arm_joint_ids)
    finger_ids = tuple(int(i) for i in env.finger_joint_ids)
    arm_names = tuple(joint_names[i] for i in arm_ids)
    finger_names = tuple(joint_names[i] for i in finger_ids)
    body_names = list(robot.root_view.body_names)
    tool_rows = tuple(body_names.index(name) for name in tool_bodies)
    orientation_row = body_names.index(orientation_body)
    tool_point = ToolPoint(
        "recorded tool",
        tool_rows,
        tool_rows,
        tool_offset,
    )
    # Arm actions precede gripper commands in the task action terms.
    # The split is stated here rather than inferred from private manager
    # ordering; bimanual tasks supply their own recorder layout.
    total = int(env.action_manager.total_action_dim)
    command_columns = tuple(range(len(arm_ids), total))
    command_names = _command_names(command_columns)
    fk = _forward_kinematics(
        robot,
        record_ee,
        arm_names,
        tool_bodies,
        orientation_body,
        tool_offset,
    )
    return RobotLayout(
        robot_name=robot_name,
        robot=robot,
        arm_ids=arm_ids,
        finger_ids=finger_ids,
        arm_names=arm_names,
        finger_names=finger_names,
        tool_rows=tool_rows,
        orientation_row=orientation_row,
        orientation_body=orientation_body,
        tool_point=tool_point,
        command_columns=command_columns,
        command_names=command_names,
        fk=fk,
    )


def _profile_name(profile: Any, robot_name: str) -> str:
    if profile is not None and robot_name == "franka_panda":
        return profile.name
    return robot_name


def _tool_config(
    profile: Any,
    tool_bodies: Sequence[str],
) -> tuple[Sequence[str], Any]:
    if profile is None or tuple(tool_bodies) != TOOL_BODIES:
        return tool_bodies, (0.0, 0.0, 0.0)
    return profile.finger_bodies, profile.tool_local_offset


def _profile_body(
    profile: Any,
    current: str,
    default: str,
    attribute: str,
) -> str:
    if profile is None or current != default:
        return current
    return getattr(profile, attribute)


def _command_names(
    columns: Sequence[int],
) -> tuple[str, ...]:
    if len(columns) == 1:
        return ("gripper",)
    return tuple(f"gripper{i}" for i in range(len(columns)))


def _forward_kinematics(
    robot: Any,
    record_ee: bool,
    arm_names: Sequence[str],
    tool_bodies: Sequence[str],
    orientation_body: str,
    tool_offset: Any,
) -> ForwardKinematics | None:
    if not record_ee:
        return None
    return ForwardKinematics.bind(
        robot,
        joint_names=arm_names,
        tool_bodies=tool_bodies,
        orientation_body=orientation_body,
        tool_local_offset=tool_offset,
    )

"""Cartesian Jacobian-IK joint-PD servos for Franka+Robotiq and Bimanual ALOHA ViperX 300S."""
from __future__ import annotations

import math
from dataclasses import replace
import torch

from sensetwin.robots.kinematics import (
    axis_alignment_error,
    finger_tool_point,
    quat_to_matrix,
    servo_lead_factor,
    solve_position_step,
)
from sensetwin.robots.gravity import gravity_command_offset
from sensetwin.robots.robotiq import angle_for_width


def _gravity_offset_for_arm(robot, arm_ids: list[int]) -> torch.Tensor:
    """Exact COM-Jacobian gravity feedforward tau_g / K (Newton's root gravcomp=1.0 does not propagate to child links)."""
    data = robot.data
    jac_attr = getattr(data, "body_com_jacobian_w", None) or data.body_link_jacobian_w
    jac_t = jac_attr.torch if hasattr(jac_attr, "torch") else jac_attr
    mass_attr = getattr(data, "body_mass", None)
    if mass_attr is None:
        mass_attr = getattr(data, "default_mass", None)
    if mass_attr is None:
        return torch.zeros((jac_t.shape[0], len(arm_ids)), device=jac_t.device, dtype=jac_t.dtype)
    mass_t = (mass_attr.torch if hasattr(mass_attr, "torch") else mass_attr).to(device=jac_t.device, dtype=jac_t.dtype)
    return gravity_command_offset(
        jac_t,
        mass_t,
        data.joint_stiffness.torch,
        arm_ids,
        gravity=9.81,
        body_offset=1,
    )


def rot_euler(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, device: str = "cuda:0") -> torch.Tensor:
    """Intrinsic ZYX rotation matrix (3, 3) on device."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32, device=device)
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32, device=device)
    Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32, device=device)
    return Rz @ Ry @ Rx


def top_down_franka(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0, device: str = "cuda:0") -> torch.Tensor:
    """Top-down Robotiq grasp rotation (hand +Z pointing down, jaw closing axis +/-Y rotated by yaw)."""
    base = rot_euler(math.pi, 0.0, yaw, device=device)
    if abs(pitch) > 1e-6 or abs(roll) > 1e-6:
        base = rot_euler(roll, pitch, 0.0, device=device) @ base
    return base


def side_franka(yaw: float = 0.0, pitch: float = 0.0, device: str = "cuda:0") -> torch.Tensor:
    """Horizontal forward (+X rotated by yaw) approach rotation for Robotiq insertion tasks."""
    return rot_euler(0.0, math.pi * 0.5 + pitch, yaw, device=device)


def aloha_top_down(side: str = "right", yaw: float = 0.0, pitch: float = 0.0, device: str = "cuda:0") -> torch.Tensor:
    """Gripper rotation for ALOHA ViperX 300S (local +X is finger-forward axis, local +/-Y is jaw axis)."""
    base_yaw = (math.pi * 0.5 if side == "right" else -math.pi * 0.5) + yaw
    return rot_euler(0.0, math.pi * 0.5 + pitch, base_yaw, device=device)


def aloha_horizontal(side: str = "right", yaw: float = 0.0, pitch: float = 0.0, device: str = "cuda:0") -> torch.Tensor:
    """Horizontal inward approach for opposing ALOHA arms (+Y for right arm, -Y for left arm)."""
    base_yaw = (math.pi * 0.5 if side == "right" else -math.pi * 0.5) + yaw
    return rot_euler(0.0, pitch, base_yaw, device=device)


def _dual_axis_error(
    current_rot: torch.Tensor,
    target_rot: torch.Tensor,
    *,
    approach_idx: int,
    closing_idx: int,
    symmetric_jaws: bool = True,
    closing_weight: float = 0.65,
) -> torch.Tensor:
    """Singularity-free orientation error aligning approach axis + jaw closing axis."""
    if target_rot.ndim == 3:
        target_rot = target_rot[0]
    app_target = target_rot[:, approach_idx]
    err = axis_alignment_error(current_rot, app_target, axis=approach_idx)
    if closing_weight > 0.0:
        cls_target = target_rot[:, closing_idx]
        if symmetric_jaws:
            # Parallel jaws are 180-deg symmetric: pick nearest sign so wrist never winds against limits
            cur_cls = current_rot[0, :, closing_idx]
            if float(torch.dot(cur_cls, cls_target).item()) < 0.0:
                cls_target = -cls_target
        err = err + closing_weight * axis_alignment_error(current_rot, cls_target, axis=closing_idx)
    return err


def _dual_axis_angle_rad(
    current_rot: torch.Tensor,
    target_rot: torch.Tensor,
    *,
    approach_idx: int,
    closing_idx: int,
    symmetric_jaws: bool = True,
    closing_weight: float = 0.65,
) -> float:
    """Maximum angle error [rad] across approach axis and (when active) jaw closing axis."""
    if target_rot.ndim == 3:
        target_rot = target_rot[0]
    cur = current_rot[0]
    app_dot = float(torch.dot(cur[:, approach_idx], target_rot[:, approach_idx]).clamp(-1.0, 1.0).item())
    err = math.acos(app_dot)
    if closing_weight > 0.0:
        cls_dot = float(torch.dot(cur[:, closing_idx], target_rot[:, closing_idx]).clamp(-1.0, 1.0).item())
        if symmetric_jaws:
            cls_dot = abs(cls_dot)
        err = max(err, math.acos(min(1.0, max(-1.0, cls_dot))))
    return err


class FrankaRobotiqServo:
    """Direct joint-target Jacobian IK servo for gravcomp-enabled franka_robotiq articulation."""

    def __init__(self, robot, dt: float, device: str = "cuda:0"):
        self.robot = robot
        self.device = device
        names = list(robot.joint_names)
        prefix = "fr3_joint" if "fr3_joint1" in names else "panda_joint"
        self.arm_ids = [names.index(f"{prefix}{i}") for i in range(1, 8)]
        self.driver_ids = [i for i, n in enumerate(names) if n.endswith("_driver_joint")]
        self.spring_ids = [i for i, n in enumerate(names) if n.endswith("_spring_link_joint")]
        self.coupler_ids = [i for i, n in enumerate(names) if n.endswith("_coupler_joint")]
        self.follower_ids = [i for i, n in enumerate(names) if n.endswith("_follower_joint")]
        self.hand_id = list(robot.body_names).index("base")
        self.tool = replace(
            finger_tool_point(robot, ("left_pad", "right_pad")),
            local_offset=(0.0, 0.0, 0.020),
        )
        self.lead = servo_lead_factor(
            robot.data.joint_stiffness.torch[:, self.arm_ids],
            robot.data.joint_damping.torch[:, self.arm_ids],
            dt,
        )

    def tool_pos(self) -> torch.Tensor:
        return self.tool.position(self.robot.data.body_link_pose_w.torch)

    def hand_rot(self) -> torch.Tensor:
        return quat_to_matrix(self.robot.data.body_link_pose_w.torch[:, self.hand_id, 3:])

    def ori_err_rad(
        self,
        target_rot: torch.Tensor | None,
        *,
        symmetric_jaws: bool = True,
        closing_weight: float = 0.65,
    ) -> float:
        if target_rot is None:
            return 0.0
        return _dual_axis_angle_rad(
            self.hand_rot(),
            target_rot,
            approach_idx=2,
            closing_idx=1,
            symmetric_jaws=symmetric_jaws,
            closing_weight=closing_weight,
        )

    def command(
        self,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor,
        half_width: float,
        *,
        max_tool_step: float = 0.012,
        max_joint_step: float = 0.065,
        orientation_weight: float = 0.35,
        symmetric_jaws: bool = True,
        closing_weight: float = 0.65,
    ):
        poses = self.robot.data.body_link_pose_w.torch
        jac = self.robot.data.body_link_jacobian_w.torch
        q = self.robot.data.joint_pos.torch[:, self.arm_ids]
        default = self.robot.data.default_joint_pos.torch[:, self.arm_ids]
        if target_pos.ndim == 1:
            target_pos = target_pos.unsqueeze(0)

        ori_err = _dual_axis_error(
            self.hand_rot(),
            target_rot,
            approach_idx=2,
            closing_idx=1,
            symmetric_jaws=symmetric_jaws,
            closing_weight=closing_weight,
        )
        cur_pos = self.tool.position(poses)
        eff_tool_step = float(max_tool_step)
        dq = solve_position_step(
            cur_pos,
            self.tool.linear_jacobian(jac, self.arm_ids, poses),
            target_pos,
            q_current=q,
            q_rest=default,
            posture_gain=0.01,
            damping=0.04,
            gain=0.65,
            max_joint_step=max_joint_step,
            orientation_error=ori_err,
            angular_jacobian=self.tool.angular_jacobian(jac, self.arm_ids),
            orientation_weight=orientation_weight,
            max_tool_step=eff_tool_step,
        )
        qtarget = q + self.lead * dq + _gravity_offset_for_arm(self.robot, self.arm_ids)
        limits = self.robot.data.joint_pos_limits.torch[:, self.arm_ids]
        qtarget = qtarget.clamp(limits[:, :, 0] + 0.02, limits[:, :, 1] - 0.02)

        full = self.robot.data.joint_pos.torch.clone()
        full[:, self.arm_ids] = qtarget
        target_hw = float(half_width)
        cur_hw = getattr(self, "_cmd_grip", None)
        if cur_hw is None:
            cur_hw = target_hw
        else:
            cur_hw = cur_hw + max(-0.0085, min(0.0180, target_hw - cur_hw))
        self._cmd_grip = cur_hw
        ang = float(angle_for_width(cur_hw))
        # Actuate ONLY active driver joints so passive 4-bar linkage (spring/coupler/follower) conforms cleanly without fighting <connect>.
        for j in self.driver_ids:
            full[:, j] = ang
        self.robot.set_joint_position_target(full)

    def reset_filter(self, grip: float | None = None):
        self._dq_ema = None
        self._prev_target_pos = None
        self._cmd_grip = float(grip) if grip is not None else None


class AlohaArmServo:
    """6-DoF Jacobian-IK + prismatic jaw servo for one gravcomp-enabled ALOHA ViperX 300S arm."""

    def __init__(self, robot, dt: float, device: str = "cuda:0"):
        self.robot = robot
        self.device = device
        names = list(robot.joint_names)
        self.arm_ids = [
            names.index(n)
            for n in (
                "aloha_waist",
                "aloha_shoulder",
                "aloha_elbow",
                "aloha_forearm_roll",
                "aloha_wrist_angle",
                "aloha_wrist_rotate",
            )
        ]
        self.finger_ids = [names.index("aloha_left_finger"), names.index("aloha_right_finger")]
        bnames = list(robot.body_names)
        self.hand_id = bnames.index("aloha_gripper_link")
        self.tool = replace(
            finger_tool_point(robot, ("aloha_gripper_link",)),
            local_offset=(0.1385, 0.0, -0.0038),
        )
        self.lead = servo_lead_factor(
            robot.data.joint_stiffness.torch[:, self.arm_ids],
            robot.data.joint_damping.torch[:, self.arm_ids],
            dt,
        )

    def tool_pos(self) -> torch.Tensor:
        return self.tool.position(self.robot.data.body_link_pose_w.torch)

    def hand_rot(self) -> torch.Tensor:
        return quat_to_matrix(self.robot.data.body_link_pose_w.torch[:, self.hand_id, 3:])

    def ori_err_rad(
        self,
        target_rot: torch.Tensor | None,
        *,
        symmetric_jaws: bool = True,
        closing_weight: float = 0.55,
    ) -> float:
        if target_rot is None:
            return 0.0
        return _dual_axis_angle_rad(
            self.hand_rot(),
            target_rot,
            approach_idx=0,
            closing_idx=1,
            symmetric_jaws=symmetric_jaws,
            closing_weight=closing_weight,
        )

    def command(
        self,
        target_pos: torch.Tensor,
        target_rot: torch.Tensor | None,
        finger_pos: float,
        *,
        max_tool_step: float = 0.012,
        max_joint_step: float = 0.065,
        orientation_weight: float = 0.25,
        symmetric_jaws: bool = True,
        closing_weight: float = 0.55,
    ):
        poses = self.robot.data.body_link_pose_w.torch
        jac = self.robot.data.body_link_jacobian_w.torch
        q = self.robot.data.joint_pos.torch[:, self.arm_ids]
        default = self.robot.data.default_joint_pos.torch[:, self.arm_ids]
        if target_pos.ndim == 1:
            target_pos = target_pos.unsqueeze(0)
        ori_err = None
        ang_jac = None
        if target_rot is not None:
            ori_err = _dual_axis_error(
                self.hand_rot(),
                target_rot,
                approach_idx=0,
                closing_idx=1,
                symmetric_jaws=symmetric_jaws,
                closing_weight=closing_weight,
            )
            ang_jac = self.tool.angular_jacobian(jac, self.arm_ids)

        cur_pos = self.tool.position(poses)
        eff_tool_step = float(max_tool_step)
        dq = solve_position_step(
            cur_pos,
            self.tool.linear_jacobian(jac, self.arm_ids, poses),
            target_pos,
            q_current=q,
            q_rest=default,
            posture_gain=0.015,
            damping=0.045,
            gain=0.65,
            max_joint_step=max_joint_step,
            orientation_error=ori_err,
            angular_jacobian=ang_jac,
            orientation_weight=orientation_weight if ori_err is not None else 0.0,
            max_tool_step=eff_tool_step,
        )
        qtarget = q + self.lead * dq + _gravity_offset_for_arm(self.robot, self.arm_ids)
        limits = self.robot.data.joint_pos_limits.torch[:, self.arm_ids]
        qtarget = qtarget.clamp(limits[:, :, 0] + 0.02, limits[:, :, 1] - 0.02)

        full = self.robot.data.joint_pos.torch.clone()
        full[:, self.arm_ids] = qtarget
        fp = max(0.0, min(0.043, float(finger_pos)))
        for j in self.finger_ids:
            full[:, j] = fp
        self.robot.set_joint_position_target(full)

    def reset_filter(self, grip: float | None = None):
        self._dq_ema = None
        self._prev_target_pos = None
        self._cmd_grip = float(grip) if grip is not None else None


class AlohaBimanualServo:
    """Simultaneous left + right ALOHA ViperX 300S controller."""

    def __init__(self, left_robot, right_robot, dt: float, device: str = "cuda:0"):
        self.left = AlohaArmServo(left_robot, dt, device)
        self.right = AlohaArmServo(right_robot, dt, device)

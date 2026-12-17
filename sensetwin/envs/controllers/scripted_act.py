"""Per-step arm actions and phase-entry orchestration.

Jaw loading and width commands are inherited from the gripper mixin.
Phase interpolation, completion, properties, and reset live in
:mod:`scripted_phase_state`. Geometry and setup helpers are reached through
``self``.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.scripted_geometry import (
    CLOSING_AXIS_OBJECT,
    JAW_AXIS_LOCAL,
    MAX_JOINT_DEVIATION,
    ORIENTATION_WEIGHT,
    ORIENTATION_WEIGHT_SIDE,
    object_closing_axis,
)
from sensetwin.envs.controllers.scripted_gripper import _GripperMixin
from sensetwin.envs.controllers.scripted_motion import (
    IK_KWARGS,
)
from sensetwin.envs.controllers.scripted_phases import _Phase
from sensetwin.envs.controllers.scripted_targets import (
    close_centering_world,
)
from sensetwin.robots.gravity import gravity_command_offset
from sensetwin.robots.kinematics import (
    axis_alignment_error,
    quat_to_matrix,
    solve_position_step,
)


class _ActMixin(_GripperMixin):
    # ------------------------------------------------------------------ acting

    def act(self, env: Any) -> torch.Tensor:
        """Advances the script by one control step.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Returns:
            A ``(num_envs, action_dim)`` tensor containing arm joint
            targets and the gripper channel.
        """
        self._ensure_ready(env)
        assert self.tool is not None and self._joint_target is not None

        robot = env.scene["robot"]
        link_pose = robot.data.body_link_pose_w.torch.reshape(
            env.num_envs, -1, 7
        )
        current = self.tool.position(link_pose)
        phase = self.phases[self._phase_index]
        self._enter_phase_if_needed(phase, env, current)
        action = self._build_action(
            env, phase, robot, link_pose, current
        )
        self._advance_if_done(phase, current)
        return action

    def _enter_phase_if_needed(
        self, phase: _Phase, env: Any, current: torch.Tensor
    ) -> None:
        self.last_phase = phase.name
        if self._phase_index != self._phase_seen:
            self._enter_phase(phase, env, current)

    def _build_action(
        self,
        env: Any,
        phase: _Phase,
        robot: Any,
        link_pose: torch.Tensor,
        current: torch.Tensor,
    ) -> torch.Tensor:
        """Builds the arm command, gripper channel, and failure override."""
        reference = self._reference(phase)
        if phase.live:
            # Re-aim only in the plane. Chasing a sinking object vertically
            # makes pad pressure press it down and follow it, a positive
            # feedback loop measured at 42 mm of table penetration.
            self._phase_goal = self._reaim_in_plane(phase, env)
        reference = self._close_centered_reference(
            phase, reference, link_pose, env
        )

        jacobian = self.tool.linear_jacobian(
            robot.data.body_link_jacobian_w.torch,
            self.joint_ids,
            robot.data.body_link_pose_w.torch,
        )
        angular = self.tool.angular_jacobian(
            robot.data.body_link_jacobian_w.torch, self.joint_ids
        )
        default = robot.data.default_joint_pos.torch[
            :, list(self.joint_ids)
        ]
        joint_pos = robot.data.joint_pos.torch[:, list(self.joint_ids)]
        rotation_error = self._rotation_error(link_pose, env)
        dq = solve_position_step(
            current,
            jacobian,
            reference,
            q_current=joint_pos,
            q_rest=default,
            orientation_error=rotation_error,
            angular_jacobian=angular,
            orientation_weight=(
                ORIENTATION_WEIGHT_SIDE
                if self._approach == "side"
                else ORIENTATION_WEIGHT
            ),
            **IK_KWARGS,
        )
        self._update_joint_target(robot, dq, joint_pos, default)

        scale = self._arm_scale(env)
        action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim),
            device=env.device,
        )
        action[:, : len(self.joint_ids)] = torch.clamp(
            (self._joint_target - default) / scale, -4.0, 4.0
        )
        action[:, -1] = self._gripper_channel(phase, env)
        self._apply_failed_override(
            action, joint_pos, default, scale
        )
        return action

    def _close_centered_reference(
        self,
        phase: _Phase,
        reference: torch.Tensor,
        link_pose: torch.Tensor,
        env: Any,
    ) -> torch.Tensor:
        """Adds live jaw-axis centering to the close's IK reference only."""
        if phase.name != "close":
            return reference
        rotation = quat_to_matrix(
            link_pose[:, self.hand_body_id, 3:]
        )
        profile = getattr(env, "robot_profile", None)
        robotiq = profile is not None and profile.gripper_kind == "robotiq"
        sign = 1 if robotiq else -1
        return reference + close_centering_world(
            self._centering_bias, rotation, JAW_AXIS_LOCAL, sign
        )

    def _rotation_error(
        self, link_pose: torch.Tensor, env: Any
    ) -> torch.Tensor:
        """Returns the combined approach and closing-axis rotation error."""
        self._resolve_object_closing_axis(link_pose, env)
        rotation_error = self._approach_error(link_pose)
        if self._closing_axis is None:
            return rotation_error
        # The two axes are orthogonal, so their rotation vectors add.
        return rotation_error + self._closing_error(link_pose)

    def _resolve_object_closing_axis(
        self, link_pose: torch.Tensor, env: Any
    ) -> None:
        """Chooses an object-facing closing axis once per cycle."""
        if (
            self._closing_axis is not None
            or self._closing_axis_source != CLOSING_AXIS_OBJECT
        ):
            return
        assert self._approach_axis is not None
        hand_rotation = quat_to_matrix(
            link_pose[:, self.hand_body_id, 3:]
        )
        self._closing_axis = object_closing_axis(
            self._object_rotations(env, "target_slot"),
            self._approach_axis,
            hand_rotation[:, :, JAW_AXIS_LOCAL],
        )

    def _approach_error(self, link_pose: torch.Tensor) -> torch.Tensor:
        """Holds the approach axis vertical while leaving spin free."""
        assert self._approach_axis is not None
        hand_rotation = quat_to_matrix(
            link_pose[:, self.hand_body_id, 3:]
        )
        error = axis_alignment_error(
            hand_rotation, self._approach_axis, axis=2
        )
        self.last_approach_error = float(
            torch.linalg.norm(error, dim=-1).max()
        )
        return error

    def _closing_error(self, link_pose: torch.Tensor) -> torch.Tensor:
        assert self._closing_axis is not None
        hand_rotation = quat_to_matrix(
            link_pose[:, self.hand_body_id, 3:]
        )
        error = axis_alignment_error(
            hand_rotation,
            self._closing_axis,
            axis=JAW_AXIS_LOCAL,
        )
        self.last_closing_error = float(
            torch.linalg.norm(error, dim=-1).max()
        )
        return error

    def _update_joint_target(
        self,
        robot: Any,
        dq: torch.Tensor,
        joint_pos: torch.Tensor,
        default: torch.Tensor,
    ) -> None:
        # Anchor every resolved-rate step to measured joints. Integrating
        # past steps accumulates servo lag and oscillates; anchoring makes
        # the lag self-correcting.
        assert self.lead is not None
        self._joint_target = joint_pos + self.lead * dq
        if self.compensating:
            self._add_gravity_offset(robot)
        self._joint_target = torch.clamp(
            self._joint_target,
            default - MAX_JOINT_DEVIATION,
            default + MAX_JOINT_DEVIATION,
        )

    def _add_gravity_offset(self, robot: Any) -> None:
        # The offset is a pose, not torque feedforward: the plant and its
        # gains remain unchanged while the command carries the arm's load.
        assert self._body_mass is not None
        assert self._joint_stiffness is not None
        self._joint_target = self._joint_target + gravity_command_offset(
            robot.data.body_com_jacobian_w.torch,
            self._body_mass,
            self._joint_stiffness,
            self.joint_ids,
            gravity=self._gravity,
            body_offset=self._body_offset,
        )

    def _apply_failed_override(
        self,
        action: torch.Tensor,
        joint_pos: torch.Tensor,
        default: torch.Tensor,
        scale: float,
    ) -> None:
        """Holds failed peers at their measured pose with the gripper open."""
        if self._grip_failed is None or not self._grip_failed.any():
            return
        # Successful peers may share an advancing phase index, but failed
        # environments must not move toward that next phase's target.
        failed = self._grip_failed
        action[failed, : len(self.joint_ids)] = torch.clamp(
            (joint_pos[failed] - default[failed]) / scale, -4.0, 4.0
        )
        action[failed, -1] = 1.0

    def _arm_scale(self, env: Any) -> float:
        """Returns the arm action term's configured scale."""
        if self._arm_scale_override is not None:
            return float(self._arm_scale_override)
        scale = getattr(env.cfg.actions.arm_action, "scale", 1.0)
        return float(
            scale if isinstance(scale, (int, float)) else scale[0]
        )

"""Construction and per-environment resolution for the scripted controller.

``_SetupMixin`` resolves robot geometry, gravity compensation and task profiles
once against an environment. Construction state belongs to
:mod:`scripted_state`; the close budget and grip criterion belong to
:mod:`scripted_grip_setup`. It remains the first base of the assembled
controller so its ``_ensure_ready`` runs before the other setup mixins.
"""

from __future__ import annotations

from typing import Any
import math

import torch

from sensetwin.envs.controllers.scripted_geometry import (
    APPROACH_FROZEN_AXES,
    CLOSING_AXIS_FREE,
    CLOSING_AXIS_OBJECT,
    CLOSING_AXIS_SOURCES,
    GRASP_APPROACHES,
    SIDE_APPROACH_AXIS,
    SIDE_CLOSING_AXIS,
    TOP_DOWN_APPROACH_AXIS,
)
from sensetwin.envs.controllers.scripted_motion import (
    REFERENCE_ACCEL,
    REFERENCE_STEP,
    control_dt,
)
from sensetwin.envs.controllers.scripted_grip import GRIP_FAILURE_NONE
from sensetwin.envs.controllers.scripted_phases import LIFT_ACCEL, LIFT_SETTLE_STEPS, LIFT_SPEED, LiftProfile, _Phase, phases_for
from sensetwin.envs.controllers.scripted_state import _StateMixin
from sensetwin.envs.controllers.scripted_gravity_setup import (
    _GravitySetupMixin,
)
from sensetwin.robots.kinematics import (
    ToolPoint,
    finger_tool_point,
    servo_lead_factor,
)
from sensetwin.robots.franka import FRANKA_EE_BODY


class _SetupMixin(_StateMixin, _GravitySetupMixin):
    # ------------------------------------------------------------------ setup

    def _ensure_ready(self, env: Any) -> None:
        """Resolves the robot, tool point and joint order on first use.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Raises:
            RuntimeError: If the robot exposes no arm joints.
        """
        if self.tool is not None:
            return
        robot = env.scene["robot"]
        from sensetwin.robots.profiles import robot_profile
        profile = robot_profile(getattr(env.cfg, "robot", "franka_panda"))
        self._resolve_arm(env, robot, profile)
        self._resolve_gravity_compensation(env, robot)
        self._resolve_hand(robot, profile)
        self._resolve_approach(env)
        self._init_gripper_runtime(env)
        self._resolve_phase_budget(env)
        self._resolve_grip_criterion(env, robot)

    def _resolve_arm(self, env: Any, robot: Any, profile: Any) -> None:
        joint_ids, joint_names = robot.find_joints(
            [profile.arm_joints], preserve_order=True
        )
        if len(joint_names) != 7:
            raise RuntimeError(f"expected 7 arm joints, found {joint_names}")
        self.joint_ids = tuple(int(i) for i in joint_ids)
        self.tool = self._tool_for_robot(robot, profile)
        self._joint_target = robot.data.joint_pos.torch[
            :, list(self.joint_ids)
        ].clone()
        self.lead = servo_lead_factor(
            robot.data.joint_stiffness.torch[:, list(self.joint_ids)],
            robot.data.joint_damping.torch[:, list(self.joint_ids)],
            control_dt(env),
        )
        self.last_lead = float(self.lead.max())

    @staticmethod
    def _tool_for_robot(robot: Any, profile: Any) -> ToolPoint:
        tool = finger_tool_point(robot, profile.finger_bodies)
        if profile.gripper_kind == "robotiq":
            from dataclasses import replace

            tool = replace(tool, local_offset=profile.tool_local_offset)
        num_jacobian_bodies = int(
            robot.data.body_link_jacobian_w.torch.shape[1]
        )
        if max(tool.jacobian_rows) >= num_jacobian_bodies:
            raise RuntimeError(
                f"tool point {tool.name} maps to Jacobian rows "
                f"{tool.jacobian_rows} but the Jacobian has only "
                f"{num_jacobian_bodies} body rows; the fixed/floating-base "
                "row offset is wrong"
            )
        return tool

    def _resolve_hand(self, robot: Any, profile: Any) -> None:
        # A finger is a prismatic child: its orientation differs from the
        # hand's by a constant this module cannot know.
        hand_ids, hand_names = robot.find_bodies(
            [profile.hand_body], preserve_order=True
        )
        if len(hand_names) != 1:
            raise RuntimeError(
                f"expected one end-effector body {FRANKA_EE_BODY!r}, "
                f"found {hand_names}"
            )
        self.hand_body_id = int(hand_ids[0])

    def _resolve_approach(self, env: Any) -> None:
        self._approach = str(getattr(env.cfg, "grasp_approach", "top"))
        if self._approach not in GRASP_APPROACHES:
            raise ValueError(
                f"unknown grasp_approach {self._approach!r}; "
                f"expected one of {GRASP_APPROACHES}"
            )
        self._frozen_axes = APPROACH_FROZEN_AXES[self._approach]
        self._closing_axis_source = str(
            getattr(env.cfg, "grasp_closing_axis", CLOSING_AXIS_FREE)
        )
        if self._closing_axis_source not in CLOSING_AXIS_SOURCES:
            raise ValueError(
                f"unknown grasp_closing_axis {self._closing_axis_source!r}; "
                f"expected one of {CLOSING_AXIS_SOURCES} "
                "(`auto` is resolved by the task, where the pads are known)"
            )
        self._closing_axis = self._closing_axis_for(env)
        self._approach_axis = self._approach_axis_for(env)
        self._apply_side_pitch(env)

    def _closing_axis_for(self, env: Any) -> torch.Tensor | None:
        free = (
            self._approach == "top"
            or self._closing_axis_source == CLOSING_AXIS_OBJECT
        )
        if free:
            return None
        return torch.tensor(
            SIDE_CLOSING_AXIS, dtype=torch.float32, device=env.device
        )

    def _approach_axis_for(self, env: Any) -> torch.Tensor:
        axis = (
            TOP_DOWN_APPROACH_AXIS
            if self._approach == "top"
            else SIDE_APPROACH_AXIS
        )
        return torch.tensor(axis, dtype=torch.float32, device=env.device)

    def _apply_side_pitch(self, env: Any) -> None:
        if self._approach != "side":
            return
        pitch = math.radians(
            float(getattr(env.cfg, "side_grasp_pitch_deg", 0.0))
        )
        if not 0.0 <= pitch < math.pi / 2:
            raise ValueError("side_grasp_pitch_deg must be in [0, 90)")
        self._approach_axis *= math.cos(pitch)
        self._approach_axis[2] = -math.sin(pitch)

    def _init_gripper_runtime(self, env: Any) -> None:
        self.gripper_action = env.action_manager.get_term("gripper_action")
        self._gripper_width = torch.full(
            (env.num_envs,),
            float(self.gripper_action.open_width),
            dtype=torch.float32,
            device=env.device,
        )
        count = (env.num_envs,)
        self._grasped = torch.zeros(count, dtype=torch.bool, device=env.device)
        self._grasp_steps = torch.zeros(
            count, dtype=torch.int32, device=env.device
        )
        self._touched = torch.zeros(count, dtype=torch.bool, device=env.device)
        self._grip_failed = torch.zeros(
            count, dtype=torch.bool, device=env.device
        )
        self._grip_reason = torch.full(
            count, GRIP_FAILURE_NONE, dtype=torch.int32, device=env.device
        )
        self._contact_entered = torch.zeros(
            (env.num_envs, len(self._finger_joint_ids or (0, 1))),
            dtype=torch.bool,
            device=env.device,
        )
        self._contact_steps = torch.zeros_like(
            self._contact_entered, dtype=torch.int32
        )
        self._contact_seen = torch.zeros_like(self._contact_entered)
        self._centering_direction = torch.zeros(
            count, dtype=torch.int8, device=env.device
        )
        self._centering_bias = torch.zeros(
            count, dtype=torch.float32, device=env.device
        )
        self._close_complete = torch.zeros(
            count, dtype=torch.bool, device=env.device
        )
        self._close_finished = False

    def _resolve_phase_budget(self, env: Any) -> None:
        # Resolve pacing last: both endpoints and the task's press must exist.
        budget = self.close_budget_for(
            open_width=float(self.gripper_action.open_width),
            closed_width=float(self.gripper_action.closed_width),
            press=float(getattr(env.cfg, "grasp_press", 0.0)),
        )
        carry = (
            self._carry
            if self._carry is not None
            else self.carry_profile_for(env)
        )
        self.phases = phases_for(
            self._approach, budget, self.lift_profile_for(env), carry
        )

    @staticmethod
    def carry_profile_for(env: Any) -> LiftProfile | None:
        """Returns the pacing this environment gives the carry phases, or ``None`` for the cycle's own reference.

        Read from the config for the same reason the lift's profile is: the solver is not reproducible run to run, so
        an arm of a sweep has to be run as several arms inside one physics scene. A config that declares neither
        ``carry_speed`` nor ``carry_accel`` asks for no pacing at all, which is what the task ships — see
        :data:`CARRY_PROFILE` for the measurement that leaves it open.

        Args:
            env: The environment.

        Returns:
            The carry profile, or ``None``.
        """
        pacing = _carry_pacing(
            getattr(env.cfg, "carry_speed", None),
            getattr(env.cfg, "carry_accel", None),
        )
        if pacing is None:
            return None
        speed, accel = pacing
        return LiftProfile(
            settle_steps=int(getattr(env.cfg, "carry_settle_steps", 0)),
            speed=_carry_rate(speed, REFERENCE_STEP),
            accel=_carry_rate(accel, REFERENCE_ACCEL),
        )

    @staticmethod
    def lift_profile_for(env: Any) -> LiftProfile:
        """Returns the lift profile an environment asks for, or :data:`LIFT_PROFILE` if it asks for nothing.

        Read from the environment's config rather than fixed here, because the lift's motion is the one part of the
        cycle whose right answer is a measurement and a measurement needs a sweep to share one physics scene across its
        arms. This is the same seam, for the same reason, as the task's
        :attr:`~tasks.move_cup.cfg.MoveCupCfg.side_grasp_height`, and the module constant is only a fallback for an
        environment that declares nothing.

        Args:
            env: The environment.

        Returns:
            The lift profile to build the cycle's phases with.
        """
        return LiftProfile(
            settle_steps=int(getattr(env.cfg, "lift_settle_steps", LIFT_SETTLE_STEPS)),
            speed=float(getattr(env.cfg, "lift_speed", LIFT_SPEED)),
            accel=float(getattr(env.cfg, "lift_accel", LIFT_ACCEL)),
        )


def _carry_pacing(
    speed: float | None, accel: float | None
) -> tuple[float | None, float | None] | None:
    if speed is None and accel is None:
        return None
    return speed, accel


def _carry_rate(value: float | None, fallback: float) -> float:
    return fallback if value is None else float(value)

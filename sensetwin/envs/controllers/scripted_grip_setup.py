"""Environment resolution for the scripted close budget and grip criterion.

``_GripSetupMixin`` derives per-driven-jaw force thresholds and safety
ceilings from the task's press and the plant's finger gains. Passive mimic
joints neither size the threshold nor participate in effort checks.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from sensetwin.envs.controllers.scripted_grip import (
    GRIPPER_GRASP_FRACTION,
    grasp_force_for,
    resolve_close_budget,
)


class _GripSetupMixin:
    def close_budget_for(
        self, *, open_width: float, closed_width: float, press: float
    ) -> int:
        """Returns the explicit close budget or the object's ramp length [-].

        Split from ``_ensure_ready`` so the decision is testable without a
        simulator. An explicit constructor value wins exactly; otherwise the
        object's own interference and the gripper endpoints size the budget.
        """
        if self._close_budget is not None:
            return self._close_budget
        return resolve_close_budget(open_width, closed_width, press)

    def _resolve_grip_criterion(self, env: Any, robot: Any) -> None:
        """Resolves the criterion's instrument and per-jaw thresholds [N].

        A driven finger's own spring and the task's press determine its
        reachable force. Passive mimic joints have zero stiffness and do not
        size the threshold. This remains a separate method because inlining
        it previously left it below early returns and unreachable on real
        scenes, silently falling back to the contact sensor.
        """
        fingers = getattr(env, "finger_joint_ids", None)
        if fingers is None or len(fingers) == 0:
            # Fingerless fake environments retain the fallback criterion.
            return
        self._finger_joint_ids = tuple(int(i) for i in fingers)
        self._resolve_finger_stiffness(env, robot)
        self._reset_contact_history(env)
        self._resolve_effort_limits(env, robot)
        stiffness = self._stiffness_for_width(env)
        thresholds = grasp_force_for(
            float(getattr(env.cfg, "grasp_press", 0.0)),
            torch.where(self._driven_fingers, stiffness, 1.0),
            fraction=self.grasp_fraction_for(env),
        )
        self._grasp_force_by_jaw = torch.where(
            self._driven_fingers, thresholds, torch.zeros_like(thresholds)
        )
        self.grasp_force = float(self._grasp_force_by_jaw.max())
        self._resolve_contact_ceiling(env)

    def _resolve_finger_stiffness(self, env: Any, robot: Any) -> None:
        self._finger_stiffness = robot.data.joint_stiffness.torch.reshape(
            env.num_envs, -1
        )[:, list(self._finger_joint_ids)]
        self._driven_fingers = torch.isfinite(self._finger_stiffness) & (
            self._finger_stiffness > 0.0
        )
        if not bool(self._driven_fingers.any()):
            raise RuntimeError(
                "gripper publishes no driven finger with positive stiffness"
            )

    def _reset_contact_history(self, env: Any) -> None:
        shape = (env.num_envs, len(self._finger_joint_ids))
        self._contact_entered = torch.zeros(
            shape, dtype=torch.bool, device=env.device
        )
        self._contact_steps = torch.zeros(
            shape, dtype=torch.int32, device=env.device
        )
        self._contact_over_steps = torch.zeros(
            shape, dtype=torch.int32, device=env.device
        )

    def _resolve_effort_limits(self, env: Any, robot: Any) -> None:
        limits = getattr(robot.data, "joint_effort_limits", None)
        self._finger_effort_limits = (
            None
            if limits is None
            else limits.torch.reshape(env.num_envs, -1)[
                :, list(self._finger_joint_ids)
            ]
        )

    def _stiffness_for_width(self, env: Any) -> torch.Tensor:
        stiffness = self._finger_stiffness
        profile = getattr(env, "robot_profile", None)
        if profile is not None and profile.gripper_kind == "robotiq":
            from sensetwin.robots.robotiq import (
                angle_for_width,
                width_derivative,
            )

            angle = torch.tensor(
                angle_for_width(env.cfg.gripper_closed_q), device=env.device
            )
            stiffness = stiffness / width_derivative(angle).square()
        return stiffness

    def _resolve_contact_ceiling(self, env: Any) -> None:
        configured = getattr(env.cfg, "grasp_contact_force_max", None)
        if configured is None:
            self.grasp_contact_force_max = None
            return
        configured = float(configured)
        if not math.isfinite(configured) or configured <= self.grasp_force:
            raise ValueError(
                "grasp_contact_force_max must be finite and greater than "
                f"grasp_force ({self.grasp_force}), got {configured}"
            )
        self.grasp_contact_force_max = configured

    @staticmethod
    def effort_contact_fallback_for(env: Any) -> bool:
        """Returns whether effort limits may supply the contact ceiling."""
        profile = getattr(env, "robot_profile", None)
        return profile is None or profile.gripper_kind != "robotiq"

    @staticmethod
    def grasp_fraction_for(env: Any) -> float:
        """Returns the configured grip fraction or its fallback [-].

        Reading the config lets one physics scene run several criterion arms.
        """
        return float(
            getattr(env.cfg, "grasp_fraction", GRIPPER_GRASP_FRACTION)
        )

"""Plant-derived gravity compensation setup for the scripted controller."""

from __future__ import annotations

from typing import Any

from sensetwin.robots.gravity import carries_its_own_weight


class _GravitySetupMixin:
    def _resolve_gravity_compensation(self, env: Any, robot: Any) -> None:
        """Decides from the plant whether to model the arm's weight.

        The measured hold-pose sag is the load compensation cancels. An
        explicit constructor choice wins; without a published hold pose a
        controller cannot infer that load and treats the arm as uncompensated.
        """
        requested = self._gravity_requested(env, robot)
        self.compensating = bool(requested)
        if not self.compensating:
            return
        self._cache_gravity_model(env, robot)

    def _gravity_requested(self, env: Any, robot: Any) -> bool:
        if self._gravity_compensation is not None:
            return self._gravity_compensation
        held = getattr(env, "arm_hold_joint_pos", None)
        # Same joint order as this controller, matching the env's measurement.
        columns = list(self.joint_ids)
        return held is not None and carries_its_own_weight(
            robot.data.default_joint_pos.torch[:, columns], held[:, columns]
        )

    def _cache_gravity_model(self, env: Any, robot: Any) -> None:
        gravity = getattr(
            getattr(env.cfg, "sim", None), "gravity", (0.0, 0.0, -9.81)
        )
        self._gravity = abs(float(gravity[2]))
        self._body_mass = robot.data.body_mass.torch.reshape(env.num_envs, -1)
        self._body_offset = (
            0 if int(getattr(robot, "num_base_dofs", 0) or 0) else 1
        )
        # Full stiffness, not arm columns: the compensator selects its own
        # columns by joint id, and duplicate selections can divide loads by
        # the wrong joint's gain.
        self._joint_stiffness = robot.data.joint_stiffness.torch

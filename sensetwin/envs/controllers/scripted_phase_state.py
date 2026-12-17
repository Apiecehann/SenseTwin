"""Phase lifecycle, interpolation, completion, and reset for the controller.

``_PhaseStateMixin`` owns the mutable phase schedule shared by the action
mixin. It records phase entry, sizes each measured travel profile, advances
completed phases, exposes phase diagnostics, and restores the controller's
cached state on reset. Environment-dependent resolution remains in
:mod:`scripted_setup` and :mod:`scripted_grip_setup`.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.scripted_grip import GRIPPER_GRASP_FORCE
from sensetwin.envs.controllers.scripted_motion import (
    LIFT_BUDGET_MARGIN,
    MIN_TRAVEL_STEPS,
    REFERENCE_ACCEL,
    REFERENCE_STEP,
    trapezoid_fraction,
)
from sensetwin.envs.controllers.scripted_phases import (
    ALIGNED_TOLERANCE,
    _Gripper,
    _Phase,
)


class _PhaseStateMixin:
    def _enter_phase(
        self, phase: _Phase, env: Any, current: torch.Tensor
    ) -> None:
        """Records phase entry and sizes its measured interpolation profile."""
        self._phase_seen = self._phase_index
        self._phase_steps = 0
        self._phase_start = current.clone()
        self._phase_goal = self._target_for(phase, env).clone()
        self._phase_frozen = self._phase_goal[
            :, list(self._frozen_axes)
        ].clone()
        if phase.gripper is _Gripper.CLOSE:
            self._reset_close_latches()
        if phase.target != "hold":
            self._hold_target = self._phase_goal.clone()
        self._size_phase_profile(phase)

    def _reset_close_latches(self) -> None:
        """Clears per-close history so each close starts its free travel."""
        self._touched = torch.zeros_like(self._touched)
        self._grasp_steps = torch.zeros_like(self._grasp_steps)
        self._grip_failed = torch.zeros_like(self._grip_failed)
        self._grip_reason = torch.zeros_like(self._grip_reason)
        self._contact_entered = torch.zeros_like(self._contact_entered)
        self._contact_steps = torch.zeros_like(self._contact_steps)
        self._contact_over_steps = torch.zeros_like(self._contact_over_steps)
        self._contact_seen = torch.zeros_like(self._contact_seen)
        self._centering_direction = torch.zeros_like(self._centering_direction)
        self._centering_bias = torch.zeros_like(self._centering_bias)
        self._close_complete = torch.zeros_like(self._close_complete)
        self._close_finished = False

    def _size_phase_profile(self, phase: _Phase) -> None:
        """Resolves phase pacing and grows its budget for measured travel."""
        distance = float(
            torch.linalg.norm(
                self._phase_goal - self._phase_start, dim=-1
            ).max()
        )
        # Resolve the profile once. Re-deciding it every step would let a
        # caller's config edit change speed in the middle of a phase.
        self._phase_cruise = (
            REFERENCE_STEP if phase.speed is None else float(phase.speed)
        )
        self._phase_accel = (
            REFERENCE_ACCEL if phase.accel is None else float(phase.accel)
        )
        self._phase_distance = distance
        _, steps = trapezoid_fraction(
            1, distance, self._phase_cruise, self._phase_accel
        )
        self._travel_steps = max(steps, MIN_TRAVEL_STEPS)
        # A measured profile longer than its declared budget must be allowed
        # to finish. The settle and arrival allowance belong to the budget,
        # not to the travel itself.
        self._phase_budget = max(
            phase.max_steps,
            self._travel_steps
            + phase.settle_steps
            + LIFT_BUDGET_MARGIN
            + 4,
        )

    def _reference(self, phase: _Phase) -> torch.Tensor:
        """Returns the trapezoidal tool reference for the current step.

        A phase with settle steps holds its entry position first. Holding the
        entry rather than the goal gives a newly closed grip time to take the
        load before the lift begins.
        """
        assert self._phase_start is not None
        assert self._phase_goal is not None
        if phase.hold_steps:
            return self._phase_goal
        index = self._phase_steps + 1 - phase.settle_steps
        if index < 1:
            return self._phase_start.clone()
        fraction, _ = trapezoid_fraction(
            index,
            self._phase_distance,
            self._phase_cruise,
            self._phase_accel,
        )
        return self._phase_start + fraction * (
            self._phase_goal - self._phase_start
        )

    def _advance_if_done(
        self, phase: _Phase, current: torch.Tensor
    ) -> None:
        """Advances a completed phase, unless the close failed terminally."""
        assert self._phase_goal is not None
        self._phase_steps += 1
        done = self._phase_complete(phase, current)
        if not done:
            return
        self._finish_phase(phase)

    def _phase_complete(
        self, phase: _Phase, current: torch.Tensor
    ) -> bool:
        aligned = self._phase_aligned(phase)
        if phase.hold_steps:
            return self._hold_complete(phase, aligned)
        return self._travel_complete(phase, current, aligned)

    def _phase_aligned(self, phase: _Phase) -> bool:
        """Returns whether both constrained hand axes are aligned."""
        return (not phase.until_aligned) or (
            max(self.last_approach_error, self.last_closing_error)
            <= ALIGNED_TOLERANCE
        )

    def _hold_complete(self, phase: _Phase, aligned: bool) -> bool:
        if self._phase_steps < phase.hold_steps:
            return False
        if not aligned:
            return False
        return self._grip_complete(phase)

    def _grip_complete(self, phase: _Phase) -> bool:
        """Returns whether a grip-forming hold may hand over."""
        if not phase.until_grasped:
            return True
        return self._close_complete is not None and bool(
            self._close_complete.all()
        )

    def _travel_complete(
        self, phase: _Phase, current: torch.Tensor, aligned: bool
    ) -> bool:
        # Completion uses the goal, not the moving reference: reaching the
        # reference is guaranteed even while the tool remains far away.
        error = float(
            torch.linalg.norm(self._phase_goal - current, dim=-1).max()
        )
        reached = error <= phase.tolerance
        return (reached and aligned) or (
            self._phase_steps >= self._phase_budget
        )

    def _finish_phase(self, phase: _Phase) -> None:
        """Latches terminal failure or moves to the next scheduled phase."""
        if self._all_grips_failed(phase):
            self._close_finished = True
        if self._close_finished:
            return
        self._advance_phase()

    @staticmethod
    def _phase_waits_for_grip(phase: _Phase) -> bool:
        return bool(phase.hold_steps and phase.until_grasped)

    def _all_grips_failed(self, phase: _Phase) -> bool:
        if not self._phase_waits_for_grip(phase):
            return False
        if self._grip_failed is None:
            return False
        return bool(self._grip_failed.all())

    def _advance_phase(self) -> None:
        if self._phase_index < len(self.phases) - 1:
            self._phase_index += 1

    @property
    def phase(self) -> str:
        """Name of the phase the script is currently in."""
        return self.phases[self._phase_index].name

    @property
    def finished(self) -> bool:
        """Whether the script completed or stopped on terminal failure."""
        return self._close_finished or (
            self._phase_index >= len(self.phases) - 1
            and self._phase_steps > 0
        )

    @property
    def total_steps(self) -> int:
        """Upper bound on control steps, including measured profile growth."""
        total = 0
        for phase in self.phases:
            budget = max(phase.max_steps, phase.hold_steps)
            if phase.speed is not None or phase.accel is not None:
                budget += LIFT_BUDGET_MARGIN + 4
            total += budget
        return total

    def reset(self, env_ids: Any = None) -> None:
        """Restarts the script and drops cached environment-dependent state.

        Args:
            env_ids: Ignored; every environment follows the same schedule.
        """
        self._phase_index = 0
        self._phase_steps = 0
        self._phase_seen = -1
        self._phase_start = None
        self._phase_goal = None
        self._phase_frozen = None
        self._joint_target = None
        self._hold_target = None
        self.last_phase = "unstarted"
        self._grasped = None
        self._grip_failed = None
        self._grip_reason = None
        self._contact_entered = None
        self._contact_steps = None
        self._contact_over_steps = None
        self._contact_seen = None
        self._centering_direction = None
        self._centering_bias = None
        self._close_complete = None
        self._close_finished = False
        self._grasp_steps = None
        self._touched = None
        self._jaw_forces = None
        self._jaw_load = None
        self._pad_press = None
        self._hand_forces = None
        if self.tool is not None:
            self.tool = None  # re-resolve against the next environment
            self.lead = None
            self._approach_axis = None
            self._gripper_width = None
            self.gripper_action = None
            # The grip criterion comes from the environment's own object and
            # robot, so it must be re-derived on the next act.
            self._finger_joint_ids = None
            self._finger_stiffness = None
            self._driven_fingers = None
            self._grasp_force_by_jaw = None
            self._finger_effort_limits = None
            self.grasp_contact_force_max = None
            self.grasp_force = GRIPPER_GRASP_FORCE

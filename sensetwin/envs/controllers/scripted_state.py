"""Construction-time state for the assembled scripted controller.

``_StateMixin`` owns the public constructor and initialises phase, grip and
approach state in assignment order. Environment-dependent resolution remains
in :mod:`scripted_setup` and :mod:`scripted_grip_setup`.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.scripted_geometry import (
    APPROACH_FROZEN_AXES,
    CLOSING_AXIS_FREE,
)
from sensetwin.envs.controllers.scripted_grip import GRIPPER_GRASP_FORCE
from sensetwin.envs.controllers.scripted_motion import (
    MIN_TRAVEL_STEPS,
    REFERENCE_ACCEL,
    REFERENCE_STEP,
)
from sensetwin.envs.controllers.scripted_phases import (
    LiftProfile,
    _Phase,
    phases_for,
)
from sensetwin.robots.kinematics import ToolPoint


class _StateMixin:
    def __init__(
        self,
        arm_action_scale: float | None = None,
        close_budget: int | None = None,
        carry: LiftProfile | None = None,
        gravity_compensation: bool | None = None,
    ) -> None:
        """Initialises the controller.

        Args:
            arm_action_scale: Override for the arm action term's scale;
                ``None`` reads it from the environment.
            close_budget: Steps the close phase may take [-]; ``None`` derives
                it from the object's ramp. An explicit value is used exactly.
            carry: Carry pacing override; ``None`` asks the environment.
            gravity_compensation: Whether to model the arm's weight; ``None``
                asks the plant. A plant without a hold pose carries no weight.
        """
        self._arm_scale_override = arm_action_scale
        self._close_budget = (
            None if close_budget is None else int(close_budget)
        )
        self._carry = carry
        self._gravity_compensation = gravity_compensation
        self.compensating: bool = False
        """Whether this controller models the arm's weight.

        Public because the emitted action and recorded commands depend on it.
        """
        self._gravity: float = 0.0
        self._body_mass: torch.Tensor | None = None
        self._body_offset: int = 1
        self._joint_stiffness: torch.Tensor | None = None
        self.tool: ToolPoint | None = None
        self.joint_ids: tuple[int, ...] = ()
        self.last_phase: str = "unstarted"
        self.last_lead: float = 1.0
        """Lead actually applied on the last setup, for diagnostics."""
        self._init_phase_state()
        self._init_grip_state()
        self._init_approach_state()

    def _init_phase_state(self) -> None:
        self._phase_index = 0
        self._phase_steps = 0
        self._phase_seen = -1
        self._phase_start: torch.Tensor | None = None
        self._phase_goal: torch.Tensor | None = None
        self._phase_frozen: torch.Tensor | None = None
        """``(num_envs,)`` value of the frozen component at phase entry.

        Named for its role rather than ``z``: a side approach freezes another
        component and re-aims in the plane only.
        """
        self._travel_steps = MIN_TRAVEL_STEPS
        self._phase_budget = 0
        """Steps the active phase may take, grown at entry from its profile.

        A declared phase budget is a floor, so a longer measured profile wins.
        """
        self._phase_distance = 0.0
        """Distance the phase reference has to cover [m]."""
        self._phase_cruise = REFERENCE_STEP
        self._phase_accel = REFERENCE_ACCEL
        """The active phase's own profile, resolved from speed and accel."""
        self._joint_target: torch.Tensor | None = None
        self._hold_target: torch.Tensor | None = None
        self.lead: torch.Tensor | None = None
        """Per-joint lead compensating joint servo lag."""

    def _init_grip_state(self) -> None:
        self._gripper_width: torch.Tensor | None = None
        """``(num_envs,)`` commanded gripper width [m, per jaw]."""
        self._grasped: torch.Tensor | None = None
        """``(num_envs,)`` bool: both jaws verify the grip criterion."""
        self._grip_failed: torch.Tensor | None = None
        """Latched bare-finger safety failure; failures never lift."""
        self._grip_reason: torch.Tensor | None = None
        """Per-environment :data:`GRIP_FAILURE_*` code, kept after a trip."""
        self._contact_entered: torch.Tensor | None = None
        """Independent left/right contact hysteresis latches for this close."""
        self._contact_steps: torch.Tensor | None = None
        """Consecutive stable-contact steps for each jaw."""
        self._contact_over_steps: torch.Tensor | None = None
        """Consecutive contact-ceiling violations for each jaw."""
        self._contact_seen: torch.Tensor | None = None
        """Per-jaw contact ever verified by hysteresis during this close."""
        self._centering_direction: torch.Tensor | None = None
        """Latched first-contact direction: left −1, right +1, or zero."""
        self._centering_bias: torch.Tensor | None = None
        """Accumulated close-only world jaw-axis reference bias [m]."""
        self._close_complete: torch.Tensor | None = None
        """Per-environment verified-or-failed outcome of the current close."""
        self._close_finished: bool = False
        """Whether an all-failed batch terminated without entering lift."""
        self._touched: torch.Tensor | None = None
        """``(num_envs,)`` bool: this close has touched the object.

        Latched for the close and cleared when the next one starts because
        contact force returns to zero while pads remain on the object.
        """
        self._init_grip_diagnostics()
        self.grasp_force: float = GRIPPER_GRASP_FORCE
        """Fallback per-jaw force before environment resolution [N]."""
        self._finger_joint_ids: tuple[int, ...] | None = None
        """Finger joint indices, or ``None`` for a fingerless fake env."""
        self._finger_stiffness: torch.Tensor | None = None
        """``(num_envs, num_fingers)`` finger position gains [N/m]."""
        self._driven_fingers: torch.Tensor | None = None
        """Mask of finite, positive-stiffness finger drives."""
        self._grasp_force_by_jaw: torch.Tensor | None = None
        """Per-driven-jaw thresholds [N]; passive mimic columns are zero."""
        self._finger_effort_limits: torch.Tensor | None = None
        """Hardware effort ceilings [N] in finger-joint order."""
        self.grasp_contact_force_max: float | None = None
        """Optional contact ceiling [N]; Robotiq has no effort fallback."""

    def _init_grip_diagnostics(self) -> None:
        self._jaw_forces: torch.Tensor | None = None
        """Most recent jaw contact-force magnitudes [N], for diagnostics.

        This contact-sensor channel drives the crawl gate, not the criterion.
        """
        self._jaw_load: torch.Tensor | None = None
        """Signed per-jaw spring load [N]; positive means it is stopped."""
        self._pad_press: torch.Tensor | None = None
        """Deepest press per pad [m], or ``None`` without pads."""
        self._hand_forces: torch.Tensor | None = None
        """``(num_envs, 1)`` palm force magnitude [N], for diagnostics."""
        self.gripper_action: Any = None
        """Gripper action term, resolved on first use."""

    def _init_approach_state(self) -> None:
        self.hand_body_id: int = -1
        """Body index of the hand, whose frame the orientation task holds."""
        self._approach_axis: torch.Tensor | None = None
        """``(3,)`` world direction the hand's approach axis is driven to."""
        self._approach: str = "top"
        """Approach used to build targets; environment setup overwrites it."""
        self._frozen_axes: tuple[int, ...] = APPROACH_FROZEN_AXES["top"]
        """World components a live phase freezes."""
        self.phases: tuple[_Phase, ...] = phases_for("top", self._close_budget)
        """Phase sequence, re-resolved against the environment at setup."""
        self._closing_axis: torch.Tensor | None = None
        """``(3,)`` closing-axis direction, or ``None`` to leave spin free."""
        self._closing_axis_source: str = CLOSING_AXIS_FREE
        """Which of the task's requested closing-axis sources is active."""
        self.last_closing_error: float = 0.0
        """Most recent angle between the actual and requested closing axis."""
        self.last_approach_error: float = 0.0
        """Most recent angle between the hand's actual and target approach."""

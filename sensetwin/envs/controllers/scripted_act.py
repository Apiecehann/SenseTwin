"""Per-step arm actions and phase transitions (docs/06-control §5b).

Jaw loading and width commands are inherited from the gripper mixin.
Geometry and setup helpers are reached through self.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.scripted_geometry import CLOSING_AXIS_OBJECT, JAW_AXIS_LOCAL, MAX_JOINT_DEVIATION, ORIENTATION_WEIGHT, ORIENTATION_WEIGHT_SIDE, object_closing_axis
from sensetwin.envs.controllers.scripted_grip import GRIPPER_GRASP_FORCE
from sensetwin.envs.controllers.scripted_gripper import _GripperMixin
from sensetwin.envs.controllers.scripted_motion import IK_KWARGS, LIFT_BUDGET_MARGIN, MIN_TRAVEL_STEPS, REFERENCE_ACCEL, REFERENCE_STEP, trapezoid_fraction
from sensetwin.envs.controllers.scripted_phases import ALIGNED_TOLERANCE, _Gripper, _Phase
from sensetwin.robots.kinematics import axis_alignment_error, quat_to_matrix, solve_position_step
from sensetwin.robots.gravity import gravity_command_offset


class _ActMixin(_GripperMixin):
    # ------------------------------------------------------------------ acting

    def act(self, env: Any) -> torch.Tensor:
        """Advances the script by one control step.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Returns:
            A ``(num_envs, action_dim)`` tensor: arm joint targets and the gripper channel.
        """
        self._ensure_ready(env)
        assert self.tool is not None and self._joint_target is not None

        robot = env.scene["robot"]
        link_pose = robot.data.body_link_pose_w.torch.reshape(env.num_envs, -1, 7)
        current = self.tool.position(link_pose)

        phase = self.phases[self._phase_index]
        self.last_phase = phase.name
        if self._phase_index != self._phase_seen:
            self._enter_phase(phase, env, current)
        assert self._phase_start is not None and self._phase_goal is not None

        if phase.live:
            # Re-aim at where the object is *now* — in the plane only. Only the close does this, and only because the
            # grip is decided by a millimetre-scale offset: a stale target leaves the jaws off the object's centre
            # line, and with the jaws commanded past its surface that asymmetry becomes a lateral push rather than a
            # grip. The height is held where the phase found it, because chasing a *sinking* object vertically is a
            # positive-feedback loop: the pads press the object into the table, the target follows it down, and the
            # pads press harder. Measured, that loop drove the cup 42 mm into the table.
            self._phase_goal = self._reaim_in_plane(phase, env)

        reference = self._reference(phase)
        jacobian = self.tool.linear_jacobian(robot.data.body_link_jacobian_w.torch, self.joint_ids, robot.data.body_link_pose_w.torch)
        angular = self.tool.angular_jacobian(robot.data.body_link_jacobian_w.torch, self.joint_ids)
        default = robot.data.default_joint_pos.torch[:, list(self.joint_ids)]
        joint_pos = robot.data.joint_pos.torch[:, list(self.joint_ids)]

        # Hold the hand's approach axis vertical for the whole cycle — tilt only, spin about that axis left free.
        # The pads hang below the finger link origins the tool point is built from, so leaving the wrist free lets
        # them land away from the point that is actually controlled, which is what turned a descent onto the cup into
        # a collision with it.
        assert self._approach_axis is not None
        if self._closing_axis is None and self._closing_axis_source == CLOSING_AXIS_OBJECT:
            # Chosen once, on the first step of the cycle, from the pose the cycle starts at: see CLOSING_AXIS_OBJECT
            # for the two measurements behind aiming it at the object's own face, and for why re-choosing later would be
            # a twist commanded during the press.
            hand_rotation = quat_to_matrix(link_pose[:, self.hand_body_id, 3:])
            self._closing_axis = object_closing_axis(
                self._object_rotations(env, "target_slot"),
                self._approach_axis,
                hand_rotation[:, :, JAW_AXIS_LOCAL],
            )
        rotation_error = axis_alignment_error(
            quat_to_matrix(link_pose[:, self.hand_body_id, 3:]), self._approach_axis, axis=2
        )
        self.last_approach_error = float(torch.linalg.norm(rotation_error, dim=-1).max())
        # A side grasp also pins the *closing* axis, because the spin about the approach is otherwise free and the jaws
        # then arrive stacked — see `SIDE_CLOSING_AXIS`. The two axes are orthogonal, so their rotation vectors add.
        if self._closing_axis is not None:
            closing_error = axis_alignment_error(
                quat_to_matrix(link_pose[:, self.hand_body_id, 3:]), self._closing_axis, axis=JAW_AXIS_LOCAL
            )
            self.last_closing_error = float(torch.linalg.norm(closing_error, dim=-1).max())
            rotation_error = rotation_error + closing_error

        dq = solve_position_step(
            current,
            jacobian,
            reference,
            q_current=joint_pos,
            q_rest=default,
            orientation_error=rotation_error,
            angular_jacobian=angular,
            orientation_weight=ORIENTATION_WEIGHT_SIDE if self._approach == "side" else ORIENTATION_WEIGHT,
            **IK_KWARGS,
        )
        # Resolved-rate command: the target is always one small step from where the joints *actually* are, never an
        # accumulation of past steps. Integrating (`target += dq`) winds up whenever the position controller lags, and
        # the lag is real: measured gap between commanded and actual joints reached 0.6 rad, and the arm oscillated
        # ±0.2 m in y instead of converging. Anchoring to the measured pose makes the lag self-correcting.
        #
        # The lead cancels what remains of that lag. A PD joint servo tracks a *ramp* target with τ = kd/kp, so a
        # command of `dq` issued as `q + dq` only advances the joint by (dt/τ)·dq per control step — measured on this
        # stack at 400/80 and 30 Hz, 15-16 %. `dq` here is already clamped to the tool step the *plant* should deliver,
        # so leading it by τ/dt makes the servo deliver that step within one control step, instead of a seventh of it.
        assert self.lead is not None
        self._joint_target = joint_pos + self.lead * dq
        if self.compensating:
            # The arm's own weight, added into the command rather than removed from the plant: a position servo rests
            # `tau_g / K` below its command, so commanding that much *above* the pose the plan means is what makes the
            # plant deliver it (`hardware.robots.gravity`, where the load is verified against the actuator torque this
            # same plant reports at rest). Nothing here is a torque feedforward: the offset is a pose, the plant's
            # weight and gains are untouched, and **this is what a policy imitates** — a demonstration whose commands
            # already carry the load is a demonstration of the arm the policy will meet.
            assert self._body_mass is not None and self._joint_stiffness is not None
            self._joint_target = self._joint_target + gravity_command_offset(
                robot.data.body_com_jacobian_w.torch,
                self._body_mass,
                self._joint_stiffness,
                self.joint_ids,
                gravity=self._gravity,
                body_offset=self._body_offset,
            )
        self._joint_target = torch.clamp(
            self._joint_target, default - MAX_JOINT_DEVIATION, default + MAX_JOINT_DEVIATION
        )

        scale = self._arm_scale(env)
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, : len(self.joint_ids)] = torch.clamp((self._joint_target - default) / scale, -4.0, 4.0)
        action[:, -1] = self._gripper_channel(phase, env)

        self._advance_if_done(phase, current)
        return action

    def _enter_phase(self, phase: _Phase, env: Any, current: torch.Tensor) -> None:
        """Records where the tool is and where the phase wants it, and sizes the interpolation.

        Args:
            phase: The phase being entered.
            env: The environment.
            current: ``(num_envs, 3)`` tool position at entry.
        """
        self._phase_seen = self._phase_index
        self._phase_steps = 0
        self._phase_start = current.clone()
        self._phase_goal = self._target_for(phase, env).clone()
        self._phase_frozen = self._phase_goal[:, list(self._frozen_axes)].clone()
        if phase.gripper is _Gripper.CLOSE and self._touched is not None:
            # A latch that survived the cycle would make the *next* close skip its free travel at a crawl, which is a
            # slower close for no reason. Per-close is what the latch means.
            self._touched = torch.zeros_like(self._touched)
        if phase.target != "hold":
            self._hold_target = self._phase_goal.clone()

        distance = float(torch.linalg.norm(self._phase_goal - self._phase_start, dim=-1).max())
        # The profile is this phase's own where it declares one, and the cycle's everywhere else; it is resolved here and
        # kept, because `_reference` runs every step and re-deciding the profile mid-phase would make a phase change
        # speed the moment a caller touched the config.
        self._phase_cruise = REFERENCE_STEP if phase.speed is None else float(phase.speed)
        self._phase_accel = REFERENCE_ACCEL if phase.accel is None else float(phase.accel)
        self._phase_distance = distance
        _, steps = trapezoid_fraction(1, distance, self._phase_cruise, self._phase_accel)
        self._travel_steps = max(steps, MIN_TRAVEL_STEPS)
        # The phase's step budget is grown here from the length of the profile it is actually running, because the two
        # cannot be allowed to disagree: a profile longer than the budget it is given is a phase that stops in the middle
        # — a lift that ends with the object still on the way up — which is a worse failure than the one a gentler
        # profile is there to fix. Deriving it here rather than when the tuple is built is what makes it work for a
        # profile a sweep swapped in, and what makes the distance it uses the one the tool really has to cover. The
        # settle comes out of the budget too, not out of the travel.
        self._phase_budget = max(
            phase.max_steps, self._travel_steps + phase.settle_steps + LIFT_BUDGET_MARGIN + 4
        )

    def _reference(self, phase: _Phase) -> torch.Tensor:
        """Returns the interpolated tool reference for this step.

        The interpolation is a **trapezoidal speed profile**, not a straight line in position: see
        :data:`REFERENCE_ACCEL` for why a linear one threw the cup out of the grip. Its two properties are the point —
        the speed is continuous, and it is zero at both ends, so a phase boundary is not a corner even when the next
        phase moves in a different direction.

        A phase with :attr:`_Phase.settle_steps` **holds its entry position** for that many steps first, and the profile
        is then indexed from the step the settle ends on rather than from the phase's own first step. Holding the entry
        position rather than the goal is the whole point: what the settle is for is *not moving*, so that a contact which
        has just been closed onto an object is given the load it is about to carry before anything moves — see
        :data:`LIFT_SETTLE_STEPS`.

        Args:
            phase: The active phase.

        Returns:
            ``(num_envs, 3)`` reference position [m]; for hold phases this is the phase goal itself.
        """
        assert self._phase_start is not None and self._phase_goal is not None
        if phase.hold_steps:
            return self._phase_goal
        index = self._phase_steps + 1 - phase.settle_steps
        if index < 1:
            return self._phase_start.clone()
        fraction, _ = trapezoid_fraction(index, self._phase_distance, self._phase_cruise, self._phase_accel)
        return self._phase_start + fraction * (self._phase_goal - self._phase_start)

    def _advance_if_done(self, phase: _Phase, current: torch.Tensor) -> None:
        """Advances the phase index when the current phase has completed.

        Completion is measured against the phase **goal**, not the moving reference: the reference always reaches the
        goal, so tolerating the goal would let a phase end while the tool is still far away.

        Args:
            phase: The phase that just ran.
            current: ``(num_envs, 3)`` current tool position.
        """
        assert self._phase_goal is not None
        self._phase_steps += 1
        # Both constrained axes have to be in place, not just the approach: a hand pointing the right way with its
        # jaws stacked is not aimed at anything, and that is exactly the state the gate exists to prevent.
        aligned = (not phase.until_aligned) or (
            max(self.last_approach_error, self.last_closing_error) <= ALIGNED_TOLERANCE
        )
        if phase.hold_steps:
            done = self._phase_steps >= phase.hold_steps and aligned
            if phase.until_grasped:
                # The phase that forms the grip does not hand over without one: `_grasped` is the criterion, sustained,
                # not a force that was non-zero on one step. A cycle whose grip never verifies stops here rather than
                # lifting an object it is not holding — which is the failure this exists to stop, because the lift is
                # where a marginal grip is spent.
                done = done and self._grasped is not None and bool(self._grasped.all())
        else:
            error = float(torch.linalg.norm(self._phase_goal - current, dim=-1).max())
            reached = error <= phase.tolerance
            # A phase that requires alignment is not done at the position tolerance unless the hand is also pointing
            # where the approach needs it. Position alone is a trap: the tool reaches a side-grasp waypoint perfectly
            # well with the wrist still pointing down, and everything downstream is then wrong.
            done = (reached and aligned) or self._phase_steps >= self._phase_budget
        if done and self._phase_index < len(self.phases) - 1:
            self._phase_index += 1

    @property
    def phase(self) -> str:
        """Name of the phase the script is currently in."""
        return self.phases[self._phase_index].name

    @property
    def finished(self) -> bool:
        """Whether the script has run every phase to completion."""
        return self._phase_index >= len(self.phases) - 1 and self._phase_steps > 0

    def _arm_scale(self, env: Any) -> float:
        """Returns the arm action term's scale.

        Args:
            env: The environment.

        Returns:
            The scale factor from ``ActionsCfg.arm_action``, or the constructor override.
        """
        if self._arm_scale_override is not None:
            return float(self._arm_scale_override)
        scale = getattr(env.cfg.actions.arm_action, "scale", 1.0)
        if isinstance(scale, (int, float)):
            return float(scale)
        first = scale[0]
        return float(first)

    @property
    def total_steps(self) -> int:
        """Upper bound on the number of control steps the script can take.

        Not simply the sum of the declared budgets, because those are **floors** for a phase that declares its own speed
        profile: :meth:`_enter_phase` grows such a phase's budget by the length of the profile it has to run, and the
        length is only known once the phase has measured its distance. The allowance below is what that growth can add
        over a declared budget, and it is deliberately generous — this property exists to bound a diagnostic loop, so
        over-counting costs a few no-op steps and under-counting silently truncates a run.
        """
        total = 0
        for phase in self.phases:
            budget = max(phase.max_steps, phase.hold_steps)
            if phase.speed is not None or phase.accel is not None:
                budget += LIFT_BUDGET_MARGIN + 4
            total += budget
        return total

    def reset(self, env_ids: Any = None) -> None:
        """Restarts the script and drops the cached joint target.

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
            # The grip criterion is resolved from the *environment's* own numbers — its object's press and its robot's
            # finger stiffness — so a value left over from a previous environment is a criterion about a different
            # scene. It is re-derived by `_ensure_ready` on the next `act`.
            self._finger_joint_ids = None
            self._finger_stiffness = None
            self.grasp_force = GRIPPER_GRASP_FORCE

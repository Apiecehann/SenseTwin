"""Scripted controllers.

.. warning::
    :class:`TeleportPlaceController` **moves the cup directly** with ``write_root_link_pose_to_sim_index`` instead of
    grasping it. It exists to verify the *MDP plumbing* — that the success kernel latches, that the latch reaches the
    termination manager, and that evaluation and logging report it. It is not a manipulation demo and must never be
    quoted as evidence that the task can be solved; a real scripted grasp needs the inverse-kinematics layer
    (Module 04), and a learned one needs a model policy (:mod:`policy`).

The module is the public face of a split, and every name the siblings define is re-exported here.
The phase plan and profiles are in :mod:`control.scripted_phases`; tool
motion is in :mod:`control.scripted_motion`; the close ramp and force
criterion are in
:mod:`control.scripted_grip`; pure contact hysteresis and safety checks are in
:mod:`control.scripted_grip_safety`; close-budget and criterion resolution
are in :mod:`control.scripted_grip_setup`; approach geometry is in
:mod:`control.scripted_geometry`; waypoints are in
:mod:`control.scripted_targets`.
Controller internals are the construction-state mixin in
:mod:`control.scripted_state`, environment and gravity setup in
:mod:`control.scripted_setup` and :mod:`control.scripted_gravity_setup`,
phase lifecycle in :mod:`control.scripted_phase_state`, and the target and
action mixins in :mod:`control.scripted_targets` and
:mod:`control.scripted_act`.
A re-exported name is a copy, so a constant a caller assigns at runtime must be assigned on the module whose code *reads*
it — ``SIDE_TOOL_REACH`` on :mod:`control.scripted_targets` — where reading one from here is what the tests do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

import torch

from sensetwin.robots.kinematics import ToolPoint, axis_alignment_error, finger_tool_point, quat_to_matrix, servo_lead_factor, solve_position_step
from sensetwin.robots.franka import FRANKA_EE_BODY
from sensetwin.robots.gravity import carries_its_own_weight, gravity_command_offset

__all__ = [
    "CLOSE_BUDGET",
    "PickPlaceScriptedController",
    "TeleportPlaceController",
    "close_steps_needed",
    "phases_for",
    "resolve_close_budget",
]


from sensetwin.envs.controllers.scripted_phases import _Gripper, _Phase, ALIGNED_TOLERANCE, CLOSE_BUDGET, LIFT_SETTLE_STEPS, LIFT_SPEED, LIFT_ACCEL, LiftProfile, LIFT_PROFILE, _with_profile, _with_lift, CARRY_PHASES, CARRY_PROFILE, LIFT_PHASES, _CYCLE_PHASES, _ORIENT_PHASE, PHASES, SIDE_PHASES, APPROACH_PHASES, phases_for

from sensetwin.envs.controllers.scripted_motion import APPROACH_HEIGHT, LIFT_HEIGHT, GRASP_Z_OFFSET, IK_GAIN, TOOL_STEP, IK_KWARGS, REFERENCE_STEP, REFERENCE_ACCEL, MIN_TRAVEL_STEPS, LIFT_BUDGET_MARGIN, trapezoid_fraction, control_dt

from sensetwin.envs.controllers.scripted_grip import (
    GRIP_FAILURE_CONTACT,
    GRIP_FAILURE_EFFORT,
    GRIP_FAILURE_INVALID,
    GRIP_FAILURE_NONE,
    GRIPPER_APPROACH_STEP,
    GRIPPER_BACKOFF_STEP,
    GRIPPER_CONTACT_EXIT_FORCE,
    GRIPPER_CONTACT_FORCE,
    GRIPPER_CRAWL_MARGIN,
    GRIPPER_FORCE_GAIN,
    GRIPPER_GRASP_FORCE,
    GRIPPER_GRASP_FRACTION,
    GRIPPER_GRASP_STEPS,
    GRIPPER_PRESS_STEP,
    PAD_GRASP_PRESS,
    close_steps_needed,
    contact_hysteresis_step,
    grasp_force_for,
    grip_safety_trip,
    resolve_close_budget,
)

from sensetwin.envs.controllers.scripted_geometry import MAX_JOINT_DEVIATION, TOP_DOWN_APPROACH_AXIS, GRASP_APPROACHES, SIDE_APPROACH_AXIS, SIDE_GRASP_HEIGHT, SIDE_APPROACH_RETREAT, APPROACH_FROZEN_AXES, JAW_AXIS_LOCAL, SIDE_CLOSING_AXIS, CLOSING_AXIS_FREE, CLOSING_AXIS_OBJECT, CLOSING_AXIS_SOURCES, OBJECT_CLOSING_AXES, MIN_AXIS_PROJECTION, object_closing_axis, ORIENTATION_WEIGHT, ORIENTATION_WEIGHT_SIDE

from sensetwin.envs.controllers.scripted_targets import _TargetsMixin, SIDE_TOOL_REACH
from sensetwin.envs.controllers.scripted_setup import _SetupMixin
from sensetwin.envs.controllers.scripted_grip_setup import _GripSetupMixin
from sensetwin.envs.controllers.scripted_phase_state import _PhaseStateMixin
from sensetwin.envs.controllers.scripted_act import _ActMixin


class TeleportPlaceController:
    """Forces the success condition: places the target cup on the goal point and opens the gripper.

    Each step it writes the target cup's pose to the goal (beside the reference cup, at the reference cup's height,
    identity orientation), zeroes its velocity, and commands the gripper open. The success predicate then holds, and
    the environment's hold latch fires after ``hold_steps`` — which is exactly what this fixture is for.

    Attributes:
        gripper_open_value: Value written on the binary gripper channel; positive means "open".
    """

    def __init__(self, gripper_open_value: float = 1.0) -> None:
        """Initialises the controller.

        Args:
            gripper_open_value: Value for the gripper action channel (positive opens the jaws).
        """
        self.gripper_open_value = float(gripper_open_value)

    def _reference_positions(self, env: Any) -> torch.Tensor:
        """Returns the reference cup's *current* position per environment.

        The success predicate compares the target cup against the reference cup's live pose, so the fixture must place
        the target relative to the live pose too: using the position captured at reset instead leaves a ~1 mm drop each
        step (the cup settles slightly below its spawn height), and the predicate's settle check then rejects it
        intermittently. The captured reset position is the fallback when an asset exposes no `.torch` view.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Returns:
            A ``(num_envs, 3)`` tensor of reference-cup positions in the world.
        """
        positions = env.reference_reset_pos.clone()
        reference_slot = env.reference_slot
        for slot, name in enumerate(env.object_names):
            ids = (reference_slot == slot).nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            live = env.scene[name].data.body_link_pose_w.torch.reshape(env.num_envs, -1)
            positions[ids] = live[ids, :3]
        return positions

    def act(self, env: Any) -> torch.Tensor:
        """Places the target cup on the goal and returns a gripper-open action.

        Args:
            env: A :class:`tasks.move_cup.env.MoveCupEnv`.

        Returns:
            A ``(num_envs, action_dim)`` tensor: zeros on the arm, ``gripper_open_value`` on the gripper channel.
        """
        gap = float(env.cfg.goal_gap)
        reference = self._reference_positions(env)  # (num_envs, 3)
        side = env.side_sign  # (num_envs,)
        goal = torch.stack(
            [
                reference[:, 0],
                reference[:, 1] + side * gap,
                reference[:, 2],
            ],
            dim=-1,
        )
        quat = torch.zeros((env.num_envs, 4), dtype=torch.float32, device=env.device)
        quat[:, 3] = 1.0  # identity, (x, y, z, w)
        pose = torch.cat([goal, quat], dim=-1).contiguous()
        zero_velocity = torch.zeros((env.num_envs, 6), dtype=torch.float32, device=env.device)

        target_slot = env.target_slot
        for slot, name in enumerate(env.object_names):
            ids = (target_slot == slot).nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            asset = env.scene[name]
            asset.write_root_link_pose_to_sim_index(root_pose=pose[ids], env_ids=ids)
            asset.write_root_link_velocity_to_sim_index(root_velocity=zero_velocity[ids], env_ids=ids)

        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        action[:, -1] = self.gripper_open_value
        return action

    def reset(self, env_ids: Any = None) -> None:
        """Does nothing; the controller is stateless.

        Args:
            env_ids: Ignored.
        """


class PickPlaceScriptedController(
    _SetupMixin,
    _GripSetupMixin,
    _TargetsMixin,
    _PhaseStateMixin,
    _ActMixin,
):
    """A scripted grasp and place cycle, driven by damped-least-squares IK.

    .. warning::
        **This controller grasps, and the grip is the part that is not settled.** Every piece underneath it was
        measured rather than assumed, and each measurement moved the failure once:

        * the **Jacobian** is correct — finite-differenced against direct joint writes at the grasp-ready pose,
          relative error `1e-3` on all seven columns, and `panda_joint7` correctly produces no linear motion at all;
        * the **action convention** is correct — the term addresses joints `0..6` in the order this module assumes,
          with scale 0.5 and the offsets it uses;
        * the **arm was not weightless** even with `robot_scripted_pd = True`: the weightlessness was requested with
          `PhysxRigidBodyCfg(disable_gravity=True)`, which the Newton path silently drops. The arm held its pose
          with 23.0 N·m of steady effort, and the IK's small commands (~11.6 N·m) were *smaller than the gravity load*,
          so the joints went where gravity's balance dictated — `panda_joint4` moved backwards against a positive
          command. Fixed in Module 04 with Newton's per-body `mjc:gravcomp`; measured, the same hold now needs
          0.000 N·m and settles to 0.000 rad;
        * the **joint servo lags**, and that was the thing the script could not cope with. `τ = kd/kp = 0.2 s`, so a
          command issued as `q + dq` advances the joint by only `dt/τ ≈ 15 %` of `dq` per control step while the
          reference advanced a full step — the reference outran the arm 7:1. The command now leads by `τ/dt`
          (:func:`hardware.kinematics.servo_lead_factor`), which took the tool's tracking error at every phase goal
          from 150-250 mm down to 0.3-8.5 mm;
        * the **reach clamp was too tight** — `MAX_JOINT_DEVIATION = 1.1` pinned `panda_joint2` and stalled the tool
          67.6 mm above the cup; at 2.5 the same target is reached to 2.0 mm;
        * the **wrist was uncontrolled**, so the hand arrived tilted and the finger pads — which hang below the link
          origins the tool point is built from — did not follow the controlled point. Fixed with a tilt-only
          orientation task (:func:`hardware.kinematics.axis_alignment_error`) — the approach axis is held vertical and the
          spin about it is left free. Pinning the *full* orientation instead does not work and the reason is worth
          keeping: the jaws are symmetric, so a hand yawed 180° about the approach axis is an equally good grasp, and
          pinning the spin reports that pose as a ~180° error where the shortest-arc error is undefined. Measured with
          the full-orientation task: 380-1000 mrad of tilt and `panda_joint6` on its limit; with the tilt-only task:
          **0.0 mrad**.

        * the **weight the arm carries is a plant choice, and the demonstrations were collected on the arm that did
          not carry it**. A collection set `robot_scripted_pd`, which was a stiff arm *and* a compensated one, while a
          policy is evaluated on an arm that carries its weight. Measured on the cube task, the expert places the cube
          in **8 of 8** layouts on the compensated arm and **0 of 8** on the loaded one. The task now declares one arm
          (`tasks.cfg.robot_high_pd`: the stiff gains, the weight kept) and the controller models the load itself when
          the plant carries one (:mod:`hardware.robots.gravity`), so a demonstration is a demonstration of the arm the
          policy will meet. The weightless arm is still reachable as a diagnostic, and a *collection* on it is not one.

        **Where it stands now**: every one of the eight phases reaches its tolerance, the tool tracks its waypoint to
        0.25-13 mm with the approach axis within 55 mrad (3°) during the descent, and the cycle places the object. On
        the deterministic play layout twelve recorded runs, six per physics preset, all end at 311 control steps with
        `success=True` and `terminated=True` (`tools/render_video.py`); on the registered 22 s horizon the expert
        places the cup in 63 and 64 of 64 layouts on two runs. What is *marginal* is the grip: over the carry the
        cup's turn in the hand peaks at 2.16-3.11 deg at the precise preset and 1.62-4.29 at the approximate one over
        six runs each, and on the cube a cycle either carries clean or wedges to 13-18 deg. The clearance budget is
        why — an 80 mm jaw opening around a 60 mm cup leaves **10 mm per side** against a waypoint error of ~5 mm, so
        the approach has to be nearly exact with no contact feedback. The numbers are in `docs/envs/README.md`.

    Unlike :class:`TeleportPlaceController` it never writes the cup, so it is the only thing in the framework that can
    test whether the *physics* of grasping works at all.

    Attributes:
        tool: The controlled point (finger midpoint).
        joint_ids: Arm joint indices, in command order.
        last_phase: Name of the phase active on the most recent call, for diagnostics.
        compensating: Whether the arm's own weight is modelled in the joint commands; resolved against the plant on
            first use, so it is ``False`` until :meth:`act` has run once.
    """

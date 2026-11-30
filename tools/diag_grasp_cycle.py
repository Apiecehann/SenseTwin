"""One cycle's record and the pure measurements over it.

``Cycle`` is what one episode's run measures, ``_Scene`` the handles it reads the simulation through, and the three
functions below are the definitions the report and the tests share: the close budget the controller itself resolves,
the hand-relative slip, and the lean the success predicate thresholds. None of it imports a reporter, so a test can
hold a ``Cycle`` without a simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from control.scripted import PickPlaceScriptedController
from hardware.kinematics import finger_tool_point
from hardware.robots.franka import FRANKA_EE_BODY
from tasks.move_cup.env import MoveCupEnv


REPORT_EVERY = 10
"""Default steps between per-step lines in ``--verbose`` mode."""

PALM_CONTACT_FORCE = 0.5
"""Palm contact force that counts as the hand touching something [N].

Deliberately below the jaws' :data:`~control.scripted.GRIPPER_CONTACT_FORCE`: the palm should never touch at all, so the
question is whether it touches, not whether it presses. Set above numerical noise and far below the tens of newtons a
collision produces.
"""

HOLD_PHASES: tuple[str, ...] = ("lift", "move", "place")
"""Phases in which the gripper is meant to be *holding* the object, for the slip measurement.

``release`` is excluded because it opens the gripper on purpose — including it reports the release as the slip.
"""


class _Scene:
    """The handful of handles the cycle needs, resolved once so repeats do not re-derive them."""

    def __init__(self, env: MoveCupEnv) -> None:
        self.env = env
        self.robot = env.scene["robot"]
        self.tool = finger_tool_point(self.robot)
        self.finger_ids, _ = self.robot.find_joints(["panda_finger.*"], preserve_order=True)
        self.hand_ids, _ = self.robot.find_bodies([FRANKA_EE_BODY], preserve_order=True)
        self.forces = env.contact_force_warps()
        self.target_name = env.object_names[int(env.target_slot[0])]
        self.reference_name = env.object_names[int(env.reference_slot[0])]

    def pose_row(self, name: str) -> torch.Tensor:
        """Returns ``(7,)`` — the live pose of one asset in environment 0, as a detached snapshot."""
        return (
            self.env.scene[name]
            .data.body_link_pose_w.torch.reshape(self.env.num_envs, -1, 7)[0, 0]
            .clone()
        )

    def tool_position(self) -> torch.Tensor:
        """Returns ``(1, 3)`` — the current tool (finger midpoint) position."""
        pose = self.robot.data.body_link_pose_w.torch.reshape(self.env.num_envs, -1, 7)
        return self.tool.position(pose)


@dataclass
class Cycle:
    """One grasp cycle in one environment.

    Attributes:
        phases: ``(name, best tool error [m], steps)`` per phase reached, in order.
        peak_force: Largest jaw contact force seen during the cycle [N].
        cups_carried: Largest distance the target cup moved from where the cycle found it [m].
        cup_lift: Largest height the target cup gained over where the cycle found it [m].
        ended_at: Step at which the episode terminated and reset, or ``None`` if the cycle ran to its end.
        terminal_cup: ``(7,)`` cup pose observed *before* the terminating step, or ``None``.
        success: Whether the episode that ended reported the success predicate.
        first_success_step: Step at which the latch fired, or ``-1``.
        completed: Whether the script reached its last phase without the episode ending first.
        close_width: Finger joint position the close phase ended at [m], or ``None`` if it was never reached.
        touch_width: The same, at the first step where either jaw reported contact [m].
        close_force: Largest force **each jaw** reached during the close [N], or ``None``.
        close_loaded_steps: Longest run of consecutive steps in which *both* jaws held
            :data:`~control.scripted.GRIPPER_GRASP_FORCE` [-]. Read off the **contact sensor**, which is not the channel
            the controller's criterion reads — the controller reads the fingers' own deflection (see
            :meth:`~control.scripted.PickPlaceScriptedController._jaw_load_of`), so this counts how long the sensor agreed
            with the criterion, not how long the criterion held. The two are separated deliberately: this tool exists to
            compare channels, and a tool that only reports the controller's own instrument cannot do that.
        grasped: Whether the controller's grip criterion was ever satisfied [-].
        palm_force: Largest palm contact force seen during the cycle [N].
        first_palm_step: First step at which the palm exceeded :data:`PALM_CONTACT_FORCE`, or ``None``.
        start_xy: Where the target cup was found, ``(x, y)`` [m]. Recorded so two runs can be shown to be looking at the
            *same* layouts rather than merely the same command — without it, a rate difference between runs cannot be
            attributed to anything.
        close_steps: Control steps the close phase took [-]. Its budget is a ceiling, so a close that used all of them
            ended on the budget rather than on the force criterion — and that is the whole difference between a pacing
            failure and a contact one.
        close_command: Width the close was *asking* the fingers for on its last step [m, per jaw].

            The measurement that decides whether the budget is what stopped the press. The controller ramps its own
            commanded width and clamps it at the closed endpoint, so this can be read against
            ``cfg.gripper_closed_q``: *equal* means the ramp finished and the shortfall is the fingers' own steady-state
            error against the contact, *above* means the ramp ran out of steps. Without it, "the close pressed 0.3 mm
            of its 2.0 mm" cannot be attributed to either.
        tilt_close: Lean at the close's last step [deg].
        lift_first_tilt: Lean on the **first** step of the lift [deg], or ``None`` if the lift was never reached.

            Named for the step rather than for the phase because that is where the failure appears: the trace of the
            shipped cycle reads 0.0-0.1 deg through approach, descend and the whole close, and then the first lift
            step is where the load goes one-sided and the object starts to rotate.
        lift_first_jaws: Jaw forces on that same first lift step [N].
        phase_tilt: Largest lean reached in each phase [deg], which is what says *where* the rotation starts.
        max_tilt: Largest lean over the whole cycle [deg].
        max_tilt_phase: The phase it was reached in.
        slip: Largest **hand-relative** lateral displacement of the object during the hold phases [m].

            The measurement of whether the lift is a *carry* or a *slip*, and it is deliberately relative: the tool
            moves throughout the lift, so the object's own displacement cannot distinguish "carried" from "slipped".
            Subtracting the tool's own lateral motion leaves only what the grip failed to hold. Measured on the shipped
            cycle it is millimetres within the first four lift steps, while the tool's own lateral motion is zero.
        slip_lift: The same displacement at the end of the lift phase [m].
        tilt_lift_end: Lean at the end of the lift phase [deg].
        finger_close_end: Mean finger joint position at the close's last step [m, per jaw].
        finger_lift_end: The same at the end of the lift [m]. If it is *smaller* the servo kept driving the jaws
            inward through the whole lift, which is what turns a fixed width command inside the object into a force
            that ratchets it.
        press_commanded: Interference past the object's surface the task commands [m], read from
            ``cfg.grasp_press``. The denominator for :attr:`close_width`'s shortfall — recorded per cycle rather than
            assumed, because a sweep over grasp heights re-derives it and a sweep that compares presses across two
            denominators compares nothing.
        close_endpoint: The closed endpoint of the gripper channel [m, per jaw], from
            ``cfg.gripper_closed_q``. What :attr:`close_command` is read against.
        close_budget: The close phase's step budget on this cycle [-], read off the controller's own phase tuple rather
            than restated, so a run at a non-default budget reports the budget it actually ran under.
    """

    phases: list[tuple[str, float, int]] = field(default_factory=list)
    peak_force: float = 0.0
    cups_carried: float = 0.0
    cup_lift: float = 0.0
    ended_at: int | None = None
    terminal_cup: torch.Tensor | None = None
    success: bool = False
    first_success_step: int = -1
    completed: bool = False
    close_width: float | None = None
    touch_width: float | None = None
    close_force: tuple[float, float] | None = None
    close_loaded_steps: int = 0
    grasped: bool = False
    palm_force: float = 0.0
    first_palm_step: int | None = None
    start_xy: tuple[float, float] | None = None
    close_steps: int = 0
    close_command: float | None = None
    tilt_close: float = 0.0
    lift_first_tilt: float | None = None
    lift_first_jaws: tuple[float, float] | None = None
    phase_tilt: dict[str, float] = field(default_factory=dict)
    max_tilt: float = 0.0
    max_tilt_phase: str = "-"
    press_commanded: float = 0.0
    close_endpoint: float = 0.0
    close_budget: int = 0
    slip: float = 0.0
    slip_lift: float = 0.0
    tilt_lift_end: float = 0.0
    finger_close_end: float | None = None
    finger_lift_end: float | None = None
    blown_up: str | None = None
    """Reason the episode was abandoned because the physics left the representable range, or ``None``.

    A contact this stiff can turn one chaotic episode into a non-finite state, and the inverse kinematics then fails on
    a singular matrix. That is a property of the scene rather than of the control law, so a sweep records it as an
    outcome instead of dying part-way through with 15 episodes still to run.
    """


def resolved_close_budget(env: MoveCupEnv, controller: PickPlaceScriptedController) -> int:
    """Returns the close budget the controller will actually use on this environment [-].

    Read through the controller's own
    :meth:`~control.scripted.PickPlaceScriptedController.close_budget_for` rather than from the phase tuple the
    controller was constructed with, because the controller *resolves* the budget in ``_ensure_ready``: with no
    explicit budget it derives the ramp's own length from the gripper's endpoints and the task's published press. A tool
    that printed the tuple instead reported ``close budget 60 steps`` in its header on a run whose own per-cycle records
    said 78 — a header that contradicts the table under it is worse than no header.

    Args:
        env: The environment.
        controller: The scripted controller.

    Returns:
        The budget in control steps.
    """
    term = env.action_manager.get_term("gripper_action")
    return controller.close_budget_for(
        open_width=float(term.open_width),
        closed_width=float(term.closed_width),
        press=float(getattr(env.cfg, "grasp_press", 0.0)),
    )


def hand_relative_slip(
    cup_xy: torch.Tensor, cup_anchor: torch.Tensor, tool_xy: torch.Tensor, tool_anchor: torch.Tensor
) -> float:
    """Returns how far the object has moved **relative to the hand** since the close ended [m].

    The measurement of whether a lift is a *carry* or a *slip*, and it has to be relative for the same reason the
    question is worth asking: the tool moves throughout the lift, so the object's own displacement cannot separate
    "carried" from "slipped" — the tool's displacement has to come out. Measured on the shipped cycle the object is
    **5.2 mm** from where the grip left it within four lift steps, while the tool's lateral motion over those steps is
    zero; a genuine carry reads ~0 here whatever the tool does.

    The height is deliberately not part of it: the lift is *meant* to move the object up, so a vertical difference is
    the tool lagging its own reference rather than the object sliding in the grip.

    Args:
        cup_xy: The object's current ``(2,)`` world ``xy`` [m].
        cup_anchor: The object's ``(2,)`` ``xy`` when the close ended [m].
        tool_xy: The tool's current ``(2,)`` world ``xy`` [m].
        tool_anchor: The tool's ``(2,)`` ``xy`` when the close ended [m].

    Returns:
        The magnitude of the relative displacement [m].
    """
    return float(torch.linalg.norm((cup_xy - cup_anchor) - (tool_xy - tool_anchor)))


def tilt_degrees(cup: torch.Tensor) -> float:
    """Returns the object's lean: the angle between its body ``z`` and world ``z`` [deg].

    Computed from the quaternion because that is what the pose row carries. Written as ``1 - 2(qx^2 + qy^2)`` rather
    than ``acos``-of-a-matrix-entry: that expression *is* the rotation's ``(2, 2)`` element, and it is the thing the
    success predicate thresholds.

    Args:
        cup: A ``(7,)`` pose row, ``(x, y, z, qx, qy, qz, qw)``.

    Returns:
        The lean in degrees, in ``[0, 180]``.
    """
    upright = 1.0 - 2.0 * (float(cup[3]) ** 2 + float(cup[4]) ** 2)
    return math.degrees(math.acos(max(-1.0, min(1.0, upright))))

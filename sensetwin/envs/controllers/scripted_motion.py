"""How the scripted cycle's tool reference moves, and how long that takes.

Every constant here is per control step: the waypoint heights, the damped-least-squares settings and
the reference's own cruise speed and acceleration limit. :func:`trapezoid_fraction` is the speed
profile the reference follows, and :func:`control_dt` is the one definition of the control period
those per-step quantities are expressed in.
"""

from __future__ import annotations

import math
from typing import Any


APPROACH_HEIGHT: float = 0.20
"""Tool height above the cup for the approach and retreat phases [m]. Generous on purpose: the arm sweeps in from
its rest pose, and a low approach clips the cup with the wrist."""


LIFT_HEIGHT: float = 0.15
"""Tool height above the **grasp point** while carrying the cup [m].

The grasp point, not the object: those are the same thing only for a top-down grasp, where the grasp point *is* the
object plus a height. A side grasp reaches in from 42 mm away, and a lift built as ``object + LIFT_HEIGHT`` therefore
moves the tool 42 mm *along the approach* — measured on the shipped side cycle, the tool slid 40 mm in ``y`` with the
pads closed and bulldozed the cup 35 mm across the table during a phase whose name says it is going straight up. The
same expression ignored the 45 mm grasp height, commanding the tool 105 mm higher *relative to the cup* than the grip
allows, so the pads climbed the cone to the lip and the cup's origin topped out at 0.086 m and never rose again.
"""


GRASP_Z_OFFSET: float = 0.025
"""Fallback height of the finger midpoint above the cup's origin during the grasp [m].

Only used when the environment does not declare its own; a task should, because the right value is a *geometric
consequence of the object* rather than a tuned number — see :data:`tasks.move_cup.cfg.MoveCupCfg.grasp_z_offset`. The
default here is the value this script was first tuned with, and it is **too deep for a 90 mm cup**: measured, the
palm drove 20 mm into the cup's top rim and pushed the cup 14 mm sideways and over while the *finger* contact forces
still read 0.0 N, since the collision was on the hand and not on a sensed jaw.
"""


IK_GAIN: float = 0.5
"""Fraction of the solved inverse-kinematics step the controller applies [-].

Named separately from :data:`IK_KWARGS` because the tool's *speed* is this times the solver's clamp, and the two
constants were once allowed to drift apart — see :data:`TOOL_STEP`.
"""


TOOL_STEP: float = 0.010
"""How far the control law can actually move the tool in one control step [m] — 0.30 m/s at 30 Hz.

**This is not** ``IK_KWARGS["max_tool_step"]``, and believing it was is the defect this constant exists to prevent. The
solver clamps the *solved* step to ``max_tool_step`` and ``gain`` then scales the whole step, so the speed the arm can
reach is ``gain * max_tool_step``. The clamp was set to 0.010 m when the gain was 1.0; the gain was later halved for
stability and nobody re-derived the clamp, so the arm's real speed silently became **5 mm per step** — half of what the
constant says, and less than half of :data:`REFERENCE_STEP`.

Measured, and it is what closed the side approach: the reference reached its goal in **58 steps** while the tool needed
**130**, so the 86-step approach budget ran out with the tool **223 mm short**, and the descent inherited a 220 mm drop
it covered with 13 mm still to go — beginning the close with the hand still descending into the cup.

It stays *below* :data:`REFERENCE_STEP`, which is the contract that matters, and the measurement behind that contract
is about the tool's speed rather than the clamp's value: at 0.025 m of clamp (0.75 m/s against a 0.36 m/s reference) the
arm tracks its full allowance every step, outruns the reference and overshoots, descending through the approach target
and onto the table. Under the reference speed the arm can only lag, and it catches up when the reference settles.
"""


IK_KWARGS: dict[str, float] = {
    "damping": 0.08,
    "gain": IK_GAIN,
    "max_joint_step": 0.25,
    # `gain` scales the clamped step, so the clamp is TOOL_STEP / IK_GAIN rather than TOOL_STEP: see :data:`TOOL_STEP`.
    "max_tool_step": TOOL_STEP / IK_GAIN,
    "clip_error": 0.10,
    "posture_gain": 0.05,
    "clip_orientation_error": 0.05,
}
"""Damped-least-squares settings for the scripted cycle.

``gain`` and ``max_tool_step`` together set the tool's speed; read :data:`TOOL_STEP` for the speed itself and for why
the clamp is written as a quotient rather than as a literal.

``clip_orientation_error`` has to do double duty that the position half splits between ``clip_error`` and
``max_tool_step``: there is no separate bound on the *angular* part of the solved step, so the clip on the error is
what bounds the commanded wrist rate. Left at the solver's 0.5 rad default the task commands a half-radian wrist
rotation per control step, and with the servo lead multiplying it by six the arm does not converge at all — measured,
the tilt *grew* from 41 mrad to 868 mrad and ``panda_joint6`` was driven into its limit. At 0.05 rad (1.5 rad/s at
30 Hz) it is a fast but bounded wrist.

``gain`` had to come down from ``1.0`` once the angular task was added. With the servo lead cancelling the joint lag,
``1.0`` makes the loop deadbeat, which is only marginally stable: measured against the fixed grasp point it held the
tilt at 0 mrad at one sample and 615 mrad a hundred steps later, a slow limit cycle rather than a converged hold. At
``0.5`` the same target converges to 2.2 mm and 0.0 mrad and *stays* there. ``posture_gain`` must not be traded away
to buy that margin — measured, zeroing it diverges outright (295 mm after 400 steps), because the null space of the
pose task is only two-dimensional and the posture term is what keeps the arm out of the far corners of it.
"""


REFERENCE_STEP: float = 0.012
"""How far the interpolated tool reference advances per control step [m] — 0.36 m/s at 30 Hz.

This is the fix for the first attempt's failure. Commanding a *fixed* goal and integrating joint targets from the
measured pose overshoots, because the position controller lags the command and the integrator keeps pushing: the tool
sailed through the commanded point and into the cup. Moving the reference instead makes the error a small *tracking*
error that decays as the reference arrives, so there is nothing left to overshoot.
"""


REFERENCE_ACCEL: float = 0.0015
"""Acceleration limit for the interpolated tool reference [m per control step squared] — 1.35 m/s^2 at 30 Hz.

**This is what the carry needed, and it is stated against a measured failure rather than a taste.** The reference used
to be a straight line in *position*: it reached :data:`REFERENCE_STEP` after one step, held it, and stopped dead at the
goal. So every phase boundary was a step change in velocity — 0 to 0.36 m/s in one 33 ms tick is **11 m/s^2**, and the
lift-to-move corner is a 90 degree turn at full speed, which is **15 m/s^2**. Measured on the shipped top-down grasp:
the hand's body acceleration spiked to **60 m/s^2** at that corner, and over the carry the cup slid **70 mm down the
grip** (its offset below the tool point grew 111 -> 180 mm) and then fell. The cup holds 111 mm below the tool, so it
is a pendulum on a 78 mm hinge: a lateral 1.5 g step swings it ~56 degrees, which opens the pads.

A trapezoidal speed profile with this as its ramp rate bounds the commanded acceleration, and makes it **zero at both
ends of every phase** — which is also what removes the corner, since one phase's stop and the next phase's start are
then the same velocity. It costs time: the ramp to 0.36 m/s takes 8 steps and 48 mm, so a 100 mm traverse becomes
~17 steps instead of 9. :data:`REFERENCE_STEP` still caps the cruise, so a long move is not made slower than before.
"""


MIN_TRAVEL_STEPS: int = 6
"""Shortest reference interpolation, so a tiny correction does not become a single-step jump [-]."""


LIFT_BUDGET_MARGIN: int = 8
"""Steps a phase's budget carries **beyond** the length of its own speed profile [-].

The budget has to cover more than the reference's length, because the arm lags it: the control law can move the tool at
most :data:`TOOL_STEP` per step, which at the shipped :data:`REFERENCE_STEP` cruise is **less than half** the
reference's speed, and a phase that ends on its budget rather than on its tolerance ends with the object still on the way
up. Applied in :meth:`_enter_phase`, where the distance the phase actually has to cover is known, rather than when the
tuple is built — a profile and its budget then cannot disagree, whatever the profile is.
"""


def trapezoid_fraction(step: int, distance: float, cruise: float, accel: float) -> tuple[float, int]:
    """Returns how far along a trapezoidal (or triangular) speed profile the tool is after ``step`` steps.

    The profile accelerates at ``accel``, cruises at ``cruise`` if it gets there, and decelerates symmetrically, so the
    speed is continuous and its derivative is bounded by ``accel`` everywhere. A move too short to reach ``cruise``
    becomes a triangle with a lower peak, which is the same rule rather than a special case.

    Args:
        step: 1-based number of steps taken along the move.
        distance: Total distance to cover [m].
        cruise: Maximum speed [m per step]. Must be positive.
        accel: Acceleration and deceleration magnitude [m per step squared]. Must be positive.

    Returns:
        ``(fraction, total_steps)`` — the fraction of ``distance`` covered, in ``[0, 1]``, and the number of steps the
        profile takes. The fraction reaches exactly ``1.0`` at ``total_steps`` and never exceeds it.
    """
    if distance <= 0.0:
        return 1.0, 1
    ramp = cruise / accel
    ramp_distance = 0.5 * accel * ramp * ramp
    if distance <= 2.0 * ramp_distance:  # triangular: the peak never reaches the cruise speed
        peak = (accel * distance) ** 0.5
        ramp = peak / accel
        total = 2.0 * ramp
    else:
        total = distance / cruise + ramp
    taken = min(float(step), total)
    if taken <= ramp:
        covered = 0.5 * accel * taken * taken
    elif taken <= total - ramp:
        covered = ramp_distance + cruise * (taken - ramp)
    else:
        remaining = total - taken
        covered = distance - 0.5 * accel * remaining * remaining
    return min(1.0, max(0.0, covered / distance)), max(1, int(math.ceil(total - 1e-9)))


def control_dt(env: Any) -> float:
    """Returns the environment's control timestep [s] — the **one** definition of the control period.

    The period every per-control-step quantity in this module is expressed in, and the interval a rate differenced from
    a pose is divided by. Public because a diagnostic reads it for the second reason (``tools/diag_robot_plant.py`` for
    the servo lead) and a hard-coded 1/30 in it would silently mis-scale by the ratio of the two periods — which is
    exactly the kind of error a *constant* cannot show you, because it looks right until the day the rate moves.

    Args:
        env: The environment.

    Returns:
        ``decimation * sim.dt``, read from the environment when it exposes it directly.
    """
    step_dt = getattr(env, "step_dt", None)
    if step_dt is not None:
        return float(step_dt)
    cfg = env.cfg
    return float(cfg.sim.dt) * float(cfg.decimation)

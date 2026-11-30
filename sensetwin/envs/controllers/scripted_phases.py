"""The scripted cycle's phases: what each one does, and how the lift and the carry move.

``_Phase`` describes one stage, :data:`PHASES` is the top-down cycle and :data:`SIDE_PHASES` the side
one, and :func:`phases_for` is the single seam through which the close's step budget and the lift's
and carry's motion profiles are varied. The per-step numbers a profile is built from are in
:mod:`control.scripted_motion`, which this module imports its speed profile from.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from sensetwin.envs.controllers.scripted_motion import trapezoid_fraction


class _Gripper(StrEnum):
    """What the gripper is asked to do during a phase."""

    OPEN = "open"
    """Drive to the fully open width and stay there."""

    CLOSE = "close"
    """Ramp the width in: quickly while the jaws are clear, slowly once they touch, and stop on force."""

    HOLD = "hold"
    """Keep the width reached by the close, so a carried cup stays gripped."""


@dataclass(frozen=True, slots=True)
class _Phase:
    """One stage of the scripted cycle.

    A phase ends when its completion test passes or its step budget runs out, whichever comes first. Fixed budgets
    alone are not enough: the arm needs a different number of steps for every target, and a phase that ends early
    while the tool is still far away is what makes the descent sweep *through* the cup instead of descending onto it.

    Attributes:
        name: Phase name, for diagnostics.
        target: Which point to drive the tool to.
        gripper: What the gripper should be doing: opening, closing adaptively, or holding the width it reached.
        tolerance: Tool-to-target distance that counts as arrived [m]; ignored when ``hold_steps`` is set.
        max_steps: Step budget for the phase.
        hold_steps: When non-zero, the phase waits this many steps (for contact and release to settle).
        settle_steps: When non-zero, the phase **holds the position it entered at** for this many steps and only then
            starts its interpolated travel. The two are not the same: ``hold_steps`` holds the *goal* and is how a
            phase is made to wait for something else to happen, while this holds the *entry* position and is how a
            phase is made to start moving from rest. See :data:`LIFT_SETTLE_STEPS`.
        live: Re-aim at the *current* object position every step instead of the one captured at phase entry. Only the
            in-plane part is re-aimed; the height stays at the phase-entry value. See `close_tracks_the_cup`.
        until_grasped: Do not let the phase end until the gripper reports a two-sided grip, rather than ending on
            ``hold_steps`` alone. Only the close uses it, and it is a **gate rather than a shortcut**: the close still
            runs its own budget, so the grip it verifies is the one its ramp really established, and a cycle whose grip
            never verifies stops *here* instead of lifting an object it is not holding. See
            :data:`GRIPPER_GRASP_FRACTION` for the criterion and :meth:`_jaw_load_of` for what it reads.
        until_aligned: Do not let the phase end on its position tolerance until the hand's approach axis is within
            :data:`ALIGNED_TOLERANCE` of the axis it is being driven to. Only the approach uses it. Position and
            orientation converge at different rates — measured on a side grasp, the tool tracked to 0.9 mm while the
            hand's axis was still **2010 mrad (115°) away** — so a phase that ends on position alone hands a
            badly-oriented hand to the descent, which then drives the cup 42 mm into the table.
        speed: Cruise speed for *this phase's* interpolated travel [m per control step], or ``None`` for
            :data:`REFERENCE_STEP`. See :data:`LIFT_SPEED`.
        accel: Acceleration magnitude for *this phase's* interpolated travel [m per step squared], or ``None`` for
            :data:`REFERENCE_ACCEL`. See :data:`LIFT_ACCEL`.
    """

    name: str
    target: str
    gripper: _Gripper
    tolerance: float = 0.015
    max_steps: int = 90
    hold_steps: int = 0
    settle_steps: int = 0
    live: bool = False
    until_grasped: bool = False
    until_aligned: bool = False
    speed: float | None = None
    accel: float | None = None


ALIGNED_TOLERANCE: float = 0.15
"""Approach-axis error that counts as aimed [rad], about 8.6 degrees.

Not tighter, because the rotation converges at roughly 25 mrad per control step and a tighter requirement would spend
the whole cycle turning. Not looser, because at 40 degrees the pads are still substantially crosswise to the cup.
"""


CLOSE_BUDGET: int = 60
"""Step budget for the close phase [-], i.e. ``hold_steps`` on the close.

A **ceiling**, not a design point, and the distinction stopped being academic the moment the press was measured. The
close ramps its *own* width, so the number of steps it needs is fixed by the two rates and the two distances, and both
distances are properties of the task:

*the free travel* — from the open width to where the crawl gate opens, ``GRIPPER_APPROACH_STEP`` per step. On the cube
that is ``0.040 - (0.028 + 0.002 + 0.001) = 9 mm``, **18 steps**;

*the crawl* — the gate width ``grasp_press + GRIPPER_CRAWL_MARGIN``, ``GRIPPER_PRESS_STEP`` per step. On the cube that
is ``2 + 1 = 3 mm``, **60 steps**.

So this phase needs **78** steps on the cube to reach the endpoint it is commanded to, which is 18 more than the
budget it ships with. The consequence is measurable rather than theoretical: the ramp — not the jaws and not the
contact — is what stops the press, so the close ends with the commanded width still **0.9 mm above the closed
endpoint** and the pads pressing with whatever force 0.09-1.00 mm of interference produces, against the **2.00 mm**
this task commands (``GRASP_INTERFERENCE_SOLID``).

The budget is kept as a *field* rather than replaced by the arithmetic, because the arithmetic depends on the object
and the rates and a phase that ran away must still end. :func:`phases_for` is how a caller varies it; the value here
is the one the shipped cycle has always run with.
"""


LIFT_SETTLE_STEPS: int = 0
"""Steps the lift holds station **before** it starts climbing [-].

The lift is the only phase that moves a load the arm is not holding: for its whole duration the object hangs from
**friction** between two pads whose normal force was set by however far the close happened to press. Holding the tool
still for a few steps first is the cheap way to put the object's weight onto that friction quasi-statically instead of at
the moment the climb begins.

Measured live on the 60 mm cube, 8 pinned layouts per arm:
a 15-step settle takes a **clean carry** — the object turning no more than 5 deg in the hand over the lift — from **1
of 8** to **4 of 8**, which is the same rate the gentler cruise below gets on its own and *not* better, while letting
the hand itself turn **12.1 deg** against that profile's **0.7**. Zero is therefore what ships: the number is decided
by measurement, and this one did not win.
"""


LIFT_SPEED: float = 0.005
"""Cruise speed of the lift's interpolated travel [m per control step] — 0.15 m/s at 30 Hz, against 0.36 for a traverse.

**The lift is not a traverse through free space, and this is the measurement that says so.** Everything the lift moves is
hanging from a friction contact, and what the object does in the first few millimetres decides whether the rest of the
carry is a grip or a wedge. Traced step by step on the cube, one arm of four:

    lift step   object's turn in the hand   object's height in the hand   palm clearance   span
        1              0.0 deg                    +0.00 mm                   +10.83 mm     60.78 mm
        4              2.0                        +0.82 (sinking)            +11.31        58.93
        6              3.8                        +0.49                      +10.18        60.52
        7              9.5                        -1.53 (rising)              +5.42        61.09
        8             13.7                        -3.50                       +1.61        62.28
       21             15.8                        -3.21                       -0.51        62.93

So the object **drops about a millimetre in the grip, creeps 3.8 deg, and then wedges in two steps**: it is driven 3.5 mm
*up* into the grip, its top corner closes the last of the palm clearance, and from there it is carried trapped between the
palm and the two pads rather than pinched — which is what a viewer reported, and which no jaw sensor can see. Those
height changes are **geometry, not slip**: the contact friction is 3.0, so a 5 N pinch has far more friction than this
2.12 N object can use, and what moves its centre is that it pivots on a lower pad contact as it turns. Slowing the cruise
and the ramp is what this constant does about it: over the same 8 layouts a clean carry rises from **1 of 8** to
**4-6 of 8** (four runs of this profile gave 4, 4, 4 and 6, against 1 and 1 for two runs of the shipped one — the rate
moved, the exact rate did not settle), and the palm's peak force falls from **1056.0 N** to **211.5-670.0 N**. It does
not fix it: the outcome is **bimodal**, not
marginal — each cycle either carries clean or wedges to 13-18 deg, so the *median* turn is unchanged at ~18 deg and must
not be read as "no effect". Two of the eight layouts fail under every variant tried, including this one, and every variant
that lengthens the lift lands on the same 4 of 8, which is what says the lift's *pacing* is not the binding constraint:
see :data:`LIFT_ACCEL` for the other arm of the sweep.
"""


LIFT_ACCEL: float = 0.0002
"""Acceleration limit of the lift's interpolated travel [m per step squared] — 0.18 m/s^2, against 1.35 for a traverse.

Chosen together with :data:`LIFT_SPEED`, from the same four-arm sweep over 8 pinned layouts each (`--lift-settle`,
`--lift-speed`/`--lift-accel`, both, and the shipped values), judged on the object's turn **in the hand frame** over the
lift:

    arm                              clean carry   median turn   palm peak    placed
    shipped (this file's defaults      1 of 8       17.8 deg     1056.0 N     8 of 8
    before this change, two runs)      1 of 8       21.5 deg      289.3 N     7 of 8
    settle 15 steps                    4 of 8       22.4 deg      559.6 N     8 of 8
    0.005 m/step, 0.0002 m/step^2      4 of 8       17.7 deg      211.5 N     8 of 8
    both                               4 of 8       18.0 deg      265.0 N     8 of 8
    4 mm press (`--closed-q 0.026`)    0 of 8       17.9 deg      751.6 N     8 of 8

Two things in that table are worth more than the win. **The deeper press is worse on every line** — it does not raise the
clean rate at all and it roughly quadruples the palm's peak force, because a firmer grip drives the object harder into
the palm — which is the recorded "closing harder is not the lever" reproduced as a rate rather than a single run. And
**the three lengthened variants tie exactly**, including two that differ in whether the tool moves at all before the
climb; a factor of two in the lift's duration buys nothing further, so what remains is not pacing. The trigger left
standing is the **one-sided first contact**: on the steps the wedge begins, one jaw reads **0.0 N** while the other reads
hundreds, and an object hanging from a single pad must be carried by a couple rather than by a squeeze.
"""


@dataclass(frozen=True, slots=True)
class LiftProfile:
    """How the lift phase moves: a settle at its entry position, then an interpolated climb.

    A value object rather than three loose arguments because the three are chosen together, a caller that overrides one
    almost always means to state all of them, and a profile is the unit a sweep varies.

    Attributes:
        settle_steps: Steps to hold station before climbing; see :data:`LIFT_SETTLE_STEPS`.
        speed: Cruise speed [m per control step]; see :data:`LIFT_SPEED`.
        accel: Acceleration limit [m per step squared]; see :data:`LIFT_ACCEL`.
    """

    settle_steps: int = LIFT_SETTLE_STEPS
    speed: float = LIFT_SPEED
    accel: float = LIFT_ACCEL

    def steps(self, distance: float) -> int:
        """Returns the number of control steps this profile's travel takes over ``distance``.

        The lift's own budget is *not* built from this any more — :meth:`_enter_phase` grows a phase's budget from the
        distance it actually measures, which is both more accurate and works for any phase — so this exists for the
        diagnostics and the tests that have to state what a profile costs.

        Args:
            distance: How far the phase has to move the tool [m].

        Returns:
            The profile's own length in steps, excluding the settle.
        """
        _, count = trapezoid_fraction(1, distance, self.speed, self.accel)
        return count


LIFT_PROFILE: LiftProfile = LiftProfile()
"""The profile the cycle runs its lift with, unless the task's config declares another.

Applied to the phase tuple by :func:`_with_lift` at import, so :data:`PHASES` **is** the shipped cycle and a close-budget
sweep does not have to be read as also moving the lift. Read through :func:`phases_for`, which is the seam a sweep
varies; the environment is consulted for overrides in
:meth:`control.scripted.PickPlaceScriptedController.lift_profile_for`.
"""


def _with_profile(
    phases: tuple[_Phase, ...], names: tuple[str, ...], profile: LiftProfile | None
) -> tuple[_Phase, ...]:
    """Returns ``phases`` with ``profile`` applied to the named phases, and no others.

    Idempotent, which is what lets :data:`PHASES` be the *resolved* tuple and :func:`phases_for` re-apply a profile to an
    already-resolved one without the two disagreeing.

    Args:
        phases: The phase tuple to modify.
        names: The phases the profile applies to.
        profile: The profile to apply, or ``None`` to return ``phases`` unchanged.

    Returns:
        The tuple, with the named phases carrying ``profile``.
    """
    if profile is None:
        return phases
    return tuple(
        replace(
            phase,
            settle_steps=profile.settle_steps,
            speed=profile.speed,
            accel=profile.accel,
        )
        if phase.name in names
        else phase
        for phase in phases
    )


def _with_lift(phases: tuple[_Phase, ...], profile: LiftProfile) -> tuple[_Phase, ...]:
    """Returns ``phases`` with the lift's motion profile applied; see :func:`_with_profile`.

    Args:
        phases: The phase tuple to modify.
        profile: The lift profile to apply.

    Returns:
        The tuple, with the lift phase carrying ``profile``.
    """
    return _with_profile(phases, LIFT_PHASES, profile)


CARRY_PHASES: tuple[str, ...] = ("move", "place")
"""Phases whose job is to transport an object that is already in the gripper [-].

The lift is deliberately not one of them: it has a profile of its own (:data:`LIFT_PROFILE`) because what it does is
*leave the table*, which is a different problem from carrying. These two are the traverse and the descent onto the goal.
"""


CARRY_PROFILE: LiftProfile | None = None
"""Profile the carry phases move with, or ``None`` for the cycle's own reference — which is what ships.

The measurement that makes this a knob rather than a decided value: the close hands the carry a symmetric grip at
**5.21 N per jaw with a 0.13 N imbalance**, and over the carry one jaw falls to **0.18-1.93 N** while the other climbs
to **9.7-25.2 N**, with the object riding more than a millimetre up the pads in **7 cycles of 8** and the worst of it
in the **move** phase in 6 of the 8. Clean over the lift alone is 6 of 8; clean over the whole carry is **0 of 8**.
So the gentler lift did not remove the wedge, it moved it: the lift is paced at 5 mm/step and 0.2 mm/step^2 and the
move at the cycle's own 12 and 1.5, i.e. 2.4x the speed and 7.5x the acceleration. This constant is the seam for
pacing the second half, and it ships ``None`` until an arm of that sweep says otherwise.
"""


LIFT_PHASES: tuple[str, ...] = ("lift",)
"""Phases the lift's own profile applies to; see :data:`CARRY_PHASES` for why the carry is separate."""


_CYCLE_PHASES: tuple[_Phase, ...] = (
    _Phase("approach", "cup_above", _Gripper.OPEN, tolerance=0.020, max_steps=90, until_aligned=True),
    # The descend's tolerance is the *press depth*, not a waypoint convenience: the pads start closing the moment this
    # phase ends, so whatever lateral error is left here becomes a one-sided first contact. Measured on the 60 mm cube,
    # which is the object with nothing to self-centre on: with the 8 mm this used to allow, the tool handed the close a
    # **5.1 mm** lateral error, the first pad shoved the cube **30 mm across the table** before the second one arrived,
    # and the close finished against 237/450 N with the cube already out of reach. See `test_the_...` in
    # ``tests/control/test_scripted_targets.py`` for the requirement as a number.
    _Phase("descend", "cup_grasp", _Gripper.OPEN, tolerance=0.002, max_steps=60),
    # The close re-aims every step: see `close_tracks_the_cup` below. It is the one phase where a millimetre of
    # lateral error decides between a grip and an ejection, so it must not work from a stale target. It does not stop
    # pressing once the grip is verified either — see `_gripper_channel`: a criterion that trims the ramp has become a
    # controller, and the endpoint is already bounded by the object's own interference. Its budget is a *ceiling*,
    # because the ramp needs time: see CLOSE_BUDGET for that arithmetic and for what running out of it costs.
    _Phase("close", "cup_grasp", _Gripper.CLOSE, hold_steps=CLOSE_BUDGET, live=True, until_grasped=True),
    # The lift carries the object, so its motion is its own profile and not the cycle's — see LIFT_SPEED. The budget
    # below is a **floor** that already covers the shipped profile: 55 steps of travel over LIFT_HEIGHT at
    # LIFT_SPEED/LIFT_ACCEL, plus LIFT_BUDGET_MARGIN and the four-step arrival allowance ``_enter_phase`` uses. It is
    # written as a number rather than as that arithmetic because the tuple is built above the geometry constants it
    # would need; ``_enter_phase`` regrows it at entry for any other profile, so a swept one cannot inherit a budget
    # that truncates it, and :attr:`total_steps` allows for that growth.
    _Phase("lift", "cup_lifted", _Gripper.HOLD, tolerance=0.015, max_steps=67),
    _Phase("move", "goal_lifted", _Gripper.HOLD, tolerance=0.020, max_steps=90),
    _Phase("place", "goal_grasp", _Gripper.HOLD, tolerance=0.008, max_steps=60),
    _Phase("release", "hold", _Gripper.OPEN, hold_steps=15),
    _Phase("retreat", "goal_above", _Gripper.OPEN, tolerance=0.020, max_steps=60),
)


_ORIENT_PHASE: _Phase = _Phase(
    "orient", "current", _Gripper.OPEN, tolerance=0.005, max_steps=120, until_aligned=True
)
"""The phase a **side** approach needs in front of the cycle, and a top-down one does not.

Aim before moving. A side approach is a ~90 degree wrist reconfiguration, and while the tool is *also* chasing a
position the angular half of the pose task loses: measured with the two combined, the hand turned at 0.025 rad per step
and was still 650 mrad (37 degrees) off when the approach budget ran out, so the descent began with the pads crosswise
to the cup and pushed it 35 mm into the table. With the tool holding station — the ``current`` target — the linear error
is ~0 and the angular rows have nothing to trade against.

It is *not* in the top-down cycle, and that is deliberate rather than an optimisation: a top-down grasp starts from the
grasp-ready pose with the hand already pointing the way it needs to, so the phase would be a no-op, and a no-op that
consumes a step and re-enters a phase is exactly the kind of change that moves a marginal configuration without
improving it.
"""


PHASES: tuple[_Phase, ...] = _with_lift(_CYCLE_PHASES, LIFT_PROFILE)
"""The top-down cycle, with the shipped lift profile already applied.

Resolved here rather than left to the controller so that this *is* the cycle the framework runs: a reader, a test or a tool
that compares a modified tuple against this one is comparing against what ships, not against a declaration that still
needs :func:`phases_for` called on it. The bare declaration is :data:`_CYCLE_PHASES`.
"""


SIDE_PHASES: tuple[_Phase, ...] = _with_lift((_ORIENT_PHASE, *_CYCLE_PHASES), LIFT_PROFILE)
"""The side-approach cycle: the same, with orientation first."""


APPROACH_PHASES: dict[str, tuple[_Phase, ...]] = {"top": PHASES, "side": SIDE_PHASES}
"""Phase sequence per approach; see :data:`GRASP_APPROACHES`."""


def phases_for(
    approach: str,
    close_budget: int | None = None,
    lift: LiftProfile | None = None,
    carry: LiftProfile | None = None,
) -> tuple[_Phase, ...]:
    """Returns the phase sequence for an approach, with the close's budget and the motion profiles set.

    The one seam through which the close's *pacing*, the lift's *motion* and the carry's *motion* are configurable, kept
    a function rather than a module global that a caller mutates because a phase tuple is what the controller reads every
    step and a global would make two controllers in one process unable to disagree. See :data:`CLOSE_BUDGET` for why the
    budget is a knob at all, :data:`LIFT_SPEED` for what the lift's profile is for, and :data:`CARRY_PROFILE` for the
    measurement that makes the carry a second one.

    Applying a profile is idempotent, so the shipped profile leaves the tuple indistinguishable from :data:`PHASES` and a
    close-budget sweep carries one change rather than two. A phase's *step budget* is not touched here at all: a
    lengthened profile needs a longer budget, and the two cannot be allowed to disagree, so
    :meth:`_enter_phase` grows the budget from the distance it actually measures — see :data:`LIFT_BUDGET_MARGIN`.

    Args:
        approach: ``"top"`` or ``"side"``; see :data:`GRASP_APPROACHES`.
        close_budget: Steps the close may take [-], or ``None`` to keep the tuple's own. Must be positive when given.
        lift: How the lift phase moves, or ``None`` for :data:`LIFT_PROFILE`.
        carry: How the carry phases move, or ``None`` for :data:`CARRY_PROFILE`.

    Returns:
        The phase tuple, with the close's ``hold_steps`` replaced and the lift's and carry's profiles applied. Where both
        profiles are the shipped ones the tuple is indistinguishable from :data:`PHASES`, so a close-budget sweep carries
        one change and not two.

    Raises:
        ValueError: If ``approach`` is not a known approach or ``close_budget`` is not positive.
    """
    if approach not in APPROACH_PHASES:
        raise ValueError(f"unknown approach {approach!r}; expected one of {tuple(APPROACH_PHASES)}")
    phases = _with_lift(APPROACH_PHASES[approach], LIFT_PROFILE if lift is None else lift)
    phases = _with_profile(phases, CARRY_PHASES, CARRY_PROFILE if carry is None else carry)
    if close_budget is None or int(close_budget) == CLOSE_BUDGET:
        return phases
    if int(close_budget) < 1:
        raise ValueError(f"close_budget must be positive, got {close_budget!r}")
    return tuple(
        replace(phase, hold_steps=int(close_budget)) if phase.name == "close" else phase for phase in phases
    )


"""The scripted cycle: approach, grasp, lift, traverse, place, release, retreat.

``close`` is marked ``live``, which is a deliberate departure from the other phases. Everywhere else the target is
frozen at phase entry, because a moving target plus a lagging position loop is what made the first attempt overshoot.
The close is the exception for a measured reason: the jaws are commanded a few millimetres *past* the cup's surface,
so the penetration each jaw reaches is set by how far the cup sits off the jaws' centre line. Measured with a stale
target, the cup was ~5 mm off centre against 8 mm of commanded compression, so one jaw penetrated ~9 mm before
contact stopped it and a rigid contact answered with a 350 N push-out impulse that ejected the cup. Re-aiming every
step drives that offset to zero, so both jaws load together and the net lateral force disappears.

**A live phase re-aims in the plane only — the height is frozen at phase entry.** This is not a detail; re-aiming in
``z`` as well makes the loop unstable in exactly the situation it is meant to fix. Measured: the pads settle onto the
cup during the descent and push it 6-9 mm down into the table; the live target then follows the sinking cup down, which
drives the pads further in, which sinks the cup further. With a light grip the cup loses 9 mm before the phase ends,
and with a 4 mm interference — where both jaws finally load — the same loop took it **42 mm** into the table and the
episode terminated. Freezing ``z`` breaks the loop: the centring job is a *lateral* one, and the tool should hold its
height rather than chase the object it is pressing on.
"""

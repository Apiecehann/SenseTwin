"""The gripper's side of the cycle: the close's two-rate ramp and the grip criterion.

``GRIPPER_*`` are the widths, forces and step counts the close is built from,
:func:`close_steps_needed` turns them into the ramp's own length, and
:func:`resolve_close_budget` turns that length into the close phase's budget.
:func:`grasp_force_for` derives the per-jaw force a grip must establish from
the object's own press and the finger's own stiffness. Pure safety checks and
their constants live in :mod:`scripted_grip_safety` and are re-exported here.
"""

from __future__ import annotations

import math

import torch

from sensetwin.envs.controllers.scripted_phases import CLOSE_BUDGET
from sensetwin.envs.controllers.scripted_grip_safety import (
    GRIP_FAILURE_CONTACT,
    GRIP_FAILURE_EFFORT,
    GRIP_FAILURE_INVALID,
    GRIP_FAILURE_NONE,
    GRIPPER_CONTACT_LIMIT_STEPS,
    GRIPPER_CONTACT_EXIT_FORCE,
    GRIPPER_CONTACT_FORCE,
    GRIPPER_GRASP_STEPS,
    contact_hysteresis_step,
    grip_safety_trip,
)


GRIPPER_APPROACH_STEP: float = 0.0005
"""Width the close gives up per control step while the jaws are clear of the cup [m] — 15 mm/s at 30 Hz.

The reference's ``default_step``. The 10 mm of free travel from the open width to the cup's surface takes 20 control
steps at this rate, which is a small part of the cycle; the point of the fast rate is that it is spent in *free space*,
where nothing can be damaged by arriving quickly.
"""


GRIPPER_PRESS_STEP: float = 0.00005
"""Width the close gives up per control step once a jaw reports contact [m] — 1.5 mm/s at 30 Hz.

The reference's ``contact_step``, and it exists for a reason this task measured: at the shipped contact stiffness
(9.9 kN/m on the hydroelastic pad-object pair, 3.6-4.3 kN/m on the point model) a 0.5 mm step changes the normal force
by ~5 N, so the fast rate cannot resolve a force. At 0.05 mm the force moves ~0.5 N per step, which is what makes
stopping *on a force* possible rather than nominal.
"""


GRIPPER_CRAWL_MARGIN: float = 0.001
"""How far before the object's surface the close drops to :data:`GRIPPER_PRESS_STEP` [m].

The two-rate ramp needs a gate, and **the gate has to be distance, not force.** Gating it on the force is what the close
did, and it fails on exactly the argument that justifies :data:`GRIPPER_PRESS_STEP` in the first place: at this contact's
stiffness one 0.5 mm step of the fast rate is tens of newtons, so by the time a jaw reports the
:data:`GRIPPER_CONTACT_FORCE` that is supposed to trigger the slow rate, the close has already crossed its own
:data:`GRIPPER_GRASP_FORCE` criterion. Measured on the 60 mm cube, whose solid faces give the interference nowhere to
go: the pads loaded to **233 N and 173 N** — 15x the criterion — and the unbalanced part of that, on a 0.216 kg object
that friction cannot anchor, spun it to **1328 deg/s** and threw it off the table. The reported symptom was that the
cube "rolls for no reason"; the per-step trace put the first rotation on the step the jaws touched it and none at all
in the 117 steps before.

Where the crawl starts is not a choice: the object's outer surface is exactly the object's own press
(:attr:`~tasks.move_cup.cfg.MoveCupCfg.grasp_press`) ahead of the closed endpoint the jaws are commanded to, because
that is what the press *means* — ``closed = radius - press``. So the crawl begins one press plus this margin before the
endpoint. The margin only has to cover the coarse rate's own resolution, and 1 mm is two of its steps.
"""


GRIPPER_GRASP_FRACTION: float = 0.5
"""Fraction of its own commanded interference a jaw must carry before the close calls the grip established [-].

The close commands each pad **through** the object's nominal surface by the object's own press
(``closed = radius - press``, :attr:`~tasks.move_cup.cfg.MoveCupCfg.grasp_press`). A pad the object *stops* therefore
ends up behind its own command by at least that press, and a pad in free space ends up *ahead* of it — where the
finger's spring pulls the other way and the force is negative. So the press is the scale that answers "did the object
stop this jaw", which is what a grip criterion is asking, and the finger's stiffness turns it into newtons. See
:func:`grasp_force_for`.

Half of it, rather than all of it, because the realised deflection is not exactly the press: the pads come to rest on
the object's support width *at the contact height*, which equals the nominal radius only if the object is exactly square
in the jaws, and the contact's own penetration takes some of the deflection back. Measured on the cube — 60 mm of face
against an 84.9 mm diagonal, so it is never quite square — the realised per-jaw force at the end of the close is
**4.8-8.3 N** against a derived threshold of **2.0 N**. The margin is real but not large, and the threshold sits below
it deliberately: a test the grip always passes is not a test, and neither is one it cannot pass.
"""


GRIPPER_GRASP_FORCE: float = 4.0
"""Force each jaw must carry before the close calls the grip established [N] — the fallback when the press cannot say.

**It was 15 N, and 15 N was reachable by nothing.** A finger is a spring: the actuator holds a stiffness (2000 N/m on
this robot) and drives a *position*, so what a jaw can carry is how far it is held behind that position times the
stiffness. 15 N is therefore **7.5 mm** of deflection against the cube's **2 mm** of interference — the criterion asked
for nearly four times what the object's own geometry allows, so it could never fire, and "the criterion has not fired
once in 0 of 8 cycles" is arithmetic rather than a measurement problem.

This value is that same fraction applied to this scene's own numbers (``0.5 x 2000 N/m x 2 mm``).
:func:`grasp_force_for` derives it at setup wherever the environment publishes both the press and the finger's
stiffness, which the real one does, so the constant is only what a controller that has never seen an environment answers
with — and what :meth:`_close_step`-style unit tests read, since a fake environment has no fingers to measure.
"""


GRIPPER_FORCE_GAIN: float = 2.0e-6
"""Width change per newton of force error, for the force regulator that was measured as *not* safely usable [m/N].

Kept as the measured starting point rather than deleted, because the number is the useful part of the experiment: it
corrects ~19 N of error per control step at this contact's ~94 N per 0.1 mm, which is what made it converge at one
grasp height and destabilise at another.
"""


GRIPPER_BACKOFF_STEP: float = 0.0005
"""Largest width change per control step that a force regulator would be allowed [m].

The correction has to move *outward* faster than the press rate, or an overshoot of hundreds of newtons takes hundreds
of steps to relieve. Unused by the controller: a proportional force regulator on this contact was rejected on measurement,
because one gain helps at one grasp geometry and destabilises at another.
"""


PAD_GRASP_PRESS: float = 5.0e-5
"""Depth each jaw's gel pad must read before the close calls the grip established [m] — 0.05 mm.

**The instrument changes with what the jaw touches, and that is the whole of this constant.** A bare finger's criterion
is a *force* (:data:`GRIPPER_GRASP_FRACTION` over the finger's own spring) because a bare finger is what the object
stops. A finger carrying a pad is not: the pad is what touches, the object never reaches the finger, and the finger's
spring then carries the close's *ramp* rather than the object — measured on this scene with both pads pressing a 60 mm
cube to **1.92-1.94 mm** each, the fingers read **0.0016 N** at the deepest press, which is the servo lag of a
0.05 mm-per-step ramp and **three orders below** the 2 N the bare-finger criterion derives. So a pad needs a *depth*, and the pad is what can report
one (:func:`sensetwin.sensors.tactile.pad_press`).

The scale is the pad's own floor rather than a fraction of the press, and the measurement is why: the press a pad reads
is the *contact area's* business and not the commanded interference's. The same 2 mm command gives **1.92-1.94 mm** under a
60 mm cube — wider than the 40 mm pad, so the whole face is loaded — and **0.09-0.52 mm** under the 25 mm bar, whose
footprint is a quarter of the pad's face and whose gel therefore bulges around it instead of being driven in. A
fraction of the command would be unreachable for the bar, which is the failure :data:`GRIPPER_GRASP_FORCE`'s own
docstring is about ("a threshold above the plant's own ceiling is a criterion that cannot be satisfied"). What is *not*
object-dependent is the other end: a pad in free space reads **0.0000 mm**, and reads it while the arm moves at its
fastest. So the criterion is "this pad has met something", it is set an order of magnitude above the floor, and the
grip's *force* is left where the criterion that trims the press would have taken it: with the ramp, which runs to the
endpoint the object's own interference defines.
"""


def _validate_grasp_press(press: float) -> None:
    if not math.isfinite(press) or press < 0.0:
        raise ValueError(
            f"press must be finite and non-negative, got {press!r}"
        )


def _validate_grasp_fraction(fraction: float) -> None:
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")


def _validated_grasp_stiffness(
    stiffness: float | torch.Tensor,
) -> torch.Tensor:
    gains = torch.as_tensor(stiffness)
    if not bool(torch.isfinite(gains).all()) or bool((gains <= 0.0).any()):
        raise ValueError(
            f"finger stiffness must be positive, got {stiffness!r}"
        )
    return gains


def grasp_force_for(
    press: float,
    stiffness: float | torch.Tensor,
    *,
    fraction: float = GRIPPER_GRASP_FRACTION,
) -> float | torch.Tensor:
    """Returns the per-jaw force the close must establish for one object and one gripper [N].

    A finger is a spring driving a position, so the criterion has to be stated as a *force the geometry can deliver*:
    commanding each pad ``press`` past the object's nominal surface and letting the object stop it is what puts the load
    on, and no command can put more than ``stiffness x press`` there. This is that product, scaled by
    :data:`GRIPPER_GRASP_FRACTION`.

    Deriving it rather than writing it down is what the 15 N it replaces got wrong: at this robot's 2000 N/m finger and
    this object's 2 mm press the reachable ceiling is 4 N, and a threshold above the ceiling is a criterion that cannot
    be satisfied — which is indistinguishable, from the outside, from one that is never evaluated.

    Args:
        press: Interference past the object's nominal surface the close's endpoint commands [m].
        stiffness: The finger's position gain [N/m], scalar or per-jaw tensor.
            Must be positive.
        fraction: How much of the achievable force a jaw must carry [-]. Must be in ``(0, 1]``.

    Returns:
        The per-jaw force threshold [N], never negative; a tensor preserves
        per-jaw values.

    Raises:
        ValueError: If press, stiffness, or fraction is invalid.
    """
    _validate_grasp_press(press)
    gains = _validated_grasp_stiffness(stiffness)
    _validate_grasp_fraction(fraction)
    force = (fraction * gains * press).clamp_min(0.0)
    return float(force) if force.ndim == 0 else force


def close_steps_needed(
    open_width: float,
    closed_width: float,
    press: float,
    *,
    approach_step: float = GRIPPER_APPROACH_STEP,
    press_step: float = GRIPPER_PRESS_STEP,
    margin: float = GRIPPER_CRAWL_MARGIN,
) -> int:
    """Returns the control steps the close's **own ramp** needs to reach its endpoint [-].

    The close is a two-rate ramp, so its length is fixed arithmetic rather than a tuned number: the distance from the
    open width down to the crawl gate at :data:`GRIPPER_APPROACH_STEP`, then the gate width at
    :data:`GRIPPER_PRESS_STEP`. The gate opens ``press + margin`` above the closed endpoint, and ``press`` is the
    object's own interference, so the answer is a property of *the object* — which is why it is computed rather than
    written down.

    This is not the budget; it is the length the budget has to cover. A budget below it does not shorten the ramp, it
    truncates it: the close ends on its budget with the commanded width still above the endpoint, and the object is
    held by whatever force that shortfall happens to produce. Measured on the cube before this existed — the ramp needs
    **78** steps and the phase had **60** — the ramp stopped **0.90 mm** above the endpoint (``cmd 28.90 mm`` against
    ``28.00``), the press was 0.09-1.00 mm of the commanded 2.00 mm, and the close's 15 N criterion fired in **0 of 16**
    cycles.

    Args:
        open_width: The gripper's open endpoint [m, per jaw].
        closed_width: The gripper's closed endpoint [m, per jaw].
        press: Interference past the object's surface the endpoint commands [m].
        approach_step: Width given up per step while the jaws are clear [m]. Must be positive.
        press_step: Width given up per step once crawling [m]. Must be positive.
        margin: How far before the object's surface the crawl starts [m].

    Returns:
        The number of control steps the ramp needs, at least ``1``.

    Raises:
        ValueError: If either rate is not positive.
    """
    if approach_step <= 0.0 or press_step <= 0.0:
        raise ValueError(f"rates must be positive, got {approach_step!r} and {press_step!r}")
    gate = closed_width + press + margin
    free = max(0.0, open_width - gate)
    crawl = max(0.0, gate - closed_width)
    return max(1, math.ceil(free / approach_step - 1e-9) + math.ceil(crawl / press_step - 1e-9))


def resolve_close_budget(
    open_width: float, closed_width: float, press: float, *, floor: int = CLOSE_BUDGET
) -> int:
    """Returns the close's step budget for one object: the ramp's own length, never below ``floor`` [-].

    The budget is what the ramp has to fit inside, and nothing else now: the close runs its two rates to the endpoint
    the object's own interference defines, and :data:`GRIPPER_GRASP_FRACTION`'s criterion is read *at* that endpoint
    rather than used to cut the ramp short. The floor is a floor for an object whose ramp is shorter than one cycle's
    worth of settling, not a target.

    Args:
        open_width: The gripper's open endpoint [m, per jaw].
        closed_width: The gripper's closed endpoint [m, per jaw].
        press: Interference past the object's surface the endpoint commands [m].
        floor: Minimum budget regardless of the arithmetic [-].

    Returns:
        The budget in control steps.
    """
    return max(int(floor), close_steps_needed(open_width, closed_width, press))

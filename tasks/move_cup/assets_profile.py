"""The reference cup's measured profile, and the bounds it puts on the grip.

Every number here was read off the collision mesh or the built model rather than ported from the reference source, and
the three ``reference_cup_*_at`` helpers are the profile the task's grip is derived from. It is separate from
:mod:`tasks.move_cup.assets` because it is the part of the family that describes a prop, and it reads nothing else.
"""

from __future__ import annotations


REFERENCE_CUP_HEIGHT: float = 0.0925
"""Height of the reference cup, measured from its own USD layer [m] — not ported from the reference source.

See :data:`REFERENCE_CUP_MATERIAL_VOLUME` for how these were measured and ``tools/diag_cup.py`` for the verifier.
"""

REFERENCE_CUP_BASE_RADIUS: float = 0.02325
"""Outer radius of the reference cup at its base [m]."""

REFERENCE_CUP_RIM_RADIUS: float = 0.034
"""Outer radius of the reference cup at its rim [m], i.e. the widest point the jaws have to open around."""

REFERENCE_CUP_TAPER_END_RADIUS: float = 0.0318
"""Outer radius where the reference cup's cone meets its lip [m]. There is a step of ~2 mm to the rim above it."""

REFERENCE_CUP_LIP_Z: float = 0.0815
"""Height above the base at which the reference cup's taper ends [m].

Above it the outer wall is a straight cylinder of :data:`REFERENCE_CUP_RIM_RADIUS` — the cup's lip. So the outer
profile is a cone from ``(0, 0.02325)`` to ``(0.0815, 0.0318)`` and then a cylinder at ``0.034`` to the rim, and the
**cone widens upward**, which is the property that matters for grasping: the contact normal on a cone that widens
upward has an upward component, so closing jaws drive the object toward their centre line and *up* into the crotch
between the pads, where a flat pad on a vertical wall can only push it sideways.
"""

REFERENCE_CUP_SIDE_GRASP_HEIGHT: float = 0.045
"""Height above the reference cup's base at which a **side** approach closes its pads [m].

On the cone — above the 2.5 mm base ring and below the lip that starts at 81.5 mm. It is a property of the object and
the gripper *together* rather than a free parameter: a side grasp's pads extend *along* the approach axis instead of
hanging below the finger origins, so the height they close at is the tool's height, and two constraints bound it.

* **Above ~35 mm**, because the palm's lowest collision vertex is **32 mm below the tool point**: at 30 mm the palm's
  underside is inside the table and its contact sensor reads **613 N** — the table, not the cup.
* **Below ~70 mm**, because the pads are 21 mm tall and so span ``h - 11`` to ``h + 10`` mm. At 70 mm the pad's top edge
  is 1.5 mm under the lip's **downward-facing** underside at 81.5 mm, and a cup that is pressed or slipped even slightly
  brings the two together: the lip converts the closing force into a *downward* push, and the measured result is the cup
  **29 mm into the table between the close and the lift**. At 45 mm the pad's top is 26 mm clear of it.

Measured over 8 cycles each, deterministic layout, side approach, with everything else at its shipped value
(``tools/diag_grasp.py --approach side --side-height ...``)::

    height   abandoned   median lift   median carry   palm contact
    25 mm      0/8          0.0 mm        0.0 mm        0/8        (the pads miss the cup)
    30 mm      0/8        137.4 mm      236.3 mm        6/8        (the palm is in the table)
    45 mm      0/8         94.4 mm      320.1 mm        1/8
    55 mm      7/8          -             -             -          (a singular solve abandons the cycle)
    70 mm      0/8         64.8 mm       98.6 mm        2/8        (the pads catch the lip)

**Every row above was measured through a defective lift** (the lifted waypoint was built from the object rather than
from the grasp point, which ploughed the cup 40 mm sideways) **and they do not transfer.** Re-taken at 45 mm
the shipped pair reads **median carry 230.5 / 228.0 / 134.0 mm and median lift 127.7 / 145.3 / 122.7 mm** over three
lone runs, and 70 mm re-reads as **52.0 / 79.7 / 61.6 mm of carry with palm contact in 20 of 24 cycles** —
the same conclusion, a worse palm channel, and no evidence for the lip acting as a shelf. 45 mm remains the shipped
height on the re-measurement, not on the table.

Its consequence is the grip: the width a side grasp commands is the radius here less
:func:`tasks.move_cup.cfg.cup_grasp_interference` — **27.19 mm** at this height, against 30.59 mm of radius if it is read
at the lip instead. That distinction is the one thing that must not be got wrong at this height, because it *is* the
grip, and it is derived rather than written down for that reason (see :func:`tasks.move_cup.cfg.cup_grasp_width`).
"""

REFERENCE_CUP_LIP_INNER_RADIUS: float = 0.03020
"""Inner radius of the reference cup at its rim [m] — **measured**, and the number the grip has to respect.

Read from the collision mesh's authored rings: the cup's inner surface is a single frustum
from 21.65 mm at the floor (2.5 mm up) to **30.20 mm** at the 92.5 mm rim, and its outer surface is the cone-and-lip
profile of :func:`reference_cup_radius_at`. So the wall is **3.80 mm thick at the rim**, 2.53 mm at the 70 mm a side
grasp closes at, and only 1.86 mm near the floor.

**Why this constant exists: the grip was bigger than the wall.** The commanded pad face was
``REFERENCE_CUP_RIM_RADIUS - GRASP_INTERFERENCE`` = 34.00 - 4.00 = **30.00 mm**, which is *inside* this radius — so
each pad passed through the 3.8 mm wall by 0.2 mm and its leading edge ended up in the cup's cavity. A pad in that
state pushes on the *inner* surface, i.e. outward, opposite to the squeeze it is supposed to apply, and which pad
breaks through is decided by the cup's ~0.5-1 mm centring error. Measured consequence: the close ended symmetric (both
jaws 9-19 N) and then, as the arm lifted, the loading went **one-sided** — one jaw 24-110 N, the other 0.0-0.8 N — the
cup pivoted on the surviving contact and slipped out. Reported from the video as *the claw stuck into the cup, but the
cup still slipped*. See :data:`GRASP_WALL_MARGIN`.
"""

REFERENCE_CUP_FLOOR_INNER_RADIUS: float = 0.02165
"""Inner radius of the reference cup's floor where it meets the inner wall [m] — measured, same mesh rings."""

REFERENCE_CUP_FLOOR_INNER_Z: float = 0.0025
"""Height of the cup's inner floor above the origin [m] — measured. The inner wall starts here, not at the base."""

GRASP_WALL_MARGIN: float = 0.0015
"""Clearance the pad face must keep from the object's **inner** surface [m].

The press is bounded by the wall it presses on: :func:`tasks.move_cup.cfg.cup_grasp_interference` takes the smaller of
:data:`GRASP_INTERFERENCE` and ``wall thickness - this``. 1.5 mm is chosen against the thing that decides which pad
breaks through — the cup's centring error between the pads, measured at 0.5-1 mm — so a cup that arrives off-centre
still cannot put a pad through the wall. It is well inside the measured force window: the contact law gives ~15 N at
1.3 mm of interference, so a 2.3 mm press at the rim is a firm grip, not a marginal one.
"""

REFERENCE_CUP_MATERIAL_VOLUME: float = 4.3703e-5
"""Volume of material in the reference cup's shell [m^3] — **measured**, and the number the solver actually weighs.

Read from the mesh by the divergence theorem, and cross-checked analytically against the measured profile: a closed
body of revolution whose outer envelope is 235.5 cm^3 and whose cavity is 191.8 cm^3 encloses 43.7 cm^3 of material.
Newton agrees exactly — binding the reference cup at :data:`CUP_DENSITY` produces a body of **0.0437 kg**, so the mass
comes from the *mesh* volume rather than from the 235.5 cm^3 convex hull.

This is the first measurement in this project that contradicts a number the task was built on. The proxy cylinder is
254.5 cm^3 of solid at the same density — 0.2545 kg, **5.8x the reference cup's mass** — and every force argument in
:mod:`control.scripted` ("two jaws at 15 N give 90 N of friction against a 2.5 N cup") is stated against that figure.
The reference cup weighs **0.43 N**.
"""

GRASP_INTERFERENCE: float = 0.004
"""Commanded penetration of each jaw past the object's surface at the grasp [m].

A parallel-jaw gripper commanded to its *mechanical* closed position drives the jaws straight through the object. For
this task that is 30 mm of interference per side, and the cup is extruded out from between the plates — measured,
along the one axis plates cannot block. Stopping the jaws a few millimetres into the object instead bounds the grip
force, which is the only way a position-controlled gripper holds anything.

**The force this produces is not the one originally claimed here, and the difference is the current blocker.** The
first version of this docstring derived the force from the finger servo: 2000 N/m over 4 mm is 8 N per jaw. Measured,
4 mm of interference produced **376 N** — about 94 kN/m, because the contact constraint is roughly **47× stiffer than
the finger servo**, so the servo's stiffness does not set the force at all. The consequence is that there is no
interference that both reaches past the cup's 1 mm-scale centring error and keeps the normal force near the cup's
2.5 N weight: the jaws are effectively a vice, and the stored energy ejects the cup rather than holding it. The
reference avoids this with a cup that is **hollow with a 1.6 mm wall** (it absorbs the interference) and a close that
is **paced at 0.5 mm per step** with a stop criterion; this task's solid cylinder and single-step close have neither
(see ``docs/04-hardware``).
"""

REFERENCE_CUP_COM_HEIGHT: float = 0.05062
"""Height of the reference cup's centre of mass above its own (base) origin [m] — **measured** from the built model.

Read off `Model.body_com` for the spawned body, not derived from the profile: the cup is a hollow
shell whose wall thickens upward, so its mass is not where its volume's centroid is. This is the number that decides
whether a side grasp closes on the object's middle or hangs it from above its own mass — see
:func:`cup_side_grasp_height`.
"""


def reference_cup_radius_at(height: float) -> float:
    """Returns the reference cup's outer radius at a height above its base [m].

    The profile is a cone from :data:`REFERENCE_CUP_BASE_RADIUS` up to :data:`REFERENCE_CUP_TAPER_END_RADIUS` at
    :data:`REFERENCE_CUP_LIP_Z`, and a straight cylinder of :data:`REFERENCE_CUP_RIM_RADIUS` above it — there is a step
    of about 2 mm where the lip begins, not a smooth blend.

    This is the number that decides whether a grasp is even possible: it is one jaw's half-opening, so
    ``GRIPPER_OPEN_Q - radius`` is the clearance per side, and ``radius - grip_width`` is the commanded interference.

    Args:
        height: Height above the cup's base [m].

    Returns:
        Outer radius at that height [m].
    """
    if height >= REFERENCE_CUP_LIP_Z:
        return REFERENCE_CUP_RIM_RADIUS
    fraction = max(0.0, height) / REFERENCE_CUP_LIP_Z
    return REFERENCE_CUP_BASE_RADIUS + fraction * (REFERENCE_CUP_TAPER_END_RADIUS - REFERENCE_CUP_BASE_RADIUS)


def reference_cup_inner_radius_at(height: float) -> float:
    """Returns the reference cup's **inner** radius at a height above its base [m].

    The inner surface is one straight frustum from :data:`REFERENCE_CUP_FLOOR_INNER_RADIUS` at
    :data:`REFERENCE_CUP_FLOOR_INNER_Z` to :data:`REFERENCE_CUP_LIP_INNER_RADIUS` at the rim — measured from the mesh's
    authored rings, and *not* a constant offset from the outer wall: the wall thickens upward, from 1.86 mm near the
    floor to 3.80 mm at the rim.

    Args:
        height: Height above the cup's base [m].

    Returns:
        Inner radius at that height [m].
    """
    span = REFERENCE_CUP_HEIGHT - REFERENCE_CUP_FLOOR_INNER_Z
    fraction = (max(height, REFERENCE_CUP_FLOOR_INNER_Z) - REFERENCE_CUP_FLOOR_INNER_Z) / span
    fraction = min(1.0, max(0.0, fraction))
    return REFERENCE_CUP_FLOOR_INNER_RADIUS + fraction * (
        REFERENCE_CUP_LIP_INNER_RADIUS - REFERENCE_CUP_FLOOR_INNER_RADIUS
    )


def reference_cup_wall_thickness_at(height: float) -> float:
    """Returns how much material the reference cup's wall has at a height above its base [m].

    This is the ceiling on the grip: a pad driven further past the outer surface than the wall is thick does not press
    the cup, it passes through it and pushes on the *inner* surface from inside. See
    :data:`REFERENCE_CUP_LIP_INNER_RADIUS`.

    Args:
        height: Height above the cup's base [m].

    Returns:
        ``outer - inner`` radius at that height [m].
    """
    return reference_cup_radius_at(height) - reference_cup_inner_radius_at(height)

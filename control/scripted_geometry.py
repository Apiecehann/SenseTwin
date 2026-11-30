"""The geometry of bringing this hand to an object: approach axes, heights and closing axes.

Which way the hand points for a top-down and for a side approach, the height a side grasp closes at,
and which world components a live phase may chase. The closing axis is the third of those:
:func:`object_closing_axis` picks the object's own axis the pads should land parallel to, over the
spin the pose task leaves free. ``SIDE_TOOL_REACH``, whose readers live with the targets, is in
:mod:`control.scripted_targets`.
"""

from __future__ import annotations

import torch


MAX_JOINT_DEVIATION: float = 2.5
"""Largest deviation from the grasp-ready pose any joint target may take [rad]; a runaway integrator clamp.

Deliberately loose. It was ``1.1``, which turned out to be *tighter than the task's own workspace*: reaching down to a
cup 0.60 m ahead pins ``panda_joint2`` at ``default + 1.1 = +0.531`` and stalls the tool **67.6 mm above the cup**,
while the joint's own limit is ``+1.7628``. Measured with the clamp at ``2.0`` (needing ``+1.22``) the same target is
reached to **2.0 mm**, and ``2.5`` changes nothing. The clamp's job is to stop a runaway command, not to shape the
reachable set — the joint limits already do that, and the per-step tool clamp bounds the step.
"""


TOP_DOWN_APPROACH_AXIS: tuple[float, float, float] = (0.0, 0.0, -1.0)
"""World direction the hand's approach axis must point for a top-down grasp: straight down.

The hand's local ``z`` runs from the wrist towards the fingertips, so this is what makes the fingers hang vertically
and the pads sit directly below the finger *link origins* the tool point is built from.

Only this **axis** is constrained, not the full orientation — see
:func:`hardware.kinematics.axis_alignment_error` for why pinning the spin about it is not just unnecessary but
actively harmful (the jaws are symmetric, and a pinned spin puts the target up to 180° away from an equally valid
pose, where the orientation error vanishes and the controller loses authority).
"""


GRASP_APPROACHES: tuple[str, ...] = ("top", "side")
"""The two ways this gripper can be brought to a cup.

``top`` descends onto it; ``side`` comes in horizontally. They are not a matter of taste — the top-down one is measured
to be geometrically impossible for this hand and this cup, and the side one is what makes the palm stop being the
obstruction.
"""


SIDE_APPROACH_AXIS: tuple[float, float, float] = (0.0, -1.0, 0.0)
"""World direction the hand's approach axis points for a side grasp: towards ``-y``.

Chosen by measurement over all four horizontal directions, and by two independent arguments that happen to agree.

**Path clearance.** The three cups are laid out along ``x`` at 0.36, 0.48 and 0.60 m. A side approach has to stand off
about 130 mm to give the hand room for its final slide, so along ``+-x`` that standoff puts the hand squarely on a
*neighbouring* cup: measured, a jaw reported **44.9 N at 105 mm from the target's axis**, before the hand was anywhere
near the object it was aiming at. Along ``+-y`` the table is empty.

**Aim.** Running the same aim phase on each direction: ``+-y`` reaches **1.9 and 0.0 mrad**, where ``+x`` reaches
28.5 mrad. Both are inside the 150 mrad that counts as aimed, but the margin is not close.

Between the two ``y`` signs, ``-y`` is the one that keeps the palm out of the way — measured, **palm contact 0 of 6**
with the spin free, against 2 of 6 for ``+y``.
"""


SIDE_GRASP_HEIGHT: float = 0.045
"""Fallback height above the cup's origin at which a side grasp's pads should close [m].

A fallback only: the authoritative value is :attr:`tasks.move_cup.cfg.MoveCupCfg.side_grasp_height`, because the grip
width is derived from the radius at this height and the two must not be able to disagree. Kept here so this module still
answers for an environment that declares nothing, and set to the same value the task ships — see
:data:`tasks.move_cup.assets.REFERENCE_CUP_SIDE_GRASP_HEIGHT` for why 45 mm and not the 70 mm this used to be.

The height is on the cone — above the 2.5 mm base ring, below the straight lip that starts at 81.5 mm, and low enough
that the pads' 21 mm of height stay clear of the lip's downward-facing underside. A horizontal close on a cone still
self-centres, for the same reason the top-down one does: the pad face is a vertical plane at a fixed distance from the
cup's axis, it meets a surface of revolution where the radius equals that distance, and the cone's normal there points
outward **and up**. What the side approach changes is not the contact law, it is that the palm no longer has to be
pushed into the cup to put the pads on the taper.
"""


SIDE_APPROACH_RETREAT: float = 0.10
"""How far further back along the approach axis the pre-grasp waypoint sits [m].

No taller or shorter than a top-down ``APPROACH_HEIGHT``: what matters is that the hand is clear of the cup before the
final advance, so the advance is a straight line into the grasp rather than a curve that sweeps through the object.
"""


APPROACH_FROZEN_AXES: dict[str, tuple[int, ...]] = {"top": (2,), "side": (1, 2)}
"""World components a *live* phase freezes, per approach [-].

A live phase re-aims at the object every step, and the rule for *which* components it may chase is the one thing here
that must not be got wrong: **freeze every axis along which contact can push the object away from the target**, because
chasing such an axis is positive feedback — the pads press the object away, the target follows, and the pads press
harder. Measured on the top-down grasp, that loop drove the cup 42 mm into the table.

For a **top-down** grasp that is ``z`` alone: the pads are two vertical plates closing horizontally, so contact pushes
the cup sideways, where chasing is *centring* and therefore negative feedback, and along the height, where it is not.

For a **side** grasp it is two axes, and leaving either one live is a runaway:

* ``y``, the approach axis. This is the axis the rule names, and this constant used to freeze ``x`` instead — the
  *closing* axis — so the side cycle chased the one axis the rule forbids and could not centre on the one it needs. A
  pad closing along ``x`` pushes the cup *towards* the jaws' centre line, so ``x`` is the centring axis for this
  approach, exactly as it is for a top-down grasp, and it is now the only component a side close re-aims.
* ``z``, the vertical. Not obvious from the approach geometry, and it is the one the *cup* decides: the reference cup
  is a cone that **widens upward**, so a horizontal squeeze has an upward normal component. Closing the pads therefore
  lifts the cup, and a target that follows it up ratchets it; but the reaction on the pads is the opposite and drives
  the *hand* down, so what the loop actually produces is the pads dragging the cup downwards — measured, **14 mm into
  the table between the close and the lift**, which is what a viewer saw and reported as the cup being spawned in the
  ground. Freezing the height leaves the pads closing on a fixed plane while the cup rises past them.
"""


JAW_AXIS_LOCAL: int = 1
"""Which of the hand's local axes the two finger origins are separated along, i.e. the jaws' **closing** axis [-].

Measured rather than assumed: transforming the world separation of the two finger origins into the hand's own frame
gives ``(0, -1, 0)`` consistently, so the closing axis is the hand's local ``y``. It matters because the closing axis
is *perpendicular* to the approach, which the pose task constrains, and its **spin about the approach is otherwise
free** — see :data:`SIDE_CLOSING_AXIS` for what that freedom costs a side grasp.
"""


SIDE_CLOSING_AXIS: tuple[float, float, float] = (1.0, 0.0, 0.0)
"""World direction the jaws' closing axis must take for a side approach: horizontal, along ``x``.

**The spin about the approach axis is not a free parameter, and leaving it free is why a side grasp loaded one jaw.**
The pose task constrains the approach axis and nothing else, so the hand arrives pointing the right way at any roll.
For a top-down grasp that is harmless — every roll keeps the jaws horizontal. For a side approach it is not: measured,
the jaws arrived closing along ``(+0.73, 0.01, -0.68)``, a *diagonal* in the ``x-z`` plane, so one pad sat above the
other and one of them met the cup's cone where the other could not — one-sided loading, ``|F| = [118.3, 0.0]``.

With the closing axis pinned horizontal the pads straddle the cup side by side, which is what a parallel-jaw grasp on a
vertical object requires. The two constraints are orthogonal (approach along ``y``, closing along ``x``), so their
rotation vectors add.
"""


CLOSING_AXIS_FREE: str = "free"
"""The jaws' closing axis is left where the approach puts it [-]: a free spin about the approach axis.

The shipped behaviour for a **top-down** grasp, and the reason it is the default there: the jaw is symmetric, so every
roll about a vertical approach leaves the jaws horizontal and grasps a surface of revolution exactly as well. What it
does *not* leave alone is a flat face — see :data:`CLOSING_AXIS_OBJECT`.
"""


CLOSING_AXIS_OBJECT: str = "object"
"""The jaws' closing axis is aimed at the **object's own** axis nearest it [-], so the pads land parallel to a face.

**The measurement this exists for.** A top-down grasp of the 60 mm cube arrives with its closing axis **65-77 mrad** (3.7
to 4.4 deg) off the cube's face normal — the free spin, carried from the grasp-ready pose — which over the pad's own
40 mm face makes the gap to that face vary by **2.6-3.1 mm** against a 2 mm commanded press. The pads therefore meet the
cube on one edge and pinch it there: the press is a *wedge* whose deepest point is a single corner of the panel and which
runs to zero across the face. Aimed at the object's face instead the same measurement reads **0.8-1.2 mrad**, which is
the IK's own tracking residual; `tests/integration/test_tactile_pad.py` measures both ends.

Only the **object's own** axes (:data:`OBJECT_CLOSING_AXES`) are candidates, and the one whose projection perpendicular
to the approach is nearest the axis the jaws already have is taken: that is the face the pads are about to meet — for a
box because its axes *are* its face normals, and for a surface of revolution because every radial axis is equally good.
The choice is made **once per cycle**, from the pose the cycle starts at: the object does not move before the close, and
re-choosing while the pads are pressing would command a twist during the press.
"""


CLOSING_AXIS_SOURCES: tuple[str, ...] = (CLOSING_AXIS_FREE, CLOSING_AXIS_OBJECT)
"""Every value :attr:`~tasks.cfg.ManipulationTaskCfg.grasp_closing_axis` may resolve to [-].

``"auto"`` is not one of them: it is the *task's* way of saying "derive this from what is in the jaws", and it is resolved
where the pads are known rather than here — the same split :func:`tasks.move_cup.cfg.pad_standoff` makes for the grip
width.
"""


OBJECT_CLOSING_AXES: tuple[int, ...] = (0, 1)
"""Which of the object's own axes may become the closing axis [-]: its ``x`` and its ``y``.

Never its ``z``, because for a top-down grasp that axis *is* the approach, and a closing axis along the approach stacks
the jaws one above the other — the failure :data:`SIDE_CLOSING_AXIS` documents, where one pad met the object and the
other could not reach it.
"""


MIN_AXIS_PROJECTION: float = 0.1
"""How much of an object's axis must survive the projection before it can be aimed at [-].

A fraction of the axis itself: an axis within about 6 degrees of the approach has no direction left to aim at, and a
direction extrapolated from a projection that short is noise. See :func:`object_closing_axis`.
"""


def object_closing_axis(
    rotation: torch.Tensor,
    approach_axis: torch.Tensor,
    current_axis: torch.Tensor,
    *,
    axes: tuple[int, ...] = OBJECT_CLOSING_AXES,
) -> torch.Tensor:
    """Returns the object's own axis nearest the jaws' closing axis, in the plane perpendicular to the approach.

    The rule :data:`CLOSING_AXIS_OBJECT` states, as arithmetic rather than as a claim: each candidate is one of the
    object's own axes, projected onto the plane the closing axis is free in and normalised, and the candidate better
    aligned with the axis the jaws already have wins — with its sign flipped towards it, because a jaw is symmetric and
    ``+-a`` are the same grasp.

    A candidate the approach has flattened — a tumbled object, whose own axis lies along the approach — is **not a
    candidate at all**: :data:`MIN_AXIS_PROJECTION` of it has to survive the projection, and a direction built from less
    than that is noise that would win a comparison by accident. When nothing survives, the answer is the axis the jaws
    already have: for an object whose faces are not where a parallel-jaw grasp can reach them, "no constraint" is the
    honest answer.

    Args:
        rotation: ``(num_envs, 3, 3)`` the object's rotation in the world, ``R = [x | y | z]`` in columns.
        approach_axis: ``(3,)`` unit world direction the hand approaches along.
        current_axis: ``(num_envs, 3)`` the jaws' closing axis as it stands [unit].
        axes: Which of the object's own axes may be chosen [-]; see :data:`OBJECT_CLOSING_AXES`.

    Returns:
        ``(num_envs, 3)`` unit world directions to drive the closing axis to.
    """
    approach = approach_axis / torch.linalg.norm(approach_axis).clamp(min=1e-9)
    chosen: torch.Tensor | None = None
    best: torch.Tensor | None = None
    for axis in axes:
        candidate = rotation[:, :, axis]
        candidate = candidate - (candidate * approach).sum(dim=-1, keepdim=True) * approach
        length = torch.linalg.norm(candidate, dim=-1, keepdim=True)
        alignment = (candidate * current_axis).sum(dim=-1).abs()
        score = torch.where(
            length[:, 0] > MIN_AXIS_PROJECTION,
            alignment,
            torch.full_like(alignment, -1.0),
        )
        if chosen is None:
            chosen, best = candidate, score
            continue
        take = score > best
        chosen = torch.where(take[:, None], candidate, chosen)
        best = torch.where(take, score, best)
    assert chosen is not None and best is not None, "a closing axis needs at least one candidate"
    sign = torch.sign((chosen * current_axis).sum(dim=-1, keepdim=True))
    chosen = chosen * torch.where(sign == 0.0, torch.ones_like(sign), sign)
    chosen = chosen / torch.linalg.norm(chosen, dim=-1, keepdim=True).clamp(min=1e-9)
    fallback = current_axis / torch.linalg.norm(current_axis, dim=-1, keepdim=True).clamp(min=1e-9)
    return torch.where((best > -0.5)[:, None], chosen, fallback)


ORIENTATION_WEIGHT: float = 1.0
"""Weight on the angular half of the pose task [-].

The position and angular halves are in different units (metres and radians), so this is what trades one against the
other. A full pose task constrains six of the arm's seven degrees of freedom, which can make a target unreachable
that a position-only task reached; lowering this softens the orientation into a preference.
"""


ORIENTATION_WEIGHT_SIDE: float = 3.0
"""Weight on the angular half for a **side** approach [-].

Measured, and it is the difference between a side grasp and a vertical hand sliding sideways. Turning the approach
axis from straight down to horizontal is a ~90° wrist reconfiguration, and at weight 1.0 the angular half loses to the
position half: with the tool tracking to 2-14 mm, the hand's axis sat at **2022 mrad (116°) and then plateaued around
700-900 mrad**, so the pads closed vertically on a cup whose axis is vertical — which is not a grasp at all. The
position rows were winning because the target is reachable *positionally* with the wrist still pointing down, so the
solver took that. Weighting the angular rows above the linear ones makes the orientation a requirement rather than a
preference, and a side approach has nothing to gain from the compromise.
"""

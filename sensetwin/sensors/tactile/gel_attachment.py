"""What holds a pad to its finger: where it sits in that body's frame, and the five kernels that write it there.

**The attachment is four kernels, and only one of them is Newton's.** A stick particle is given **zero mass**, which is
how ``add_soft_grid``'s own ``fix_*`` flags pin an edge and what Newton's VBD reads as a particle that is not integrated.
That is enough to hold a pad still in the world while an indenter moves into it — the relative motion a deformation is a
function of — and it is what :mod:`tools.diag_tactile` measures. It does **not** carry a pad with a finger: Newton 1.2.1
has no per-particle kinematic target for VBD (``isaaclab_contrib``'s ``nodal_kinematic_target`` belongs to its own
deformable assets, which are read from USD and driven by a separate manager), so the moving half is written here, in four
places: :meth:`~sensetwin.sensors.gel_body.GelPad.place` writes **every** vertex, undeformed, at the pose the body has now
(the one-shot a reset needs), :meth:`~sensetwin.sensors.gel_body.GelPad.carry` moves **every** vertex by the rigid
increment its frame has covered since the last call, :meth:`~sensetwin.sensors.gel_body.GelPad.carry_velocity` states that
same increment as the velocity it implies instead, and :meth:`~sensetwin.sensors.gel_body.GelPad.follow` writes the stick
vertices, exactly on the frame. A particle nothing integrates is a particle a run may place, and that is the whole
mechanism.

**Position or velocity, and it is the coupling that decides.** A teleport is invisible to a contact law that reads the
particle's step over the sub-step from a snapshot taken *after* the teleport; a velocity is not, because the solver's own
predictor advances the particle and the snapshot predates the advance. So a run whose particles are carried by a write
outside the solve wants the position (:meth:`~sensetwin.sensors.gel_body.GelPad.carry`), and a run whose contact is
resolved by a solver that integrates them wants the velocity
(:meth:`~sensetwin.sensors.gel_body.GelPad.carry_velocity`) — one per sub-step, since a velocity is per unit time. Both
are the same rigid increment, taken from the same ``previous`` frame, so a pad is carried by exactly one of them and
``previous`` advances once per call.

**Why the rigid increment, and not only the pin.** Pinning the glued face leaves the rest of the gel to the solver, and
the solver does not carry it: measured on the shipped sheet, a jaw moving at **0.2775 m/s** (9.25 mm per control step)
leaves the coat **28.7 mm** behind its own frame, growing for as long as the arm keeps moving and relaxing only when it
stops — five times the gel's own 5.93 mm thickness, so the sensor reads the *arm* and not the contact. It is not a
convergence deficit: **10 and 60 VBD iterations give the same 28.68 mm**, so the solver is at its fixed point and the lag
is the arm's own speed carried by the gel (the lag over the speed that produces it is **103 ms**, which is longer than the
arm moves at all). A pad is *glued*: the rigid part of its motion is the glue's and not the elastomer's, so it is imposed
here, on every vertex, and only the *deformation* is left to the solver — which is the split a static press was always
measured with.

The two conversions this module owns are :func:`pad_frame` and :func:`pose_matrix`: a placement as a file states it, and
a body pose as Newton hands one back, are both a 4x4 transform in the pad's frame before any kernel sees them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

__all__ = [
    "GEL_ANCHOR_RADIUS",
    "GEL_ATTACHMENT_ASCENT",
    "GEL_ATTACHMENT_PRESSURE",
    "PAD_ATTACHMENTS",
    "PAD_ATTACHMENT_ANCHORED",
    "PAD_ATTACHMENT_PINNED",
    "carry_frame_kernel",
    "carry_kernel",
    "carry_velocity_kernel",
    "follow_kernel",
    "hold_kernel",
    "pad_attachment",
    "pad_frame",
    "place_kernel",
    "pose_matrix",
]

PAD_ATTACHMENT_PINNED: str = "pinned"
"""The glue as a **boundary**: a stick particle is massless, and :func:`follow_kernel` writes it onto the frame.

What ships and what every number in `docs/sensors_and_calibration.md` was measured with. Its two properties are exact by
construction — a particle nothing integrates is a particle a press cannot move, and a particle a run may place is one a
carry can put anywhere — and its cost is that the glued face is not a *body* of the gel: it has no mass and no velocity
inside the solve, so nothing that reads either can see it.
"""

PAD_ATTACHMENT_ANCHORED: str = "anchored"
"""The glue as a **force**: the stick particle keeps its mass, and a zero-rest-length spring ties it to an anchor.

The alternative the field is measured against (`docs/sensors_and_calibration.md`), and the state `pinned` cannot be: the glued
face is integrated, carried and swept like the rest of the gel, so a viscosity, a contact law or a coupling that reads a
particle reads it too. What holds it is a spring whose rest length is zero — which is a *linear three-degree-of-freedom*
tie, `force = -ke (x - a)` and `hessian = ke I`, exactly the soft position constraint a FEM elastomer is glued with
(:data:`GEL_ATTACHMENT_PRESSURE`) — plus the dual of an augmented Lagrangian, folded into the anchor's own position
(:func:`hold_kernel`, :data:`GEL_ATTACHMENT_ASCENT`).
"""

PAD_ATTACHMENTS: tuple[str, ...] = (PAD_ATTACHMENT_ANCHORED, PAD_ATTACHMENT_PINNED)
"""Every attachment a pad may state, **the tier's own first** [-]; a name it does not carry is refused.

A name rather than a branch in a caller, so a third realization is a registry entry and a document section rather than
an edit to :func:`~sensetwin.sensors.gel.add_gel_pad`'s call site — and the order is load-bearing rather than cosmetic:
``PAD_ATTACHMENTS[0]`` is what :func:`pad_attachment` hands a pad that states none and is glued to a body.
"""


def pad_attachment(stated: str, *, glued: bool) -> str:
    """Returns how a pad is held [-]: the attachment it states, or the tier's own for what it is glued to.

    **Two answers rather than one, because an anchor is written *from* a frame.** :func:`hold_kernel` computes where a
    glued vertex belongs as ``body_q[row] * placement`` applied to that vertex's rest position, so a pad the world holds —
    the one :func:`~sensetwin.sensors.gel.add_gel_pad` is handed no ``placement`` for, which is what `tools.diag_tactile`
    builds — has no frame for an anchor to hang from, and is held the only other way this tier has. Nothing else about a
    pad decides it: a gel on a finger is a gel on a finger whatever it is made of.

    **A stated attachment is answered as stated and never second-guessed.** Asking for an anchor with no frame is a
    statement about a pad this tier cannot build, and :func:`~sensetwin.sensors.gel.add_gel_pad` refuses it by name rather
    than quietly pinning it, because a glue that was not the one asked for is a run that reads a different gel.

    Args:
        stated: The attachment a caller states [-], or ``""`` for none, which is how an entry leaves the field out.
        glued: Whether the pad follows a body of the model [-], i.e. whether it has a frame at all.

    Returns:
        One of :data:`PAD_ATTACHMENTS`.
    """
    if stated:
        return stated
    return PAD_ATTACHMENT_ANCHORED if glued else PAD_ATTACHMENT_PINNED


GEL_ATTACHMENT_PRESSURE: float = 1.6436e10
"""How stiff a pad is glued to its finger, **per unit area of its own mounting face** [N/m^3] — the anchored glue's.

**A pressure rather than a spring, for the reason the contact is one.** The constraint is a spring *per stick vertex*,
so the same glued surface is a stiffer aggregate the more finely it is sampled: :func:`~sensetwin.sensors.gel.add_gel_pad`
states ``this * spacing^2`` on each one, which is :meth:`~sensetwin.sensors.gel_material.GelMaterial.contact_ke`'s own
conversion and **554 times** :data:`~sensetwin.sensors.gel_material.GEL_CONTACT_PRESSURE` — a glue, not a contact.

**What it is measured at, and what the number buys.** With the multiplier taking up the load
(:data:`GEL_ATTACHMENT_ASCENT`) the **press** stops depending on this number at all — measured on Taccel's own mesh with
the load of a 2 mm push spread over the pad's 55 stick vertices, a glue at **a tenth** of it reads **0.0448 mm** of
press, the pinned boundary's own number, exactly as this one does. What the pressure sets is the **give** the multiplier
has to take up: **0.0097 mm** at a tenth against **0.0002 mm** here, a fifth of a micron, which is the "glued" a press
resolving 0.0448 mm cannot see (`tests/hardware/test_gel_glue.py::test_an_anchored_glue_is_a_boundary_the_solver_integrates`).
It is also the glue's own share of the pair's compliance, which is what the dual's gain is a function of — so this is
the number that keeps the iteration away from a soft-penalty limit rather than a force a press is read against.
"""

GEL_ATTACHMENT_ASCENT: float = 1.0
"""How much of one sub-step's constraint residual a pad's glue multiplier takes up [-].

**A dual advanced once per sub-step is a dual that lags, and the lag is this number's whole subject.** An AVBD row
advances its multiplier once per *solver iteration* — ``rigid_vbd_kernels._alm_relaxed_ascent``, whose ``s = K/(K+rho)``
is 1 for a hard row, interleaved with the primal (``newton/_src/solvers/vbd/solver_vbd.py``) — where a run's seam offers
one call per **sub-step**, twenty sweeps coarser. Measured on the tier's own scene, over a **2 mm** push followed by the
arm's own **9.25 mm** carry, the coat's carry residual as this number rises:

    ===========  ======  =====  =====  ====
    ascent       0.02    0.25   0.5    1.0
    push [mm]    0.0450  0.0448 0.0448 0.0448
    carry [mm]   0.0431  0.0107 0.0028 0.0009
    ===========  ======  =====  =====  ====

against the pinned face's own **0.0448 mm** and **0.0000 mm**. So the residual is the multiplier's lag and nothing else —
the *push* does not move with this number at all — and **1.0 is the smallest value at which the anchored glue carries as
well as the pinned one**. A gain of 1.0 is also where the update ``u <- u - ascent * C`` is dead-beat, which is why it is
not a fitted number: the iteration is stable while ``ascent * g < 2``, and ``g``, the glue's share of the pair's
compliance, is at most 1 — so this has the whole margin rather than sitting on the edge of one.

**And it is only reachable because the multiplier is a position rather than a force.** The same glue with its dual
written into ``state.particle_f`` — the obvious realization — is NaN at a *tenth* of this stiffness at an ascent of 1,
because an explicit force's increment is bounded by ``ke dt^2 / m`` where a target's is bounded by nothing. The coupled
manager is the other half of why: it zeroes ``particle_f`` inside every sub-step, after the seam this runs on
(``thrid-party`` IsaacLab's ``coupled_mjwarp_vbd_manager._step_two_way``).
"""

GEL_ANCHOR_RADIUS: float = 0.0
"""How big an anchor is in collision [m] — **nothing**, because an anchor is a point and not a body.

The third thing that keeps the anchors out of a contact, and the only one that is the pad's rather than the scene's. A
glue line's fixed end is a particle because that is what ``add_spring`` takes and because :func:`hold_kernel` has to write
*something* every sub-step; it is not a vertex of the gel, it has no mass, and it is not part of any surface, so it must
not collide. Newton's ``ParticleFlags`` carries no bit for that — ``ACTIVE`` and ``PROXY`` are the whole of it — so the
radius is the only way this API can say "a point", and leaving the argument off does not say it:
``ModelBuilder.add_particle``'s own default is ``default_particle_radius``, **0.1 m**, two hundred times
:data:`~sensetwin.sensors.gel_material.GEL_PARTICLE_RADIUS`.

**And an anchor left at that default is a hundred-millimetre sphere on the mounting face**, which is not a thing a glue
may be: the two facts above keep the anchors clear of the *hand* and of each other and say nothing about the object the
pad is for, so the object is met by the anchors' own spheres and never reaches the coat — a grasp that reads nothing. It
is stated here rather than left to the builder because the pad may not depend on a default that means "a body this big":
`tests/hardware/test_gel_material.py::test_a_pad_states_which_attachment_holds_it` holds it at zero, against the material's own
radius on the particles beside it.
"""

def pad_frame(
    pos: Any = (0.0, 0.0, 0.0),
    rot: Any = (0.0, 0.0, 0.0, 1.0),
) -> np.ndarray:
    """Returns a placement as a 4x4 transform [-], built from a position [m] and a quaternion ``(x, y, z, w)``.

    The one conversion between how a file states a placement and what composing it with a body pose needs, written once
    because three callers do it: the builder placing a body, the kernel's rest array, and a reader asking a pad where it
    is.
    """
    frame = np.eye(4, dtype=np.float64)
    frame[:3, :3] = np.asarray(wp.quat_to_matrix(wp.quat(*[float(v) for v in rot])), dtype=np.float64).reshape(3, 3)
    frame[:3, 3] = np.asarray([float(v) for v in pos], dtype=np.float64)
    return frame


def pose_matrix(pose: Any) -> np.ndarray:
    """Returns a Newton pose — a ``wp.transform`` or a ``(7,)`` position-then-quaternion row — as a 4x4 transform [-].

    A body's pose comes back from the solver as the former and out of a recording as the latter (``docs/learning/recording/README.md`` writes ``scene/<body>/pose`` as seven numbers), and a pad's world frame is one composition either way.
    """
    values = np.asarray(pose, dtype=np.float64) if not hasattr(pose, "p") else None
    if values is not None:
        position, quaternion = values[:3], values[3:7]
    else:
        position = np.asarray([float(pose.p[0]), float(pose.p[1]), float(pose.p[2])], dtype=np.float64)
        quaternion = np.asarray([float(pose.q[0]), float(pose.q[1]), float(pose.q[2]), float(pose.q[3])], dtype=np.float64)
    return pad_frame(position, quaternion)


@wp.kernel
def follow_kernel(
    rest: wp.array(dtype=wp.vec3),
    stick: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    row: wp.int32,
    offset: wp.int32,
    placement: wp.transform,
    particle_q: wp.array(dtype=wp.vec3),
) -> None:
    """Places one stick vertex where the body the pad is glued to has carried it.

    The whole of "a pad on a moving finger" in a few lines: a stick particle has no mass, so nothing integrates it, and
    this puts it where its rest position in the pad's own frame lands under the pad's placement in the body and the
    body's pose in the world. It runs **in the kernel** rather than on the host for the reason the renderer's own ray
    transform does: the alternative is a device round trip per pad per physics step.

    Args:
        rest: ``(n, 3)`` the asset's vertices in the pad's own frame [m], uploaded once.
        stick: ``(n_stick,)`` the stick vertices' indices into that array [-].
        body_q: The model's body poses [-].
        row: The body's row in ``body_q`` [-].
        offset: The pad's first particle in the model [-].
        placement: Where the pad sits in the body's frame [-].
        particle_q: The model's particle positions [m], written in place.
    """
    index = wp.tid()
    world = wp.transform_multiply(body_q[row], placement)
    particle_q[offset + stick[index]] = wp.transform_point(world, rest[stick[index]])


@wp.kernel
def hold_kernel(
    rest: wp.array(dtype=wp.vec3),
    stick: wp.array(dtype=wp.int32),
    anchors: wp.array(dtype=wp.int32),
    glue: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    row: wp.int32,
    offset: wp.int32,
    placement: wp.transform,
    ascent: wp.float32,
    particle_q: wp.array(dtype=wp.vec3),
) -> None:
    """Holds one anchored pad: advances its glue's multiplier and writes the anchors the springs pull toward.

    **Two lines of physics and one of algebra.** The constraint is ``C = x - base``, where ``x`` is the glued vertex the
    solver just left and ``base`` is where the body's frame puts it; a zero-rest-length spring from ``base`` would satisfy
    ``ke C = 0`` only in the limit of infinite stiffness, so the *dual* takes up what the penalty does not. An augmented
    Lagrangian's multiplier is exactly a shift of its constraint's target — a spring at ``a`` pulls with
    ``-ke (x - a)``, and the force of ``0.5 ke |C|^2 + lam.C`` is ``-ke C - lam``, which is the first with
    ``a = base - lam/ke`` — so this kernel stores ``lam/ke`` and writes the anchor at ``base`` *plus* it. The multiplier
    therefore needs no force buffer, which is what makes it reachable at all: the coupled manager zeroes
    ``state.particle_f`` inside every sub-step, *after* the seam this runs on.

    The dual's own update is ``glue -= ascent * C``: with ``u = -lam/ke`` the ascent ``lam <- lam + ke C`` is
    ``u <- u - C``, and :data:`GEL_ATTACHMENT_ASCENT` is what keeps one sub-step of it from integrating without feedback.

    Args:
        rest: ``(n, 3)`` the asset's vertices in the pad's own frame [m], uploaded once.
        stick: ``(n_stick,)`` the stick vertices' indices into that array [-].
        anchors: ``(n_stick,)`` one massless particle per stick vertex, its index in the model [-].
        glue: ``(n_stick,)`` each glue line's ``lam/ke`` [m], advanced in place.
        body_q: The model's body poses [-].
        row: The body's row in ``body_q`` [-].
        offset: The pad's first particle in the model [-].
        placement: Where the pad sits in the body's frame [-].
        ascent: How much of the residual one sub-step takes up [-].
        particle_q: The model's particle positions [m], read at the glued vertices and written at the anchors.
    """
    index = wp.tid()
    world = wp.transform_multiply(body_q[row], placement)
    base = wp.transform_point(world, rest[stick[index]])
    here = particle_q[offset + stick[index]]
    held = glue[index] - ascent * (here - base)
    glue[index] = held
    particle_q[anchors[index]] = base + held


@wp.kernel
def place_kernel(
    rest: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    row: wp.int32,
    offset: wp.int32,
    placement: wp.transform,
    previous: wp.array(dtype=wp.transform),
    particle_q: wp.array(dtype=wp.vec3),
) -> None:
    """Places **every** vertex of one pad, undeformed, at where its body has carried it.

    The one-shot that a build needs and a step does not: the builder places a pad's particles at the body pose the USD
    authored, and the model's first state evaluates the joints — so between the two the pad is somewhere the finger is
    not, and pinning only its stick vertices would leave the gel stretched from the finger to that place. Measured: the
    builder's pose put a Franka jaw at joint zero 0.44 m from where ``eval_fk`` puts the same jaw at the pose the run
    starts from, which is a 44 cm gel.

    It also **re-arms the carry**: the frame it seats the gel at is written into ``previous``, so the increment
    :func:`carry_frame_kernel` measures is the one from here. That is what makes a reset — a body *teleported* rather than
    moved — a placement and a carry apart: the gel lands on the new pose rigidly, and the carry then measures from it.
    Thread 0 alone writes it, because no other thread reads it here.

    Args:
        rest: ``(n, 3)`` the asset's vertices in the pad's own frame [m], uploaded once.
        body_q: The model's body poses [-].
        row: The body's row in ``body_q`` [-].
        offset: The pad's first particle in the model [-].
        placement: Where the pad sits in the body's frame [-].
        previous: ``(1,)`` the pad's own frame as of the last place/carry, written here [-].
        particle_q: The model's particle positions [m], written in place.
    """
    index = wp.tid()
    world = wp.transform_multiply(body_q[row], placement)
    particle_q[offset + index] = wp.transform_point(world, rest[index])
    if index == 0:
        previous[0] = world


@wp.kernel
def carry_frame_kernel(
    body_q: wp.array(dtype=wp.transform),
    row: wp.int32,
    placement: wp.transform,
    previous: wp.array(dtype=wp.transform),
    delta: wp.array(dtype=wp.transform),
) -> None:
    """Writes how far one pad's frame has moved since the last call, and advances the frame to now.

    One thread, because this is one transform and two writes: a per-particle kernel that both read and wrote ``previous``
    would have to rely on an order between its own threads, which no warp kernel promises.

    Args:
        body_q: The model's body poses [-].
        row: The body's row in ``body_q`` [-].
        placement: Where the pad sits in the body's frame [-].
        previous: ``(1,)`` the pad's frame as of the last place/carry, advanced here [-].
        delta: ``(1,)`` the rigid increment from that frame to this one, written here [-].
    """
    now = wp.transform_multiply(body_q[row], placement)
    delta[0] = wp.transform_multiply(now, wp.transform_inverse(previous[0]))
    previous[0] = now


@wp.kernel
def carry_kernel(
    delta: wp.array(dtype=wp.transform),
    offset: wp.int32,
    particle_q: wp.array(dtype=wp.vec3),
) -> None:
    """Carries **every** vertex of one pad by one rigid increment.

    What makes a glued pad a pad rather than a body dragged by its mounting face (see the module docstring): the whole
    gel moves with the frame, undeformed, and the solver is left the deformation. A vertex that is in contact with
    something keeps its own offset through it — the carry moves the frame's motion into the gel, and the contact solve
    then pushes back.

    Args:
        delta: ``(1,)`` the rigid increment to apply [-].
        offset: The pad's first particle in the model [-].
        particle_q: The model's particle positions [m], written in place.
    """
    index = wp.tid()
    particle_q[offset + index] = wp.transform_point(delta[0], particle_q[offset + index])


@wp.kernel
def carry_velocity_kernel(
    delta: wp.array(dtype=wp.transform),
    offset: wp.int32,
    inverse_dt: wp.float32,
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
) -> None:
    """Writes the velocity a particle would have if the pad's rigid increment were what moved it.

    **The one thing a teleport cannot say.** A contact law that builds its relative translation from the particle's own
    step over the sub-step reads that step from a position the solver snapshotted at its head — and the carry writes the
    positions *before* that snapshot, so a carried pad's step is zero and the contact sees no slip to oppose. The same
    motion stated as a velocity is not: the solver's own predictor advances the particle by it, the snapshot is taken
    from where the particle was *before* the advance, and the step the contact reads is the frame's. So this is the
    attachment for a coupling whose contact is resolved by a solver that integrates particles
    (:meth:`~sensetwin.sensors.gel_body.GelPad.carry_velocity`).

    Linear only, and exactly: a rigid increment ``T`` over ``dt`` moves the point ``x`` to ``T(x)``, so ``(T(x) - x)/dt``
    *is* the point's mean velocity over the sub-step, angular part included. Every particle of the pad is written — the
    stick vertices are pinned by :func:`follow_kernel` and their zero mass means the predictor leaves them where it found
    them, so writing them costs a launch width and changes nothing.

    Args:
        delta: ``(1,)`` the rigid increment the pad's frame covered since the last call [-].
        offset: The pad's first particle in the model [-].
        inverse_dt: ``1 / dt`` for the sub-step the increment covers [1/s].
        particle_q: The model's particle positions [m], read.
        particle_qd: The model's particle velocities [m/s], written in place.
    """
    index = wp.tid()
    here = particle_q[offset + index]
    particle_qd[offset + index] = (wp.transform_point(delta[0], here) - here) * inverse_dt

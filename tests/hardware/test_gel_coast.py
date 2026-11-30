"""The coast: what a coat carried at the gel's own viscosity does on the pin, and what the anchored glue pays.

One scene, one case, and every row of its table is a reading of that scene — the pinned coat multiplies, the
anchored glue settles, and the controls say which half of the seam each reading belongs to. Every other file
here is a press; this is what a gel does after one.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import newton

from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer
from hardware.sensors.gel import (
    GEL_RELAXATION,
    GEL_VISCOSITY,
    PAD_ATTACHMENT_ANCHORED,
    PAD_ATTACHMENT_PINNED,
    GelMaterial,
    add_gel_pad,
    apply_gel_contacts,
)
from hardware.sensors.pad import LatticeSpec, lattice_pad, read_pad

from _gel_scene import LATTICE, _give_the_face_a_mass


COAST_MOVING = 10
"""Sub-steps the frame is carried for before it stops [-] — ten of 1/1200 s, which is the arm's own **9.25 mm** per
control step, the same motion :func:`_carried_coat` is measured over.
"""


COAST_CHECK = 30
"""Sub-steps after the stop that the coast is first read at [-] — **0.025 s**, a quarter of
:data:`~hardware.sensors.gel.GEL_RELAXATION`.
"""


COAST_FRAMES = 300
"""Sub-steps the frame is held for after the stop [-] — **0.25 s**, two and a half relaxation times.

Long enough to tell three things apart: a coat that has arrived is flat from :data:`COAST_CHECK` on, a coat that
*relaxes* settles somewhere, and a damping that is **unstable** at this step keeps multiplying.
"""


COAST_EASE = 20
"""Sub-steps the frame is **eased** to rest over in the control arm, instead of stopped in one [-].

The control that says a coast is the model's own and not an excitation: a step of velocity is a shock, and a shock's
ringing decays over the gel's own relaxation time — which is the window the coast is read over. The same travel with the
frame eased to rest over twenty sub-steps is the same measurement without one.
"""


COAST_STEP = 1.0 / 1200.0
"""The sub-step this rig carries a pad at [s] — the shear's own, and **not** the play cycle's.

VBD writes the tet damping into its Hessian as a penalty of stiffness ``k_damp / dt``, so the *step* is half of what the
damping costs a body: the same gel at the cycle's own sub-step — ``sim.dt`` 1/600 s over ``num_substeps`` 10, i.e.
**1/6000 s** — is a **five times** stiffer penalty than at this one, and
:func:`test_a_coast_at_the_play_cycles_own_sub_step_is_the_counts_of_one_body_and_not_the_others` reads what that does
to the two meshes.
"""


PLAY_SUBSTEP = 1.0 / 6000.0
"""The play cycle's own sub-step [s] — ``sim.dt`` 1/600 s over the scene's ``num_substeps`` 10.

The step a run integrates at and this rig does not, which is the other half of an iteration count: VBD writes the
damping into its Hessian as a penalty of stiffness ``k_damp / dt``, so the same body is a **five times** stiffer penalty
here than at :data:`COAST_STEP`, and the count that converges a body at one of the two is not the count that converges it
at the other.
"""


def _coasting_coat(
    rig,
    damping: float,
    *,
    iterations: int = VBD_ITERATIONS,
    face_mass: float = 1.0,
    ease: int = 0,
    attachment: str = PAD_ATTACHMENT_PINNED,
    velocity: bool | None = None,
    dt: float = COAST_STEP,
) -> list[float]:
    """Carries a pad, stops its frame, and returns the coat's displacement from the frame at every sub-step [m].

    **The measurement a gel that has arrived cannot move.** The pad is glued to a body that covers the arm's own 9.25 mm
    over :data:`COAST_MOVING` sub-steps and then stops — in one sub-step, or eased to rest over ``ease`` of them — and the
    run continues for :data:`COAST_FRAMES` more with nothing moving at all. A coat that has taken its frame's motion up
    rigidly is flat from the stop onwards; one the discretisation is *unstable* at keeps multiplying. The easing arm is
    the control for the first reading: a shock's ringing decays over the gel's own relaxation time, so a coast that is the
    same either way is the model's and not the excitation's.

    Built on the attachment a carry stays rigid with at any viscosity — the glued face carrying a mass the solver
    integrates (:func:`_give_the_face_a_mass`) — because with the shipped massless face a carried coat has already been
    left behind *by the carry* at the viscosity under test, and a coast after that is the carry's number rather than the
    gel's. **What the face's mass does not change is the coast**, which is what the case beside this one measures. An
    anchored pad is the third state instead and needs no face mass: its glued vertices keep the mesh's own.

    Args:
        rig: The pad asset.
        damping: The material's tet viscosity [Pa s].
        iterations: VBD sweeps per sub-step [-]; a coast that moves with this is a solve and not a gel.
        face_mass: The glued face's mass as a multiple of the gel's own [-]; the coast is read against it.
        ease: Sub-steps the frame is eased to rest over [-]; ``0`` stops it in one, which is the shipped trajectory.
        attachment: Which of :data:`~hardware.sensors.gel.PAD_ATTACHMENTS` holds the glued face [-]. A pinned pad is
            carried and pinned; an anchored one is held by its own glue per sub-step and is **neither carried nor
            pinned**, which is the whole difference (`hardware.sensors.gel_attachment.PAD_ATTACHMENT_ANCHORED`).
        velocity: Whether the frame's motion is stated as a **velocity** for the solver to advect [-], which is the
            shipped seam, or as a rigid **teleport** of every vertex. Both are one rigid increment and only the first is
            a step a contact law can read (§14.7); the second is the control that says which half of the seam a coast is
            the damping's answer to. ``None`` is each attachment's own: a pinned pad is carried by the velocity, and an
            anchored one is carried by **neither** — its glue is what moves it — so ``True`` on an anchored pad is the
            control that states the frame's motion as well and ``False`` on a pinned pad is the teleport.
        dt: The sub-step the carry is integrated at [s]; :data:`COAST_STEP` unless a caller states the play cycle's own.

    Returns:
        One displacement per sub-step, from the first carried one: index :data:`COAST_MOVING` - 1 is the moment the frame
        has stopped and the last is :data:`COAST_FRAMES` later [m].
    """
    material = GelMaterial.from_young(k_damp=damping)
    anchored = attachment == PAD_ATTACHMENT_ANCHORED
    if velocity is None:
        velocity = not anchored
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    pad = add_gel_pad(
        builder,
        rig,
        bind="finger",
        body_row=body,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        material=material,
        attachment=attachment,
    )
    if not anchored:
        _give_the_face_a_mass(builder, pad, rig, face_mass)
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, rig.contact_spacing())
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=int(iterations),
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    states = [model.state(), model.state()]
    control, contacts = model.control(), model.contacts()
    assert pad.place(states[0]), "a glued pad is placed before it is ever carried"
    coat = rig.fabrication.coat
    placement = np.asarray(pad.placement, dtype=np.float64)
    travel = 0.00925
    per = travel / (COAST_MOVING + (ease - 1) / 2.0 if ease else COAST_MOVING)
    positions = [per * (step + 1) for step in range(COAST_MOVING)]
    if ease:
        # The same 9.25 mm, reached with the last ``ease`` sub-steps decelerating to rest instead of in one step, so the
        # two arms differ in how the frame *stops* and in nothing else.
        positions += [positions[-1] + per * (1.0 - (step + 1) / ease) for step in range(ease)]
    reads: list[float] = []
    for step in range(len(positions) + COAST_FRAMES):
        here = positions[min(step, len(positions) - 1)]
        states[0].body_q.assign(np.array([[here, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        if anchored:
            if velocity:
                pad.carry_velocity(states[0], dt)
            pad.hold(states[0])
        elif velocity:
            pad.carry_velocity(states[0], dt)
        else:
            pad.carry(states[0])
            pad.follow(states[0])
        states[0].clear_forces()
        model.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, dt)
        states[0], states[1] = states[1], states[0]
        if velocity and not anchored:
            pad.follow(states[0])
        body_now = states[0].body_q.numpy()[pad.body_row]
        matrix = np.asarray(wp.quat_to_matrix(wp.quat(*body_now[3:7])), dtype=np.float64).reshape(3, 3)
        local = (states[0].particle_q.numpy()[pad.slice][coat] - body_now[:3]) @ matrix
        expected = (rig.mesh.vertices @ placement[:3, :3].T + placement[:3, 3])[coat]
        reads.append(float(np.linalg.norm(local - expected, axis=1).max()))
    return reads


@pytest.mark.slow
def test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory(rig) -> None:
    """**What a gel at its own viscosity costs a *pinned* coat, and what the tier's own attachment pays instead.**

    The ``0.1`` the line this branch started from wrote into a stiffness's field is **1.7857e4 Pa s** here
    (:data:`~hardware.sensors.gel.GEL_RELAXATION`), which is the number the material now states
    (:data:`~hardware.sensors.gel.GEL_VISCOSITY`). A coat carried and then left alone at it does not settle on the
    **pin**, it **multiplies**: measured on a pad that carries the arm's own 9.25 mm and is then held still, the pinned
    coat's displacement from its frame reads **67.8 um** at the moment the frame stops, **300.7 um** thirty sub-steps
    later, **1.05 mm** at 100, **2.67 mm** at 300, **7.63 mm** at 600 and **25.6 mm** after a second — about **3x** every
    300 sub-steps, which is a growth and not a settling.

    **It is the model's own and not the trajectory's.** Stopping a frame travelling at 1.11 m/s in one sub-step is a
    shock, and a shock's ringing decays over the gel's own relaxation time, which is this window exactly — so the two have
    to be told apart, and the easing arm is that control. The same 9.25 mm with the frame *eased* to rest over twenty
    sub-steps instead of one reads the same to five figures at the check (**300.688 um** against **300.693 um**), and the
    two tails differ by **6 %** only because a gentler approach over the same distance is a different history and a
    *growth* amplifies history rather than erasing it. It is not a solve that has not converged either: five times the
    sweeps leaves the coat *further* out, so this is what the solve converges **to**.

    **And on the tier's own attachment the same number is flat.** The anchored glue at the gel's own **1.7857e4 Pa s**
    reads **0.593 um** thirty sub-steps past the stop and **0.791 um** at the end of the window, where the pin reads
    **300.7 um** and **2.67 mm** — thousands of times further out, on the same gel. So the *timescale* is what sets the
    number: ``damping * (C - C_prev) / dt`` is a penalty of stiffness ``damping / dt`` on a sub-step's change of metric,
    that penalty is **600x** the material's own elastic stiffness at this step, and what makes it integrable is the glued
    face being a body rather than a boundary (`docs/04-hardware` §14.5, §14.8).

    **Two controls say where the defect is, because "a softer damping" is not the same finding as "the pin".** The
    anchored glue is at **0.753 um** with the frame's motion also written as a velocity, against **0.791 um** without it,
    so the seam's advection is not what the coast is the damping's answer to. A rigid **teleport** of every vertex
    instead of a velocity is far worse than the shipped pin — **2818 mm** against **2669 um** — so a formulation that
    moves the gel exactly is not the one that carries it either. What separates the two rows is only whether the glued
    face is a **boundary** the state is written into or a **body** the solve carries.

    **And the attachment is not what grows.** A glued face carrying a hundred times the gel's own mass ends within **2 %**
    of one carrying the gel's own, so no choice of face moves this number.

    **Every row of the table is one run of one scene**, which is why they are one case: the same pad, the same 9.25 mm
    carry and the same held window, read at the stop, thirty sub-steps later and at the end:

    =============================  ==========  ===========  ===========  ============
    the glued face                 at the stop  +30          +100         +300
    =============================  ==========  ===========  ===========  ============
    pinned                        67.785 um   300.693 um   1045.993 um  2669.265 um
    anchored, frame lent as well   924.754 um     0.359 um      0.552 um     0.753 um
    **anchored** (E)               924.764 um     0.593 um      0.681 um     0.791 um
    pinned, teleported instead     375.659 um  6680.166 um  43995.453 um  2818.000 mm
    =============================  ==========  ===========  ===========  ============

    so the pinned coat **multiplies by 39** over the window while the anchored one is flat from the thirtieth sub-step
    on. The 924 um both anchored arms read *at* the stop is the arm's own step and not a defect: the glue's dual has one
    sub-step of the frame's motion to take up, and it does — 0.593 um by the check.
    """
    converted = GEL_RELAXATION * GelMaterial.from_young().k_mu
    stop = COAST_MOVING - 1
    early = stop + COAST_CHECK
    stated = _coasting_coat(rig, GEL_VISCOSITY, attachment=PAD_ATTACHMENT_ANCHORED)
    flowed = _coasting_coat(rig, converted)
    eased = _coasting_coat(rig, converted, ease=COAST_EASE)
    heavy = _coasting_coat(rig, converted, face_mass=100.0)
    # The tier's own sweep count is one of the two rungs below, so its reading is the pinned coast above rather than a
    # second solve of the same scene.
    deeper = {
        VBD_ITERATIONS: flowed[early],
        5 * VBD_ITERATIONS: _coasting_coat(rig, converted, iterations=5 * VBD_ITERATIONS)[early],
    }
    lent = _coasting_coat(rig, GEL_VISCOSITY, attachment=PAD_ATTACHMENT_ANCHORED, velocity=True)
    teleported = _coasting_coat(rig, GEL_VISCOSITY, velocity=False)
    arms = {"pinned": flowed, "anchored": stated, "lent": lent, "teleported": teleported}
    print(
        "[coast] a coat carried through the arm's own 9.25 mm and then held for "
        f"{COAST_FRAMES}/1200 s: on the anchored glue at {GEL_VISCOSITY:g} Pa s it reads {stated[stop] * 1e6:.3f} um at "
        f"the stop, {stated[early] * 1e6:.3f} um {COAST_CHECK} sub-steps later and {stated[-1] * 1e6:.3f} um at the end; "
        f"on the pin at the same {converted:.6g} it reads {flowed[stop] * 1e6:.3f}, {flowed[early] * 1e6:.3f} and "
        f"{flowed[-1] * 1e6:.3f} um, and eased to rest over {COAST_EASE} sub-steps instead of one it reads "
        f"{eased[early] * 1e6:.3f} um on the way (ends {eased[-1] * 1e6:.3f}); at {COAST_CHECK} sub-steps it reads "
        + ", ".join(f"{value * 1e6:.3f} um at {count} sweeps" for count, value in deeper.items())
        + f", and on a face of a hundred times the gel's own mass it ends at {heavy[-1] * 1e6:.3f} um; the two controls "
        "read "
        + "; ".join(
            f"{name} {reads[stop] * 1e6:.3f}/{reads[early] * 1e6:.3f}/{reads[-1] * 1e6:.3f} um"
            for name, reads in arms.items()
        )
        + " at the stop/+30/+300"
    )
    assert stated[early] < 1.0e-6 and stated[-1] < 1.0e-6, (
        f"a coat carried on the tier's own attachment at the gel's own {GEL_VISCOSITY:g} Pa s reads "
        f"{stated[early] * 1e6:.3f} um {COAST_CHECK} sub-steps past the stop and {stated[-1] * 1e6:.3f} um at the end of "
        f"the window, so it does not stay on its frame — the {stated[stop] * 1e6:.3f} um at the stop is the arm's own "
        f"step and one sub-step of the dual's lag, not a coast"
    )
    assert flowed[-1] > stated[-1] * 1000.0, (
        f"the pinned face at the same {converted:.6g} Pa s ends {flowed[-1] * 1e6:.3f} um from its frame against the "
        f"anchored glue's {stated[-1] * 1e6:.3f} um, so what this case separates is the attachment and not the viscosity"
    )
    assert flowed[-1] > flowed[early] * 3.0 and flowed[early] > flowed[stop] * 2.0, (
        f"a coast carried at the converted {converted:.6g} Pa s reads {flowed[stop] * 1e6:.3f} um at the stop, "
        f"{flowed[early] * 1e6:.3f} um later and {flowed[-1] * 1e6:.3f} um at the end, so it does not keep multiplying "
        f"and this case is not measuring what it exists to measure"
    )
    assert flowed[-1] / flowed[early] > flowed[early] / flowed[stop], (
        f"the coast multiplies by {flowed[early] / flowed[stop]:.2f} over the first {COAST_CHECK} sub-steps and by "
        f"{flowed[-1] / flowed[early]:.2f} over the next {COAST_FRAMES - COAST_CHECK}, so it is not accelerating and what "
        f"is measured is a *relaxation* to some offset rather than a **growth**"
    )
    assert abs(eased[early] / flowed[early] - 1.0) < 0.01, (
        f"easing the frame to rest over {COAST_EASE} sub-steps instead of stopping it in one leaves {eased[early] * 1e6:.3f}"
        f" um against {flowed[early] * 1e6:.3f} um {COAST_CHECK} sub-steps after the stop, so what this case measures is "
        f"the *step's* own ringing and not the model's — and a shock is not what a gel does when an arm decelerates"
    )
    assert deeper[5 * VBD_ITERATIONS] > deeper[VBD_ITERATIONS] * 1.04, (
        f"the coasting coat reads {deeper[VBD_ITERATIONS] * 1e6:.3f} um at {VBD_ITERATIONS} sweeps and "
        f"{deeper[5 * VBD_ITERATIONS] * 1e6:.3f} um at {5 * VBD_ITERATIONS}, so five times the sweeps does not leave it "
        f"further from its frame — and a drift that *falls* as a solve converges is a solve that had not converged, "
        f"while this one is what it converges to"
    )
    assert abs(heavy[-1] / flowed[-1] - 1.0) < 0.2, (
        f"a face of a hundred times the gel's own mass coasts to {heavy[-1] * 1e6:.3f} um where the gel's own mass coasts "
        f"to {flowed[-1] * 1e6:.3f} um, so the coast moves with the attachment after all and this is not the damping's own "
        f"number"
    )

    # **And the refusal, on the same two runs.** The pinned arm's growth and its acceleration are asserted above, on the
    # same `flowed`; what these add is the anchored face against it, and the two controls that say which half of the seam
    # the coast is the damping's answer to.
    assert stated[early] < flowed[early] / 100.0 and stated[-1] < stated[early] * 2.0, (
        f"the anchored glue coasts to {stated[early] * 1e6:.3f} um {COAST_CHECK} sub-steps past the stop and "
        f"{stated[-1] * 1e6:.3f} um at the end, against the pinned face's {flowed[early] * 1e6:.3f} um, so the glue does "
        f"not settle the gel the pin refuses"
    )
    assert stated[-1] < 5.0e-6, (
        f"a pad carried at the gel's own viscosity and held for {COAST_FRAMES}/1200 s ends "
        f"{stated[-1] * 1e6:.3f} um from its own frame, which is not a gel that has stopped"
    )
    assert lent[early] < flowed[early] / 100.0 and abs(lent[early] / stated[early] - 1.0) < 1.0, (
        f"stating the frame's motion as a velocity as well leaves the anchored coat at {lent[early] * 1e6:.3f} um against "
        f"{stated[early] * 1e6:.3f} um without it, so the seam's own advection is not what a coast at this viscosity is "
        f"the damping's answer to and the pinned face is"
    )
    assert teleported[early] > flowed[early] * 10.0, (
        f"a rigid teleport of every vertex coasts to {teleported[early] * 1e6:.3f} um against the shipped pin's "
        f"{flowed[early] * 1e6:.3f} um, so moving the gel exactly is the formulation the coast is stable at and this "
        f"control does not separate the two rows"
    )


@pytest.mark.slow
def test_a_coast_at_the_play_cycles_own_sub_step_is_the_counts_of_one_body_and_not_the_others() -> None:
    """**Why a finer coat costs a *run* and not a reading — and what the play cycle's own NaN is.**

    An iteration count is a property of the body, and the *step* is the other half of it: VBD writes the material's
    ``k_damp`` into its Hessian as a penalty of stiffness ``k_damp / dt``, so the same gel integrated at the play cycle's
    own sub-step — ``sim.dt`` 1/600 s over ``num_substeps`` 10, i.e. **1/6000 s** — is a **five times** stiffer solve
    than the one the shear and this file's coast are read at (**1/1200 s**). The tier's count is the *shipped* body's at
    **that** step, and a body the count does not converge at it is not a softer gel: a damping penalty that has not
    reached its fixed point **flows**, and a flow is unbounded where a deformation is not, because it is the metric being
    driven rather than opposed.

    Measured on the anchored glue this tier ships — what a scene's pads get, **not** the pin — at the material's own
    **1.7857e4 Pa s**, over the same 9.25 mm carry and the same held window, the coat's displacement from its frame reads,
    in um:

    ======================  =========  =========  =========  ==========
    body (sweeps)           step       at stop    +30        +300
    ======================  =========  =========  =========  ==========
    shipped 675 (20)        1/6000 s   809.8      15.8       11.4
    27-cell 3,920 (20)      1/6000 s   2657.8     8692.9     **27.6 m**
    27-cell 3,920 (60)      1/6000 s   836.8      17.5       12.0
    27-cell 3,920 (20)      1/1200 s   767.1      73.0       76.5
    ======================  =========  =========  =========  ==========

    so the tier's count leaves the 27-cell body **multiplying** at the step a run integrates at — **27.6 m** from a frame
    it is glued to, five orders of magnitude past where this window started, which is a state outside the representable
    range and therefore the play cycle's NaN — while the *same* body at the rig's own step only fails to settle (**76.5
    um**, not a growth) and the *same* count that is wrong here settles it to the shipped body's own order as soon as it
    is **60** (12.0 um against 11.4). The shear's own table states the same count for this body
    (:data:`~deps.newton_pad.VBD_ITERATIONS`), which is why the two readings are one claim: **20 is the shipped body's
    count, and a scene is where stating it for another body costs the run rather than the reading.**
    """
    shipped = read_pad(LATTICE)
    coarse = lattice_pad(LATTICE, LatticeSpec(cells=27, layers=(2, 2)))
    rig_step = _coasting_coat(coarse, GEL_VISCOSITY, attachment=PAD_ATTACHMENT_ANCHORED)
    scene_step = _coasting_coat(coarse, GEL_VISCOSITY, attachment=PAD_ATTACHMENT_ANCHORED, dt=PLAY_SUBSTEP)
    settled = _coasting_coat(
        coarse,
        GEL_VISCOSITY,
        attachment=PAD_ATTACHMENT_ANCHORED,
        iterations=3 * VBD_ITERATIONS,
        dt=PLAY_SUBSTEP,
    )
    shipped_scene = _coasting_coat(shipped, GEL_VISCOSITY, attachment=PAD_ATTACHMENT_ANCHORED, dt=PLAY_SUBSTEP)
    stop = COAST_MOVING - 1
    print(
        f"[coast] at the play cycle's own {PLAY_SUBSTEP:.6g} s sub-step and the material's own {GEL_VISCOSITY:g} Pa s: the "
        f"shipped body at {VBD_ITERATIONS} sweeps ends {shipped_scene[-1] * 1e6:.3f} um from its frame, the 27-cell body "
        f"ends {scene_step[-1] * 1e6:.3f} um at the same count (from {scene_step[stop] * 1e6:.3f} um at the stop and "
        f"{scene_step[stop + COAST_CHECK] * 1e6:.3f} um {COAST_CHECK} sub-steps later), {settled[-1] * 1e6:.3f} um at "
        f"{3 * VBD_ITERATIONS}, and at this file's own {COAST_STEP:.6g} s step the same count ends "
        f"{rig_step[-1] * 1e6:.3f} um instead"
    )
    assert shipped_scene[-1] < 5.0e-5, (
        f"the shipped body coasts to {shipped_scene[-1] * 1e6:.3f} um at the play cycle's own sub-step and the tier's "
        f"{VBD_ITERATIONS} sweeps, so the step this case is about is not one the tier's own body is integrated at — and "
        f"what the case reads is then not the other body's answer to it"
    )
    assert scene_step[-1] > scene_step[stop + COAST_CHECK] > scene_step[stop] and scene_step[-1] > 1.0e-3, (
        f"the 27-cell body reads {scene_step[stop] * 1e6:.3f} um at the stop, {scene_step[stop + COAST_CHECK] * 1e6:.3f} "
        f"um {COAST_CHECK} sub-steps later and {scene_step[-1] * 1e6:.3f} um at the end of the same window, so it is not "
        f"multiplying and this is not the flow the play cycle's NaN is"
    )
    assert settled[-1] < 5.0e-5, (
        f"the same body at {3 * VBD_ITERATIONS} sweeps ends {settled[-1] * 1e6:.3f} um from its frame, so the count is "
        f"not what separates the two rows and a body that flows at one might flow at any"
    )
    assert rig_step[-1] > shipped_scene[-1] and rig_step[-1] < 5.0e-4, (
        f"at this file's own {COAST_STEP:.6g} s step the same body and count end {rig_step[-1] * 1e6:.3f} um, against the "
        f"{scene_step[-1] * 1e6:.3f} um the play cycle's step leaves it at, so the two arms differ in something other "
        f"than the sub-step"
    )

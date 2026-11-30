"""The glued face: the boundary a press is measured against, and the anchored glue the solver integrates instead.

Two cases, each building its own press-and-carry scene: whether the glued face may be a body the solve carries,
and whether the glue that stays a boundary can carry the gel as well."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import newton

from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer
from hardware.sensors.gel import (
    GEL_ATTACHMENT_ASCENT,
    GEL_ATTACHMENT_PRESSURE,
    GEL_RELAXATION,
    GEL_VISCOSITY,
    PAD_ATTACHMENT_ANCHORED,
    PAD_ATTACHMENT_PINNED,
    PAD_ATTACHMENTS,
    GelMaterial,
    add_gel_pad,
    apply_gel_contacts,
)

from _gel_scene import CREEP_SUBSTEPS, ELASTIC_DAMPING, HALF_TURN, _give_the_face_a_mass


CARRY_M = 9.25e-3
"""How far a frame covers in one control step of the arm this tier measures against [m] — Taccel's own 9.25 mm.

The distance :func:`_attached_readings` carries a pad over, and the one `docs/04-hardware` §14.5's own 0.2775 m/s is
stated at: 9.25 mm per control step at 30 Hz.
"""


def _press_attachment(rig, damping: float, *, face_mass: float) -> float:
    """Returns the coat's indentation under a 2 mm push, for one way of attaching the glued face [m].

    ``face_mass=0`` is what this tier ships: the glued face is a **massless** particle, which is a boundary VBD does not
    integrate, and it is placed on the frame **before** the sub-step it is solved in. Every positive mass is one the
    solver integrates and therefore carries, and the pin then lands the face on the frame **after** the sub-step instead —
    those are the only two attachments a carry can have, and the multiplier is what
    :func:`_give_the_face_a_mass` exists for. Both are pinned: a bound pad with a massive face and no pin is a gel its own
    press shoves off its finger entirely.

    Args:
        rig: The pad asset.
        damping: The material's tet viscosity [Pa s].
        face_mass: The glued face's mass as a multiple of the gel's own [-]; ``0`` is the massless boundary.

    Returns:
        The furthest coat displacement from the gel's rest pose [m].
    """
    material = GelMaterial.from_young(k_damp=damping)
    builder = newton.ModelBuilder()
    jaw = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    pad = add_gel_pad(
        builder,
        rig,
        rot=HALF_TURN,
        bind="finger",
        body_row=jaw,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        material=material,
        attachment=PAD_ATTACHMENT_PINNED,
    )
    _give_the_face_a_mass(builder, pad, rig, face_mass)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()), is_kinematic=True)
    stiffness = material.contact_ke(rig.contact_spacing())
    builder.add_shape_box(
        body=box,
        hx=0.008,
        hy=0.008,
        hz=0.004,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, ke=stiffness, kd=stiffness * material.soft_contact_kd),
    )
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, rig.contact_spacing())
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=VBD_ITERATIONS,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    pipeline = newton.CollisionPipeline(model)
    states = [model.state(), model.state()]
    assert pad.place(states[0]), "a glued pad is seated before it is pressed"
    rest = states[0].particle_q.numpy().copy()
    control, contacts = model.control(), pipeline.contacts()
    carries = face_mass > 0.0
    for frame in range(30):
        bottom = 0.002 - min(frame, 25) / 25 * 2.0e-3
        poses = np.array(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, bottom + 0.004, 0.0, 0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        for _ in range(10):
            states[0].body_q.assign(poses)
            if not carries:
                pad.follow(states[0])
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 2400.0)
            states[0], states[1] = states[1], states[0]
            if carries:
                pad.follow(states[0])
    coat = rig.fabrication.coat
    moved = np.linalg.norm(np.asarray(states[0].particle_q.numpy()) - rest, axis=1)
    return float(moved[coat].max())


@pytest.mark.slow
def test_the_glued_face_has_to_be_a_boundary_while_the_gel_is_solved(rig) -> None:
    """**The attachment a rigid carry needs, measured, and what it costs — and the cost is not the inertia.**

    A carry stays rigid at *any* viscosity only if the glued face is one the solver **integrates**, because a massless
    particle is one ``forward_step`` leaves where it found it: it has to be teleported onto its frame *ahead* of the
    solve, and the tet damping then reads the whole rigid increment as a shear of the gel
    (`test_a_carried_coat_keeps_up_with_its_frame_until_the_gels_own_viscosity`). But the face is also the pad's **boundary**, and a
    boundary the solver may move is one the gel can move: measured on the same **2 mm** push, the shipped massless face
    indents the coat **0.0448 mm** where a face carrying the gel's own mass reads **0.6670 mm** — **15x** — because a nearly
    incompressible gel with a free mounting face escapes backwards instead of being confined by its finger. At the gel's
    own **1.7857e4 Pa s** the carrying attachment does not merely read deeper: it is shoved **65.7 mm** off its own frame
    inside the same push, while the shipped attachment stays where a press leaves it.

    **And a heavier face does not buy it back**, which is the measurement that closes the question rather than leaving one
    alternative open. A glued face is bonded to the *finger*, so its inertia is the finger's and not the gel's, and a face
    heavy enough to be quasi-rigid is the honest model of that — so if the defect were the boundary's *inertia*, a
    hundredfold mass would shrink it. It does not: **0.6674 mm** at a hundred times the gel's own mass against **0.6670
    mm** at the gel's own, and **68.1 mm** against **65.7 mm** at the gel's own viscosity — no smaller, and no better. What
    a press pays for is the boundary being **movable at all**. VBD integrates a particle exactly when its mass is
    positive, and there is no third state between "immovable and separate from the gel" and "carried and part of it" —
    which is why this tier's glued face is a boundary *during* the solve rather than a passenger of it
    (`docs/04-hardware` §14.5, §14.2).
    """
    converted = GEL_RELAXATION * GelMaterial.from_young().k_mu
    masses = (0.0, 1.0, 100.0)
    stated = {mass: _press_attachment(rig, ELASTIC_DAMPING, face_mass=mass) for mass in masses}
    gel = {mass: _press_attachment(rig, converted, face_mass=mass) for mass in masses}
    print(
        "[face] a 2 mm push on a pad glued to a moving jaw: a massless face reads "
        + " and ".join(f"{stated[mass] * 1e3:.4f} mm" for mass in masses[:1])
        + f" at {ELASTIC_DAMPING:g} Pa s and {gel[0.0] * 1e3:.4f} mm at {converted:.6g}; a face of "
        + ", ".join(f"{mass:g}x the gel's mass reads {stated[mass] * 1e3:.4f}" for mass in masses[1:])
        + f" mm and {', '.join(f'{gel[mass] * 1e3:.4f}' for mass in masses[1:])} mm"
    )
    assert stated[0.0] * 1e3 == pytest.approx(0.0465, abs=0.01), (
        "the shipped attachment is the elastic equilibrium a press was always measured at"
    )
    for mass in masses[1:]:
        assert stated[mass] > stated[0.0] * 5.0, (
            f"a glued face of {mass:g}x the gel's own mass reads {stated[mass] * 1e3:.4f} mm against the shipped "
            f"{stated[0.0] * 1e3:.4f} mm, so the face is no longer the boundary this pad's press is measured against"
        )
    assert stated[100.0] > stated[0.0] * 5.0, (
        f"a hundred times the gel's own mass on the face reads {stated[100.0] * 1e3:.4f} mm against the shipped "
        f"{stated[0.0] * 1e3:.4f} mm, so the defect does not shrink with the mass and what a press pays for is the "
        f"boundary being movable at all rather than how heavy it is"
    )
    assert gel[0.0] * 1e3 < 0.1 and min(gel[1.0], gel[100.0]) * 1e3 > 5.0, (
        f"at the gel's own viscosity the carrying attachment reads {gel[1.0] * 1e3:.1f} and {gel[100.0] * 1e3:.1f} mm "
        f"against the shipped attachment's {gel[0.0] * 1e3:.4f} mm, so the two are not two readings of one pad — one of "
        f"them is a gel being pushed off its own finger"
    )


def _attached_readings(
    rig,
    attachment: str,
    *,
    pressure: float | None = None,
    ascent: float | None = None,
    damping: float | None = None,
) -> dict[str, float]:
    """Returns what one attachment reads on the tier's own press-and-carry scene [m].

    The scene ``_press_attachment`` measures a press on, driven further: the box presses **2 mm** into the coat over
    thirty frames, then is lifted clear, and then the jaw the pad is glued to covers **9.25 mm** — the arm's own motion
    over one control step — over twenty frames.

    **The box is lifted before the carry, and that is not tidiness.** Left in place it is a wall the gel is clamped
    between, and every attachment then reads the wall instead of its own glue: measured, the pinned face and both
    anchored glues all read **0.049-0.050 mm** with the box down and **0.0015 / 0.0019 / 0.0094 mm** with it clear, so a
    carry measured through a press discriminates nothing.

    Args:
        rig: The pad asset.
        attachment: One of :data:`~hardware.sensors.gel.PAD_ATTACHMENTS`.
        pressure: The anchored glue's stiffness per unit area [N/m^3], or ``None`` for the tier's own.
        ascent: How much of one sub-step's residual its multiplier takes up [-], or ``None`` for the tier's own.
        damping: The material's tet viscosity [Pa s], or ``None`` for :data:`ELASTIC_DAMPING`, the viscosity a press is
            read at — a caller states :data:`~hardware.sensors.gel.GEL_VISCOSITY` to read the attachment at the number the
            material ships.

    Returns:
        ``press``, the furthest coat displacement from the gel's rest pose under the push [m]; ``glue``, the furthest a
        **glued** vertex stands from where its own frame puts it [m]; and ``carry``, the furthest a coat vertex ends
        from where the rigid increment of the frame would have carried the shape the gel was in [m].
    """
    material = GelMaterial.from_young(k_damp=ELASTIC_DAMPING if damping is None else damping)
    builder = newton.ModelBuilder()
    jaw = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    kwargs = {} if pressure is None else {"attachment_pressure": pressure}
    if ascent is not None:
        kwargs["attachment_ascent"] = ascent
    pad = add_gel_pad(
        builder,
        rig,
        rot=HALF_TURN,
        bind="finger",
        body_row=jaw,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        material=material,
        attachment=attachment,
        **kwargs,
    )
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()), is_kinematic=True)
    stiffness = material.contact_ke(rig.contact_spacing())
    builder.add_shape_box(
        body=box,
        hx=0.008,
        hy=0.008,
        hz=0.004,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, ke=stiffness, kd=stiffness * material.soft_contact_kd),
    )
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, rig.contact_spacing())
    if attachment == PAD_ATTACHMENT_ANCHORED:
        assert np.all(model.spring_rest_length.numpy() == 0.0), "an anchored pad's tie is the rest length zero"
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=VBD_ITERATIONS,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    pipeline = newton.CollisionPipeline(model)
    states = [model.state(), model.state()]
    assert pad.place(states[0]), "a glued pad is seated before it is pressed"
    rest = states[0].particle_q.numpy().copy()
    control, contacts = model.control(), pipeline.contacts()
    stick = np.asarray(pad.stick.numpy(), dtype=np.int64)
    glued = pad.offset + stick
    coat = rig.fabrication.coat
    mine = slice(pad.offset, pad.offset + pad.count)

    def frame_puts(state):
        """Where the pad's own frame puts each glued vertex [m], which is the anchor's `base`."""
        world = pad.world_frame(state.body_q.numpy()[pad.body_row])
        rows = np.asarray(pad.rest.numpy(), dtype=np.float64)[stick]
        return (world @ np.append(rows, np.ones((rows.shape[0], 1)), axis=1).T).T[:, :3]

    def run(bottom: float, frames: int) -> None:
        for _ in range(frames):
            poses = states[0].body_q.numpy().copy()
            poses[1, 2] = np.float32(bottom + 0.004)
            states[0].body_q.assign(poses.astype(np.float32))
            for _ in range(CREEP_SUBSTEPS):
                if attachment == PAD_ATTACHMENT_ANCHORED:
                    pad.hold(states[0])
                states[0].clear_forces()
                pipeline.collide(states[0], contacts)
                solver.step(states[0], states[1], control, contacts, 1.0 / 2400.0)
                states[0], states[1] = states[1], states[0]
                if attachment == PAD_ATTACHMENT_PINNED:
                    # The pinned pad's own seam: the whole gel by the rigid increment, then the glued face onto the
                    # frame. One per sub-step, which is what the coupled manager's seam does (`deps.newton_pad`).
                    pad.carry_velocity(states[0], 1.0 / 2400.0)
                    pad.follow(states[0])

    for frame in range(30):
        run(0.002 - min(frame, 25) / 25 * 2.0e-3, 1)
    pressed = states[0].particle_q.numpy().copy()
    press = float(np.linalg.norm(pressed - rest, axis=1)[mine][coat].max())
    glue = float(np.linalg.norm(pressed[glued] - frame_puts(states[0]), axis=1).max())

    run(0.020, 5)
    before = states[0].particle_q.numpy().copy()
    frame_before = pad.world_frame(states[0].body_q.numpy()[pad.body_row])
    rigid = frame_before.copy()
    rigid[0, 3] += CARRY_M
    rigid = rigid @ np.linalg.inv(frame_before)
    for _ in range(20):
        poses = states[0].body_q.numpy().copy()
        poses[:, 0] = poses[:, 0] + np.float32(CARRY_M / 20.0)
        states[0].body_q.assign(poses.astype(np.float32))
        run(0.020, 1)
    landed = states[0].particle_q.numpy()
    want = (rigid @ np.append(before, np.ones((before.shape[0], 1)), axis=1).T).T[:, :3]
    return {
        "press": press,
        "glue": glue,
        "carry": float(np.linalg.norm(landed[mine][coat] - want[mine][coat], axis=1).max()),
    }


@pytest.mark.slow
def test_an_anchored_glue_is_a_boundary_the_solver_integrates(rig) -> None:
    """**The third state, measured: a glue the solver carries *and* a boundary a press cannot move.**

    The pinned attachment is exact by construction and costs the gel the glued face's own mass, so a run that needs the
    face *inside* the solve — a viscosity, a contact law, a coupling — cannot have it
    (`test_the_glued_face_has_to_be_a_boundary_while_the_gel_is_solved`). The anchored attachment is the same glue as a
    **force**: the stick vertex keeps its mass, a zero-rest-length spring ties it to a massless anchor on the frame, and
    the dual of an augmented Lagrangian takes up what the spring's finite stiffness leaves
    (:data:`hardware.sensors.gel_attachment.GEL_ATTACHMENT_PRESSURE`). A zero-rest-length spring is not an approximation
    of the soft position constraint a FEM elastomer is glued with — at rest length zero it *is* that constraint,
    ``force = -ke (x - a)`` and ``hessian = ke I``.

    Measured here, all three on the tier's own scene: the pinned face reads **0.0448 mm** of press and **nothing** of
    carry residual — a velocity carry advances the whole gel and the pin then lands the glued face exactly — and the
    anchored glue at the stated pressure reads **0.0448 mm** of the same press and **0.0009 mm** of carry, with the glued
    vertices standing **0.0002 mm** off where their frame puts them. So the boundary is the same one, through a face the
    solver integrates.

    **And the multiplier is what makes a *soft* penalty enough**, which is the measurement that says this is an augmented
    Lagrangian rather than a spring: the same glue at **a tenth** of the stiffness reads the same **0.0448 mm** of press
    and the same order of carry, and the only thing that shows the softer penalty at all is the give — **0.0054 mm**
    against **0.0031 mm**. A half-rest-length-free spring alone at that stiffness reads **0.0466 mm** of press and lets
    the face stand **0.0043 mm** out, which is the gel being shoved off its own frame. Both gives are read at the pair's
    own friction, **0.7071**, which is the mixing law's gel-against-this-indenter: with the gel's own **0.5** written over
    the shape's number instead, the stated glue read **0.0002 mm** and the tenth-stiffness one **0.0097 mm**
    (`test_a_padded_model_does_not_restate_the_scenes_friction`).

    **And the same two attachments at the viscosity the gel actually has.** §14.2 states two refusals of
    ``GEL_VISCOSITY``, the **1.7857e4 Pa s** this material is built with, and *both* are the **attachment's**: a face the
    solver integrates carries the gel but is movable, so a press reads it **15x** too deep
    (`test_the_glued_face_has_to_be_a_boundary_while_the_gel_is_solved`), and the pinned face's coast **multiplies**
    (`test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory`). The anchored glue is the third
    state, and this is the two refusals asked again at that viscosity and answered on the anchored face: the same gel
    carries, and it settles. On the tier's **2 mm** push and the same carry, both attachments read the same press —
    **0.0186** against **0.0192 mm** over this window, and **0.0450 mm** settled at this viscosity against **0.0465 mm**
    at a **1 Pa s** one (:func:`_creep`, §14.2) — so the viscosity costs the *press* nothing at equilibrium. What it
    costs a pinned pad is the carry, and the number is the whole carry: **9.0501 mm** of the arm's **9.25 mm**, a gel that
    stays put while its finger goes, against the anchored glue's **0.0096 mm**.
    """
    pinned = _attached_readings(rig, PAD_ATTACHMENT_PINNED)
    anchored = _attached_readings(rig, PAD_ATTACHMENT_ANCHORED)
    soft = _attached_readings(rig, PAD_ATTACHMENT_ANCHORED, pressure=GEL_ATTACHMENT_PRESSURE / 10.0)
    print(
        f"[glue] a 2 mm push and a {CARRY_M * 1e3:.2f} mm carry: pinned {pinned['press'] * 1e3:.4f} / "
        f"{pinned['carry'] * 1e3:.4f} mm, anchored {anchored['press'] * 1e3:.4f} / {anchored['carry'] * 1e3:.4f} mm "
        f"(glue gives {anchored['glue'] * 1e3:.4f} mm), and the same glue at a tenth of the stiffness "
        f"{soft['press'] * 1e3:.4f} / {soft['carry'] * 1e3:.4f} mm (glue gives {soft['glue'] * 1e3:.4f} mm)"
    )
    assert pinned["glue"] == 0.0 and pinned["press"] * 1e3 == pytest.approx(0.0448, abs=0.002), (
        f"the pinned face reads {pinned['press'] * 1e3:.4f} mm of press, and the number this tier's boundary is stated "
        f"at is 0.0448 mm"
    )
    assert anchored["press"] < pinned["press"] * 1.05, (
        f"the anchored glue reads {anchored['press'] * 1e3:.4f} mm of press against the pinned boundary's "
        f"{pinned['press'] * 1e3:.4f} mm, so it is not the same boundary through a face the solver integrates"
    )
    assert 0.0 < anchored["glue"] < 1.0e-5, (
        f"the stated glue lets a glued vertex stand {anchored['glue'] * 1e3:.4f} mm off its own frame; 'glued' is what "
        f"a press cannot resolve, and this tier's press resolves 0.0448 mm. The bound is **10 um** because the number "
        f"moved with the pair's friction: the gel's own mu written over every shape's made this scene's indenter meet "
        f"the gel at 0.5 instead of the **0.7071** the mixing law gives it, and the same reading was **0.0002 mm** there "
        f"(`tests/hardware/test_gel_material.py::test_a_padded_model_does_not_restate_the_scenes_friction`)"
    )
    assert anchored["carry"] < 5.0e-6, (
        f"over a {CARRY_M * 1e3:.2f} mm carry the anchored glue leaves the coat {anchored['carry'] * 1e3:.4f} mm from "
        f"where the rigid increment would put the shape it was in; the pinned face leaves it {pinned['carry'] * 1e3:.4f} "
        f"mm, and what the tier's own reads subtract is the same order (`docs/04-hardware` §14.5)"
    )
    assert soft["glue"] > anchored["glue"] * 1.3, (
        f"a tenth of the stiffness gives {soft['glue'] * 1e3:.4f} mm against the stated {anchored['glue'] * 1e3:.4f} "
        f"mm, so the stated number is not the stiffness the give is a function of. The ratio is **1.8x** and not the "
        f"**48x** this case read while the gel's own mu was written over every shape's: that write made this scene's "
        f"indenter meet the gel at 0.5 instead of the 0.7071 the mixing law gives it, and the give is the reading that "
        f"moved most with it"
    )
    assert soft["press"] < pinned["press"] * 1.05, (
        f"the multiplier is what makes a soft penalty enough; without it a tenth of the stiffness reads "
        f"{soft['press'] * 1e3:.4f} mm of press against the stated glue's {anchored['press'] * 1e3:.4f} mm, which is "
        f"the spring alone"
    )

    # **The ascent is the one number that is the multiplier's own**, so it is measured rather than asserted: a dual
    # advanced once per sub-step instead of once per solver sweep can only lag, and the lag is exactly the carry
    # residual. The value the tier states is the smallest one at which an anchored glue carries as well as a pinned one,
    # so the ladder's top rung is the case's own `anchored` run rather than a second solve of the same scene.
    ladder = {
        value: _attached_readings(rig, PAD_ATTACHMENT_ANCHORED, ascent=value)
        for value in (0.02, 0.25, 0.5)
    }
    ladder[GEL_ATTACHMENT_ASCENT] = anchored
    print(
        "[glue] and the ascent, at the stated stiffness: "
        + ", ".join(
            f"{value:g} -> {reading['press'] * 1e3:.4f} / {reading['carry'] * 1e3:.4f} mm"
            for value, reading in ladder.items()
        )
        + f", against the pinned face's {pinned['press'] * 1e3:.4f} / {pinned['carry'] * 1e3:.4f} mm"
    )
    lag = [ladder[value]["carry"] for value in (0.02, 0.25, 0.5, GEL_ATTACHMENT_ASCENT)]
    assert all(later < earlier for earlier, later in zip(lag, lag[1:])), (
        f"the carry residual reads {[round(value * 1e3, 4) for value in lag]} mm as the ascent rises, so it is not the "
        f"multiplier's lag that sets it"
    )
    assert ladder[0.02]["press"] * 1e3 == pytest.approx(anchored["press"] * 1e3, abs=0.002), (
        "the press is the multiplier's and not the ascent's: a glue whose dual barely moves holds the same boundary"
    )
    assert ladder[GEL_ATTACHMENT_ASCENT]["carry"] < 5.0e-6 and (
        ladder[0.02]["carry"] > ladder[GEL_ATTACHMENT_ASCENT]["carry"] * 10.0
    ), (
        f"the stated ascent reads {ladder[GEL_ATTACHMENT_ASCENT]['carry'] * 1e3:.4f} mm of carry against a slow dual's "
        f"{ladder[0.02]['carry'] * 1e3:.4f} mm, so the tier's own number is not the one the lag is read at"
    )

    # **And the same two attachments at the viscosity the gel actually has**: the press is the same through either glue
    # and the carry is not, which is what makes the attachment — and not the material — what a carry needs. Two more runs
    # of the scene above, on the same seam, with the material's own number on the gel.
    at_gel = {name: _attached_readings(rig, name, damping=GEL_VISCOSITY) for name in PAD_ATTACHMENTS}
    gel_pin = at_gel[PAD_ATTACHMENT_PINNED]
    gel_glue = at_gel[PAD_ATTACHMENT_ANCHORED]
    print(
        f"[glue] and at the gel's own {GEL_VISCOSITY:.6g} Pa s, on the same scene: "
        + "; ".join(
            f"{name} {reading['press'] * 1e3:.4f} mm of press, {reading['glue'] * 1e3:.4f} mm of give and "
            f"{reading['carry'] * 1e3:.4f} mm of carry"
            for name, reading in at_gel.items()
        )
    )
    assert gel_glue["press"] == pytest.approx(gel_pin["press"], rel=0.1) and gel_glue["press"] < gel_pin["press"] * 1.2, (
        f"the anchored glue reads {gel_glue['press'] * 1e3:.4f} mm of press against the pinned boundary's "
        f"{gel_pin['press'] * 1e3:.4f} mm at the gel's own viscosity, so the viscosity is what the press is read against "
        f"and not the glue"
    )
    assert gel_glue["glue"] < 1.0e-5 and gel_pin["glue"] == 0.0, (
        f"the anchored glue lets a glued vertex stand {gel_glue['glue'] * 1e3:.4f} mm off its own frame at this "
        f"viscosity, against {gel_pin['glue'] * 1e3:.4f} mm for the pinned boundary"
    )
    assert gel_pin["carry"] > 1.0e-3 and gel_glue["carry"] < gel_pin["carry"] / 100.0, (
        f"over the arm's own {CARRY_M * 1e3:.2f} mm carry at the gel's own viscosity the pinned face leaves the coat "
        f"{gel_pin['carry'] * 1e3:.4f} mm from where the rigid increment would put it and the anchored glue leaves it "
        f"{gel_glue['carry'] * 1e3:.4f} mm, so this carry is not the one the glue is what carries the gel through"
    )

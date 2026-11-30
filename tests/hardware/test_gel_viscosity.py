"""The gel's viscosity: the unit it is stated in, the relaxation it sets and the carry it decides.

**The tet damping ``k_damp`` changed unit in the same move, and the conversion it implies is measured and refused.**
1.2.1 read the field as a coefficient against the elastic Hessian, which is a *time* — its own asset class says
"dimensionless" while its ``Model`` array already says ``[Pa s]`` — and the declared Newton reads it as an absolute
viscosity, so the ``0.1`` this tier carried is **0.1 Pa s** here. The gel that number states is ``GEL_RELAXATION`` over
its own shear modulus, **1.7857e4 Pa s**, and that is the number the material is built with: a press at it settles over
**0.79** of the relaxation time it states (`test_a_press_relaxes_over_the_time_the_gels_viscosity_states`), and a coat
carried at it on the tier's own attachment stays on its frame where a **pinned** one keeps **2.2 %** of its frame's
motion at **20** and at **600** sweeps — the same gel the old line read **5.5 %** at, and one the pin cannot carry
(`test_a_carried_coat_keeps_up_with_its_frame_until_the_gels_own_viscosity`). So the number is the material's and the
attachment is what carries it (`docs/04-hardware` §14.2, §14.8).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

import newton

from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer
from hardware.sensors.gel import (
    GEL_RELAXATION,
    PAD_ATTACHMENT_PINNED,
    GelMaterial,
    GelPad,
    add_gel_pad,
    apply_gel_contacts,
)

from _gel_scene import CREEP_SUBSTEPS, HALF_TURN


CREEP_FRAMES = 96
"""Recorded frames the relaxation measurement runs for [-].

``96 * 10 / 2400`` = **0.40 s** of solve, four times the **0.1 s** the gel states, so a press that relaxes over that
time has arrived by the end of the window and the reading it settles at is read from there rather than assumed.
"""


def _creep(rig, material: GelMaterial, *, push_mm: float = 2.0, frames: int = CREEP_FRAMES) -> np.ndarray:
    """Steps the indenter onto the coat in one frame and returns the coat's reading per recorded frame [mm].

    The measurement a *viscosity* has a number for, and the one a settled press cannot make: at equilibrium the metric
    rate is zero, so what the coat settles at is the elastic reading whatever ``k_damp`` is, while *how long* it takes to
    get there is the viscosity over the modulus. The indenter therefore starts where :func:`_pressed` ends — 2 mm past a
    2 mm standoff — so the whole press is a step and the trace is the relaxation.

    Args:
        rig: The pad asset.
        material: The pad's material, whose ``k_damp`` [Pa s] is the number under test.
        push_mm: How far past the standoff the box's bottom face lands [mm].
        frames: Recorded frames to run for [-], each :data:`CREEP_SUBSTEPS` solver steps of 1/2400 s.

    Returns:
        The furthest coat displacement at the end of each recorded frame [mm].
    """
    builder = newton.ModelBuilder()
    add_gel_pad(builder, rig, rot=HALF_TURN, material=material)
    finger = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.002 - push_mm * 1e-3 + 0.004), wp.quat_identity()), is_kinematic=True
    )
    ke = material.contact_ke(rig.contact_spacing())
    builder.add_shape_box(
        body=finger,
        hx=0.008,
        hy=0.008,
        hz=0.004,
        cfg=newton.ModelBuilder.ShapeConfig(mu=1.0, ke=ke, kd=ke * material.soft_contact_kd),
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
    rest = states[0].particle_q.numpy().copy()
    control, contacts = model.control(), pipeline.contacts()
    coat = rig.fabrication.coat
    trace = []
    for _ in range(frames):
        for _ in range(CREEP_SUBSTEPS):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 2400.0)
            states[0], states[1] = states[1], states[0]
        moved = np.linalg.norm(np.asarray(states[0].particle_q.numpy()) - rest, axis=1)
        trace.append(float(moved[coat].max()) * 1e3)
    return np.asarray(trace)


def _relaxation(trace: np.ndarray) -> tuple[float, float]:
    """Returns ``(the reading it settles at [mm], the time it reaches 63 % of it [s])``."""
    settled = float(trace[-16:].mean())
    reached = np.flatnonzero(trace >= 0.63 * settled)
    return settled, (float(reached[0]) * CREEP_SUBSTEPS / 2400.0 if len(reached) else float("nan"))


def test_the_tet_damping_is_stated_in_the_declared_newtons_unit() -> None:
    """**The field is a viscosity and the line this branch started from wrote a time into it.**

    1.2.1 reads ``k_damp`` against the elastic Hessian — its asset class calls the field "dimensionless" and its ``Model``
    array calls it ``[Pa s]``, which is the inconsistency — and the declared Newton builds the tet force as
    ``rest_volume * k_damp * (the metric rate)`` and documents it as "Viscous damping coefficient [Pa s]". So the ``0.1``
    this tier carried meant a **0.1 s** relaxation there and is **0.1 Pa s** here, and the same gel is that relaxation
    over its own shear modulus: **1.7857e4 Pa s**. This is the arithmetic; the two cases beside it measure what the
    conversion does to a press and to a carry, and the second of them is why the **pin** is not the attachment the
    tier's own is (`docs/04-hardware` §14.8).
    """
    k_mu = GelMaterial.from_young().k_mu
    converted = GEL_RELAXATION * k_mu
    assert converted == pytest.approx(1.7857e4, rel=1e-3), (
        f"the gel's own {GEL_RELAXATION:g} s relaxation over its {k_mu:.6g} Pa shear modulus is {converted:.6g} Pa s, "
        f"so the conversion the old field's unit states has moved"
    )
    assert GelMaterial.from_young().k_damp == pytest.approx(converted), (
        f"the material is built with {GelMaterial.from_young().k_damp:.6g} Pa s against the {converted:.6g} Pa s the old "
        f"line's own number converts to, so the field and the conversion are one number and the unit is stated rather "
        f"than worked around"
    )


@pytest.mark.slow
def test_a_press_relaxes_over_the_time_the_gels_viscosity_states(rig) -> None:
    """**The field is a viscosity and not a stiffness: what it decides is a *time*, and the time is ``k_damp / k_mu``.**

    At equilibrium the metric rate is zero, so the reading a press arrives at is the elastic one whatever the viscosity
    is. Measured here on a **2 mm** press stepped on in one frame, the same coat settles at the same reading from
    **0.1 Pa s** to the converted **1.7857e4 Pa s** — five and a half decades apart — while the time it takes to get
    there is the viscosity over the gel's shear modulus:

    ==================  ==============  ==============  ==============
    k_damp [Pa s]       k_damp / k_mu   settled [mm]    reaches 63 %
    ==================  ==============  ==============  ==============
    1                   5.6e-06         0.0465          inside a frame
    1e4                 5.6e-02         0.0462          45.8 ms
    1.7857e4 (the gel)  1.0e-01         0.0446          79.2 ms
    ==================  ==============  ==============  ==============

    so the two are one multiplication apart — **0.79** of the relaxation time at the converted value and **0.82** of it a
    decade below, which is the same factor and not a property of the press. A **1 Pa s** viscosity reaches 63 % inside one
    recorded frame, the whole window being **4.17 ms** per frame, and the reading it settles at is the equilibrium all
    three share: at equilibrium the metric rate is zero, so the press a run reads is the elastic one whatever the
    viscosity is.
    """
    k_mu = GelMaterial.from_young().k_mu
    decade = 1.0e4
    gel = GEL_RELAXATION * k_mu
    read: dict[float, tuple[float, float]] = {}
    for damping in (gel, decade, 1.0):
        read[damping] = _relaxation(_creep(rig, replace(GelMaterial.from_young(), k_damp=damping)))
    print(
        "[relax] a 2 mm press stepped on in one frame: "
        + ", ".join(
            f"{damping:g} Pa s -> {settled:.4f} mm settled, 63 % at {reached * 1e3:.2f} ms"
            for damping, (settled, reached) in read.items()
        )
    )
    spread = max(settled for settled, _ in read.values()) / min(settled for settled, _ in read.values()) - 1.0
    assert spread < 0.10, (
        f"the press settles at {', '.join(f'{settled:.4f} mm at {damping:g} Pa s' for damping, (settled, _) in read.items())}"
        f" — a {spread * 100:.1f} % spread over five decades of viscosity, so the damping is not a static drag on the "
        f"gel and the reading a press arrives at is not the material's"
    )
    tau = gel / k_mu
    assert read[gel][1] == pytest.approx(tau, rel=0.5), (
        f"the coat reaches 63 % of its settled press in {read[gel][1] * 1e3:.1f} ms against the {tau * 1e3:.1f} ms that "
        f"the viscosity over the gel's own `k_mu` states, so the field is not the relaxation time a viscosity is"
    )
    assert read[gel][1] / read[decade][1] == pytest.approx(gel / decade, rel=0.3), (
        f"a decade of viscosity moves the relaxation by {read[gel][1] / read[decade][1]:.2f}x where the two viscosities "
        f"are {gel / decade:.2f}x apart, so what is measured is a property of the press and not of the gel"
    )
    assert read[1.0][1] < tau / 10.0, (
        f"a {1.0:g} Pa s viscosity reaches 63 % in {read[1.0][1] * 1e3:.2f} ms against the {tau * 1e3:.2f} ms the gel's "
        f"own relaxation is — the same multiplication five decades away — which is what makes the field a viscosity "
        f"rather than a stiffness in one"
    )


@pytest.mark.slow
def test_a_velocity_carry_states_the_frames_motion_and_moves_nothing(rig) -> None:
    """The carry a coupling needs when the solver's own contact reads the particles' step.

    A teleport is invisible to a contact law that snapshots the particle's position *after* the carry wrote it, and a
    velocity is not — so the two halves of the attachment are two calls rather than one, and this is the measurement that
    says they are the same rigid increment seen two ways: the frame's motion over ``dt`` becomes
    ``(T(x) - x) / dt`` on every particle of the pad, ``particle_q`` is left exactly where it was, and the *second* call
    with the body where it already is writes zero rather than the motion again.
    """
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    pad = add_gel_pad(
        builder,
        rig,
        bind="finger",
        body_row=body,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        attachment=PAD_ATTACHMENT_PINNED,
    )
    builder.color()
    model = builder.finalize()
    state = model.state()
    assert pad.place(state), "a pad glued to a body is placed before it is ever carried"
    seated = state.particle_q.numpy().copy()

    moved = np.array([0.010, -0.002, 0.003], dtype=np.float64)
    state.body_q.assign(np.array([[moved[0], moved[1], moved[2], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    dt = 1.0 / 600.0
    assert pad.carry_velocity(state, dt)
    assert np.array_equal(state.particle_q.numpy(), seated), "a velocity carry is not a teleport"
    velocity = state.particle_qd.numpy()[pad.slice]
    assert velocity == pytest.approx(np.tile(moved / dt, (pad.count, 1)), rel=1e-5)

    assert pad.carry_velocity(state, dt), "the increment is per call, so a stationary frame still launches"
    assert state.particle_qd.numpy()[pad.slice] == pytest.approx(np.zeros((pad.count, 3)), abs=1e-6), (
        "the body has not moved since the last call, so the frame's velocity is zero"
    )
    assert not pad.carry_velocity(state, 0.0), "a velocity is per unit time, so a zero step writes nothing"
    assert not GelPad(
        name="held", rig=rig, offset=0, count=rig.mesh.n_vertices
    ).carry_velocity(state, dt), "and a pad the world holds has nothing to follow"


def _carried_coat(
    rig, damping: float, *, iterations: int = VBD_ITERATIONS, substeps: int = 10, travel: float = 0.00925
) -> tuple[float, float]:
    """Carries one pad by the velocity its frame's travel implies and returns ``(the coat's advance [m], the travel)``.

    The one measurement a *velocity* carry has to pass and a position write cannot fail: the pad is glued to a body that
    moves one control step's own travel, nothing touches it, and the coat's centroid is read against the frame's. Ten
    sub-steps at ``1/1200 s``, which is the shipped solver's own split.

    Args:
        rig: The pad asset.
        damping: The material's tet viscosity [Pa s].
        iterations: VBD sweeps per sub-step [-], which is what tells a gel a solver cannot carry from one it has not
            converged on.
        substeps: Sub-steps the travel is spread over [-] — each one is one carry call.
        travel: The frame's own travel over the whole window [m].

    Returns:
        ``(the coat's advance [m], the travel [m])``.
    """
    builder = newton.ModelBuilder()
    material = GelMaterial.from_young(k_damp=damping)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    pad = add_gel_pad(
        builder,
        rig,
        bind="finger",
        body_row=body,
        placement=(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])),
        material=material,
        attachment=PAD_ATTACHMENT_PINNED,
    )
    builder.color()
    model = builder.finalize()
    apply_gel_contacts(model, material, rig.contact_spacing())
    solver = newton.solvers.SolverVBD(
        model=model,
        iterations=iterations,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=particle_contact_buffer(model),
    )
    states = [model.state(), model.state()]
    control, contacts = model.control(), model.contacts()
    assert pad.place(states[0]), "a glued pad is placed before it is carried"
    coat = rig.fabrication.coat
    rest = states[0].particle_q.numpy()[pad.slice][coat].mean(axis=0).copy()
    for sub in range(substeps):
        here = travel * (sub + 1) / substeps
        states[0].body_q.assign(np.array([[here, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        pad.carry_velocity(states[0], 1.0 / 1200.0)
        pad.follow(states[0])
        states[0].clear_forces()
        model.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, 1.0 / 1200.0)
        states[0], states[1] = states[1], states[0]
    advance = float(states[0].particle_q.numpy()[pad.slice][coat].mean(axis=0)[0] - rest[0])
    return advance, travel


@pytest.mark.slow
def test_a_carried_coat_keeps_up_with_its_frame_until_the_gels_own_viscosity(rig) -> None:
    """**A carry is only a carry if the gel goes with it — and where the pin stops carrying it is the gel's own number.**

    Writing a velocity is not moving a particle: the solver advances a particle toward an *inertial target*
    (``inertia = pos + vel * dt``), so anything that holds the particle back leaves the pad behind its own frame, and a
    contact law that reads the particle's step over the sub-step then sees no slip. What could hold it back is a drag on
    *relative* motion — and a rigid carry gives every particle the same increment, so this Newton's VBD has almost nothing
    to oppose and the coat follows at **100.0 %** from **0** to **1 Pa s**. The assertion that matters is the first one —
    the gel goes where the carry says it does — and the second records the insensitivity rather than leaving it to be
    re-derived.

    **It is not insensitive for ever, and the band below is where it stops.** The ``0.1`` this tier carried means
    **1.7857e4 Pa s** on the declared Newton (:data:`~hardware.sensors.gel.GEL_RELAXATION`), which is now the number
    :class:`~hardware.sensors.gel.GelMaterial` is built with. Carried at it, over one control step of the arm's own
    **9.25 mm**, a **pinned** coat keeps **2.2 %** of that motion — and the same **2.2 %** at **20** and **600** sweeps,
    so what holds the gel back is the gel and not a solve that has not converged. That is a statement about the *pin*: the
    anchored glue, which is the tier's own attachment, carries the same gel over the same carry to **0.0096 mm**
    (`docs/04-hardware` §14.8). Below it the pin is fine, and this case brackets where it stops being fine:

    ==============  ==========  ==============  ==========  ==========
    k_damp [Pa s]   0.1         1               3           10
    coat keeps      100.0 %     **99.9 %**      99.7 %      98.9 %
    ==============  ==========  ==============  ==========  ==========

    so at **10 Pa s** the pin still keeps **98.9 %** where at the gel's own **1.7857e4** it keeps **2.2 %**: the cliff is
    between the two and it is the attachment's rather than the material's. What the material's own number costs is stated
    with it: **1 Pa s** is a relaxation time of **5.6e-6 s** against a **1/1200 s** sub-step, which is a gel this tier
    does not state (`docs/04-hardware` §14.2).

    **The sweep and the band are one scene**, which is why they are one case: a carry per viscosity, each read once, and
    the two claims are two readings of those runs rather than two sets of them.
    """
    low = (0.0, 1.0e-4, 1.0e-2, 1.0e-1, 1.0)
    band = (1.0e-1, 1.0, 3.0, 1.0e1)
    kept: dict[float, float] = {}
    travel = 0.0
    for damping in sorted(set(low) | set(band)):
        advance, travel = _carried_coat(rig, damping)
        kept[damping] = advance / travel
    print(
        "[carry] the coat keeps "
        + ", ".join(f"{share * 100:.1f} % at k_damp {damping:g}" for damping, share in kept.items())
        + f" of its frame's own {travel * 1e3:.2f} mm step"
    )
    assert kept[1.0] > 0.99, (
        f"a pad carried by the velocity its frame's motion implies kept {kept[1.0] * 100:.1f} % of that motion, so "
        f"the gel is not going where the carry says it is"
    )
    assert min(kept[damping] for damping in low) > 0.99, (
        "every value in this sweep follows the frame, which is what makes the value a pad is built with a choice the "
        "*carry* sets rather than one the sweep does: the band it is bracketed by is in the same dict, and its top is "
        "where the pin starts to lose the gel"
    )

    # **And where the pin stops carrying it, on the same scene.**
    converted = GEL_RELAXATION * GelMaterial.from_young().k_mu
    counts = (20, 600)
    stalled = {count: _carried_coat(rig, converted, iterations=count)[0] / 0.00925 for count in counts}
    print(
        f"[carry-band] at the converted {converted:.6g} Pa s the coat keeps "
        + ", ".join(f"{share * 100:.1f} % at {count} sweeps" for count, share in stalled.items())
    )
    assert kept[1.0] > 0.995, (
        f"a pinned coat keeps {kept[1.0] * 100:.1f} % of its frame's motion at {1.0:g} Pa s, so the band this case is "
        f"bracketed by has moved"
    )
    assert kept[1.0e1] < kept[1.0], (
        f"ten times that viscosity keeps {kept[1.0e1] * 100:.1f} % against {kept[1.0] * 100:.1f} %, so the band's top is "
        f"no longer where the pin starts to lose the gel"
    )
    assert max(stalled.values()) < 0.05, (
        f"the conversion the old field's number states carries the coat "
        f"{max(stalled.values()) * 100:.1f} % of the way, so it would not leave the pad behind its finger"
    )
    assert max(stalled.values()) - min(stalled.values()) < 0.005, (
        f"the coat keeps {', '.join(f'{share * 100:.2f} % at {count}' for count, share in stalled.items())} of its "
        f"frame's motion at the converted viscosity, so what holds it back moves with the sweep count and this is a "
        f"solve that has not converged rather than a gel that cannot be carried"
    )

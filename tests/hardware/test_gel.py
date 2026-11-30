"""The gel in a Newton model: a pad's body, its material, and the press a coat's deformation comes from.

`docs/04-hardware` §14.2 states the design. What this file pins is that the pad is a *soft body in Newton* rather than a
mesh in a file — the four claims a solver tier has to make and none of which a picture shows:

* **the model is the asset.** A pad of 98 vertices becomes 98 particles in one call, and the slice a renderer reads back
  is that pad and not another soft body's.
* **the stick mask is the attachment.** Those particles do not move while the rest of the coat does, which is what makes
  a pad a sensor glued to a finger rather than a block of gel lying in the world.
* **a press deforms the contact face, and the deformation is the physics' and not a pose's.** This is the whole reason a
  pad needs its own state instead of forward kinematics: the same finger pose gives a different coat (`docs/11-recording`
  §9).
* **the conversion is the material.** A Young's modulus and a Poisson ratio become the two Lamé parameters VBD takes, and
  the two are *not* the pair they came from — a port that copied them would be wrong by a factor of three.

The numbers here are the ones `docs/04-hardware` §14.2 states: a rigid box closing a **2 mm** standoff onto the coat makes
a **0.5 mm** overlap — the particle radius, which is what the overlap *is* — and at ``soft_contact_ke = 1e3`` the contact
carries all but a tenth of it, so the coat reads **0.0465 mm**. That is the finding a study needs, and it is a measurement
rather than a parameter.

**Two constants here are damping, the move changed the unit of both, and neither is re-fitted.**
``soft_contact_kd`` is ``kd / dt`` on the declared Newton where VBD on the line this branch started from built
``kd * ke / dt`` — Newton's own 1.2.1 docstring names the difference, "multiplied by ``ke`` as a relative damping factor
by VBD", and the declared Newton drops the clause. So the material states the number **as that ratio** — which is what
survives a change of a coat's spacing — and ``apply_gel_contacts`` multiplies it out to the coefficient the model is
handed: at this pad's own ``contact_ke``, the shipped **1e-2** is the **10 N s/m** the old line's ``1e1`` read as an
absolute, and the coat settles at its elastic equilibrium instead of being dragged. Porting the value instead drags the
press to **0.482 mm** on a bare pad, so the constant keeps the declared Newton's reading and the bare-pad press is what
moved; `test_a_press_reads_the_coat_and_the_levers_a_press_is_read_against` measures both ends.

**The scene is what a solve costs, so a case here is a pipeline of one and every reading of it is a reading of that
run**: the press case makes its four readings of one press, the carry case reads one sweep for both of its claims, the
coast case fills its whole table from one set of runs, the anchored-glue case reads its press-and-carry scene at
both viscosities and every attachment on it, and the shear case reads its count sweep, the load's own line and the
material's own viscosity off three sweeps of one body. The light cases — the material's conversion, the tet damping's
unit, the builder's own statements, the pair a gel meets — call a function or a builder and no solver, and stay small. No
case solves a scene another case has already solved.

**This file is the press; the subject is split across the files beside it.** The material's conversion and the
builder's own statements are `test_gel_material.py`, the viscosity's unit, its relaxation and the carry it decides
`test_gel_viscosity.py`, the coast `test_gel_coast.py`, the glued face and the anchored glue `test_gel_glue.py`,
and the shear `test_gel_shear.py`; the scene they all state the same way is `_gel_scene.py`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

import newton

from deps.newton_pad import VBD_ITERATIONS, particle_contact_buffer
from hardware.sensors.gel import GelMaterial, add_gel_pad, apply_gel_contacts
from hardware.sensors.vbts import PadState, VbtsRenderer

from _gel_scene import ELASTIC_DAMPING, HALF_TURN


@pytest.mark.slow
def test_a_press_reads_the_coat_and_the_levers_a_press_is_read_against(rig) -> None:
    """The coat under a press, and the three levers a press's own reading is stated against.

    Four claims on one press scene, because they are four readings of one solve — the indentation a closed standoff
    makes and the glued face it leaves alone, that the same solve is what a renderer's rays are handed, that the overlap
    *is* the particle radius, and that the contact damping is a ratio written out to the absolute coefficient Newton
    reads — and each of them otherwise builds the scene's own 300 sub-steps to make one.

    **The claim a tactile sensor exists for is the first.** The pad is held at its own frame with the contact face up (a
    half turn about ``x``), a kinematic box comes down onto it, and the coat moves while the stick mask does not.
    Measured, a **2 mm** standoff closed onto the coat indents it **0.0465 mm** at the defaults: the box's own overlap is
    the **0.5 mm** the particle radius reaches past the coat's rest plane, and the contact carries the other 0.45 mm,
    which is why the contact stiffness and not the push is the number a study fits.

    * **The renderer's half.** The pad frame is the half turn the body was added with, so the rays travel up into the
      contact face — and the indentation the solve produced is what the depth plane reports. Nothing is re-simulated to
      draw it.
    * **The radius is the overlap.** The box's bottom face ends on the coat's rest plane whatever the radius is, so the
      radius is the whole of the geometric overlap and the coat's own reading is what the contact spring leaves it. A
      radius eight times larger reads an eight times deeper coat, which is the measurement that says a pad's sensitivity
      is *this* constant rather than a resolution: measured, **0.0183 mm** at 0.2 mm, **0.0465 mm** at 0.5 mm and
      **0.1537 mm** at 1.5 mm. This file's pad is Taccel's own mesh (:data:`PAD`), so these are the coarse readings by
      construction: ``tools/diag_tactile.py`` measures the same three levers on the shipped lattice and reads
      **0.0216 / 0.0596 / 0.1650 mm**, which is a property of that coat's spacing and not of the constant. The **0.5 mm**
      entry is the default material's own radius, so it is the press above rather than a second solve.
    * **The damping is a ratio.** Newton's particle-rigid damping Hessian is ``kd / dt``; on the line this branch started
      from it was ``kd * ke / dt`` and ``kd`` was itself the relative factor. Stated as a ratio the number survives a
      change of the coat's spacing — which is what a lattice needs — and ``hardware.sensors.gel.apply_gel_contacts`` is
      where it becomes the coefficient. So what is measured here is the pair of *absolute* coefficients, driven through
      the ratio: at this pad's own ``contact_ke``, the shipped **1e-2** is the **10 N s/m** the old line's ``1e1`` read
      as an absolute, and the old *relative* factor read as an absolute — **1e4 N s/m** — is the number the branch
      recorded at **0.482 mm**, which is why it is not the shipped one.
    """
    pad, _, _, states, initial = _pressed(rig, push_mm=2.0, frames=30)
    moved = np.linalg.norm(np.asarray(states[0].particle_q.numpy()) - initial, axis=1)
    coat = rig.fabrication.coat
    stick = rig.fabrication.stick
    assert moved[coat].max() * 1e3 == pytest.approx(0.0465, abs=0.01), "a closed 2 mm standoff indents the coat 0.0465 mm"
    assert moved[stick].max() == 0.0, "the glued face is held, which is what `stick` means"
    assert np.all(np.isfinite(states[0].particle_q.numpy())), "the solve is stable at this stiffness and step"
    assert np.abs(states[0].particle_q.numpy() - initial).max() < 0.01, "and the pad is still a pad-sized object"

    # **And the same solve is what a renderer's rays are handed**: the physics publishes a slice and the renderer reads
    # a depth plane off it, with nothing re-simulated to draw it.
    rotation = wp.quat_to_matrix(wp.quat(*HALF_TURN))
    frame = np.eye(4)
    frame[:3, :3] = np.asarray(rotation).reshape(3, 3)
    state = pad.pad_state(states[0].particle_q, frame)
    assert isinstance(state, PadState)
    assert state.vertices.shape == (rig.mesh.n_vertices, 3)
    assert frame[:3, :3] @ np.array([0.0, 0.0, 1.0]) == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)

    renderer = VbtsRenderer(rig, device="cuda:0")
    depth = renderer.depth(state)
    rest = renderer.depth(PadState.at_rest(rig, frame))
    assert rest.max() < 1e-6, "before the press the contact face is the ray grid's own plane"
    assert depth.max() * 1e3 > 0.02, "and after it, the coat has moved into the rays"
    assert depth.max() <= renderer.grid.depth_clip

    # **The radius: the overlap a press makes *is* the particle radius, and the coat reads a tenth of it.** The box's
    # bottom face ends on the coat's rest plane whatever the radius is, so the radius is the whole of the geometric
    # overlap and the coat's own reading is what the contact spring leaves it.
    radii = {5.0e-4: float(moved[coat].max()) * 1e3}  # the press above is the default material's own radius
    for radius in (2.0e-4, 1.5e-3):
        _, _, _, states, initial = _pressed(
            rig, push_mm=2.0, frames=30, material=replace(GelMaterial.from_young(k_damp=ELASTIC_DAMPING), particle_radius=radius)
        )
        moved = np.linalg.norm(np.asarray(states[0].particle_q.numpy()) - initial, axis=1)
        radii[radius] = float(moved[coat].max()) * 1e3
    assert radii[2.0e-4] == pytest.approx(0.0183, abs=0.005), "0.2 mm of radius reads 0.0183 mm of coat"
    assert radii[5.0e-4] == pytest.approx(0.0465, abs=0.01), "the shipped 0.5 mm reads 0.0465 mm"
    assert radii[1.5e-3] == pytest.approx(0.1537, abs=0.02), "and 1.5 mm reads 0.1537 mm"
    assert radii[1.5e-3] / radii[2.0e-4] > 8.0, "so the radius is the lever, and it is not a resolution"

    # **The damping: ``soft_contact_kd`` is stated against the stiffness and written as the absolute ``[N s/m]`` Newton
    # reads.** Both ends are measured from the pair of *absolute* coefficients, driven through the ratio.
    spacing = rig.contact_spacing()
    stiffness = GelMaterial.from_young().contact_ke(spacing)
    read = {}
    for absolute in (1.0e1, 1.0e4):
        _, _, _, states, initial = _pressed(
            rig,
            push_mm=2.0,
            frames=30,
            material=replace(GelMaterial.from_young(k_damp=ELASTIC_DAMPING), soft_contact_kd=absolute / stiffness),
        )
        moved = np.linalg.norm(np.asarray(states[0].particle_q.numpy()) - initial, axis=1)
        read[absolute] = float(moved[coat].max()) * 1e3
    print("[damping] " + ", ".join(f"{kd:g} N s/m -> {v:.4f} mm" for kd, v in read.items()))
    assert read[1.0e1] == pytest.approx(0.0465, abs=0.01), "the shipped 10 N s/m settles at the elastic equilibrium"
    assert read[1.0e4] == pytest.approx(0.482, abs=0.02), "and the old relative factor read as absolute drags it to 0.482"


def _pressed(rig, *, push_mm: float, frames: int, material: GelMaterial | None = None):
    """Builds one pad, one kinematic indenter and a VBD solver, and drives the indenter into the contact face.

    The pad is added with a half turn about ``x``, which puts its contact face at the world origin facing up, so an
    indenter descending from above presses the coat. The loop is Newton's own — clear the forces, collide, step, swap the
    states — and the collision goes through a **``CollisionPipeline``** rather than ``Model.collide``: the declared
    Newton deprecates the model's own two calls in favour of the pipeline's (``Model.contacts()`` and ``Model.collide()
    are deprecated``), and the pipeline is what the framework's coupled manager holds per substep.

    Args:
        rig: The pad asset.
        push_mm: How far the box's bottom face travels, from a 2 mm standoff onto the coat's rest plane [mm].
        frames: Control steps the press is applied over [-].
        material: The pad's material, or ``None`` for :meth:`~hardware.sensors.gel.GelMaterial.from_young`'s defaults.
            Every constant a press can be read against is on it, so a caller states one here rather than editing a module.

    Returns:
        ``(pad, model, solver, states, rest)``: the pad's handle, the model, its solver, the two alternating states —
        ``states[0]`` is the current one — and the particles' **world** positions before the press, which is what a
        displacement is measured against (the asset's own vertices are in the pad's frame, and the body was added rotated).
    """
    rotation = wp.quat(*HALF_TURN)
    builder = newton.ModelBuilder()
    material = material if material is not None else GelMaterial.from_young(k_damp=ELASTIC_DAMPING)
    pad = add_gel_pad(builder, rig, rot=HALF_TURN, material=material)
    finger = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.006), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(
        body=finger,
        hx=0.008,
        hy=0.008,
        hz=0.004,
        cfg=newton.ModelBuilder.ShapeConfig(
            # **Both halves of the pair are the gel's own.** Newton builds a particle contact out of the model's number
            # and the shape's (`soft.body_particle_contact_penalty_k` averages them), so an indenter left on Newton's
            # defaults would press this gel with half of somebody else's stiffness. And the damping is the *absolute*
            # coefficient in that pair, which is why the ratio the material states is multiplied out here.
            mu=1.0,
            ke=material.contact_ke(rig.contact_spacing()),
            kd=material.contact_ke(rig.contact_spacing()) * material.soft_contact_kd,
        ),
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
    for frame in range(frames):
        bottom = 0.002 - min(frame, frames - 5) / (frames - 5) * push_mm * 1e-3
        states[0].body_q.assign(np.array([[0.0, 0.0, bottom + 0.004, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
        for _ in range(10):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 2400.0)
            states[0], states[1] = states[1], states[0]
    return pad, model, solver, states, rest

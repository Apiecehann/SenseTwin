# 04 Hardware — the two glues a pad may be held by, and the third state between them

This is `tactile.md`'s family **§14.8**, in its own file because `tactile-sensor.md` — which states §14.6, the entry a
task declares — reached its line limit. The section number is stated by `tactile.md`; §14.5 is what a pad's *glue* is
([tactile-run.md](tactile-run.md)), and this file is the two attachments it names and the state between them.

## What the field was, and what it could not be

A pad is glued to a jaw, and `docs/04-hardware` §14.5 states the attachments it may name. One of them is the **pin**: a
**stick particle has no mass**, so nothing integrates it, and `deps.newton_pad.carry_pads` writes the whole gel by the
rigid increment its frame has covered and then writes the stick vertices onto the frame. That is a **boundary** of the
solve, exact by construction in both directions a press can ask about — and it costs the gel the glued face *as a body*:
no mass, no velocity, nothing a viscosity, a contact law or a coupling can read. §14.5's own carry rework needs that face
inside the solve, and every attempt to put it there was refused by measurement: a face the solver integrates is a face a
press moves (**0.6670 mm** against **0.0448 mm**), and a heavier one does not help (**0.6674 mm** at a hundred times the
mass). The conclusion the field drew was that VBD integrates a particle exactly when its mass is positive, so there is no
state between "immovable and separate from the gel" and "carried and part of it".

**There is one, and it is the state an augmented Lagrangian is for.** The mistake was looking for it in the particle's
**mass** — a Dirichlet boundary and an integrated body are the only two things a mass can say. The third state is a
particle that keeps its mass, stays in the solve, and is held by a **constraint** instead: a spring to a target that is
written per sub-step, plus the multiplier that takes up whatever the spring's finite stiffness leaves.

## The anchored attachment

`hardware.sensors.gel_attachment.PAD_ATTACHMENT_ANCHORED` — what a pad states as `attachment: anchored`, and what
`hardware/sensors/gel.add_gel_pad` builds:

- **one massless particle per stick vertex**, which Newton's own words for are "a 'kinematic' particle that is not
  subject to dynamics" (`ModelBuilder.add_particle`) and which VBD skips in its predictor *and* in its local solve;
- **one spring between them whose rest length is zero.** A spring with no rest length is `force = -ke (x - a)` and
  `hessian = ke I` — a *linear three-degree-of-freedom* tie, which is exactly the soft position constraint a FEM
  elastomer is glued with (`libuipc`'s `SoftPositionConstraint`, whose energy, gradient and Hessian this reproduces term
  for term). `add_spring` would otherwise state the distance the builder happened to place the two at, so
  `add_gel_pad` overwrites it;
- **the mass the mesh gave the glued face**, which a pinned pad zeroes and this one does not. That is the whole
  difference: a face the solver integrates;
- and **a multiplier per glue line**, advanced and spent by one kernel.

`hardware.sensors.gel_attachment.hold_kernel` is that kernel, and its two lines are the algebra. The multiplier of an
augmented Lagrangian is exactly a **shift of its constraint's target** — a spring at `a` pulls with `-ke (x - a)`, the
force of `0.5 ke |C|^2 + lam.C` is `-ke C - lam`, and the two agree at `a = base - lam/ke` — so the kernel stores
`lam/ke` as a displacement and writes the anchor at `base` **plus** it. The dual's ascent `lam <- lam + ke C` becomes
`u <- u - C`, one line more.

**And the position is not a convenience, it is the only realization that works.** Writing the same multiplier into
`state.particle_f` — the obvious half of the algebra — is NaN at a *tenth* of this stiffness at an ascent of 1, because
an explicit force's increment is bounded by `ke dt^2 / m` where a target's is bounded by nothing. It is also unreachable:
the coupled manager zeroes `particle_f` **inside** every sub-step, after the seam a run's own hold runs on.

## What it measures

On the tier's own scene — a **2 mm** push from a rigid box, then the box lifted clear, then the jaw the pad is glued to
covering the arm's own **9.25 mm** — three readings, and the third is the one the box must be out of the way for: left in
place it is a wall the gel is clamped between and every attachment then reads the wall
(`tests/hardware/test_gel_glue.py::_attached_readings`).

| attachment | press [mm] | glue give [mm] | carry residual [mm] |
|---|---|---|---|
| pinned (ships) | 0.0448 | 0 (by construction) | 0.0000 |
| **anchored, stated glue** | **0.0448** | **0.0002** | **0.0009** |
| anchored, glue at a tenth | 0.0448 | 0.0097 | 0.0005 |

`GEL_ATTACHMENT_PRESSURE` = **1.6436e10 N/m^3** on Taccel's own mesh, which is **554 times**
`GEL_CONTACT_PRESSURE`; `GEL_ATTACHMENT_ASCENT` = **1.0**.

**Three things that table says.** The anchored glue is the pinned boundary's own press to four digits, with the glued
vertices integrated — the state §14.5 could not reach. The multiplier is what makes a **soft** penalty enough: at a tenth
of the pressure the press is still 0.0448 mm and the only thing that shows the softer spring is the give, 0.0097 mm
against 0.0002 mm. And the carry residual is the **multiplier's lag** and nothing else — it is the one reading the ascent
sets, falling over the same scene from **0.0431 mm** at an ascent of **0.02** to **0.0028 mm** at **0.5** and
**0.0009 mm** at **1.0**, while the press stays 0.0448 mm throughout. That is why 1.0 is where the tier states it: it is
the smallest ascent at which the anchored glue carries as well as the pinned face does.

**What it is not, and which one the tier is.** The glue is a *penalty*, so it is a give: a fifth of a micron where the
pin's Dirichlet boundary has none, and 0.9 um of lag over a 9.25 mm carry where the velocity-carry-plus-pin has none. A
run that cannot afford either states `attachment: pinned` and gets the boundary back — the pin is still one of the two, and
§14.2's first numbers are still *its* — but **the tier's own is the anchored glue**, because this is the state §14.5's
viscosity question was blocked on and a pad on a finger is glued. `hardware.sensors.gel_attachment.pad_attachment` is where
that is decided: a pad that states nothing and is glued to a body gets the anchor, and a pad the **world holds** gets the
pin, because an anchor is written *from* a frame and that is the one pad with none. It is stated here rather than assumed
because the two attachments read the same press and differ by a micron.

**Every number above is `tests/hardware/test_gel_glue.py::test_an_anchored_glue_is_a_boundary_the_solver_integrates`**, which
measures all three arms on that scene and fails if any of them moves; what a pad *is* before any solve, and which of the
two the builder was told, is
`tests/hardware/test_gel_material.py::test_a_pad_states_which_attachment_holds_it`.

## What the glue is for, at the viscosity the gel actually has

The material states the gel's own **1.7857e4 Pa s** (`docs/04-hardware` §14.2), and what that number costs is the **pin**:
carried and then held still at it, the pinned coat's displacement from its frame does not settle, it **multiplies**. This
is the same measurement on the anchored face, carried through the arm's own **9.25 mm** over ten sub-steps and then held
for 300:

| the glued face | at the stop | +30 | +100 | +300 |
|---|---|---|---|---|
| pinned | 67.785 um | 300.693 um | 1045.993 um | 2669.265 um |
| anchored, frame lent as well | 924.754 um | 0.359 um | 0.552 um | 0.753 um |
| **anchored** (E) | 924.764 um | 0.593 um | 0.681 um | 0.791 um |
| pinned, teleported instead | 375.659 um | 6680.166 um | 43995.453 um | 2818.000 mm |

The pinned coat **multiplies by 39** across the window; the anchored one is flat from the thirtieth sub-step on. The
**924 um** both anchored arms read *at* the stop is the arm's own step and not a defect — a dual advanced once per
sub-step has exactly that one sub-step of the frame's motion to take up, and it has by the check.

**Two controls, because "this damping is too stiff" is a different finding from "the pin".** Stating the frame's motion
as a velocity *as well* leaves the anchored coast at **0.753 um** against **0.791 um**, so the seam's own advection is not
what a coast is the damping's answer to. Carrying the gel by **teleporting** every vertex instead — exact, and the one
formulation that asks the damping for nothing — is far **worse** than the pin, **2818 mm** against **2669 um**, so moving
the gel exactly is not the answer either. What separates the rows is only whether the glued face is a **boundary** the
state is written into or a **body** the solve carries.

**And on a press the viscosity costs nothing, which is the half that makes it worth stating.** At equilibrium a metric
rate is zero, so the anchored glue reads **0.0192 mm** against the pinned boundary's **0.0186 mm** over that scene's
**0.125 s** window, and **0.0450 mm** against **0.0465 mm** settled (§14.2) — so the viscosity is not what a settled press
is read against. What it costs a *pinned* pad is the whole
carry: **9.0501 mm** of the arm's **9.25 mm** — a gel that stays where it was while its finger goes — against the anchored
glue's **0.0096 mm**.

**Every number here is
`tests/hardware/test_gel_coast.py::test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory` — the
table and the three controls — or
`tests/hardware/test_gel_glue.py::test_an_anchored_glue_is_a_boundary_the_solver_integrates`, which reads both attachments of
the press-and-carry scene at the same viscosity**, on the tier's own scene at the viscosity `GEL_VISCOSITY` names.

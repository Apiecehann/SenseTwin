# 04 Hardware — the solver: the body is ours to build and Newton's to integrate

This is `tactile.md`'s **§14.2**, in its own file because that document reached its line limit; the section number is
stated by `tactile.md` and the family `§14` is stated there too.

**The solver is Newton's, and this tier writes none.** What it writes is the **body**: `add_gel_pad` puts the asset into a
`ModelBuilder` with one `add_soft_mesh` call, sets the two Lamé parameters, and attaches it to its body by the pad's
**attachment** — the tier's own is the anchored glue, one massless anchor and one zero-rest-length spring per stick vertex,
and the other is the pin, which gives every `stick` particle **zero mass** the way Newton's own `add_soft_grid`'s `fix_*`
flags pin an edge and what VBD reads as a particle that is not integrated
(`hardware.sensors.gel_attachment.pad_attachment`, §14.5, §14.8). **This section's numbers are the *pinned* boundary's**:
they are what it was measured with, and §14.8 is what the anchored glue reads against them. The pinned moving half is
written too, because the declared Newton has no per-particle kinematic target for VBD: a stick particle is one nothing
integrates, so the run states the frame's motion itself — the **velocity** of every vertex over each sub-step, from the pose
of the body the pad is glued to, which is what lets the solver's own contact see the pad slide (§14.7).

**The material is a conversion, not a copy.** Taccel states `E = 5e5 Pa` and `nu = 0.4`; VBD takes the Lamé parameters, so
`k_mu = E / (2 (1 + nu))` = **1.786e5 Pa** and `k_lambda = E nu / ((1 + nu) (1 - 2 nu))` = **7.143e5 Pa**. `k_damp` has no
Taccel counterpart at all, and the one this tier carries is not a port either: the field's **unit moved between the two
Newtons**, and the number did not move with it.

**`k_damp` is a viscosity on the declared Newton and a coefficient against the stiffness on 1.2.1, so the number is the
conversion.** 1.2.1 documents the field as a "Rayleigh damping coefficient [-] (dimensionless)" on the asset and builds
`P_damp = damping * H * F_dot` with `hessian *= (1 + damping / dt)` — a *time* — while its own `Model` array already
documents the same numbers as `[Pa s]`. The declared Newton says `[Pa s]` everywhere and builds the force that way
(`rest_volume * k_damp * (the metric rate)`), so the field is a relaxation time over a modulus: ported unchanged, this
tier's `0.1` would be **0.1 Pa s**, and the gel it states is `0.1 s * 1.78571e5 Pa` = **1.7857e4 Pa s** — which is also the
magnitude a silicone gel has, a 0.3 loss factor at 1 Hz on this modulus being **8.5e3 Pa s**.
:data:`~hardware.sensors.gel_material.GEL_VISCOSITY` is that number and it is what
:class:`~hardware.sensors.gel_material.GelMaterial` is built with.

**And the refusals that number meets are the *glue's*, which is why the tier's own glue is the one that carries it.**
Carried at **1.7857e4 Pa s** over one control step of the arm's own **9.25 mm**, a **pinned** coat keeps **2.2 %** of its
frame's motion — and the same **2.2 %** at **20** and at **600** VBD sweeps, so it is the gel and not a solve that has not
converged; the same gel read **5.5 %** at `1e-1` on the line this branch started from. Below it the pin is fine —
**99.9 %** at **1 Pa s** and **98.9 %** at ten times that — so the cliff is between there and the gel's own, and it is the
attachment's rather than the material's
(`tests/hardware/test_gel_viscosity.py::test_a_carried_coat_keeps_up_with_its_frame_until_the_gels_own_viscosity`). The anchored glue has no
cliff: it carries the same gel over the same carry to **0.0096 mm** and settles it, and it is the tier's own attachment
(`hardware.sensors.gel_attachment.pad_attachment`, §14.5, §14.8).

**And stating the gel's own number costs the press nothing, which is what makes it free to state.** At equilibrium the
metric rate is zero, so a settled press cannot see the viscosity at all — a 2 mm push settles at **0.0465 mm** at
**1 Pa s**, **0.0462 mm** at **1e4** and **0.0446 mm** at **1.7857e4**, a **4 %** spread over four and a half decades —
while the time it takes to arrive is the viscosity over the modulus: **5.6e-6 s** at **1 Pa s**, **45.8 ms** at **1e4** and
**79.2 ms** at **1.7857e4** — **0.82** and **0.79** of what each states
(`test_a_press_relaxes_over_the_time_the_gels_viscosity_states`).

**The glue the number needs is a constraint and not a free face, and that is the second thing it refuses.** A face the
solver integrates is the one attachment a carry stays rigid with — a massless particle is one `forward_step`
leaves where it found it — but a glued face that is *only* a face is also the pad's **boundary**, and a boundary the solver
may move is one the gel can move. Measured on the same **2 mm** push, the shipped massless face indents the coat
**0.0448 mm** where a face carrying the gel's own mass reads **0.6670 mm** — **15x** softer, because a nearly
incompressible gel with a free mounting face escapes backwards instead of being confined by its finger — and at the gel's
own viscosity the carrying attachment is shoved **65.7 mm** off its own frame inside the same push. **And a heavier face
does not buy it back**, which is what closes the question rather than leaving one alternative open: a glued face is bonded
to the *finger*, so its inertia is the finger's and a hundredfold mass is the honest model of that, and it reads **0.6674
mm** against the gel's-mass **0.6670 mm** and **68.1 mm** against **65.7 mm** at the gel's own viscosity — no smaller and
no better, because what a press pays for is the boundary being **movable at all** and not how heavy it is
(`tests/hardware/test_gel_glue.py::test_the_glued_face_has_to_be_a_boundary_while_the_gel_is_solved`). And carried on that
attachment the coat does not settle — **it multiplies**: held still after the arm's own **9.25 mm**, its displacement from
the frame reads **67.8 um** at the moment the frame stops, **300.7 um** thirty sub-steps later, **1.05 mm** at 100, **2.67
mm** at 300, **7.63 mm** at 600 and **25.6 mm** after a second, about **3x** every 300 sub-steps. **It is the model's and
not the trajectory's**: stopping a frame at 1.11 m/s in one sub-step is a shock whose ringing decays over the gel's own
relaxation time — this window exactly — and *easing* it to rest over twenty sub-steps across the same 9.25 mm reads the
same to five figures at the check (**300.688 um** against **300.693 um**); five times the sweeps also leaves it further
out, so it is what the solve converges *to*. And no choice of face moves it: a face of a hundred times the gel's own mass
ends within **2 %** of one carrying the gel's own
(`test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory`). `damping * (C - C_prev) / dt` is a penalty of
stiffness `damping / dt` on a sub-step's change of metric, and that penalty is **600x** the material's own elastic
stiffness at this step. **So a gel run at the viscosity it actually has needs a glue that is a constraint rather than a
boundary** — which is the anchored attachment the tier ships (§14.5, §14.8) — and the free face is what that glue exists
instead of; Newton's kernel is not where this is paid.

**And both refusals turn out to be the *pin's*, which is the measurement that makes the number statable at all.** Held by
the state between the two — E's anchored glue, a face the solver integrates and a constraint holds (`docs/04-hardware`
§14.8) — the same gel over the same carry and at the same **1.7857e4 Pa s** is **carried and settles**: the coast this
section measures as a multiplication is flat, **0.593 um** thirty sub-steps past the stop and **0.791 um** at the end of
the window against the pinned coat's **300.7 um** and **2.67 mm**, and on the press-and-carry scene the pinned face leaves
the coat **9.0501 mm** from where the rigid increment would put the shape it was in — the whole of the arm's own **9.25
mm** — where the anchored glue leaves **0.0096 mm**. **The press is the same either way, which is what a viscosity is**:
at equilibrium a metric rate is zero, so the two attachments read **0.0192** against **0.0186 mm** over that scene's
**0.125 s** window and **0.0450** against **0.0465 mm** settled, so the viscosity is not what a settled press is read
against. So **the viscosity a pad may be built with is a function of its attachment**: **1 Pa s** under the pin, and the
gel's own **1.7857e4 Pa s** — :data:`~hardware.sensors.gel_material.GEL_VISCOSITY`, which is what this section's
conversion has been about — under the anchor, which is the tier's own
(`tests/hardware/test_gel_coast.py::test_a_coast_at_the_gels_own_viscosity_is_the_attachment_and_not_the_trajectory`,
`tests/hardware/test_gel_glue.py::test_an_anchored_glue_is_a_boundary_the_solver_integrates`). **Which of the
two a pad is built with is a field of its entry** — ``gel_viscosity`` [Pa s], left out for the material's own
(:func:`hardware.sensors.tactile.pad_spec`, §14.6) — because the two answer *different* runs. A **reading**: a smaller one
is what a scene states when what it reads is a press that has to have **arrived**, since a settled press cannot see the
viscosity and a pad that reads *nothing* has stopped — at the gel's own the coat is still flowing when it does.

**And a *carry*, which is the same penalty this section has just been about.** The damping that refuses a free mounting
face is a stiffness of ``k_damp / dt`` on one sub-step's change of metric, so a coat built at the material's own carries
**600x** its own elasticity at this scene's sub-step — and what that costs is not the glue but the *object*: measured on the
coupled play cycle, over the first 60 steps of the lift the cube slides **6.359 mm** inside the hand and turns **4.49 deg**
at **1.7857e4 Pa s**, where a sheet that states **29.76 Pa s** — the gel's ``k_mu`` **1.7857e5 Pa** times that sub-step
**1/6000 s**, the viscosity at which the penalty *is* the elasticity rather than a multiple of it — reads **0.749 mm** and
**0.36 deg** (`tests/integration/test_tactile_pad.py`, which states that number for the same scene). The trend is the
material's and the plateau is wide: **0.740 mm** at **1 Pa s**, **0.817 mm** at **1e3**, **4.361 mm** at **1e4** on the
same window. So a sheet that **carries** an object states the bound (`examples/render-video-tactile-cube/pads.yml`) and one
that only *meets* one keeps the material — and what a grasp turns on is this number and not the contact's own two: rebuilt
with ``soft_contact_kd`` ten times larger the press changes by **2.7x** and the slide by **4.5x** *the wrong way*, and with
``SolverVBD``'s ``friction_epsilon`` ten times smaller (**1e-3 m/s**) the same window reads **6.380** against **6.359 mm**.
The law's own two readings say the same thing in its own units: instrumented over the same window, the tangent the carry
spends is **1.20-1.36** of its normal load at the material's own — the pair's **1.2247** cone, so the contact is *sliding*
— and **0.030-0.038** of it at the bound, so the contact is *stuck* and the object is carried by the coat rather than by
friction.

**A pad glued down is still a sensor.** The relative motion is what deforms a gel, so a world-fixed pad pressed by a
moving indenter is the same physics a finger-mounted pad sees. Measured by `tools/diag_tactile.py` on the shipped lattice
and by `tests/hardware/test_gel.py` on Taccel's own mesh, a **2 mm** push from a **16 mm** indenter indents the coat
**0.0596 mm** on the lattice against **0.0465 mm** on the mesh — the same *surface* at two resolutions, and the difference
is the coarse mesh's linear tets being stiffer than the elastomer they stand for. What the box overlaps is not the push
but the particle's own radius — **0.5 mm** — and the contact carries all but a small part of it, which is why the
**contact stiffness is the number a study fits** against a real sensor. `particle_radius` is the same lever from the other
end and it *is* the overlap: **0.0216 mm** at 0.2 mm, **0.0596 mm** at 0.5 mm and **0.1650 mm** at 1.5 mm on the lattice,
against **0.0183 / 0.0465 / 0.1537 mm** on Taccel's mesh.

**The contact stiffness is stated per unit *area* and the damping as a ratio to it, and `apply_gel_contacts` is where both
become the per-particle numbers Newton reads.** The law is `F = soft_contact_ke * overlap` for every particle in reach, so
the same surface is a *stiffer* one the more finely its coat is sampled and a stiffness per particle is not a material:
`GEL_CONTACT_PRESSURE` is **2.9666e7 N/m^3** — Taccel's own coat samples the pad's 40 mm face with 43 vertices every
**5.8067 mm**, and the tier's fitted **1e3 N/m** is that over one such patch — so the spring a model is handed is this
times the pad's own spacing squared: **1.0003e3 N/m** on Taccel's mesh, **242.2 N/m** on the shipped **2.8571 mm**
lattice. The
damping is the same statement once more, and its *absolute* unit is the declared Newton's. Newton's `Model` documents
`soft_contact_kd` as `[N s/m]`, and its own 1.2.1 docstring named VBD the exception — "used directly as damping [N s/m] by
SemiImplicit, but multiplied by `ke` as a relative damping factor by VBD" — a clause the declared Newton drops: VBD now
builds the damping Hessian as ``kd / dt`` where it built ``kd * ke / dt``. So the material states the number as that
**ratio** — **1e-2**, which is what survives a change of a coat's spacing — and the model is handed the product: **10 N s/m**
on Taccel's mesh, which is the coefficient the old `1e1` reads as an absolute there, and **2.4217 N s/m** on the shipped
lattice.
Porting the old *relative* factor as an absolute instead — **1e4 N s/m** — reads the recorded **0.482 mm** on a bare pad
where the elastic equilibrium is **0.0465 mm**, and collapses the *coupled* scene: the press falls to **0.0048 mm** and one
case throws a marker **45 mm** off the contact face (§14.4). What moved is therefore the bare-pad press, and
`tests/hardware/test_gel.py` asserts both halves of the pair.

**And a gel is both halves of every pair it is in, which is the one that made the lattice unusable.** VBD builds a
particle-against-shape coefficient as `0.5 * (soft_contact_ke + shape_material_ke[shape])` — arithmetic for `ke`/`kd`,
geometric for `mu` (`init_body_particle_contacts`) — so the model's scalar is only **half** the law and the other half is
each *rigid shape's* own number, which on this stack is Newton's own `ShapeConfig.ke` = **2.5e3 N/m** and `kd` =
**100 N s/m**: a rigid contact's numbers, which know nothing about a pad's resolution. Measured on a shape left on those
defaults, the coefficient the solve actually integrates is **1.75x** the material on Taccel's **5.8067 mm** mesh and
**5.66x** it on the shipped **2.8571 mm** lattice — **5.50x** against **21.15x** on the damping — so refining a coat made
the contact *stiffer* where the per-area statement asks for it *softer*, and the discrepancy has no bound at all. That is
what a per-area statement exists to prevent, and it is why the gel's own two numbers are written onto the shapes as well:
the pair is then the material on any coat
(`tests/hardware/test_gel_material.py::test_the_pair_a_gel_meets_is_the_materials_own_number`). Measured on the play cycle's own
close, the pads read **0.7623 / 0.7744 mm** with the shapes written against **3.8680 / 10.1726 mm** without, and the
object is carried **+141.556 mm** of the tool's **150 mm** against slipping **-9.042 mm**
(`tests/integration/test_tactile_pad.py`).

**Those two are the *stiffness* and the damping, and the friction is the third number and not the model's to state.** The
two mix as an **arithmetic mean** and the model's scalar is one half of it; ``mu`` mixes as a **geometric mean**,
``sqrt(soft_contact_mu * shape_material_mu[shape])``, so a shape's own friction is the *object's* material rather than a
missing half of the gel's, and writing the gel's over it replaces the pair with the gel against itself. Measured on a
shape stating **3.0** — what `tasks.kit.CONTACT_FRICTION` states for the objects and the table — the pair a gel meets it
at is **1.2247** left as the scene states it and **0.5** with the gel's own number written, and on the coupled play cycle
**every** shape in the scene read the gel's 0.5, the one shape that scene states 3.0 for included.
``shape_material_mu`` is also what the MuJoCo solver reads as each geom's sliding friction, so the write reached a padded
run's *rigid* contacts too (§14.2,
`tests/hardware/test_gel_material.py::test_a_padded_model_does_not_restate_the_scenes_friction`).

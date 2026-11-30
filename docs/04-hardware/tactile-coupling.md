# 04 Hardware — what carries the object out of a two-way coupled step

This is `tactile.md`'s **§14.7**, in its own file because that document reached its line limit; a section number is
stated by one file and the family `§14` is stated by the other.

§14.5 names the solver a padded run uses and says its coupling is two-way. This is what two-way carries, and the answer is
the object: measured on the shipped play sheet, the scripted cycle lifts the cube **+141.545 mm** of the **150 mm** the tool
climbs (`tests/integration/test_tactile_pad.py`). It did not before, and the difference is one array and one reading.

**And the route below is the *pin's*, which is worth knowing before reading it.** It exists because a massless stick face
is teleported onto its frame, and a teleported particle has no step for the contact to read. The tier's own attachment has
no such problem — its glued face is integrated, so the coupling reads its motion with no write at all, and on that same
sheet it carries the cube **+141.545 mm** against the pin's **+136.258 mm** (§14.5, §14.8).

## The one term that can carry the object, and the step it is read over

A coupled sub-step evaluates the deformable's contact once, on the **rigid** side. `isaaclab_contrib`'s
`_kernel_body_particle_reaction` asks Newton's `evaluate_body_particle_contact` for the force on the *particle*, negates
it, and adds the result to `body_f` as a force and a moment about the body's centre of mass, before the rigid sub-solver
reads `body_f`. That reaction is the only thing in a coupled sub-step that can hold an object against gravity, so the
carry is decided there and nowhere else. The law builds what it opposes out of two displacements over the sub-step:

```
dx                   = p_pos - p_pos_prev          # the particle's own step
relative_translation = dx - (bx - bx_prev)          # less the body's, at the contact point
```

and turns it into `mu * f_n` directed against it (`compute_projected_isotropic_friction`). **That is a slip-rate law and
not a stick one**: at zero relative translation the force is exactly zero, so a contact that is not sliding holds nothing
tangentially however hard it is pressed.

**Both readers take `p_pos_prev` after the carry has written.** The reaction reconstructs it from the velocity array,
`p_pos_prev = p_pos - particle_qd * dt`; VBD's own contact reads `pos_anchor`, which `forward_step` snapshots as
`pos_prev[particle] = pos[particle]` from the state the sub-step was handed. A pad carried by **teleporting** its
positions has already been moved when either snapshot is taken, so its step is zero — and the object's own half is zero
too while it is at rest. `relative_translation` is then zero, the friction force is zero, and the gel presses the object
and never carries it: measured on the shipped sheet, the tool climbs **150 mm** and the object rises **0.009-0.155 mm**.

**The same increment stated as a velocity is not hidden.** The solver's own predictor advances the particle by it
(`inertia = pos + vel * dt`), the snapshot that becomes `pos_anchor` predates the advance, and `dx` is the frame's motion
over the sub-step — which is exactly the slip the law wants. So a glued pad has two equivalent statements of one rigid
increment and a coupling must pick the one its contact can read: `GelPad.carry` for a contact resolved **outside** the
particle solve, `GelPad.carry_velocity` for one resolved **inside** it.

## Why it is the velocity alone, once per sub-step

Method: the pad scene — the one `tests/integration/test_tactile_pad.py` builds — with CUDA graphs on, its carry given the
finger's motion in one of six places, run to the end of the scripted cycle or to the step the run left the representable
range. The first five rows are **Taccel's own coarse mesh** (`franka_pad_1e-05`), which is the pad the sweep was made
with: what a design *dies* of is a property of the design, and the question this table answers is which of the six ends a
run at all. The scene reproduces under a fixed design, so the step a design dies at is a property of that design rather
than of the run.

| the carry | what moves the gel | free space | the press | the cycle |
|---|---|---|---|---|
| position only, once per step, as it shipped | the teleport alone | exact | **0.009-0.155 mm** of the tool's **150 mm** | runs, and the object never moves |
| the teleport, *and* the velocity into `particle_qd` | the teleport, then VBD advects the gel again | exact | — | dies at **105-141** |
| the velocity *instead of* the teleport, once per step | VBD advects the gel by the whole step's travel | markers **7.76 mm** from where the pad carries them, against the **0.1 mm** bound (`FREE_SPACE_FLOW_MM`) | — | dies, and three of `tests/integration/test_tactile_pad*.py`'s cases fail |
| the velocity lent to the reaction alone | the teleport | exact | at most **0.0096 mm**, against the **0.1 mm** a touched pad must read (`PRESS_DEPTH_MM`) | dies at **106** |
| as above, with `soft_contact_kd = 0` | the teleport | exact | — | dies at **105** |
| **the velocity alone, once per sub-step, with the material's own viscosity, on the pin** | the solver advects the gel | exact (**0.0023 mm** furthest marker) | **0.7754 mm** at the handover | runs, hands over at **162**, lifts the object **136.3 mm** |

The first three rows are one mistake stated three ways: **a write per physics step, for a solver that takes between them
ten sub-steps.** A velocity standing in for a *step* is applied by every sub-step of it — `_finalize_particles` recomputes
`particle_qd` from the positions it just integrated, so sub-step *n+1* predicts from the advance *n* already made — and the
gel outruns its frame by the end of the physics step. The last two rows are the reaction on its own: lending the slip
**only** to the kernel that computes it leaves VBD's advection provably untouched — every particle is the shipped one — so
the one quantity that differs from the shipped run is what the reaction computes, and it still dies on the first deep
press. And with `soft_contact_mu = 0` **and** `soft_contact_kd = 0` the relative translation enters no term of the law at
all, so the physics is identical whether or not the velocity is written — yet the run *with* it died at control step 105
and the run without it completed the cycle. Two mechanisms, then, and both are real: VBD's advection, isolated by that
`mu = 0`, `kd = 0` control, and the reaction's unpartnered force, isolated by the window.

**What the carry is, then, is a velocity and it belongs to the sub-step.** `deps.newton_pad.carry_pads` is launched from
the manager's own `_step_solver` — inside the same CUDA graph, once per sub-step, on the state that sub-step is about to
integrate — and writes the increment the frame covered **over that sub-step**. `deps.newton_pad.follow_pads` still seats a
pad and still pins its glued face, and a manager declares `_pads_carry_per_substep` so that the per-step hook stops at the
seating: a teleport and an advection of the same increment is a gel that moves twice, which is the second row of the table.
A velocity is also per unit time, so a write that outlives its sub-step is an increment the solver applies again — which is
why the seam is the sub-step and not the step.

## The second route: a coupler that holds both bodies

`tasks.cfg.SensorsCfg.pad_coupling` names **two** couplings, and **this is the one a run gets when it states none**: a
task, a tool and a sheet that declare a pad and say nothing else are proxied, and `"coupled"` is the word a study states
to be handed the other route. The default sits here because where a run's body force comes from is not a detail a sheet
should have to opt into, and because the field is what keeps the route it left reachable rather than deleted.
`deps/newton_proxy.py` builds Newton's own virtual-proxy coupler (`newton.solvers.experimental.coupled`): one model
partitioned into named **entries** with disjoint ownership — the rigid half owning every body, joint and shape and solved
by the task's own `SolverMuJoCo` block, the soft half owning every particle and solved by VBD — with one directed
**proxy**, rigid to soft, that hands the palm and the two jaws to the soft entry as virtual bodies. The contact is then
resolved once, by a solver that has both bodies in it, and `SolverVBD` harvests the wrench it applied rather than a
kernel injecting one.

**It is the same scene with one field changed**, which is what makes the two comparable at all: the same rigid solver
block, the same sub-steps and the same collision pipeline. **On the shipped lattice this route's outcome was not
reproducible until the gel was written onto both halves of every pair**: over five runs of that one case the pads read
**0.0022 mm** — no contact at all — and **2.9916 / 7.5144 mm**, **3.2703 / 2.4893 mm**, **4.2010 / 14.9492 mm** and
**12.3576 / 5.3929 mm**; the close handed over at **162**, **184** and **188** and once never inside the **220** steps
the case allows; and the object slipped **-9.659 mm** of the tool's **150 mm** or was carried **+147.035 mm**. The cause
was the contact law rather than the solve: a particle and a shape are handed the **mean** of their two stiffnesses, and
the shape half was Newton's own rigid-contact `ShapeConfig.ke` = **2.5e3 N/m** against this coat's **242.2 N/m**, i.e.
**5.66x** the material — and **21.15x** it on the damping — so a gel 5.93 mm thick was pressed with nearly six times the
force it states (§14.2). With the gel on both halves the same scene reads **0.7623 / 0.7744 mm** and
**0.7561 / 0.7668 mm** over two runs, hands over at **162** both times, and carries the object **+141.556** and
**+141.568 mm** of the tool's **150 mm** (`tests/integration/test_tactile_pad.py`).

**Where the body's force comes from is the difference, and it is a count rather than an argument.** The coupled route's
whole two-way path is one kernel: it asks Newton's contact law for the force on the *particle* and negates it onto the
body, handing `model.soft_contact_ke`/`soft_contact_kd` — which since the gel is on both halves of the pair are the
material's own numbers, so the second evaluation agrees with the first about the *value* and the asymmetry the two used
to have is gone. The proxy route has no second evaluation at all, and the measurement that separates them is a launch
count taken **while the graph is captured** — during the build, which is the only moment a Python-level counter can see
inside it: the coupled route launches that kernel **ten** times on a ten-sub-step capture, so every control step replays
it, and the proxy route launches it **zero** times and harvests **ten** wrenches from `SolverVBD` instead
(`tests/integration/test_tactile_pad.py`).

**And the coupler is not what carries the object, which is the measurement worth keeping.** Built and run over a gel
carried by a *teleport*, this route reproduced the coupled law's press to a percent and lifted the cube **0.136 mm** of
150 on Taccel's own pad: a coupler changes *where* the rigid-particle contact is resolved, not *what the particle's step
over the sub-step is*, and a teleported particle's step is zero on either route. So the two mechanisms are separable —
the velocity carry is what a contact can read, and the coupler is what resolves that reading jointly — and the question
the lattice leaves is the one above: whether this route's carry is *reliable*, not whether it is possible.

## The four breaks a Newton move makes, and where they are bridged

Measured by installing the other Newton *beside* this one — a `--system-site-packages` venv holding Newton 1.5.1,
`warp-lang` 1.17.0, and `mujoco` and `mujoco-warp` 3.11.0 — and running this repository's own Newton-level tests
against it, then again against the Newton this branch moved to. They are in increasing depth, and only the first is an
alias.

| # | what breaks | what it is |
|---|---|---|
| 1 | `newton.solvers.SolverNotifyFlags` | **A rename.** Newton 1.5 calls it `newton.ModelFlags`; its members and their values are identical. An AST scan of the vendored Isaac Lab finds **one** missing `(module, name)` pair across **557** files and **86** `from newton...` imports, and this is it. With the name aliased, `tests/deps/test_newton_pad.py` passes **12 of 12** — the builder, `finalize`, the per-world particle layout, the particle colouring and the carry arithmetic all survive. `tests/deps/test_newton_api.py` is that scan, kept. |
| 2 | `Control.joint_target_pos`, `Control.joint_target_vel` | **A removal, and a layout migration.** Newton 1.5 states both as removed attributes naming `joint_target_q` and `joint_target_qd`, and `isaaclab_newton` binds both by name — `articulation_data.py` reads `get_attribute("joint_target_pos", control)` for every articulation in every scene, and `runtime/record.py` reads the result on every recorded run. The replacement is not a drop-in: the target arrays move from a DOF-shaped to a coordinate-shaped layout, and the retired *name* must also be re-registered in `Model.attribute_specs`, because a model view resolves a name twice — once by attribute lookup and once through `Model.get_attribute_frequency`, which is a registry lookup that raises. |
| 3 | `evaluate_body_particle_contact` | **The reaction kernel's own signature**, which is this section's subject. Between 1.2.1 (`rigid_vbd_kernels.py:832`) and 1.6.0 (`:2172`) the function inserts `shape_margin: wp.array[float]` between `contact_normal` and `dt`. `_kernel_body_particle_reaction` passes twenty arguments and the declared Newton wants twenty-one, so the failure is a Warp codegen error — not a warning — when the kernel is first parsed. |
| 4 | `newton.geometry.build_bvh_shape`, `refit_bvh_shape` | **A move onto the model.** The declared Newton drops both module functions for `Model.bvh_build_shapes`/`bvh_refit_shapes`, and the vendored tracer calls the two by name — `newton_warp_renderer.py:251` under a `bvh_shapes is None` guard, and `:328` unconditionally whenever `shape_count > 0`. The retired spellings are restored as calls onto the model they are handed. Measured: mapped to a function that refreshes only the per-shape world transforms instead, the *scene* camera still drew and the **wrist** camera drew a five-colour flat frame, and the right mapping takes `tests/integration/test_camera_render.py` to **7 passed**. |

All four are made from `deps/`, the one package allowed to reach the stack, because `thrid-party/` is read and never
written and an installed Newton is not this repository's to patch either. Breaks 1 and 2 live in `deps/_compat.py` as
two tables, because the two moves need two kinds of repair: a rename is *set* — Newton kept the enum's members and
values, so the two spellings are one object — while a removal has to *forward*, because the array it names is created
per instance and a class-level copy of it would be `None` forever. Break 4 is set the same way: it is a *call* on the
object the retired name is handed, so the table records the method rather than a value. All of them are applied from the
seam's import funnels rather than from `_compat` itself, which would make `import deps` pay a Newton import.

A fifth change is Newton's rather than a name — the sensor camera's render context and config are reached through private
spellings and `RenderContext` no longer carries a `config` — and it belongs to the appearance tier's own document
(`docs/04-hardware` §9), not here.

Break 3 is different in kind and is not in that module. A Warp kernel's body is this repository's to write but the
vendored one's to own, and the body has to change: `deps/newton_reaction.py` states the vendored kernel again with the
argument added and the launch that hands it `model.shape_margin`, and `deps/newton_pad.py`'s manager subclass overrides
`_apply_reactions` — a class method it was already positioned to own — to launch it. What is copied is the wrench, not
the law: Newton's own `evaluate_body_particle_contact` is called unmodified.

Measured on the Newton this branch moved to: with all three applied, the file's own close case
`tests/integration/test_tactile_pad_carry.py::test_the_pads_read_nothing_until_the_close_meets_the_cube_and_the_grip_carries_it`
reaches the same close and reads the same press it read before the move. Without break 2 it fails inside
`articulation_data.py` naming `Control.joint_target_pos`; without break 3 it fails in the Warp code generator naming
`_kernel_body_particle_reaction`.

**And the third is the contact list, which `SolverVBD` will not grow.** It allocates one particle-contact list *per rigid
body* of a fixed capacity — **256** by default — and reports what did not fit ("Per-body particle contact buffer
overflowed 2712 > 256"); a gel at this tier's resolution fills it eleven times over on the first press it is given, because
a coat is sampled by thousands of particles rather than dozens. The capacity is therefore written onto the soft config in
`_build_solver`, where the finalized model is in hand, and it is the model's own particle count
(`deps.newton_pad.particle_contact_buffer`): the most one body can reach without being told how many pads share its world.
Measured on the shipped pad: the press is the same **0.0562 mm** at 256 and at 675, with **479** contacts reported either way, so what the default drops is not what holds a gel up —
an overflowing list is an *unstated* behaviour and not, here, a wrong number.

## What this leaves a run

A padded run gets the press **and the carry**: the pads meet the cube at control step **107**, the close reads them at **110**,
and the tool brings the object **+141.5 mm** of the **150 mm** the scripted cycle climbs. The press is the pair the solve
integrates: **270** particles at a **0.3061 mm** deepest overlap, **1.64 N** against the object's **2.12 N** weight, at the
material's own **242.2 N/m** on *both* halves, where **19.6-22.1 N** used to be stated for a shape left on Newton's rigid
**2.5e3 N/m** at **5.66x** it (`tests/integration/test_tactile_pad.py`, `tests/hardware/test_gel_shear.py`, `tests/hardware/test_gel_material.py`).

**And that carry is the gel's viscosity, which is why a carrying sheet states one**: at the material's own **1.7857e4 Pa s**
the same window slides **6.36-6.45 mm** and the contact spends its whole cone, where the **29.76 Pa s** such a sheet states —
the gel's shear modulus times this run's sub-step, §14.2 — slides **0.749 mm** and spends **3-4 %** of it. **The *proxy*
route's carry is the same number, not the couple's**: at the material's own it rises **+6.880 .. +31.843 mm** of the tool's
**150 mm** and shears through the jaws against the coupled route's **+135.858 mm**, where at **1 Pa s** the two read
**+141.569** and **+141.544 .. +141.589 mm** (`tests/integration/test_tactile_pad.py`).

**Read in free space, the pad is the sensor it was meant to be.** Over the approach's own 30 control steps the deepest
either panel reads is **0.0003 mm** against the **0.05 mm** it must not exceed, the gel's rigid transport is
**-0.0695 .. +0.0087 mm** on one pad and **-0.0692 .. +0.0000 mm** on the other, and the furthest marker moves
**0.0023 mm** — against **2.25-2.37 mm** at the close's own press (`tests/integration/test_tactile_pad.py`).

**What it costs is that the grip is a grip.** The cube is loaded by the pads' own torque and answers by tilting, so the *aimed* close reads **0.9-1.3 mrad** where the pads first meet it and **9.7-29.2 mrad** by its deepest press, and the free-spin
arm of the same comparison reads **78.8 mrad** at its own first contact — a **3.15 mm** wedge across the pad's 40 mm face,
which is the defect `control.scripted.CLOSING_AXIS_OBJECT` removes. Both arms are read at the **first contact**, because
that is the approach and a later read is the object's own business (see `FACE_ANGLE_MRAD`).

**And a narrow object is still thrown by the meeting.** A **25 mm** bar's contact is a wedge on one corner rather than a
face on a face: the pads meet it at control step **138** and the cycle ends one step later, with **0.0003 mm** of press over **15.9-22.9 %** of a panel and the glued layer's closest approach at **+3.584 mm**. That is unchanged by the carry and is
a property of the meeting rather than of the coupling (`tests/integration/test_tactile_pad.py`).

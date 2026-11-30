# 04 Hardware — the run a pad needs: its solver, and the three writes that attach a gel

This is the tactile family's **§14.5**, in its own file because `tactile-sensor.md` reached its line limit; a
section number is stated by the module's README ([README.md](README.md)) and does not move. §14.6 — the entry
a task declares and the pictures it reads — is `tactile-sensor.md`'s.

## The run: the solver a pad needs, and the three writes that attach it

Sections 14.1 to 14.4 are the tier's three parts, each with a test and none of them in a task. This is the run.

**The solver is named by the task, and the pads ride on it.** A gel is a volumetric soft body, so a run that carries one
names `CoupledMJWarpVBDSolverCfg` — `isaaclab_contrib`'s coupled MJWarp + VBD manager — in its physics block;
`tasks.move_cup.cfg.MoveCupTactileCfg` is that statement for this task, and it is a *variant* rather than an edit, because
`deps.newton_pad.soft_body_solver` builds it from the task's own `MJWarpSolverCfg`, sub-step count and collision pipeline.
Coupling is **two-way**: one-way lets the finger press the gel and the gel say nothing back, so a grasp would be measured
against a compliant contact that no longer exists; *which* two-way coupling a run gets is
`tasks.cfg.SensorsCfg.pad_coupling`, whose default is the proxy, and what separates the two is §14.7.

**And the coupled manager and this framework did not agree in two places, both measured, both fixed by subclassing it** —
its rigid sub-solver is handed `contacts=None`, and its canonical `_solver` slot holds a placeholder whose
`update_contacts` raises. `deps.newton_pad.manager_class` is that subclass and §14.7 carries the two.

**Where a pad enters the model, and the one private write it costs.** `MODEL_INIT` — the window §14.2's sibling modules
already use — adds one `add_soft_mesh` per pad per **world**, so a pad on every environment's finger is N bodies of 675
particles and not one. Newton reads a particle's world off the builder's *current* world, which has no public setter after
`end_world()`, so that is the one name written through: measured, 3 worlds and one pad give 3 bodies and
`particle_world_start` `0, 675, 1350, 2025`. `builder.color()` is called once for all of them, because VBD reads a
per-particle colouring that `finalize` does not compute. The particle-against-shape contact is written at `PHYSICS_READY`
— it lives on the finalized **model** — and its margin is **0.25 mm**, not the pipeline's 10 mm default: a pad's mounting
face is a millimetre from the finger it is glued to, and 10 mm puts every stick particle inside its own hand.

**How a pad is held is its attachment, and the tier's own is the anchored glue** — the glue the gel's own viscosity of
**1.7857e4 Pa s** needs, because a pinned face is written onto its frame ahead of the solve and the damping then reads the
whole rigid increment as a shear (§14.2, §14.8). The write is
`deps.newton_pad.follow_pads`, once per physics step on the physics manager's post-actuator hook — inside the same CUDA
graph as the physics, after the actuators and before that step's sub-steps — and a pad whose attachment is `anchored` is
held there by `GelPad.hold`: one massless anchor per stick vertex, one **zero-rest-length** spring per anchor, and a
multiplier per glue line that takes up whatever the spring's finite stiffness leaves
(`hardware.sensors.gel_attachment.pad_attachment`, §14.8). The glued face **keeps the mass the mesh gave it**, so nothing
about it is written per vertex, and the coupling's own contact reads its motion with no write at all. **One launch per
sub-step**, because the multiplier is an augmented Lagrangian's dual and a sub-step is the finest thing a seam can
advance: for an anchored pad `carry_pads`'s whole content is `hold` — no carry and no pin, which is the whole difference
between the two attachments in one line. Two rules then make that a *glued gel* rather than a thrown one:

- **the whole pad is seated on every pose the run is teleported to.** The builder puts a pad's particles at the pose the
  USD authored and the model's first state evaluates the joints, and the two are not the same place: measured on this
  scene, the jaw at joint zero stands **0.44 m** from where the run's own starting pose puts it.
  `deps.newton_pad.place_pads` is that placement, and it is a **reset** step rather than a build step, because the base
  constructor's own reset is what writes the robot's joints and a reset *teleports* the robot — so a gel seated before it
  is dragged by its stick vertices and left stretched. Measured with the seating missing: the left gel stood **16.66 mm**
  and the right **82.84 mm** from the frames their rays are stated in, against the **10 mm** a ray travels — **1,644 of
  the left pad's 4,096 rays** and **every one of the right pad's** missed the coat, and **a missed ray is reported as a pad
  at rest**, so that is a black panel and not a fault. The seating therefore reads its own work back, and a pad that did
  not land within `PAD_SEAT_TOLERANCE` (0.1 mm) stops the run. One more trap, one level down: a reset writes *joints* and
  `body_q` is stale until forward kinematics runs, so the seating runs `NewtonManager.forward` first — without it the gel
  is placed on the pose the *previous* step ended at and the read-back agrees with it (measured: **16.66 mm**).
- **the other attachment is the pin, and its half is a velocity.** A pad that states `pinned` keeps the boundary §14.2's
  first numbers were measured with: its stick particles are massless, nothing integrates them, and `carry_pads` moves the
  whole gel by the **rigid increment its frame has covered since the last call** and then writes the stick vertices onto
  the frame. That increment has to be stated as the **velocity** it implies, once per sub-step, for the coupling's own
  contact to see it at all — a teleported gel's step is zero and the friction with it (§14.7) — and which of the two a pad
  gets is its `attachment` and nothing else. What the pin buys is exactness in both directions a press can ask about; what
  it costs is the glued face *as a body*.
- **The residual — what the gel does not take up
  rigidly — is taken off both reads**, `pad_flow`'s markers and `VbtsRenderer._cast`'s plane (§14.4): measured over the
  approach's own 30 steps it spans **-0.0695 .. +0.0087 mm** on one pad and **-0.0692 .. +0.0000 mm** on the other, and a
  plane is an indentation, so a mirrored pair once showed it on one jaw only.
- **the articulation a pad is glued to stops colliding with particles** (`ShapeFlags.COLLIDE_PARTICLES`, cleared on every
  body of that world whose joints lead to the same root). Measured without it on Taccel's coarse pad: **77 of its 98
  particles** are in soft contact with `.../panda_hand/collisions/collisions` — the palm's mesh reaches down between the
  jaws where a gel sits — and the run is NaN before its first control step. The cups and the table are separate roots, so a
  pad still collides with everything it is there to touch.

**And a run with pads starts with its jaws at its own reset pose.** The two jaws' faces are **0.26 mm** apart at joint
zero and a shipped pad stands **6.93 mm** off its finger's face, so a model built at joint zero has one jaw's pad inside
the other; the solver takes one step before any task reset. `deps.newton_pad.initial_joints` writes the run's
`grasp_ready_joint_pos` into the builder in the same window. That is the *joints* half of the statement the seating above
makes about the *particles*: a model has no pose until a reset writes one, and both halves have to be told which pose
that is.

**A pad inside the jaws narrows the grip, and the task states it.** The base task's closed endpoint is the object's radius
less a press (`tasks.move_cup.cfg.cup_grasp_width`), and that number is where the *jaw's* face ends up. A pad standing
6.93 mm off each face puts the *gel* there instead, so the endpoint that presses the cup by the same amount is that one
plus the standoff — and left out, the run presses the cup by both pads' thickness. Measured on the shipped pair:
**13.85 mm** of interference, which throws the cup out of the grasp and ends the episode before the carry. So
`tasks.move_cup.cfg.pad_standoff` reads the standoff off the pads a sheet declares and the width is stated from it, which
is zero for every run without pads and keeps the base task's measured grasp the base task's.

**And the entry, the read and the panel are §14.6**, which is its own file: [tactile-sensor.md](tactile-sensor.md).

# 02 Tasks — the second family: one cube, one plate

## 9. The second family: one cube, one plate

`OSL-CubePlate-Franka-Warp-v0` (and its deterministic `-Play-v0` variant): **one cube at the centre of the table, one
plate on the left or the right drawn per episode, and success is that the cube has been picked up and put on the
plate.** It is a *family* — `tasks/cube_plate/` — sharing everything that is not about its objects with the cup family:

===========================  ==========================================  ==========================================
                             `OSL-MoveCup-…`                             `OSL-CubePlate-…`
===========================  ==========================================  ==========================================
objects                      three cups; one is moved beside another     one cube; one plate
scene                        `tasks.kit.TaskSceneCfg` + three cup slots  `tasks.kit.TaskSceneCfg` + cube and plate
environment                  `tasks.env.ManipulationTaskEnv`              the same base class
physics, robot, sensors     the shared config half (`tasks.cfg`)         the same
observation surface          `policy` 17 + `privileged` 16, + camera      **the same widths and terms**
success                      `move_relative`: a lateral gap, aligned,     `place_absolute`: containment in the plate
                             on the reference object's own surface        and on its top surface
goal point                   `goal_gap` beside the reference              the plate's axis, `place_z_offset` above it
side command                 which side to place on                       which side the plate was drawn on
===========================  ==========================================  ==========================================

The observation surface is the cup family's *dimension for dimension* on purpose: an observation-scaling study compares
surfaces, so two tasks that differ in what is manipulated but not in what the policy is told are two experiments one
ladder can be read across.

Like the cup family, the config resolves `grasp_closing_axis: auto` before handing control to the scripted expert:
`object` for a top-down grasp with declared gel pads, and `free` otherwise. Explicit `free` or `object` settings are
preserved. The controller receives a resolved axis source, never `auto`.

### 9.1 What "on the plate" means

`SuccessSpec.kind = "place_absolute"` with the plate's own geometry in it; three *stated*, untuned things decide the
task's difficulty:

- **the footprint**: `plate_usable_radius() = PLATE_RADIUS - half diagonal of the cube` (5.94 cm - 4.24 cm = 17.0 mm).
  It is the cube's **corner** that has to fit, not its face, because the cube can arrive at any yaw.
- **the height**: the cube's bottom has to be within `success_height_margin` (4 mm) of the plate's **top surface**, and
  that margin **must be smaller than the plate's own thickness** (8 mm) — the two states it separates, on the plate and
  on the table beside it, differ in the object's height by exactly that thickness.
- **the plate is a disc, not a dish.** A rimmed plate is a **concave** body and every spawner in this scene builds a
  convex primitive; a real dish needs an authored mesh with a decomposition or an SDF. What ships is a flat disc whose
  *footprint* is the containment condition.

### 9.2 What it measures

The scripted expert is the cup family's, unchanged, on the same cube:

- **the grasp is not the hard part.** With the plate pinned to one side, or moved out to 35 cm, the expert lifted the
  cube in **32 of 32** sampled layouts. Every failure the task has is the *set-down*.
- **the plate's size is the task's placement tolerance, and the expert's rate follows it.** At 32 layouts per sample:

  =========================  ====================  =========================================
  plate radius / diameter     usable footprint      expert's placements
  =========================  ====================  =========================================
  0.075 m (15 cm)             32.6 mm               22/32  (68.8%)
  0.090 m (18 cm)             47.6 mm               31/32  (96.9%), 20/20 in three collections
  **0.0594 m (12 cm)**        **17.0 mm**           **69/96 over three seeds (71.9%)**
  =========================  ====================  =========================================

  At 17 mm the expert places the cube in about seven layouts of ten, which is what a collection of 64 episodes yields
  ~45 successes from and what a *policy* has to beat. The 17 and 33 mm samples are not distinguishable from each other
  at these sizes (69/96 against 22/32); the 48 mm sample is, being the size at which nearly the whole error distribution
  fits.
- **a wave is one regime or the other, and which one is decided below the last bit.** Seven collections at seed 3 - 64,
  96, 64, 72, 80, 96 and 64 environments, one run each - placed the cube in **46, 0, 61, 0, 73, 0 and 0** of their
  layouts, never in between. The layouts are the *same draws* in all of them (the cube's start, the goal and the
  commanded side agree across widths, and across those runs to the last float32 the recording holds), and the recorded
  joint positions at the first logged step agree to **4.8e-7 .. 7.2e-7 rad** - a few float32 ULP - and then separate:
  **1.4e-6 rad by step 2, 9.2e-4 by step 50, 0.38-1.03 rad by step 200**. The solver's rounding is not reproducible
  run to run, and this task's contact chain (cube -> plate -> table) amplifies it until the grip catches in every world
  or in none of them. So the expert's rate is an estimate **over waves**, and a collection of fifty successful
  demonstrations is one lucky wave's layouts: a collection is therefore retried until a recording holds fifty of them,
  and every attempt's own summary is kept, because which regime it landed in is a measurement rather than a nuisance.
- **the object contact was the cause, and this family stiffens it.** The plate ships at 0.222 kg against the cube's
  0.216 kg, and the solver's contact for them is a *soft* spring: Newton's default `ke` **2500 N/m**, measured off the
  built model, sags 0.85 mm under a resting cube. Between two bodies that light it does not merely settle: a cube put on
  the plate's axis at rest was measured **catapulted** 15 mm up within six control steps and **332 mm** at twelve, its
  bottom **9.2 mm inside the plate's top face** on the way down (the plate is 8 mm thick -- visibly inside it), the plate
  **2.6 mm into the table** and then thrown **7 mm to 74 m**, after which the place predicate can never hold for its 30
  consecutive steps and the episode ends in a time-out with the objects reset -- which is what
  `tests/integration/test_cube_plate_runs.py`'s intermittent failure was. It is not the schedule (eager physics, a 5 mm
  release clearance and a second of settling all fail the same way) and not the arm, which is 378 mm away.
- **what ships: `contact_ke` 250 kN/m with `contact_kd` 320 N s/m on the objects and the table.** The family sets the
  contact to **100x** Newton's default (`tasks.cube_plate.cfg`), which drops the cube's static sag from 0.85 mm to
  0.009 mm and removes the ejections: a failed placement now moves the plate a few millimetres instead of throwing it,
  and the cube no longer sinks into it. What is left is the task's own tolerance -- the 17 mm footprint above, i.e. the
  71.9 % the expert's column measures -- and the *solver step* is where the residue shows: **4 of 6** attempts latch at
  the shipped 166.7 us against **14 of 16** at 55.6 us. That finer arm is measured and **not shipped**: it costs about
  2.5x a control step, which is out of budget, so the object contact runs with its manifold rebuilt 2.5 times per period
  of its 241 Hz spring and the integration test holds the plate when it pins the predicate rather than the difficulty.
  The cup family keeps Newton's 2500 N/m contact, because every grasp measurement in `docs/04-hardware` §5 was taken
  against it.

### 9.3 Running it

```bash
python tools/run_task.py --task OSL-CubePlate-Franka-Warp-v0 --mode collect --controller scripted \
    --num-envs 32 --episodes 32 --seed 3
```

`--video --video-env all` records every world's frames, and `tools/video_from_recording.py <run> --env N` turns one of
them into an mp4 — the cheap way to get several layouts on video out of a single wave.
Four episodes at the shipped plate — both sides, a random layout and a failure — are one wave, which is what a 71.9 %
rate looks like. The `-Play-v0` variant is the deterministic one (no reset noise, plate on the left) and a config file
pins the other side:

```yaml
task: OSL-CubePlate-Franka-Warp-v0
placement_side: right          # left | right | random (the shipped default)
cube_reset_xy_noise: 0.0       # a deterministic layout, so two runs are comparable
plate_reset_xy_noise: 0.0
```

# 11 Recording — the scene's poses, and drawing a run again

## 9. The scene's own poses: what a recording holds to be drawn again

The replay tool selects a scene with either `--task-config FILE` or `--task ID`.
The latter uses the registered task's Python defaults, including its cameras;
both paths retain the recording/scene compatibility checks.

A recording holds where every body of the scene was, one channel per body (§2). The reason to hold it is that a run's
**physics** and a run's **pictures** are separable: the same trajectory can be drawn again under another light, another
paint or another camera without integrating anything. The trajectory is the *expensive* half — measured below, a control
step of this stack's own play scene is **86.8 ms** and a replay of that step is **2.18 ms** — and the frames are the
*bulky* half, so holding the poses turns "one collection per observation surface" into "one collection, drawn as many
times as there are surfaces to study". That is the arithmetic the whole section rests on, and it is worth being exact
about what it does *not* claim: two collections at the same seeds already agree on their trajectories, because the
appearance is drawn after the family has resampled its layout and is a statement about what a camera draws rather than
about the task (`docs/02-tasks` §10). What a replay saves is the re-simulation, not a difference.

**What is written is one root link pose per body**, `scene/<body>/pose`, `(E, 7)` — three position components [m] then
`xyzw` — for the robot and for every rigid object. Not the links: a link's pose is a function of its articulation's root
and its joints, and the joints are recorded beside these (`robot/state/joint_position`), so the pair reproduces every
link. Measured, evaluating forward kinematics from the recorded joints reproduces `body_link_pose_w` with a maximum
position error of **0.0 m** (`docs/10-export` §6a), which is what makes the pair a complete description rather than an
approximation of one.

Articulations also publish `scene/<name>/joint_position`, with all joint names
in the channel schema, including passive linkage joints and non-robot articulations.
Replay resolves columns by joint name and writes them before forwarding kinematics.
This keeps an egg-carton lid and a Robotiq linkage moving with the recorded scene.
The action/state channels keep their original controlled-joint semantics.
New recordings use schema version 2; version 1 recordings remain readable.

Tasks with deformable contents may also implement
`restore_recorded_observations(recording, row)`. Replay calls this after restoring
rigid poses and joints, before forwarding and drawing. Audio soft/liquid tasks
restore their recorded particle positions and velocities and update their visual
mesh through this hook. The particle count must match the rebuilt topology;
replay never advances a material solver to guess an omitted deformation.

**The bodies are discovered, not declared.** Every articulation of the built scene, then every rigid object, in the
order the scene holds them. That is the opposite of how an observation group is chosen, and for the opposite reason: the
group list is this study's independent variable and has to be a decision, while "which bodies a scene holds" is a fact
about the scene — and the one failure that matters here is a missing body, which draws a scene that is not the one that
was recorded. The schema states the set it found, so a reader is told rather than left to infer.

**A pose write must first be forwarded into the kinematics.** Writing a pose into the
simulation marks the environments whose kinematics are out of date, and that mask is consumed by a *step*
(`isaaclab_newton.physics.newton_manager.NewtonManager.invalidate_fk`) — so a frame drawn straight after a write is a
frame of the state the scene was already in. What carries the write to the renderer is the **kinematics forward**
(`NewtonManager.forward`, `eval_fk` over every articulation), which integrates nothing. Measured on the play scene at
two environments through the Warp scene camera (`tests/integration/test_pose_replay.py`): a physical control step is
**86.8 ms**, a replay tick that writes the arm's joints, writes a body's pose, forwards and draws is **2.18 ms**, and the
kinematics alone is **0.036 ms** — so a replay costs one camera read (`docs/04-hardware` §4) and nothing else. Two
drawings of one frozen state are **byte-identical**, which is the floor every "nothing moved" claim is read against.

**A backend that keeps its own scene copy also needs a transform refresh.** The Warp tracer reads the current
Newton state directly, while `ovrtx` draws a copy whose transforms are synchronized at most once per physics step.
A replay writes new poses without taking physics steps, so that cadence must be invalidated for every recorded row.
`tools/replay_render_scene` calls `RenderContext.reset_transform_cadence()` before updating and reading the cameras,
after the row's poses have been written and forwarded. Advancing the camera clock alone would render a new image of
the first row's stale scene. `tests/tools/test_replay_render.py` checks the complete invalidation, camera-update and
frame-read order across multiple rows and views; this refresh adds no physics step.

The real RTX regression is invoked with
`uv run python -m pytest tests/integration/test_ovrtx_replay.py -q -n 0`.
It runs its scene in a bounded child process, so native plugins, CUDA state and random-number state cannot leak into
another test. A fixed scene camera observes joint poses A/A/B/B/A without advancing physics. The test checks that
body transforms and images follow the written pose and recover on returning to A, with repeated poses establishing
the image-noise floor. The joint offset is 0.8 rad within the authored limits. First-frame changes remain the
acceptance measurement; four extra reads at each held pose separately describe temporal-renderer convergence.
Temporarily disabling cadence invalidation provides the stale-scene control. Missing optional
OVRTX packages, CUDA or robot assets are explicit skips; a present but broken backend fails. Images and measurements
are written under pytest's temporary directory, not into a run's recording.

In the Linux RTX 4090 validation with OVRTX 0.3.0.312915, the first changed-pose frame differed on **2.18%** of
pixels (channel difference above 8/255), against **0%** with cadence invalidation disabled. Body positions changed
by up to **336 mm** while the physics counter stayed fixed. Repeated-pose image differences reached **0.203%** and
the return to A differed by **0.396%**; additional held-pose reads converged further. These are this regression's
observations, not a promise of byte-identical RTX frames or a platform-independent noise bound.

**The look a replay draws goes through the same call the reset chain uses**, with a stream the replay states:
`ManipulationTaskEnv.draw_appearance` (`docs/02-tasks` §10.3). A replay has no trial and no reset, so it cannot inherit
an episode's appearance from the runner's seed; stating its own generator is what makes one variant exactly reproducible
and the next one different. The rig is the part it has to *ask* for, because the tracer's light array is scene-wide —
one lighting for every environment — where a paint and a map are per (shape, world).

**What it costs to keep.** 56 bytes per environment per body per step — seven float64 columns (`(E, 7)`, widened by the
recorder like every other channel) — against **25.7 kB/step** for one JPEG frame of one view (§4). A six-body scene is
therefore about 1 % of the frames it sits beside, and every run records it: a collection nobody asked to be replayable
is still one somebody may want to draw again, and the file says in `recording.json`'s `scene_bodies` what it holds.

**What it is not.** It is not a demonstration a policy can be trained on: the poses are not an observation of any group,
and the export layer reads state, action and observation channels by name, so a dataset is built exactly as it was
(§7). It is also not a *new* trajectory — a replay draws the states that were recorded and cannot close a loop around a
model — so it multiplies what a collection can be *seen through*, not what it demonstrates.

## 10. Drawing a recording again: `tools/replay_render.py`

The tool that does it, and the one invocation is `examples/replay_render/run.sh`. It takes a recording, the **task
config file that built the scene it was made in**, and one or more `--appearance-seed`s, and writes **one run directory
per variant**. What each holds is a complete recording — the input's rows, its channels and its episode closings, and
the variant's frames — so a replay is a recording like any other: `tools/video_from_recording.py` turns it into what a
person watches and `tools/convert_run.py` turns it into a dataset, with no new reader anywhere.

**It copies and does not re-derive.** Measured against the collection it replayed: every channel comes back
bit-identical, the joint position column and every body's pose included, and the episode closings carry the same
lengths, the same outcomes and the same `seed`/`trial` — which is what makes a variant's episode line up with the
collection's episode by episode. What changes is the pictures: the first wrist frame of two variants is **26.36** of 255
apart, and each of them is **19.72** from the collection's own.

**What a variant costs.** A 256-row, 2-environment, 2-view collection of `examples/configs/move-cup-appearance.yml`
with the scripted expert spends **32.6 s** in its step loop; drawing that recording again spends **2.6 s** and **5.1 s**
— one per appearance — so the two variants together cost a fifth of the collection they came from, and the *second*
variant costs only its own drawing. The scene build is paid once per process by either, which is why a study replays
several variants in one invocation.

**What it refuses**, each by name, because a replay of a run this file cannot be is worse than a refusal:

- a recording with no `scene/<body>/pose` channel — one written before every run recorded them (§9);
- a recording that keeps no camera frames, which is a run with nothing to draw again;
- a scene whose built `spec_hash` is not the one the recording states, or that carries no camera for a view the
  recording has frames of: the state, the actions and the frames of a run belong to one observation surface, so drawing
  another is a different dataset rather than a re-drawing of this one;
- `--num-envs` at a width the recording does not have — a replay draws the worlds that were recorded;
- `--tag` beside more than one `--appearance-seed`, because one tag for several runs is one directory for several runs
  and the second would overwrite the first.

**A pad's view is dropped rather than drawn again, and that is not a refusal.** A recording holds the rigid bodies and
not the gel's particles (§9), so a rebuilt pad stands at rest: a picture of one would be of a press that is not there,
and it would be a plausible frame of the wrong thing rather than a missing one. The tool names the views it left out and
draws the rest as it always has, so a run with pads is still replayable — its pads are simply not among the frames the
variant writes, and the frames of them are in the recording that was replayed.

**Dataset replay** preserves the source cameras and identity. Presentation replay (§14) may add explicit cameras. The workbench tasks additionally provide seeded CC0 wood colour/normal maps on their scenery
(`docs/02-tasks/workbench.md` §14). Generic object `pattern` choices remain the procedural maps or
the asset's own (`docs/02-tasks` §10.2); scenery randomisation does not replace an object's material.

## 13. Drawing a collection that kept no camera

A run can be told to build no camera at all (`--no-camera`, `docs/02-tasks` §12), and what it writes is then a
trajectory and not a film: poses, joints, actions and outcomes, and no frames. This tool draws that file too, which is
what makes the split a *two-step* collect rather than a one-step one — the collection pays for physics, and as many
drawings as there are looks pay for a camera read each.

**What the second step is gated on changes, and it has to.** §10's refusal compares the recording's `spec_hash` with
the built environment's, which is right for a recording with pictures: its frames *are* its observation surface. A
state-only collection has no camera group in its spec at all, so that comparison can never succeed — measured on the
move-cup task, `2f939025a9edb683` for the collection against `c5e77f603ffab55c` for the same task with a wrist camera
observed. The two steps are therefore gated on **`TaskSpec.geometry_hash`**: the same spec with its camera half left
out — no camera observation group, no `metadata.camera_views`, no `metadata.camera_mounts` — which the collection writes
beside its `spec_hash` and which is measured equal across the two steps (`tests/tasks/test_move_cup_spec.py`) while
still moving when the episode length does.

**What the drawing rebuilds is the run's own declaration.** A frames-less recording names its views in its identity
rather than its schema, because a run that built no camera has no frame to declare one by, and this tool draws the views
that run stated — refusing by name where the rebuilt scene does not carry one. A recording that keeps no frames *and*
has no such declaration is a run made with `--no-video`, which renders and discards, and it is still refused: there is
nothing left that says what to look through.

**A view only declared has no recorded lens**, because no camera was built to state one from, so it is drawn through the
lens its own entry states in the sheet the drawing rebuilds from (`docs/02-tasks` §13) — the same lens the collection
would have built. The views are the whole of what a drawing inherits from the
pass that had a camera, which is why they are written down even though no frame ever used them.


The replay CLI warms the renderer for 64 frames at the first recorded pose before
logging images. No physics or recording time advances during warmup; it allows
progressive lighting and material loading to settle. `--warmup-frames 0` disables
this for a renderer that does not need it.

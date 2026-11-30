# 04 Hardware — tools, limits and the interface to the other modules

## 6. Tools

A tool survives only while it verifies a block a normal run performs: the build's invariants, the object, the cycle's
outcome, the contact law the unsolved grip depends on, or the planner. Fourteen survive: **ten checks and four
commands**. Capture stays on by default in all of them — the eager path is a different physical realisation. Every tool
in `tools/` answers `--help` with its usage and every parameter, before it touches the stack; `tests/test_tool_help.py`
is the scan, and `asset_closure.py` is the one it was written for (it used to read `--help` as an unknown set name and
run the check instead).

- **`diag_grasp.py`** — cycle vs the task predicate; close press depth, each jaw's peak, longest both-loaded run.
  Trap: red by design; seed 7 + `--repeat N --noise 0.030` or the layouts differ; it drains resets.
- **`diag_grip_force.py`** — the contact law: stiffness, realised interference, and the onset geometry at close entry.
  Trap: the cup is pinned, so it is a law, not a grasp test (`--free`); onset moves 2.5-9.0 mm between repeats.
- **`diag_robot_plant.py`** — the runtime plant: held gains, the scripted arm's weightlessness, the servo lead, reset,
  and the controller's gravity model against the load the plant is holding at rest.
  Trap: must be runtime (a config test cannot see a dropped gravity flag); exit 1 when the arm carries a load, or when
  the model disagrees with the actuator torque by more than 0.5 N·m.
- **`diag_mass_props.py`** — mass and inertia the solver integrates, against density times collision-mesh volume.
  Trap: the per-build `negative mass` warning is a false positive; exit 1 on a bad mass, inertia or disagreement.
- **`diag_friction.py`** — `Model.shape_material_mu` and the contact dimension off the built model and the MuJoCo geoms.
  Trap: 1.0 is Newton's default, so an experiment at 1.0 measures the default; a pair resolves to the max of the two.
- **`diag_cup.py`** — the reference cup read from USD (profile, closed-shell volume, mass), the constants, the spawn.
  Trap: ported constants are a claim; the layer has no `PhysicsRigidBodyAPI`, hence the committed wrapper.
- **`asset_closure.py`** — every USD layer the robot and the cups reference resolves inside the local cache, offline.
  Trap: a render-only dependency (`OmniPBR.mdl`) is a warning; a physics or geometry one exits non-zero.
- **`diag_frontend.py`** — warp-first twice: each `deps` symbol's module, and each live component's module.
  Trap: a falling-back candidate is a silent downgrade; exit 0 needs no live component from the stable package.
- **`diag_curobo_ik.py`** — the FK/IK round trip, solve timings, and an unreachable pose reported, not raised.
  Trap: it re-runs FK instead of trusting the solver's self-reported error; a solve needs a CUDA kernel backend.
- **`render_video.py`** — software render of simulation state (collision meshes at live poses) with forces annotated;
  `--views wrist`, `--views scene` or `--views wrist,scene`, each panel labelled from the mount it was drawn through
  (`docs/07-visualization` §8). Trap: a frame here is state, not a camera's own frame, so a wrong prim path draws a
  plausible other scene; the camera tier's own frames are `diag_camera.py`'s. An empty view list is refused with a
  reason.
- **`diag_camera.py`** — the camera tier against the mounts it was built from: pose error (mm, mrad), clear-colour
  share, distinct colours, the centre ray's distance per scripted phase, one video plus stills per view, and one depth
  picture per view beside it. Flags: `--views wrist,scene --task-config FILE --envs N --steps N
  --controller {scripted,zero} --every N --depth-video`. `--task-config` builds the scene from the sheet
  `tools/run_task.py` reads as well, so a still carries the lighting, the paint and the sky a collection would
  (`docs/02-tasks` §10) — it is what makes this the tool to *look at* an appearance statement with; a file that also
  states a `sensors:` block is refused, because `--views` is this tool's own statement of which views to build.
  `--depth-video` (the default) writes `<view>-depth.mp4`, a grey frame per plane on the range that view
  measured over the sweep — near is white, far and no-hit are black, and the range is printed and in `camera.json`,
  because a picture whose scale is unknown says nothing. It is a **picture, not the depth**: a plane is 4 bytes per
  pixel per frame, the tool keeps the sweep's worth of them (a long run is what `--no-depth-video` is for), and the
  metres stay in the plane and in the recording (`docs/11-recording` §4). It is the repository's only depth picture
  (`docs/07-visualization` §8). Trap: the pose is compared against the *live* body pose, so it drifts while the arm
  moves (§4), and the strict bound is checked at rest. It exits **3** on a view that draws nothing, the one failure a
  frame of the right shape would hide.
  The report identifies each camera by its measured `bind` (or `world`); orientation error is the rotation
  angle in radians multiplied by 1000, matching the milliradian acceptance threshold.
- **`run_task.py`** — the smallest complete loop: build the scene, drive it with a controller, log each episode.
- **`run_plan.py`** — slots collapsing into waves in one process; `--print-only` checks a plan without a build.
- **`bench_scale.py`** — the cost per control step and the throughput against the number of environments.

Retired, no longer re-runnable from this checkout: `diag_press.py`, `diag_cup_drop.py`, `diag_grasp_map.py`,
`diag_contact_interface.py`, `diag_jaw_partners.py`, `diag_substep_load.py`, `diag_lean.py`, `diag_curobo.py`.

## 7. Limits

- Nothing is stubbed: `hardware/sensors/` holds `contact.py` and the camera tier, both wired into the scene.
- The frame transformer is not written (§4); an end-effector pose is derived from a body index, not a named frame.
- The **head** camera is not written: the reference tier is "head + wrist", no mount has been measured on the robot's
  head, and the second view the shipped sheet states is the world-fixed scene camera (``bind: world``, §13.1). Adding one
  is a mount with numbers behind it — `camera_cfg` builds whatever mount it is given.
- Camera legality is a `data_types` set on the renderer a run selected — the vision tier
  (`deps.facts.VISION_TIERS`) against the backend's own kinds (§10). A `data_type` the renderer does not publish is
  warned and dropped; one it *advertises and cannot draw* — depth beside colour on the RTX backend — is refused.
- **Depth without a renderer is not written** (`MultiMeshRayCasterCameraCfg`, multi-mesh ray casting): depth comes from
  the tracer, and from nowhere else.
- **Black outside the image circle is a mask, not a ray**: the tracer takes one direction per pixel and cannot be told
  to shoot nothing, so the pixels a lens has no ray for are zeroed where the frame is read — colour and depth — rather
  than drawn with the domain's edge ray (§4). **Either of a lens' two limits bounds the mask**: the mode's own domain
  (an orthographic fisheye's quarter turn, an image circle smaller than the sensor) and the narrower angle the lens
  states for itself (`angular_limit_deg`), which is how a characterisation says "I have no measurement past 45 degrees"
  — a pixel between the two is masked, and `rays.limitation` names the narrower of them
  (`tests/hardware/test_rays.py`). A lens that covers every pixel allocates no mask, and a run prints the share it
  masked for every view it carries.
- `focal_length`, `horizontal_aperture` and `clipping_range` live on `spawn` (`PinholeCameraCfg`), not on `CameraCfg`.
- `CameraCfg.OffsetCfg` defaults to `convention="ros"`; this tier authors `"opengl"`, which needs no conversion.
- A frame reaches the MDP only when the task observes it (`SensorsCfg.observe`, `docs/02-tasks` §3.5) and a dataset
  only when an export asks for one (`docs/10-export`).
- Collision-aware trajectories are not written; cuRobo's trajopt is the next entry in `hardware/planning/`.
- Nothing in `control/` or `tasks/` calls `CuRoboPlanner`; the scripted tier servos with `solve_position_step`.
- cuRobo cannot sit in the control loop (6.5 ms against an 8.3 ms tick), so it supplies waypoints only.
- `CUROBO_TOOL_FRAME` is `panda_hand`, not the finger midpoint the grasp is expressed at (§3); a consumer must
  translate. The DLS step is not a planner: no collision model, no joint-limit-aware global search, no answer to "is
  this pose reachable at all?", and a singular matrix when the state is non-finite.
- Tactile and visuotactile sensing is **in as a tier and as a kind**: the pad asset, the soft body and the ray cast that
  draws it are §14, the entry a task config declares is §14.6, and the body it puts in the run's own model is §14.5. What
  is not in yet is the pad's place in a recording (§14.6 names it). The reference path is IPC (`uipc`), excluded by the
  Newton-only rule; what §14 uses instead is Newton's own `SolverVBD`, through `isaaclab_contrib`'s coupled MJWarp + VBD
  manager.
- Force/impedance control and surface grippers are refused; Newton's USD parser rejects surface grippers.
- Other robots and actuator modelling are out under the one-robot-end-to-end rule. A **sensor kind registry is in**: a
  kind is where a sensor's behaviour lives — which scene field an entry becomes, which roles it offers, what Newton
  config it builds — so a task config names one per entry (`docs/02-tasks` §13) and a further kind is a registry row
  rather than a branch in a caller. The kinds this tier registers are the camera (§4), the contact sensor (§4) and the
  gel pad (§14.6).
- The gripper sensor's limits are §4's: body-level and unfiltered, one `vec3f` per jaw, no points, no friction;
  `pose_w` raises.
- `FRANKA_GRIPPER_CLOSED_Q` and `franka_joint_summary` are absent from `__all__` and both `__init__.py` surfaces.

## 8. Interfaces to the other modules

| Module | Hardware gives | Hardware needs |
|---|---|---|
| 01 Deps | capability strings (contact, camera, planner) | `deps` seam, `Capability`, `boot()` |
| 02 Tasks | name exprs, poses, gripper values, sensor cfgs, planner | which sensors the MDP reads; planner use |
| 03 Assets | nothing; it owns the USD path contract | the cached path; `hardware/` resolves no path |
| 05 Logger | JSON-able robot and sensor summaries | the run dir and config snapshot |
| 06 Control | the scripted expert's grasp, which collect needs | nothing directly |
| 07 Visualization | the mounts a state-drawn panel projects through, and the sensor's frame reader | nothing: a viewer is on no path this module runs |
| 08 Runtime | the contact model both presets carry | `InstanceCfg.physics_preset`; memory limit |

**A run's sensor *roles* are also a file** (`hardware/sensors/views.py`: §4's statements in the form a tool reads it).
`ViewsCfg` is `roles`, one `ViewRoleCfg` per sensor naming the sensor it is about — a file cannot know the task's sensor
names, so an entry names its own — and the role this run gives it: `observe` (built, recorded, and one observation group)
or `record` (built and recorded only). A sensor the file does not name is one the run does not build, so the sheet is the
study's own statement of which sensors it uses and what for, and the order of the entries is panel and axis order — for
the kinds whose registry row offers roles at all (`docs/02-tasks` §13). What a
sensor *is* — its lens, its resolution, where it stands — is the task config's sensor block (`docs/02-tasks` §13), which
is the split `docs/02-tasks` §6a states. `read_views_config(path)` returns the block and the keys the file stated,
and `ViewsConfigFile.task_fields()` the task-config field those keys land in: a role is a statement about the task's own
sensor entries, so the file's `roles` key lands in the config's `sensors` field, which is what the runner's
one-setting-one-home check compares against a task config.
`tools/run_task.py --sensor-config` reads one and writes that one field — the place the `--camera-*` flags land — so a
role has one meaning and one implementation, and a field the file does not state keeps the task's own.
`tests/hardware/test_views_config.py` holds the block's rules and
`tests/tools/test_sensor_config_flag.py` is where it meets the config.

Capability strings Hardware exports: `sensor.contact`, `camera.rgb`, `camera.depth`, `curobo`.Both presets carry `condim` 6 with the 40 mm torsional and 10 mm rolling levers; neither is a cheaper model.
Sizing on this 12 GiB card: 1024 environments fit at the shipped contact model (~7 MB each); 4096 do not.
Module 01's `VISION_TIERS` is what says a camera's `data_types` can be published at all, and `OSL-VER-005` is where a
tier it does not declare is refused.

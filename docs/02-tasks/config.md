# 02 Tasks — the config example, the file layout and config files

## 4. Config example

`MoveCupCfg(ManagerTaskCfg)` sets `TaskMetaCfg(task_id="OSL-MoveCup-Franka-Warp-v0", requires=("newton.mjwarp",
"env.warp.manager"), tags=("manipulation", "move_cup", "franka"))`.

```python
episode = EpisodeCfg(length_s=22.0, is_finite_horizon=False, success_hold_s=0.5)
target_cup = "random"; reference_cup = "random"; placement_side = "left"   # each may be a fixed name
cup_spawn_mode = "cube"   # "cube" | "die" (25 mm cube) | "bar" (25 x 25 x 60 mm) | "rod" (25 x 60 mm cylinder) | "proxy" | "usd" (needs the cache)
goal_gap = 0.10           # goal point beside the reference cup [m]
scene = MoveCupSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False)
decimation = 20           # physics steps per control step; written by the instance's preset
sim = SimulationCfg(dt=1.0/600.0, physics=NewtonCfg(num_substeps=10, use_cuda_graph=True))
```

- Physics is declared explicitly, never inherited from a default; `__post_init__` applies `InstanceCfg()` and resolves
  the grasp width and press from the spawn mode and approach.
- `scene.num_envs = 1` is a declaration only, the width is the instance's. `MoveCupPlayCfg` is the deterministic eval
  variant: no reset noise, `target_cup="blue"`, `reference_cup="yellow"`, `placement_side="left"`.

The second family states the same three things and its own placement goal (§9):

```python
placement_side = "random"   # left | right | random: the side the plate is drawn on, per episode
goal_gap = 0.0              # the goal *is* the plate's axis, not a point beside it
place_z_offset = 0.034      # the cube's origin belongs 34 mm above the plate's: its top plus half a cube
cube_reset_xy_noise = 0.020   # the cube is jittered about the centre of the table
plate_reset_xy_noise = 0.020  # ... and the plate about its offset
```

- `ManipulationTaskCfg.__post_init__` applies the shared half — the default instance, the episode clock and the sensor
  binding — and a family adds its own derived values around it (`MoveCupCfg` its mode-dependent grasp, `CubePlateCfg`
  the cube's).
- `"cube"` is **painted** (`CUBE_COLOUR`, linear RGB `(0.35, 0.18, 0.07)`), all three slots, through a
  `primvars:displayColor` on the mesh rather than a material — the one colour source the ray tracer reads for a body with
  no bound material (`docs/04-hardware` §4, `deps/visual.py`). It is a visual property only: the physics material,
  mass and collider are untouched, and the rendered pixel is asserted in `tests/integration/test_camera_render.py`. The
  other two spawn modes are reference assets with their own appearance.

## 5. File layout

```
tasks/                 # reaches the stack through deps, except mdp/** and the families' env.py, which import warp
  spec.py   TaskSpec, ObservationSpec, ObservationGroup, ActionSpec, SuccessSpec, camera_groups(), stated_mount()
  interfaces.py   Task, TaskState, SuccessCheck, EvaluationResult, up_z_from_quat
  kit.py    the scene kit every family builds on: the robot, the table, the cube, the contact material, TaskSceneCfg
            (which declares no sensor), bind_sensors(), bind_asset_paths()
  cfg.py    TaskMetaCfg, EpisodeCfg, SensorsCfg, CameraObsCfg, AppearanceCfg, PhysicsRequirementCfg,
            TaskCfg, ManagerTaskCfg, ManipulationTaskCfg (the plant, the contact model, the sensors, the appearance and
            the measured solver)
  appearance.py  AppearanceCfg, LightingCfg, LightCfg, LightDrawCfg, PaintCfg, the per-episode draw (§10) (stated in `appearance_cfg.py`, drawn by `appearance_draw.py`)
  env.py    TaskEnv, ManagerTaskEnv, ManipulationTaskEnv (the device arrays, the settle, the park, the reset chain,
            the appearance draw)
  config_file.py  TaskConfigFile, read_task_config(), load_task_config(), ConfigFileError
  registry.py  FAMILIES, TASKS, TaskRegistration, family_of(), load_cfg(), load_env(), register_all()
  mdp/      state.py  observations.py  cameras.py  rewards.py  terminations.py  actions.py
  move_cup/ __init__.py  reset.py  task.py  env.py  success.py
            assets.py (with assets_modes.py, assets_profile.py, assets_geometry.py and assets_scene.py)
            cfg.py (with cfg_task.py, cfg_mdp.py and cfg_grasp.py)
  cube_plate/ __init__.py  assets.py  reset.py  cfg.py  task.py  env.py  success.py
```

- The family is the part a task id does not carry: its tasks share a scene contract, so several run in one process.
- Two families share the three files that are not about objects — `kit.py`, `cfg.py`'s `ManipulationTaskCfg` and
  `env.py`'s `ManipulationTaskEnv` — and each adds its own `__init__.py`, `assets.py`, `reset.py`, `cfg.py`, `task.py`,
  `env.py` and `success.py`.

## 6. Config files

With neither `--task` nor `--task-config`, `tools/run_task.py` loads
`examples/configs/move-cup-factory.yml`: Franka/Panda, three cubes, the factory
room and wood-PBR workbench, with wrist and scene cameras rendered by OVRTX.
The default sheet is resolved relative to the repository, not the caller's
working directory. An explicit task id or config file replaces this default.
`--task OSL-MoveCup-Franka-Warp-v0` keeps the minimal camera-free task;
`examples/configs/move-cup.yml` keeps the plain-table Warp camera configuration.
Factory asset and appearance requirements are in §14.1.

`tools/run_task.py --task-config FILE` takes the task config from a YAML file instead of a registered id, and the
two are mutually exclusive — the file names its own task, so a run cannot be handed two:

```yaml
task: OSL-MoveCup-Franka-Warp-v0      # required, and the only reserved key
cup_spawn_mode: proxy                 # any field the config class declares
episode: {length_s: 30}               # YAML has one number type: 30 is read as 30.0
rewards: {grasp: {weight: 2.5}}       # any leaf, including an MDP term's own parameters
```

- **A task file states what the task provides, and that includes every sensor it carries — in one `sensors:` block
  (§13).** A sensor's name, its *kind* and the fields that kind declares are facts about the robot and the scene, so they
  are stated once, here; nothing else defines a sensor, so a task config with no such block carries none. What a run
  *does* with the sensors whose kind offers roles is the role file's own statement (§6a), and it states only that: the
  role file selects and re-roles the task's own entries, so the two sheets cannot restate each other.

- **The mechanism is Module 01's** (`deps/settings.py`, `docs/01-dependencies` §5), and this module is the task tier's
  half of it: the reserved key, the registry lookup, and the two functions a tool calls. `read_task_config(path)` reads
  the YAML, checks the shape, resolves the id through the registry and returns the settings untyped;
  `TaskConfigFile.build()` constructs the config. Reading needs YAML and the registry, none of the stack, so a sweep's
  files can be checked before GPU time
  (`tests/tasks/test_config_file.py` runs that half in a subprocess and asserts `torch` is not imported). What a file
  may say — the merge, the types, the refusals, the "did it land" check — is stated once, where the mechanism is.
- **A file is a list of settings, not a serialisation of a resolved config.** Everything it does not name keeps the
  value the class declares, and a run's `config.json` is deliberately not loadable: it holds derived fields and the
  fields the instance owns, which are refused.
- **The file is applied through the class's own constructor**, only the named fields passed, so `__post_init__` derives
  from the file's numbers. A setting mutated in place keeps the old mode's geometry: measured on `cup_spawn_mode: proxy`,
  `grasp_z_offset` is **0.081169...** and `side_grasp_height` **0.0** through the constructor against **0.05373** and
  **0.007** for the in-place edit — those two are guarded by `is None`, while `gripper_closed_q` is rebound
  unconditionally (**0.026** either way).
- **A setting that does not land is an error, not a no-op.** The built config is compared against what the file asked
  for and the first mismatch is refused with both numbers: `decimation: 40` → holds **20** (the instance's, see
  `docs/08-runtime.md` §2), `gripper_closed_q: 0.03` → holds **0.027999...** (derived from the object), and on the play
  variant `target_cup: green` → holds **"blue"**, `placement_side: right` → holds **"left"** (both pinned by
  `MoveCupPlayCfg.__post_init__`).
- Other refusals, each with the dotted path of the setting: an unknown setting (the message lists the block's fields), a
  wrong type, a mapping where the class declares no value to check it against (`grasp_ready_joint_pos` is `None`, so a
  partial pose cannot be accepted unexamined), a list holding a mapping, a callable (`func` is code), and a key set
  twice (YAML keeps the last silently).
- `null` means "the class default", i.e. the same as omitting the key, and is refused on a setting that declares a
  value. A Mapping field is **merged**, so `rewards: {grasp: {params: {max_distance: 0.1}}}` keeps the term's other
  parameters, compared key by key so a sibling the class rewrites (`params["closed_q"]`, the derived grip width) does
  not refuse the merge.
- **A block is reached at any depth, and the base is the value the task declares**: `sim.physics.solver_cfg.iterations:
  20` lands (the task's own solver block, `None` under the upstream class alone), and so does
  `observations.policy.joint_pos_rel.params.asset_cfg.joint_names: [panda_joint1]`. What is inside a block is still
  checked against it, so an instance-owned sibling in the same file is refused by name (`sim.physics.num_substeps: 4` →
  holds **10**).
- **A file is self-contained.** It names no base and inherits from no preset, and the **instance** config (`device`,
  `num_envs`, `physics_preset`, ...) stays on the runner's flags. `examples/configs/move-cup.yml` is the shipped example
  and a test loads it; it states every sensor the task carries and no role, which is what lets a run name it and
  `--sensor-config` together (§6a). It sits under `examples/configs/` rather than beside the task it configures because
  **two tools read it** — `run_task.py` and `bench_scale.py`, each through its own `--task-config` — and a sheet several
  tools read is a sheet the study keeps, while a config one tool reads belongs in that tool's own example directory.

Success thresholds are set through the family's `success_*` fields and `episode.success_hold_s` (§3.3).
Their values in `terminations.success.params` are derived; conflicting nested overrides are refused by the
loader's existing check that every explicitly requested setting landed.

### 6a. The role file: which of a run's sensors it carries, and what for

`tools/run_task.py --sensor-config FILE` states what each of the task's sensors is *for*. It is the one part of a run's
config that a *collection and an evaluation of the same study* both state, which is why it is a sheet a study keeps:

```yaml
roles:
  - {name: wrist, role: observe}     # built, its frames enter the MDP as an observation group and are recorded
  - {name: scene, role: record}      # built and recorded, and not an observation
```

- **The task defines a sensor; this file gives it a role** (§13). The sensor's name and its fields are the task sheet's;
  the role is the study's. A role entry names its own sensor, which is why the block is a *list* and not a mapping: the
  names belong to the task that defines them, and a mapping's keys are the class's own.
- **A sensor whose kind offers no role is not this file's business.** It is built because it was declared, and a role
  stated for it is refused by name rather than dropped — a jaw reading is not a picture a study may decline. The two
  roles are the camera kind's: `observe` is built, recorded *and* put in the MDP as the camera observation group (§3.5);
  `record` is built and recorded only. A sensor this file does not name is one this run does **not** build, so a
  wrist-only study is one entry; the order of the entries is the panel order of a recording and the axis order of the
  observation group.
- The block is `hardware.sensors.views.ViewsCfg` (Module 04, `docs/04-hardware` §8), and `apply` writes the roles into
  the task config's own sensor entries, which are what the `--camera-observe` flag lands in.
- **The two files are the two halves of a run: the task file says what the task provides and the role file says what the
  study wants.** The shipped pair splits that way exactly: `examples/configs/move-cup.yml` states every sensor,
  `examples/configs/sensors.yml` states one role per camera, and neither states a field the other does — which is what
  lets `examples/collect-cameras/run.sh` name both. A flag that restates one of them (`--task` beside a task file,
  `--camera-observe` beside a role file) is refused for the same reason.
- The role file and the three camera flags are **mutually exclusive**, and a field stated by both it and the task file is
  refused before anything is built: one setting has one home. The check is per field, so a task sheet that states a lens
  is not refused beside a roles sheet.
- `examples/configs/sensors.yml` is the shipped example, read by `examples/collect-cameras/run.sh`; `tools/bench_scale.py
  --sensor-config` reads the same file to measure a scene that carries and observes cameras (`docs/08-runtime` §2).

## 12. A run that builds no camera at all

`tools/run_task.py --no-camera` states the camera half exactly as §6a does and then constructs none of it. It is
**stronger than `--no-video`**, and the difference is the whole reason it exists: a declared view that is never read
still renders on every control step that reads it, so `--no-video` saves the *storage* and not the work, while
`--no-camera` saves both. What such a run is, is a **trajectory**: where every body of the scene was, one
`scene/<body>/pose` channel per body, beside the joints and the actions (`docs/11-recording` §9).

- **It drops the camera kind, roles and all.** The camera entries go so that no sensor is constructed, and the roles go
  with them, because the MDP's camera group is *derived* from the entries whose role is `observe` (§13): an observed
  entry left in place would declare an observation group whose frames no run could fill, which is the rows-of-zeros
  failure `camera_groups` refuses at spec time. A camera free run therefore has no `CAMERA_GROUP` in its spec, and its
  contact entries — which have no role to drop — stay exactly as the sheet declared them.
- **The sensors are still stated, and that is not bookkeeping.** A drawing pass has to rebuild them before its frames
  can be called frames of *this* run, and a run that declared none leaves nothing to rebuild — so the run records
  `declared_views` and `declared_observe` in its identity, which is the only place they survive, since the config the
  run actually builds from has no camera at all.
- **It is refused beside `--video`**, which is one statement said twice: with no camera built there is no frame to keep.
  The refusal names both flags rather than ordering them, and it is made before a scene is built, because both halves
  follow from the arguments alone.
- **The flag is spelled `--camera`/`--no-camera`**, and the direction matters: `argparse.BooleanOptionalAction` builds
  the second name by prefixing `no-` to the one it is given, so declaring `--no-camera` would make it the negative form
  of `--no-no-camera` and passing it would set the value to false. The base name is the positive one.
- **Everything else is left exactly as declared**, which is the constraint that makes a re-drawing a re-drawing: the
  bodies, their placement, the appearance, the physics and the MDP are untouched, so the scene a later pass rebuilds is
  the scene this run ran in and the poses it reads are poses of that scene.

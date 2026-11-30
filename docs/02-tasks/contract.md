# 02 Tasks — the contract, the warp MDP library and the observation surface

## 1. What a task is here

- Artifacts: the `@configclass` records plus the frozen `TaskSpec`/`ObservationSpec`/`ActionSpec`/`SuccessSpec`; the
  pure `Task` ABC; and `TaskEnv`, the glue that validates spec against runtime. The observation surface is the
  independent variable of the study.
- Tasks owns MDP term composition, the warp kernels, success/eval, the metric channel, registration and the manifest.

## 2. The contract the stack imposes

- Warp envs reuse the stable cfgs: `ManagerBasedEnvWarp` is a plain object, `ManagerBasedRLEnvWarp` adds `gym.Env` and
  `is_vector_env = True`, `DirectRLEnvWarp` derives from the stable `DirectRLEnv`; no warp-specific `*_cfg` exists.
- Terms are plain callables, not strings, writing into a pre-allocated buffer; no declared dimension raises at build.
  Signature: `def term(env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None`, carrying
  `@generic_io_descriptor_warp(out_dim=3, observation_type="ObjectState")` and launching a `@wp.kernel`.
- Shapes: observations `(num_envs, D)` float32, rewards `(num_envs,)` float32, terminations `(num_envs,)` bool; events
  are `(env, env_mask, **params)` with no `out`. Resets are a boolean `env_mask`; `RewardManager.reset` raises
  `RuntimeError` if it is `None` while capturing, so `env_ids` never reaches a captured path, and no buffer is allocated
  in the step loop.
- No `wp.to_torch`, no torch arithmetic, no lazy asset properties in a captured scope. Capture-safe: `joint_pos`,
  `joint_vel`, `root_link_pose_w`, `body_link_pose_w`, `body_com_vel_w`, `root_com_vel_w`; the `@capture_unsafe` ones
  (`root_com_pose_w`, `root_link_vel_w`, `body_link_vel_w`) raise.
- `concatenate_dim` must be 0 or -1 with `history_length == 0`; history raises `NotImplementedError`. `Scene` stages cap
  at `WARP_NOT_CAPTURED` because the actuator model uses `wp.to_torch` and torch indexing; sensors get `env_ids` only.

### 2.1 The gaps this library fills

- No manipulation terms on the warp path: 11 observations, 16 rewards, 4 terminations, 6 events, 2 actions, all classic
  or locomotion. No object/goal pose, gripper state, reach/lift/place reward, success termination, no gripper action, and
  no warp action beyond `JointPositionAction` and `JointEffortAction`.
- No Franka pick-and-place on Newton (`Isaac-Lift-Cube-Franka-v0` hardcodes `self.sim.physics = PhysxCfg(...)`), no warp
  task ships a camera, renderer or ray-caster observation, and no USD asset ships locally (upstream paths are remote
  HTTPS, fetched by a helper that imports `omni.client`; the cache is `docs/03-assets.md`'s).
- Newton's MJWarp USD parser rejects reversed `body0`/`body1` joint ordering, surface grippers are PhysX-only, and
  material-randomization events are unimplemented: the gripper must be joint-driven.

## 3. The task contract

A manipulation environment owns one live simulation per process. Construction refuses an already-live context before
registering model callbacks. If construction fails, its managers, scene and simulation are released; callbacks registered
before the simulation existed are also removed. The original construction exception remains the reported failure.
`deps.scene_lifecycle.scene_construction` supplies this boundary around `tasks.env_scene._SceneBuild`; a failed build
must not leave prims or model callbacks for the next task.

- `TaskCfg` is a mixin, not an env cfg: `meta: TaskMetaCfg` (`task_id`, `version`, `workflow`, `description`, `tags`,
  `requires`), `episode: EpisodeCfg` (`length_s`, `is_finite_horizon`, `success_hold_s`),
  `sensors: SensorsCfg` (every sensor this run carries — `entries`, one entry each, plus the camera half's run-wide
  `renderer`, `projection` and `fov_deg`; §13 is the normative statement of the mechanism),
  `appearance: AppearanceCfg` (the light rig and the per-object paint a run draws, and what an episode may vary about
  them; inert as declared, §10) and
  `physics_requirement: PhysicsRequirementCfg` (`control_hz`, `contact_hz`, `min_contact_samples`, `max_solver_us`).
- **A sensor is data, and its kind is a registered name** (§13). An entry is a `hardware.sensors.kinds.SensorCfg`: it
  states its own `name` and `kind`, an optional `role`, and the fields its kind declares — a camera's whole mount
  (`bind`, `frame`, `eye`, `lookat`, `up`, the lens, `clipping_range`) or a contact sensor's body expression and cadence.
  `SensorsCfg` is the one place a sensor is defined, so a task config with no `sensors:` block carries none, and
  `tasks.kit.bind_sensors` writes one scene entity per entry — `camera_<name>` for a camera, the entry's own name for a
  contact sensor. §13 has the refusals and the roles.
- **The camera half is read as names through the same block.** `SensorsCfg.views` is the camera entries' names in
  entry order, which is panel order and the axis order of the group; `mounts` is the same entries as *statements*;
  `entry(name)`, `names()`, `of_kind(kind)`, `camera_entries()` and `resolved_mounts()` are the rest of the reads. The
  names are in the spec metadata (`camera_views`) and in `spec_hash`, so a wrist-only collection and a wrist-and-scene one
  are distinguishable, and `camera_entity_name` checks each one is a name.
- **An entry states its whole mount, so nothing is inherited and nothing is defaulted.** The two mounts the shipped task
  states are **measurements as data** in the sheet that ships them (`examples/configs/move-cup.yml`, `docs/04-hardware`
  §13.1), not constants in the tier, so a camera entry that leaves a placement field out is refused by name and there is
  no tier-side mount for it to fall back on. A **list** rather than a mapping, because the names are the task's:
  `sensors: {entries: [{name: tabletop, kind: camera, role: record, bind: Table, eye: [...], lookat: [...], up: [...],
  projection: perspective, fov_deg: 60, width: 320, height: 180}]}`.
- `SensorsCfg.observe`: the cameras whose role is `observe` — their frames enter the MDP as one observation group,
  resolved into a `CameraObsCfg` by `SensorsCfg.observation()`. Empty by default — a camera is data generation until a
  run says it is an input — and a camera observed twice, or two observed cameras whose entries disagree about resolution
  (one group is one tensor), is refused at build. §3.5 has the group, the capture constraint and the cost.
- `SensorsCfg.projection`/`fov_deg` re-lens every carried camera for a run, with the ray tracer's own flags
  (`hardware.sensors.rays`); an entry's own lens fields win for that camera alone, which is how a 200-degree wrist
  fisheye sits beside a 58-degree scene pinhole (`docs/04-hardware` §4). `SensorsCfg.renderer` and an entry's own
  `renderer` are the same pair one subject over — which backend draws that camera (`docs/04-hardware` §10, §13). The
  entries, with the run-wide statements folded under them, are the spec metadata's camera half too —
  `metadata["camera_mounts"]`, 15 keys per camera with `renderer` and `clipping_range` among them
  (`tasks.spec.stated_mount`; `tests/tasks/test_cube_plate_spec.py`) — because a collection drawn through a fisheye, or
  by another renderer, is not the same data as one drawn through a pinhole.
- `ManagerTaskCfg(TaskCfg, ManagerBasedRLEnvCfg)` is the shipped base. `PhysicsRequirementCfg` declares what the
  instance must deliver; `InstanceCfg.verify` refuses anything else.
- `ObservationGroup`: `name`, `dim`, `kind`, `dtype`, `terms`, `history_length`, `requires`, `decimation`;
  `flattened_dim` is `dim * history_length`. `ObservationSpec` adds `concatenate_dim` and `capabilities()`. `kind` is
  `state` for the vector groups and `rgb` for a camera group, whose `dim` is pixels x channels.
- Group names are the policy interface: `obs_groups = {"policy": ["policy"], "critic": ["policy", "privileged"]}`. And
  the two groups are a claim about the **robot**: `policy` holds what a controller on it has — its own joints and the
  command it was given — while the object's pose and velocity, the goal and the contact forces are `privileged`, which
  is what makes a camera-conditioned policy a question about *seeing* the object rather than being told where it is.
- `TaskSpec` is frozen and hashable: `to_dict()`, `manifest_json()` (sorted keys), `spec_hash()` (sha256, first 16 hex).
  The hash has **two halves**, and the camera half is exactly the part a two-step collect is allowed to vary:
  `CAMERA_METADATA_KEYS` (`camera_views`, `camera_mounts`) is left out of `geometry_hash()`, so a state-only collection
  and the drawing that rebuilds its cameras share one geometry hash while a collection drawn through a different lens
  does not (`docs/11-recording` §13).
- `Task` requires `success_check(state) -> SuccessCheck`; `TaskEnv` adds `_validate_spec_against_runtime()` and
  `evaluate_rollout()`. Sizes and rates live in the config, never in an `__init__` body.

### 3.1 The `tasks/mdp/` inventory

- Observations (dims): `gripper_joint_pos` 2, `gripper_open_ratio` 1, `cup_pos_in_base` 3, `cup_quat_in_base` 4,
  `reference_pos_in_base` 3, `goal_pos_in_base` 3, `side_command` 1, `cup_lin_vel` 3, `gripper_contact_forces` 2. The
  terms are what this inventory is; which group each sits in is the task config's, and the four that describe the scene
  — where the cup is, how it is turned, how fast it moves, and where the goal is — are the privileged group's
  (`tasks/move_cup/cfg.py`).
- `cameras.py`: `camera_frames` — the one term that is not asset state. It copies each observed view's newest frame into
  its slot of the flat row (`(num_envs, views x height x width x 3)`, `[0, 1]`), and is marked `@warp_capturable(False)`
  (§3.5).
- Rewards: `reach_cup_exp`, `cup_to_goal_exp`, `lift_cup`, `upright_cup`, `grasp_bonus`, `success_bonus`.
- Terminations: `task_success` (the hold latch), `cup_dropped`. Actions: `GripperWidthAction` with
  `GripperWidthActionCfg`, following upstream's two-stage contract.
- `state.py`: `select_cup_pose`, `select_cup_velocity`, `upright_score`, `spatial_linear_speed`,
  `relative_vec_in_base`, `relative_quat_in_base`, `to_int32_warp`, `CUP_SLOTS = 3`, and the env-owned array contract.
- Cups are three `RigidObject` assets read live by slot, so no per-step gather exists. Upstream terms composed:
  `joint_pos_rel`, `joint_vel_rel`, `action_rate_l2`, `joint_vel_l2`, `time_out`, `reset_joints_by_offset`.

### 3.2 The gripper action

- The channel is a width, not a sign: `a = -1` closes, `a = +1` opens, values between interpolate; `action_dim` is 1.
- The closed endpoint is the grasp width, not the mechanical stop: cube 0.030 m radius less 0.002 m press is 0.028 m per
  jaw against a 0.040 m open endpoint. `max_close_step` clamps the fall per call and defaults to `None`; a binary
  channel cannot stop the close on measured contact.

### 3.3 Success, evaluation and the metric channel

- Training reward is dense and staged; success is a termination plus the pure predicate in `tasks/move_cup/success.py`,
  which the warp kernel mirrors and a parity test compares.
- `task_success` counts consecutive true steps and latches for the rest of the episode after `hold_steps`, reset per
  environment, with no Python in the step loop.
- Both manipulation families derive their success term parameters from the task's `success_*` fields and
  `episode.success_hold_s`, which also supply `SuccessSpec` and the recorded thresholds. The default hold is **1 s**.
  `configure_success()` runs during construction and after an instance applies its timing or overrides.
  Hold duration is a minimum: `max(1, ceil(success_hold_s / (sim.dt * decimation)))` consecutive control steps.
  A one-ULP rounding allowance avoids adding a step at exact sample boundaries.
  Zero means the first true sample; negative or non-finite durations are refused. Non-integral durations round up
  to the next sample, so the effective hold may be less than one control period longer than requested.
  `tests/tasks/test_success_config.py` checks configuration, recorded semantics and instance reapplication.
- `TaskEnv.evaluate_rollout()` derives per-env success and `success`/`dropped`/`timeout` from the latch and the
  termination flags; the runner drains episode records, and `extras["log"]` reaches the logger prefixed `Task/`.

### 3.4 Authoring rules

- Terms are `func(env, out, **params) -> None` over a pre-allocated `out`; every observation carries
  `@generic_io_descriptor_warp(out_dim=...)`; resets and events take `env_mask`.
- Every term needs a numeric test and a capture-parity test (eager vs `wp.ScopedCapture()`): a silent capture bug yields
  wrong numbers, not a crash. No capture-safety lint exists; these are conventions, not checks.

### 3.5 The camera observation group

A rendered frame is data generation and diagnosis until a task says it is an input: `SensorsCfg.observe` names the
cameras whose role puts their frames in the MDP, and `tasks.spec.camera_groups()` reads the group they resolve to off the
config, so the spec cannot describe a frame shape the environment did not build.

- **One group, one term.** `tasks.spec.CAMERA_GROUP` (field `camera` on the observations config) holds one term,
  `tasks.mdp.cameras.camera_frames`, copying the sensors' newest frames into a flat float32 row — view-major, three
  channels per pixel, scaled into `[0, 1]`. It is declared `kind="rgb"` with `requires=("camera.rgb",)`: a boot that
  cannot see colour refuses the task rather than filling the group with zeros, and `dim` is pixels x channels. The group
  is the sensor's own frame, **byte for byte**, checked in `tests/integration/test_camera_render.py` against
  `hardware.sensors.camera.frame_rgb` before and after the scene moves — ruling out a buffer filled once, two views in
  the wrong order, and a scale that is not `1/255`.
- **The term's stage is eager.** `sensor.data` renders a due camera during the read, which cannot happen inside a
  captured stage: it reached `Camera._env_mask_has_any`, whose device-to-host read CUDA refuses during a capture
  (`operation would make the legacy stream depend on a capturing blocking stream`), failing the whole step. So the term
  is declared `@warp_capturable(False)`, the observation manager runs its stages eagerly when a camera is observed, and
  the render happens once per control step, between the physics and the observation. A run that observes no camera keeps
  every stage captured.
- **What observing costs, measured** on the shipped pair at two environments over forty control steps: declaring the
  cameras and reading them (what a recording does) is **+3.04 ms per step** against not reading them (**+3.5 %**), and
  observing them *on top of that* is **+0.13 ms per step** (**+0.1 %**) — the row is **3.11 MB per environment**, four
  bytes per channel (the read itself is `docs/04-hardware` §4's).

### 3.6 Multimodal camera observations

`SensorsCfg.modalities` defaults to `("rgb",)`; an explicit selection of
`rgb`, `depth` and/or `pointcloud` creates the corresponding groups
(`camera` is the existing RGB group name). All selected observed views share
a resolution. Depth uses two channels and point clouds four: metric values
followed by validity, as specified in docs/04-hardware §15.
The same acquisition reader serves MDP terms, model execution and recording.
Required depth without renderer support raises an error during configuration.
The optional `record_samples` flag also preserves timestamped RGB samples;
non-RGB modalities enable this automatically. Simulation truth remains in the
separately named `privileged` group and is never inferred to be a camera input.

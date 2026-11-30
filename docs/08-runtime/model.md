# Module 08 — Runtime: the process, the width and the trials

Owns the process-level simulation parameters (`runtime/cfg.py`), the task registry (`tasks/registry.py`), the slot and
wave model (`runtime/plan.py`), the trials a run runs (`runtime/trials.py`), the wave runner (`runtime/instance.py`, with
the values it returns in `runtime/results.py`) and
the commands `tools/run_plan.py` and `tools/bench_scale.py`. It owns *how wide* a process runs — width, resolution,
device, seed and viewer. The pipeline that chains several such processes into a study's whole artefact is §7
([pipeline.md](pipeline.md)).
Depends on `deps/` (its `configclass` symbol),
`tasks/cfg.py`, `control/`, `logger/`, `visualization/`.

## 1. The two stack facts, and what the process owns

* One process holds one live simulation: `SimulationContext.__new__` returns the process-wide `_instance`, and
  `NewtonManager` keeps the builder, model, solver, both states and the collision pipeline in **class** attributes, so a
  second environment built while the first is alive binds to the first one's model.
* `ManagerBasedEnv.close()` calls `sim.clear_instance()`, which makes sequential environments in one process legal. So
  two tasks cannot hold different physics timesteps inside one simulation, and no task can apportion the GPU: width,
  resolution, device, seed and viewer belong to the process.
* The scene stays on the task config, because a wave shares one scene by definition.
* `tools/run_task.main()` scopes its dependency capability publication to that invocation (docs/01-dependencies §4);
  an early refusal or a completed run restores the caller's capability set for the next environment.

## 2. Instance config and the resolution contract

| field | default | what it decides |
|---|---|---|
| `device`, `cuda_graph` | `"cuda:0"`, `True` | where and how the solver runs |
| `physics_preset` | `"precise"` | the resolution: `dt`, `decimation`, `num_substeps` from one name |
| `num_envs`, `seed` | `1`, `7` | width, and the sampling shared by every environment in a wave |
| `viewer`, `viewer_envs`, `viewer_port`, `viewer_record_to` | `"none"`, `1`, `None`, `None` | what draws the run |

* `apply(cfg, num_envs=None)` is the single writer of `sim.dt`, `decimation`, `num_substeps`, `sim.device`,
  `use_cuda_graph`, `scene.num_envs`, `seed` and `sim.visualizer_cfgs`; `preset()` raises on an unknown preset name.
  After writing the instance, it calls a task's `configure_success()` hook when provided; the task owns the derived
  termination parameters, including the hold window in control steps (docs/02-tasks §3.3).
* `tasks.cfg.PhysicsRequirementCfg` is the task's half: `control_hz`, `contact_hz`, `min_contact_samples`,
  `max_solver_us`, read by attribute, so the instance never imports the task layer.
* `precise` is a 600 Hz collision pitch with decimation 20 and 10 sub-steps; `approximate` is 300 Hz with decimation 10
  and 20 sub-steps. Both hold the control rate at 30 Hz and the step at 166.7 us, so the pitch is the only knob either
  moves: 200 solver steps per control step, but 20 against 10 rebuilds and 12.5 against 6.25 samples per 48 Hz period.
* **A finer step than 166.7 us is measured and not shipped.** The cube-in-plate family stiffened its *object* contact to
  250 kN/m (`tasks.cube_plate.cfg`), a 241 Hz spring, and on the shipped plate's placement **4 of 6** attempts latch at
  166.7 us against **14 of 16** at 55.6 us (30 sub-steps) — about **2.5x** the cost per control step, which is out of
  budget, so the default stays here and that contact runs with its manifold rebuilt 2.5 times per period. A preset that
  buys the finer step is a config change away (`PhysicsPreset(name="stiff", physics_hz=600.0, solver_us=55.6)`) and the
  numbers above are what it is worth.
* `min_contact_samples=6.0` is the requirement: a 120 Hz resolution samples that contact 2.5 times per period and is
  refused with both numbers (`needs 6 samples per period ... gives 2.50`). `max_solver_us=210.0` is the top of the
  170-210 us plateau; a preset at another control rate is refused first, because `control.scripted` pacing is per step.
* Missing requirement attributes read as "no requirement"; `run_plan.py --print-only` checks a plan without building it.
* `tools/run_task.py --physics-preset` and `tools/render_video.py --physics-preset` resolve a name through
  `InstanceCfg(...).apply(cfg)` and then check `violations` against the task's requirement, so neither a run nor a
  recording can be made at a resolution the task refuses. A recording states the arm it was made at on every frame.
* `tools/run_task.py --task-config FILE` is the **task half of the same split** (`tasks.config_file`,
  `docs/02-tasks` §6): a file names the task and the settings the task layer owns, while every flag above stays the
  instance half. `--sensor-config FILE` is the sensor half of the same idea (`hardware.sensors.views`,
  `docs/04-hardware` §8): which of the task's cameras a run carries and what each is for — observed, or recorded only —
  in a file a collection and an evaluation share. A file that names a field this module writes — `decimation`, `sim.dt`,
  `sim.physics.num_substeps`, `scene.num_envs`, `seed` — is refused with both numbers rather than ignored.
* `tools/bench_scale.py` reads the same two files: `--task-config` measures a *variant's* curve — mutually exclusive
  with its `--task`, because the registered id is what its *environment* is resolved from and a file states fields and
  not a class — and `--sensor-config` measures a scene that carries and observes cameras. Both are read before the first
  width's build, so a broken file costs a message rather than a build per width
  (`tests/tools/test_bench_scale.py`). `tools/run_plan.py` takes neither: a plan names a task per slot, and a wave's
  config is built by the wave runner (`runtime/instance.py`), so a plan-level task file is that module's change.
* `runtime/record.py` is the second thing that drives environments: it reads a *built* environment (the articulation's
  `joint_pos`, `joint_pos_target` and `body_link_pose_w`) into the plain numpy arrays `export` wants, and it is the only
  file on the export path that knows the simulator exists. `deps/fk.py` is its kinematic half — Newton's `eval_fk` on a
  scratch state, so a commanded target can be turned into a tool pose without the physics seeing the query
  (`docs/10-export` §6a). The wave runner goes through neither: recording is a property of a run loop, and a wave has
  several slots with different tasks in one simulation.

## 3. Slots, waves and ranges

* A slot is a request: task id, `num_envs`, `episodes`, controller, optional seed, overrides, slot id.
* A wave is derived: slots share a wave when their task id, their overrides and their seed agree; one scene, one config
  and one seed. Each slot owns a contiguous half-open env range; waves run sequentially, each closed before the next.
* `episodes` counts across a slot's environments: 256 envs asked for 256 episodes stop after one round. A target is
  checked once per drain, so a batch finishing on one step is recorded whole rather than partly lost.
* Only each live slot's range of the composed action tensor is kept. A finished slot is still stepped with a zero action
  and its records discarded: a mask would make a wave's cost depend on which slot finished first.
* A `scripted` slot no longer chooses the wave's plant: the arm is the task's, so a plan's expert and its policy run
  one arm and it is the one the task ships. A slot that wants another arm states it in its own overrides
  (`robot_high_pd`, `robot_gravity_compensated`).
* `validate(known_task_ids=...)` refuses an empty plan, a non-positive width or episode count, and duplicate slot ids;
  the `slot_from_spec` grammar is `[NAME@]TASK[:ENVS[:EPISODES[:CONTROLLER[:SEED]]]]`.

## 4. The measured width

`tools/bench_scale.py`, play variant, `precise`, controller `zero`, RTX 5070 12 GiB, CUDA graph, 2 warm-up + 15 steps.

| envs | build [s] | step [ms] | env-steps/s | ms/env-step | memory [GiB] |
|---|---|---|---|---|---|
| 1 | 14.7 | 85.6 | 11.7 | 85.64 | 1.35 |
| 16 | 11.0 | 91.0 | 175.8 | 5.690 | 1.51 |
| 64 | 12.7 | 106.2 | 602.7 | 1.659 | 1.88 |
| 256 | 19.9 | 150.8 | 1697.5 | 0.589 | 3.23 |
| 1024 | 43.0 | 312.8 | 3273.4 | 0.305 | 8.51 |
| 1280 | 57.8 | 380.4 | 3364.8 | 0.297 | 9.63 |
| 1536 | did not finish | — | — | — | 11.9 of 12.2 |

* **A control step is nearly flat in the width.** 1024 worlds cost 3.65x one world (85.6 ms against 312.8 ms) for 1024
  times the work, and throughput rises 281x (11.7 to 3273.4 env-steps/s). This is an upper bound; the curve is still
  falling at 1280.
* **Memory binds before time does.** 1.35 GiB for the CUDA context plus one world, plus roughly 7 MB per environment
  (7.16 GiB from 1 to 1024 envs at the `condim` 6 contact model), so the ceiling between 1280 and 1536, whose build did
  not finish at 11.9 of 12.2 GiB in use, is memory; width is a GPU property and lives on `InstanceCfg`.
* **The cheaper preset buys less at width.** At 1024 envs `approximate` takes 295.0 ms per control step against
  `precise`'s 312.8 ms, a 5.7 % saving, where the full scripted arm measured 11 % (30.1-30.2 s against 27.0-28.7 s).
  Build cost also grows with width, 14.7 s at one env to 43.0 s at 1024, and a wide run pays it once.
* One wave of 256 teleport episodes: 35 control steps, 256 of 256 successful, 5.4 s of stepping (1,645 env-steps/s),
  25.5 s build, 31.6 s total; one env at a time is 719 s of stepping for the same episodes. The scripted expert over 64
  sampled layouts in one wave: 64 of 64, 82.7 s stepping at 64 envs, 12.5 s build, 96.0 s.
* The horizon, not the controller, is the limit: 0 of 64 at 8 s (240 steps) and 0 of 64 at 12 s (360) — the expert's
  phase plan is 619 control steps (20.6 s) and success latches near step 531-558. The task declares 22 s (660
  steps); collected twice, the wave gives 63 of 64 and 64 of 64, a mean of 530.9 and 558.0 steps, the run-to-run spread
  the solver shows at any width. `horizon_warnings` flags a controller budget a horizon cannot hold.
* **A wave is not only a collection's shape.** An evaluation is one too — the policy is asked for the whole batch every
  control step, so N environments are N closed-loop episodes in one process. Measured with a trained ACT in the loop,
  16/64/256 envs step 73.9/115.4/270.4 s for as many episodes (142.9/366.0/624.9 env-steps/s), so 16x the episodes cost
  3.66x the time and 256 closed-loop episodes fit in 4.5 minutes (`docs/09-policy` §10d).

## 5. Limits

* **One task per slot.** Two slots of a wave run the same task and differ only in controller and width.
* **One live simulation per process, one GPU.** Concurrent simulations and distributed or multi-GPU execution are
  properties of the stack rather than choices here, so several tasks are several waves in sequence, and a run that does
  not fit is two waves or two widths.
* **A run's width is explicit.** `bench_scale.py --auto` finds the ceiling by doubling until the first failure; a run
  states the width it wants.
* A slot that cannot reach its episode target inside `max_steps` (20,000 per wave) is reported incomplete and the
  process exits 1; `run_plan.py` exits 2 on a missing asset and 3 on a refused plan.

## 6. Trials: a run is a sequence of them, and a trial is a seed

`tools/run_task.py` runs one task in one scene, and what it runs there is a list of **trials**: a trial is one episode
under one seed, and trial `i` of a run whose `--seed` is `S` is seeded `S + i` (`runtime/trials.TrialPlan`). Two numbers
can stop a run — how many trials it may run (`--episodes`) and how many of them must succeed (`--successes`, a
collection only, because an evaluation's width is its number of seeds) — and `summary.json` says which one did, with the
range: `trials: {started, closed, successes, first_seed, last_seed, waves, complete, exhausted}`.

* **The seed is what makes a trial identifiable.** `torch.manual_seed(S + i)` before that trial's own
  `env.reset(seed=S + i, env_ids=[world])` is what places its objects. Sampled at four worlds: the same seed puts the
  cube at **(0.499845, 0.016432)** and the plate at
  **(0.479771, 0.155410)** in world 0 and in world 2 alike, a consecutive seed draws the other side and a different
  jitter, and re-seeding one world reproduces the first trial's layout exactly. So a collection and the evaluation of the
  model it trained are compared **on the same layouts**, and a video named after a seed shows the same world in both.
* **A wave is one trial per environment.** `--episodes 200` in 64 environments is four waves of 64 and not one wave of
  200: `TrialPlan.assign` gives the next seeds to the lowest-numbered free worlds. A controller that cannot be restarted
  per environment — the scripted expert is one phase schedule for the whole batch (`control.base`) — gets its waves as
  **barriers**, with `controller.reset()` between them. That is the regime `SimInstance.reuse_warnings` measured: **15 of
  16** first episodes succeeded and **0 of the next 32** when an environment was reused inside a wave, against **63 of
  64** when every environment runs exactly one episode. A controller with per-environment state takes its next trial the
  moment it finishes: six trials of a model checkpoint in three environments ran as **4 waves** (3 + 1 + 1 + 1).
* **An episode an environment runs outside its trial is dropped, not counted.** A world whose trial closes at step 274
  recycles into an episode nobody asked for; `runtime.record.EpisodeRecorder.discard` throws its rows away, so a run's
  episodes are its trials. A six-trial collection left **307 environment-rows** that belong to no episode — the recycled
  worlds, in flight when the run ended — which the recording reports as `orphan_rows` and the conversion drops
  (`docs/11-recording` §5).
* `--max-steps` is a **total** cap and a run is several waves, so `tools/run_task.py` warns when the trials asked for
  cannot fit: 200 trials in waves of 64 is up to 2640 steps of a 660-step horizon against the 2000 a run allows by
  default, which would stop the run on the budget rather than on its trials.
* The loop a collection-and-look workflow is: `python tools/run_task.py --mode collect --controller scripted
  --num-envs 8 --successes 50 --episodes 200 --seed 1000 --camera-observe wrist --camera-observe scene --video-env all
  --export hdf5 --export-successful-only`, then `python tools/video_from_recording.py
  runs/<task>/<run> --per-episode` for a gallery of the trials (`docs/07-visualization` §8). `--video-env all` is what
  gives every trial a video; the default keeps one world's frames and the gallery says so rather than inventing them.
  What the recording carries beside the robot state is the task's own observation groups (`docs/10-export` §6b), so a
  collection serves any model that reads a group the task declares. The loop that wants several *looks* of those trials
  is §7.
* An evaluation is the same shape with a checkpoint: `--mode eval --checkpoint <path> --num-envs 20 --episodes 100
  --seed 21 --camera-observe wrist --camera-observe scene --video-env all` is the hundred trials whose seeds are
  **21..120**, in a *stream* rather than in barriers — a model's chunk is per environment, so a free world takes the
  next seed the moment it finishes (six trials in three worlds ran as 4 waves, 3 + 1 + 1 + 1). Its gallery is the
  collection's, seed by seed: the same 100 layouts the teacher was measured on if it was collected with that seed range.

### 1.5 Timing a controlled run

The task runner writes `timing.json` inside its existing run directory.
It separates controller calls, input acquisition, environment steps, archive
writes and remaining loop overhead. These are host wall-time intervals;
environment steps include sensor work performed inside the simulator and CUDA
kernels may complete at a later synchronization point. They are not GPU kernel
profiles. Controller phases additionally count control steps and their simulation
duration, keeping simulated task time separate from server and video time.

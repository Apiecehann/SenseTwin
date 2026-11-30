# 02 Tasks — implementation status, runtime traps and limits

## 7b. Implementation status

- The move-cup task runs: scene built, Franka from the local asset cache, Newton/MJWarp with capture on, success latched,
  one JSON record per finished episode. `tools/run_task.py` exposes `--mode smoke|eval|collect`,
  `--controller zero|random|teleport|scripted` and `--task-config FILE` (§6); registered ids are
  `OSL-MoveCup-Franka-Warp-v0` and `OSL-MoveCup-Franka-Warp-Play-v0`.
- Live surface, split by **what the robot knows**: `policy` **17** = joint pos 7 + joint vel 7 + gripper joint pos 2 +
  side command 1 — the encoders and the task's instruction, and nothing about the object; `privileged` **16** = cup pos 3
  + cup quat 4 + cup lin vel 3 + goal pos 3 + gripper open ratio 1 + jaw contact 2 — what the simulator knows and a
  controller on the robot does not. `ActionSpec(dim=8, arm_dim=7, gripper_dim=1)`.
  The object's state moved out of `policy` when the camera-conditioned study needed it there: where the cup is is state
  *estimation*, so a group named `policy` that held it was a claim about the simulator rather than about the robot.
- Managers run in `WARP_CAPTURED` mode against a `WarpGraphCache` with `Scene` capped at 1; `--cuda-graph` also builds
  the physics solver graph.
- Scripted expert (reference measurements): phase budgets sum to **619** control steps (20.6 s at 30 Hz).
  Success latches at a mean of **530.9** steps over 64 sampled layouts. At 8 s and 12 s horizons **0 of 64** succeeded; at the shipped **22 s** (660 steps),
  **63 and 64 of 64** on two runs.
- **4096 environments do not fit**: **1024 allocate 8.51 GiB** of the 11.9 GiB card (~7 MB each), so 4096 needs roughly
  **34 GiB**. A control step costs **85.6 ms** at one environment against **312.8 ms** at 1024 (**3.65x**), so memory
  binds before time.
- Proven via `control.TeleportPlaceController`, which writes the cup pose directly: the MDP terms, the hold latch, the
  terminations, spec↔runtime validation and the episode log. Proven by grasping via
  `control.PickPlaceScriptedController`: twelve recorded runs, six per physics preset, all ending in success at 311
  control steps (`docs/06-control` §5b). A camera is an observation group only when a task observes one (§3.5).

## 7c. Runtime traps — what only running it taught

- **A cup collection cannot be built on Newton.** `RigidObjectCollectionData` binds state through
  `ArticulationView.get_root_velocities` (`None` for a non-floating-base view), so `_create_buffers` calls
  `wp.clone(None)`: `AttributeError: 'NoneType' object has no attribute 'device'`. Three `RigidObject`s are used; the
  collection's poses would be stale anyway (`get_root_transforms` returns `joint_X_p`).
- **`find_joints` / `find_bodies` return Python lists on the warp path**, so `.to()` fails inside `ActionManager`
  construction; `state.to_int32_warp` accepts list, tuple, numpy, torch or warp. **Terminations need environment-local
  coordinates**: at `env_spacing=2.5` the grid is `env_origins[0] = [1.25, -1.25, 0]`, so a `workspace_half_extent=1.0`
  test against world `x` fired on step 0 everywhere (`terminated=4`).
- **A missing `scipy` silently degrades every convex-hull collision mesh to a bounding box** (warning only
  `Remeshing with method 'convex_hull' failed for shape N: ... Falling back to bounding_box.`); nothing checks for it and
  buffered stdout hides it, so probes run `python -u`.
- **The scene must be reset.** The grasp-ready pose lives in `ArticulationCfg.init_state.joint_pos` and is written by the
  reset chain, so stepping without `env.reset()` plays the first episode with every joint at zero, a singular
  configuration for the Jacobian IK. `_record_episodes` skips environments at step counter zero.
- **`quat[..., 0] = 1.0` spawns the objects upside down** — a 180° rotation about `x` for these `(x, y, z, w)`
  quaternions — so the upright score `1 - 2(x² + y²)` was `-1` against a `>= 0.95` requirement and success could never
  latch, silently. `tasks.move_cup.reset.identity_quat_xyzw` spells the convention out and a test pins it.
- **`disable_gravity=True` is ignored on the Newton path** (it writes the PhysX-era `physics:disableGravity`). A
  scripted arm at 400/80 held 0.052 rad of error and **23.0 N·m** of steady effort, its full weight, against 0.000 rad
  and 0.000 N·m with scene gravity zeroed; Newton uses per-body `mjc:gravcomp`.
- **Upstream's Franka gains (stiffness 80 / damping 4) are too soft to carry the arm**: about three times the commanded
  tool step (0.033 m/step against a 0.010 m limit), reaching the table within ~15 control steps — `kp · dq = 400 × 0.029
  = 11.6 N·m` against a **20.8 N·m** gravity load.
- **A PD servo tracks a ramp with lag `τ = kd/kp = 0.2 s`**, so `q + dq` advances only `dt/τ ≈ 15 %` of `dq` per control
  step. Leading by `τ/dt` took the tool's tracking error from **150-250 mm** to **0.3-8.5 mm**; `MAX_JOINT_DEVIATION` at
  1.1 stalled the tool **67.6 mm** above the cup, and 2.5 reaches 2.0 mm.
- **The wrist is uncontrolled** (296 mrad, 17°, off vertical) and a full orientation task is worse (380-1000 mrad): that
  pose has 296 mrad of tilt but only **43.8 mrad** of full orientation error — mostly spin about the approach axis, where
  symmetric jaws grasp equally well yawed 180°. `axis_alignment_error` reaches **0.0 mrad**.
- **The grip, not the plan, is the marginal part.** All eight scripted phases reach tolerance and the tool tracks to
  **0.25-13 mm** with the approach axis within 55 mrad during the descent, and the cycle places the object (§7b); what
  varies is what the cup does *inside* the grip. An 80 mm opening around a 60 mm cup leaves **10 mm per side** against a
  ~5 mm waypoint error with no contact feedback, so the cup's turn over the carry peaks at **2.16-3.11 deg** at the
  precise preset and **1.62-4.29 deg** at the approximate one, and the cube wedges to 13-18 deg instead of carrying
  clean (`docs/06-control` §5b).
- **A hand collision is invisible to the jaw-only contact sensor, so that failure is silent.** Closing at
  `CUP_HEIGHT / 2` exactly drives the cup **87 mm below the table and 141 mm sideways with both jaw channels reading
  0.0 N** for the whole close; `MoveCupSceneCfg.hand_contact` exists for it, and the 10 mm `GRASP_HAND_CLEARANCE` is a
  tool-point height — the palm's lowest vertex is **7.57 mm below** the tool point, leaving **2.43 mm** of real gap
  (`tasks/move_cup/cfg.py`, `docs/04-hardware` §5.4).

## 8. Limits

- The USD cup's top-grasp width is a nominal rim-radius calculation; it does not
  account for the bare Franka finger's sloping contact face. In the Linux seed-7
  review, force-bearing contacts occurred on that slope and the dual-finger load
  gate was not reached. This is separate from replay transform synchronization.
  Side grasping uses a different contact height and derives its own wall-limited
  press and load gate; compare those settings explicitly rather than treating
  the approaches as an identical-threshold experiment. See README.md for current
  validation scope.
- Implemented spec-validation codes: `OSL-TASK-001` (group missing), `OSL-TASK-002` (dimension mismatch),
  `OSL-TASK-004` (capability absent), `OSL-TASK-005` (action dim), `OSL-TASK-006` (an image group whose declared width
  and declared pixel grid disagree, or which declares no grid at all). Codes 003 and 007 are not implemented.
- Not implemented: observation history (`history_length` is declared, but warp groups cannot carry history: no ring
  buffer exists and every group is 0); `DirectTaskEnv` (only `ManagerTaskEnv` exists); a capture-safety lint; depth as a
  camera group's second kind — a task can observe **colour** (§3.5), and the renderer's depth and normals beside it are
  not declared.
- Scripted collection uses `tools/run_task.py --mode collect --controller scripted`: the expert drives a real grasp
  with the resolved-rate servo (docs/06-control §5), and trials reset its shared phase schedule between waves
  (docs/08-runtime §6). Collision-aware motion planning is not integrated into that controller.
- Multi-task or language conditioning and deformable tasks are not implemented; aggregation across runs belongs to
  Module 05. The reference measurements in §7b describe their cited experiments, not Linux acceptance results.
- Both `SuccessSpec.kind`s are implemented — `move_relative` (the cup family) and `place_absolute` (the cube-in-plate
  family, §9) — and each has its on-device twin in `tasks/mdp/terminations.py`. Thresholds and hold time are derived
  from the same task settings that supply the recorded spec (§3.3); the default remains **30 steps at 30 Hz**.

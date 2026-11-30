## 1. The `Controller` protocol

- `act(env)` returns `(num_envs, action_dim)` on the env device; `reset(env_ids=None)` names the reset environments.
- `@runtime_checkable class Controller(Protocol)`; the three fixtures pass `isinstance`, a bare `object()` does not.
- A protocol, not a base class: a model keeps its own framework, nothing in the runtime imports a model, and a test —
  not inheritance — asserts the wrapper satisfies it.
- Vectorised by necessity: one `act` call yields every environment's action in one tensor, with no per-env loop.
- Per-environment state must be keyed by `env_ids` on `reset`, or a mid-rollout reset corrupts it with no error.
- An episode ends on a different step per environment, so a run resets a *slice* of the batch inside `env.step` and
  tells each controller which slice. A controller declares whether it can act on a slice:
  `control.base.resets_per_environment` reads a `resets_per_environment = True` attribute.
  `ModelController` sets it; the scripted expert leaves it unset, because its state is one schedule shared by the whole
  batch and restarting it for one finished environment would restart every other environment mid-episode.
- **The scripted expert runs once per environment per wave.** Every phase of its plan is vectorised over the batch,
  so its phase index belongs to the wave. `tools/run_task.py` waits for all trials in that wave to close, then resets
  the controller before opening the next seeds (`runtime.trials.TrialPlan.assign`, `tools/run_task_loop.run_waves`).
  A run may therefore request more episodes than it has environments; each wave still assigns at most one trial to
  each environment. `runtime.instance.SimInstance.reuse_warnings` guards that per-wave limit, not the run's total.
  A controller with per-environment state may refill finished environments without waiting (docs/08-runtime §6).
- The expert's success latches at a mean of **402.5** control steps over 64 layouts (range 377-406), against the
  530.9 measured over a different 64-layout draw; the 619-step declared phase budget is an upper bound.
- Surface pinned by a fake env: `num_envs`, `device`, `total_action_dim` (8, gripper last), `jaw_forces()`, cfg fields.
- No shipped controller reads an observation group; `TeleportPlaceController` reads live cup state via
  `body_link_pose_w`. Reading observations is the model tier's job, and the wrapper is where it happens.

## 2. Names and `build_controller`

- `CONTROLLERS` includes `zero, random, teleport, scripted, bulb_scripted, eggs_scripted, fruit_scripted, ikea_scripted`; `build_controller(name, seed)` raises `ValueError` if
  the name is unknown.
- `seed` reaches only `random`; the returned controller is not yet reset, and the name is part of a run's identity.
- `zero`, `random` and `teleport` can share one scene as different slots; `tools/run_task.py`, `tools/run_plan.py` and
  `runtime.instance` all build from this one table, so a name has exactly one meaning in a run.
- The name travels: `TaskSlot.controller` (and its JSON key), the `--controller` flag on three tools, the `controller`
  field of `summary.json` and of the instance's plan/result documents.
- A model is deliberately *not* nameable here: a run names a controller, and a model is built, wrapped and handed over.

## 3. Fixtures: `ZeroController` and `RandomController`

- `ZeroController` returns zeros of `(num_envs, action_manager.total_action_dim)` on `env.device`.
- A zero action means "hold the default pose" under `JointPositionActionCfg(scale=0.5, use_default_offset=True)`.
- `RandomController(seed=None, scale=1.0)` owns a CPU `torch.Generator`, seeded only when `seed` is given.
- `act` maps `torch.rand` to `[-scale, scale]` and copies to `env.device`, so `--seed` reproduces a run's noise.

## 4. `TeleportPlaceController`: the plumbing fixture

- Each step it writes the target cup's pose to the goal, zeroes its velocity, and returns zeros on the arm plus
  `gripper_open_value` (default `1.0`) on the last channel.
- Goal is the reference cup's live position plus `side_sign * cfg.goal_gap` (0.10 m), identity quaternion.
- Live, not the reset capture (a ~1 mm drop per step); one write per cup, only for its `target_slot` environments.
- It proves the success kernel latches through termination, recording, logging and evaluation, not solvability.
- It writes physics state through the gripper gap: never cite it as manipulation, as its docstring and a test insist.
- Measured: 4/4 episodes, `first_success_step` 48, 53, 53, 65 against the 30-step hold, `success_rate 1.0`.

## 5. `PickPlaceScriptedController`: the phase plan

- The only controller that tries the task: a real grasp through the jaws on damped-least-squares IK, never a cup write.
- Arm action `(joint_target - default) / scale` clamped to `±4.0`; the last channel is the commanded gripper width.
- A phase ends on position tolerance against the phase goal or on its budget; `hold_steps` phases just wait.
- `until_grasped` gates the close on a verified grip; `until_aligned` needs axis error `<= 0.15 rad` (8.6 degrees).
- Budgets are floors: `_enter_phase` regrows one to `max(max_steps, travel + settle + LIFT_BUDGET_MARGIN + 4)`.
- `total_steps` bounds a cycle at 619 control steps (20.6 s at 30 Hz), or 739 (24.6 s) with the side `orient`.
- `phases_for(approach, close_budget, lift, carry)` is the one seam; an explicit `close_budget` is used exactly.

| Phase | Target | Gripper | Tolerance [m] | Budget [steps] |
|---|---|---|---|---|
| `approach` | `cup_above` | open | 0.020 | 90, aligned |
| `descend` | `cup_grasp` | open | 0.002 | 60 |
| `close` | `cup_grasp` | close | ignored | 90 max, 60 hold, live |
| `lift` | `cup_lifted` | hold | 0.015 | 67 floor |
| `move` | `goal_lifted` | hold | 0.020 | 90 |
| `place` | `goal_grasp` | hold | 0.008 | 60 |
| `release` | previous target | open | ignored | 90 max, 15 hold |
| `retreat` | `goal_above` | open | 0.020 | 60 |

The side cycle prepends `orient`: hold station, open, 0.005 tolerance, 120 steps, aligned.

## 5b. Speed profile, and what the scripted close, lift and place measured
`scripted_gripper.py` owns per-step jaw load, pad press and width commands; `scripted_act.py` owns arm actions and phase transitions.

- Cruise `REFERENCE_STEP` 0.012 m/step (0.36 m/s at 30 Hz); ramp `REFERENCE_ACCEL` 0.0015 m/step² (1.35 m/s²).
- `trapezoid_fraction(step, distance, cruise, accel)` returns `(fraction, total_steps)`: zero speed at both ends.
- A position-linear reference demanded 11 and 15 m/s² and measured a 60 m/s² spike with 70 mm of slip.
- `TOOL_STEP` 0.010 m/step (0.30 m/s) is the delivered speed; keep it below `REFERENCE_STEP` or the arm outruns it.
- Trap: taking `TOOL_STEP` for the clamp halves the speed to 5 mm/step — reference 58 steps, tool 130.
- The close is a two-rate ramp: 0.0005 m/step (15 mm/s) while clear, then 0.00005 m/step (1.5 mm/s) near contact.
- One rate cannot do it: at a measured 9.9 kN/m a 0.5 mm step is ~5 N and 0.05 mm is ~0.5 N.
- The gate is a distance, not a force: a force-gated close spun a 0.216 kg cube to 1328 deg/s off the table.
- `close_steps_needed` gives the ramp its own length: on the cube, 9 mm free at 0.5 mm/step + 3 mm crawl = 78 steps.
- `CLOSE_BUDGET` 60 truncates that ramp: 0.90 mm short at 28.90 mm against 28.00 mm; the default derives it instead.
- Grip criterion `grasp_force_for(press, k, 0.5)` = `fraction * k * press`; rejects a bad stiffness or fraction.
- The fallback is 4.0 N (15 N needed 7.5 mm of the cube's 2 mm); 4.8-8.3 N per jaw clears it for 3 steps.
- The criterion reads the finger's own spring, `k * (realised - commanded)`, resolved from the plant on the first `act`
  (`_resolve_grip_criterion`). The block that does it used to sit after a `return` in `carry_profile_for`, so it never
  ran and every shipped run silently read the contact sensor; the test that pins it has to reach `_ensure_ready`.
- **With pads the criterion reads the pads**: `PAD_GRASP_PRESS` = **0.05 mm** of the gel's own press per jaw, because a
  jaw carrying a pad never touches the object. Both pads read over it at control step **110** on the cube, and at the deepest press they read **0.7696 / 0.7776 mm** while the finger's own spring reads **0.0014 N** — the ramp's own servo lag, some thousand times below what a bare finger's criterion derives. The scale is the pad's own floor
  (**0.0003 mm** in free space) and not a fraction of the command, because the press a pad reads is the contact area's
  business: the same 2 mm command gives **0.7696-0.7776 mm** under the cube and at most **0.0003 mm** under the 25 mm bar,
  whose contact is a wedge on one corner and which the meeting throws (`tests/integration/test_tactile_pad.py`). A sheet
  with a pad on one jaw only never verifies a grip.
- **A top-down grasp's closing axis is a free spin unless the task states one** (`grasp_closing_axis`, derived from the
  sheet's pads and stated per task). Carried from the grasp-ready pose, that spin arrives tens of mrad off the cube's face normal at the pads' first contact — a millimetre-scale wedge across the pad's 40 mm — so the pads meet the
  cube on one *edge* and pinch that corner. `"object"` aims the axis at the object's own face nearest it
  (`object_closing_axis`), chosen once per cycle from the pose the cycle starts at. Measured at the same moment instead:
  **under 1.5 mrad**, the object **0.000 mm** from where the close found it, and the close hands over on its own budget.
- The close still runs to its endpoint after the criterion passes: trimming it there measured a 2.0 N grip.
- **And the pads carry the object**, which is the contact's force and not the criterion's: the gel's reaction reaches the
  *finger* through a position write and not a constraint (`hardware.sensors.gel.GelPad.follow`), and the force the gel puts
  on the object is the model's own particle-against-shape law over the overlap it reports — **270** particles at a
  **0.3061 mm** deepest overlap, which `hardware.sensors.gel.GEL_CONTACT_PRESSURE` **2.9666e7 N/m^3** over the coat's own
  **2.8571 mm** spacing, the material's own **242.2 N/m** on *both* halves of the pair, puts at **1.64 N** against the
  cube's own **2.12 N** weight while the finger's own spring reads **0.0005-0.0014 N**. **What the carry turns on is the
  coat, and neither the friction nor the press.** The pair's `mu` is the *object's* own and mixes geometrically to
  **1.2247**, and the coefficient is not the lever: a **19 %** wider cone moved the slide **2 %**, ten times the contact
  damping moved it the wrong way, and ten times less friction regularisation left it where it was
  (`docs/04-hardware` §14.2). The law's own readings say it in its own units: over the same 60 steps the tangent the carry
  spends is **1.20-1.36** of its normal load at the material's own viscosity — the **1.2247** cone, a contact that is
  *sliding* — and **0.030-0.038** of it at the gel a grasping sheet states, a contact that is *stuck*. The viscosity is
  what moves that: over the first 60 steps of the lift the object slides
  **+0.749 mm** inside the jaws — **-0.058 mm** of it along the closing axis, so all of it across — while the hand itself
  rises **142.1 mm** of the same **150 mm** and each pad still reads **0.78 mm** of press, and the lift brings it
  **+141.527 mm** of the tool's **150 mm** with its lowest point where the handover left it. At the material's own
  viscosity the same window slid **6.363 .. 6.449 mm** and the **grasp height** was what moved that — **10.63-10.73 mm**
  at the 48 mm the grasp used to close at — while at the **29.76 Pa s** a grasping sheet states the same 48 mm arm reads
  **0.735 mm**, so the height is a geometry that only a coat which cannot follow its frame can spoil
  (`tests/integration/test_tactile_pad.py`). `docs/04-hardware` §14.7 carries the mechanism.
- `LIFT_SPEED` 0.005 m/step (0.15 m/s), `LIFT_ACCEL` 0.0002 m/step², `LIFT_SETTLE_STEPS` 0, against 0.36 and 1.35.
- Over 8 pinned cube layouts a clean carry rose from 1 of 8 to 4-6 of 8; palm peak fell 1056.0 to 211.5-670.0 N.
- It is bimodal, not marginal: a cycle carries clean or wedges to 13-18 deg, so the ~18 deg median is unchanged.
- A 15-step settle ties at 4 of 8 but turns the hand 12.1 deg; a 4 mm press is worse everywhere, 0 of 8 clean.
- Traced on one lift: the object drops ~1 mm, creeps 3.8 deg, then wedges in two steps, driven 3.5 mm up the grip.
- Carry `move`/`place`: 5.21 N per jaw at the close, then 0.18-1.93 N against 9.7-25.2 N; clean 0 of 8, not 6 of 8.
- It runs 2.4x the lift's speed; `carry_speed`, `carry_accel` and `carry_settle_steps` are the knob.
- Only the close re-aims live, and only in the plane; `APPROACH_FROZEN_AXES` freezes `z` top-down and `y`/`z` side-on —
  chasing an axis a contact can push along is positive feedback and drove the cup 42 mm and 14 mm down.
- `LIFT_HEIGHT` 0.15 m is above the **grasp point**; the object-based form slid the pads 42 mm and bulldozed 35 mm.
- The descend tolerance 0.002 m is the press depth: at 8 mm the close gets a 5.1 mm error and 237/450 N.
- The servo leads by `servo_lead_factor` (`tau = kd/kp = 0.2 s`); unleaded, a joint moves 15-16% of the command.
- Newton silently drops `disable_gravity=True`: the arm holds pose with 23.0 N·m of effort — `mjc:gravcomp` is the fix.
- A position servo has no gravity *model*, so the controller now carries one (`hardware.robots.gravity`): the load
  `tau_g = g sum_b m_b (dz_b/dq_j)` over the arm's **COM** Jacobians, added to the command as `tau_g / K`. At rest the
  actuator torque *is* the load, and the model matches it on the physical arm to **0.0000 N·m** and **0.00001 rad**.
- Measured on `OSL-CubePlate-Franka-Warp-v0`, seeds 1000..1007: the expert places the cube in **8 of 8** layouts on the
  compensated stiff arm, **0 of 8** on an arm carrying its weight at *either* gain, and **8 of 8** on the stiff loaded
  arm with the model — three runs of the same command, all three clean. The cup family is **0 of 8** on the physical arm
  with the model and **7 of 8** on the stiff loaded one.
- **The physical arm's rate is not a rate.** The same command on the same eight seeds, three times, put the cube on the
  plate **5, 0 and 0** times out of eight. A static model cancels the arm's *load*; what is left is a grip with no
  margin against the solver's own run-to-run variation, which `docs/09-policy` §10 measures as 19, 16, 17, 18 and 0 of
  20 across five waves of one teacher. A collection needs more margin than that: on the stiff loaded arm, **50 of 52**
  seeds 1000..1063 solved in two waves, and on a hundred evaluation layouts (seed 21..120) the expert takes **96** and
  an **8,000-step ACT** trained on 50 of those demonstrations takes **22**.
- The cycle succeeds and the *grip* is the fragile part: on the deterministic play layout 12 recorded runs, six per
  physics preset, all end at 311 control steps with `success=True` (`tools/render_video.py`), and on the registered
  22 s horizon the expert places the cup in 63 and 64 of 64 layouts on two runs (`runtime.instance.horizon_warnings`).
- What varies is what the cup does *inside* the grip: over the carry its turn peaks at 2.16-3.11 deg at the precise
  preset and 1.62-4.29 at the approximate one over six runs each, so the two presets are not separable on that number
  from one episode. See `docs/11-recording` §4 for the recording and `tests/control/test_scripted_grip.py` for the
  grip criteria as numbers.

External model adapters register zero-argument controller factories with
`control.register_controller(name, factory)` before importing a task runner.
The name joins the same runtime vocabulary; built-in factories are preserved.

The ChargerSocket recovery controller uses the plug and socket geometry in docs/02-tasks §52.10.
The recorder labels the command issued at each step before the next observation.

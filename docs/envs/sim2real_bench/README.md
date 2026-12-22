# Sim2Real Bench

`sensetwin.envs.sim2real_bench` owns the 26 Bench task definitions and the native batch environment that executes them. A task definition supplies scene assets, episode sampling, success semantics, scripted demonstration behavior and sensor metadata. `BenchmarkEnv` owns the live scene, robot state, observations, actions, partial resets, success latches and episode records.

The environment uses one Newton `InteractiveSceneWarp` with `num_envs` worlds. It does not compose several single-environment runtimes and does not require an evaluation-only observation or action wrapper. Batch model inference, batch physics and per-environment episode completion therefore remain on one control path. `BenchmarkEnvCfg` adds variant selection, tactile enablement, tactile resolution and the benchmark render statement to the normal manipulation config.

```mermaid
flowchart LR
  TASK[BenchTaskDef] --> ENV[BenchmarkEnv]
  CFG[BenchmarkEnvCfg] --> ENV
  RENDER[BenchmarkRenderCfg] --> CFG
  ENV --> SCENE[InteractiveSceneWarp]
  ENV --> OBS[policy and sensed observations]
  ENV --> ACT[absolute joint targets]
  ENV --> EVENTS[per-env success records]
  EVAL[scripts/eval.py] --> ENV
  COLLECT[Bench collector] --> ENV
  PREVIEW[Bench preview] --> ENV
  PREVIEW -->|Observer products and sampling request| SIM[Simulation]
  SIM -->|Copied observer frames| PREVIEW
  RENDER --> COLLECT
  RENDER --> PREVIEW
```

The render statement separates the dataset grid from the observer grid. The collector builds its cameras at the dataset resolution; the preview builds its observer cameras at the presentation resolution and writes a montage of the camera views and, when the task has pads, the tactile views. Neither channel rewrites a camera after the environment is built.

## Incoming Connections

Runtime entry points supply a Bench task id, a batch width, the requested simulation device and reset seeds. They also supply the benchmark render statement: the dataset camera resolution, the presentation camera resolution, the observer render mode and its samples. The collector supplies scripted controller targets through the environment's common `advance` path. Policy evaluation supplies absolute joint and gripper targets with one row per environment.

Bench accepts distinct worlds in evaluation order. Sampling depends only on each trial's seed and variant. The last sample leaves Torch in the same state as individual resets. Newton applies pending reset masks without advancing physics, so the worlds can share a forward pass.

```mermaid
flowchart LR
  W[Runtime wave] --> R[Seed Torch and sample each episode in order]
  R --> I[Replace assigned contexts and write indexed state]
  I --> F[Forward once and refresh scene at zero elapsed time]
  F --> C[Invalidate assigned camera frames]
  C --> A[Clear shared audio traces]
```

For ukulele tuning, both arms start from the calibrated demonstration pose with the joint noise sampled for each world. This keeps the grippers in frame before the first action without running the demonstration controller during reset.

Assigned worlds restore articulated props to their initial joint state and position targets. Unassigned worlds retain their episode records and indexed state. Audio traces remain scene-wide. Evaluation drains pending events after the wave reset.

For each requested capture, Bench consumes one fresh set of copied observer frames from Simulation. The preview uses these frames for presentation and keeps the sensor RGB-D views for diagnostics and point clouds. A missing view or a stale result fails the capture.

## Policy scoring

```mermaid
flowchart LR
  D[Solver substep] --> B[Shared contact snapshot across worlds]
  B --> E[Per-world contact evidence]
  E --> P[Post-physics callbacks] --> A[Active worlds in environment order]
  A --> C[Existing success predicates]
  C -->|First task pose request| S[One local pose snapshot across worlds]
  S -->|CPU float64 poses by world| C
  C --> L[Latch first success and metrics once]
```

At each physics substep, 3D trackers share a solver contact read and select only their own world's pairs in both orientations. Exhausting the solver buffer fails the step. Each tracker retains transient contacts across the control interval or counts individual ticks when required. Single-world predicate views retain the source scene and world for shared pose reads.

During policy scoring, `task_pose.py` gathers the scene's task root poses on demand and subtracts each world's origin at simulation precision before copying the batch to the host. The snapshot expires when scoring ends, including on failure. Scripted controllers continue to read live world coordinates. The public step returns device zero rewards and episode accounting uses the known zero directly.

## Outgoing Connections

Before reading the sensors, the preview declares its observer products and sampling request to [Simulation](../../sim/README.md#incoming-connections). The [Vision](../../sensors/vision/README.md) sensor interface stays unchanged.

Bench supplies weld declarations, world selection and attachment changes to [Simulation](../../sim/README.md#world-specific-welds). Bench sends the current pair and pad selectors to [simulation for solved rigid contact forces](../../sim/README.md#solved-rigid-contact-forces).

The environment returns the standard task spec, observation manager and action manager surfaces, device-resident camera and tactile observations, per-environment episode records, and current scene state. Collection converts those values into its existing HDF5 schema; evaluation converts them into its existing trial and summary records. The preview returns the observer montage and its `presentation.json`, whose observer frames are not policy observations.

## Source Ownership

`benchmark_force_binding.py` selects and caches the contact monitors' sampling mode. `benchmark_sampling.py` tracks force peaks and publishes them to task contexts and callbacks.

`benchmark_env.py`, `benchmark_lifecycle.py`, `benchmark_actions.py`, `benchmark_episodes.py`, `benchmark_surfaces.py`, `benchmark_state.py`, `benchmark_scene.py`, `benchmark_config.py` and `benchmark_render.py` own the runtime and render contract. `collector*.py` owns scripted dataset collection and HDF5 writing. `harness*.py` owns scripted preview, capture and report artifacts; `harness_montage.py` owns the observer layout and composition. `observer_product.py` owns the observer reference layer the preview attaches to the loaded native renderer. Task files under `tasks_*.py` own task geometry, controllers, success predicates and episode sampling.

## Episode scoring

The board insertion mechanism checks blade alignment against the slot guides before moving the latches. A closed latch holds the module in its seated pose while the gripper releases it.

Each active world accumulates evidence from its first control step until reset or completion. Scripted demonstrations and policy rollouts use the same task tracker. The controller chooses actions. The tracker observes motion and contact and can also change the simulated scene, for example by attaching a seated cap or moving a latch. A scripted controller failure or detected divergence overrides the task result.

```mermaid
flowchart TD
  Reset[Reset selected world] --> Fresh[Fresh episode context]
  Fresh --> First[First control after any settling]
  First --> Track[Create task tracker]
  Track --> Before[Observe world before action]
  Before --> Action[Scripted or policy targets]
  Action --> Physics[Advance shared physics]
  Physics --> Contact[Optional substep tracking then contact callback]
  Contact --> Post[Publish forces and run scene callbacks]
  Post --> After[Update mechanisms and record world events]
  After -->|Prop or constraint changes| Scene[Scene for next physics step]
  Scene --> Physics
  After --> Result[Evaluate task evidence when requested]
  After -->|Next active control| Before
  Result --> Script[Scripted outcome and audit]
  Result -->|First policy success| Frozen[Stop recording for this world]
```

`benchmark_scoring.py` owns observation timing and score dispatch. The `score_*.py` family modules select the evidence tracker for each task.

### Interpreting success

A policy trial ends at its first passing control step. Only conditions with an explicit dwell requirement establish stability over time. Other worlds continue advancing in the same scene. Scripted runs evaluate the outcome at the end of their trajectory, so later loss of support can change their result.

| Family | Evidence used for scoring | Interpretation |
| --- | --- | --- |
| 3D | Final geometry plus task-specific handling history. A stack needs low releases for both upper blocks. Glasses must fold, lift and rest in the case after release. | The tracker infers handling from poses and solver contacts. Most 3D checks combine contacts across a control interval, so the two pads may touch on different substeps. The flower task counts individual contact ticks. |
| Audio | Pouring counts received parcels and requires cutoff and upright recovery. Counting compares capsule impacts with cup contents. Sorting uses shake motion and placement. Scraping measures blade load and transfer. Tuning checks plucks and pitch after release. | Sound events and pitch are derived from simulated motion and task models. A pass cannot establish whether a policy listened to the microphone. |
| Tactile | Contact loads and motion establish events such as chip damage, connector insertion, wiping, bulb seating, card travel, zipper snag recovery, seal release and cap removal. | The checks use mechanical evidence. Card success measures a mechanical swipe. It gives no information about electronic readout. |
| Omni | Tool and object positions, jaw openings and selected contact forces drive the mechanisms. The drill and board require prompt unloading after engagement. The container needs both locks, the stapler needs rebound and tray placement, and the battery needs a powered test after seating. | Some parts move kinematically. For example, a seated battery snaps into place and a button press generates the buzzer event. These events represent modeled interactions and do not independently verify electrical continuity or the underlying contact forces. |

Controller phases can provide diagnostic context. A policy may reach the same physical result with a different sequence of actions, so its recorded phases and controller diagnostics need not match a demonstration.

## Sensors

Camera and tactile data use the normal sensor configuration and `read_sensed` path. Bench tactile hardware uses rigid Robotiq or ALOHA finger assets with the calibrated optical tactile renderer and native pair-force monitors; it does not substitute VBD soft-pad entries. The credit-card checkpoint therefore keeps the `scene`, `wrist`, `pad_left` and `pad_right` names and axis order it was trained with.

## Contact sampling

Bench enables automatic batching by default. Each new configuration takes its default from the process environment. An explicit configuration choice takes precedence. An invalid process setting raises an error when used as the default. Disabling batching forces individual reads throughout the control step.

```mermaid
flowchart TD
  Start[Clear pair and pad peaks] --> Scene[Advance physics and update scene]
  Scene --> Check{Batching enabled and all monitors eligible?}
  Check -->|Yes| Batch[Bind or reuse batch and read together]
  Check -->|No| Single[Read pairs then pads in monitor order]
  Batch --> Peaks[Update per-environment running peaks]
  Single --> Peaks
  Peaks --> Gate[For each environment record contacts if a collision gate exists]
  Gate --> Callback[Run tracker then task contact hook with running pair peaks]
  Callback -->|Next substep| Scene
  Callback -->|Last substep| Sync[Publish pair and pad peaks and maximum finger force]
  Sync --> Sample[For each environment sample its collision gate if present]
  Sample --> Post[Run post-physics callback if registered]
```

After each sampled scene update, Bench checks the current monitors against [simulation's native CUDA requirements](../../sim/README.md#solved-rigid-contact-forces). A single custom or incompatible monitor selects individual reads for the entire sample. Replacing or reordering monitors triggers a fresh decision on the next sample. Running peaks follow monitor names across mode changes. Batch construction and sampling errors propagate without retrying the sample individually.

Batching also requires the pair and pad monitor names to match their respective peak dictionaries, regardless of order. If a callback removes a monitor, individual sampling preserves its recorded peak for publication through the end of the step.

In batch mode, contact callbacks share one host transfer of running pair peaks per substep. Without a contact callback, the first transfer occurs at step end, when Bench publishes pair and pad peaks together. Each environment's gate runs before its corresponding callback.

Bench retains any invalid contact index reported by simulation across substeps and monitor replacements within the control step. It checks this status with the peaks before invoking a contact callback or publishing final forces. A failure aborts the step before scoring.

Settling advances physics without sampling contacts. Reset preserves the existing scope of episode and sensor updates. Floating-point summation may vary within tolerance, but scores and audio events must agree exactly across both paths.

## Invariants

- A reset touches only the requested environments and does not rebuild the scene.
- A completed episode is drained once, even if later steps continue in the same batch.
- Franka state and action order matches the collected dataset: 22 state channels and 8 absolute joint-target channels.
- ALOHA state and action order matches the collected dataset: 40 state channels and 14 absolute joint-target channels.
- Observed camera names and order are stable for checkpoint validation.
- Tactile names are `pad_left` and `pad_right`; the live tensor includes the batch environment axis.
- Collector width remains one, but uses the same `BenchmarkEnv`, reset, sensor and advance path as multi-environment evaluation.
- The dataset resolution and the observer resolution are stated once in `BenchmarkRenderCfg`; no channel rewrites a built camera's width or height.
- The observer montage is not a dataset: its frames are rendered for a person and do not enter the observation group or HDF5.
- The observer channel uses the OVRTX backend and a RenderProduct on the existing native renderer; it is not a second rendering stack.

## Rendering

Read [rendering.md](rendering.md) for capture order, video timing, montage layout and the separation between preview and dataset images.

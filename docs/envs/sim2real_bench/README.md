# Sim2Real Bench

## Interval ownership

The approved full-spectrum extension adds task trials and independent drive capture to the earlier migration below. It supersedes the post-step ordering when cooperative refinement or feedback is enabled.

```mermaid
flowchart TD
    T[Bench control frame] --> N[Newton candidate]
    N -->|Timed motion, events and impulses| B[Bind scene and physical ports]
    B -->|Independent capture only| C[Commit]
    B --> A[Acoustic trial]
    A -->|Reaction or finer motion needed| R{Trial allowed and time left}
    R -->|Yes, restore opening| N
    R -->|No| F[Discard private state and report failure]
    A -->|Validated and within budget| C
    C --> D[Versioned drive]
    C --> O[Publish due observations once]
```

`audio_intervals.py` coordinates the opt-in A04 and A05 path at the eager solver boundary in `interval_manager.py`. Settling remains outside control frames. Independent recording retains the current control frame's accepted solver intervals in memory. Consume them before the next frame. A coupled caller supplies a physical audit that stages reversible participants for contact, propagation, strings or recording. Every participant must support undo through the end of joint adoption. Durable delivery follows acceptance. Earlier committed intervals survive a later failure. Stop the frame on failure and resume from a verified boundary before issuing new actions.

`interval_reaction.py` converts world impulses about the origin to opposite loads about the opening mass centres for an explicitly excluded shape pair. The audit checks the returned discrete work against the new acoustic proposal on each retry. Feedback uses the closing twist conjugate to the semi-implicit update in the [isolated test](../../sim/physics.md#acoustic-reaction-target). Contact snapshots for the legacy fixed-rate recorder cannot represent variable solver partitions. Use the accepted trajectory for these runs.

Receive [simulation evidence](../../sim/README.md#cooperative-refinement) for each physical interval. Reconstruct smooth segments with poses and velocities. Impacts require timed contact history and impulses. Bind [A04 pairs](audio_events.md#distributed-contact) and [A05 ports](aud05.md#continuous-instrument) to [audio](../../sensors/audio/README.md). Default to one-way input. Run trajectory-affecting audio during capture whenever a policy listens, reactions feed back or audio can request Newton refinement.

Send optional reactions or finer partitions to [simulation](../../sim/README.md#cooperative-refinement). Share one optional extra-time budget across all physical steps and retries in a control frame. Reset at the next frame. Charge actual extra elapsed time, excluding ordinary advancement. Check a monotonic clock before each extra trial, on return and before joint commit. Discard late results even if numerically valid. Rebuild the contact field from the accepted candidate motion and impulses before adoption. Commit simulation, acoustic history and archive together whenever coupled.

If refinement is unavailable or exhausted and accuracy still fails, restore the last verified boundary and report the interval, unmet criteria and attempted refinements. Withhold pressure and success records. Preserve already committed external drives for one-way replay. Retry publication from committed data without advancing physics.

Supply [offline generation](../../learning/visualization/README.md#offline-datasets) with solver and model versions, initial scene and histories, parameter provenance, actual accepted partitions and timed drives on the original action and outcome clock. Recapture both tasks under a new compatible revision, preserving older files. Identify incompatible versions or missing evidence explicitly. The existing revisions below describe the baseline only.

## A04 and A05 graph migration

This approved design defines the migration gates. The preview, strict recording and instrument paths below describe the pre-migration implementation. Bench owns asset selection, episode parameters and task bindings. The [acoustic engine](../../sensors/audio/pbr_engine/README.md) owns the physical graph and its evolution.

```mermaid
flowchart TD
    B[Bench assets and empirical properties] --> G[Graph and initial equilibrium]
    N[Newton] -->|Read-only substeps| T[Bench task binding]
    T -->|A04 contact points or A05 pick and shaft| D[Timed drive]
    G --> S[Online session]
    D --> S
    S -->|Retry before publication| C[Restore acoustic and receiver checkpoint]
    C --> S
    S -->|Commit once at observation deadline| O[Microphone observation]
    G --> A[Staged recording]
    D --> A
    A -->|Complete and atomically published| F[Independent archive]
    F --> R[Fresh process replay]
    R --> V[Compare committed outputs]
    O --> V
    T -.->|Optional coupling ports only| P[Simulation trial step]
    P -->|Accepted load once| N
```

### Incoming task evidence

Both tasks default to one-way drive. Bind read-only simulation evidence by world, body and physical time to the [A04 contact pairs](audio_events.md#a04-graph-binding) or the [A05 instrument](aud05.md#geometry-and-task-binding). Preserve the Newton trajectory. Only committed microphone observations may reach the controller. A failed publication must retry the same interval without stepping Newton again. Keep the pending inputs, solved output if available, receiver history and publication cursor until commit.

### Outgoing graph inputs

Supply geometry and connections to [physics](../../sensors/audio/pbr_engine/physics/README.md), timed evidence to [render](../../sensors/audio/pbr_engine/render/README.md) and optional feedback ports to [simulation](../../sim/README.md). Task migration depends on an independent free-pick and single-string test of synchronous feedback, rollback and one-time force application. Disable Newton collision for that test pair. A failed trial capability check blocks feedback. Delaying loads by one step changes the experiment.

### Recording and independent replay

`physical_dataset.py` supplies each verified frame to the selected stateful acoustic solver. It sends uniform committed field observations to [passive microphones](../../sensors/audio/pbr_engine/render/README.md#passive-field-microphones) and publishes a separate [aligned variant](../../learning/visualization/README.md#offline-datasets) only after validating the entire episode. The solver must expose its validated clock, accept every frame including quiet intervals and provide a spatial query at each sample from the settled opening. Missing samples, invalid clocks and failed solves abort publication. No debug stream or reference audio is required.

Recapture A04 and A05. The new reader must reject older or incomplete acoustic drives and recordings, identify the missing or incompatible evidence and request recapture. Retain historical files without adding a converter or legacy player. Other tasks retain their existing recording contracts.

A complete drive must reconstruct the graph, geometry and material versions, estimated properties, equilibrium and initial state, clocks, ordered events and boundary motion, random streams, listener and boundary histories. Restore in-flight sound, contact and texture state and causal microphone history at checkpoints. Publish a complete archive atomically. Failed writes must leave the original intact.

Bench publishes a verified A04 ZIP (revision 3), an A05 endpoint drive (revision 2) or an A05 strict recording (revision 3) by linking a closed staging file into a new destination on the same filesystem. Each product is independent. An existing name or a filesystem without hard links fails publication. Preserve an external digest when replacement by another complete recording matters.

Replay starts at the settled boundary. Replaying the accepted prefix rebuilds receiver and solver history. The archive contains no arbitrary mid-episode snapshot. A04 binds task geometry, contact materials, texture seed and ordered solver increments to each frame's events, work and observed signals. A05 binds the initial pitch and shaft reference to ordered physics endpoints and the local instrument declarations. A drive-only run defers equilibrium construction until replay. A simultaneous online run also checks the reconstructed calibration. The strict recording stores the solved model inputs, microphone realization and sample-resolved force and work evidence. Matching a declaration identifies a numerical experiment and supplies no calibration guarantee.

The Bench archive and graph archive tests cover format rejection, interrupted publication, synthetic CPU A04 replay and A05 strict replay in a fresh process. Repeat these checks on each migrated task graph before accepting its outputs. Replay in a fresh process without live state or future samples. On the same deterministic path, platform and build, require identical PCM samples, Mel frames, events and work records. Report the first difference. Repeat across irregular chunks, silent tails, checkpoint restores and injected retries. Report other backends separately. See [numerical checks and timing observations](aud05_validation.md#replacement-gates).

## A05 acoustic boundary

Bench supplies [timed instrument observations](../../sensors/audio/pbr_engine/render/README.md#assembly-session) and the initial scene. It accepts committed pressure at the current observation deadline for tasks that consume live microphone input. A05 mechanical control and nominal pitch scoring can proceed with [drive recording alone](aud05.md#drive-selection).

```mermaid
flowchart LR
    P[Physics clock] --> D[Raw instrument motion]
    D --> S[Render session]
    S -->|Online pressure| O[Bench observation]
    D -->|Record only| A[Independent drive]
```

`sensetwin.envs.sim2real_bench` owns the 26 Bench task definitions and the native batch environment that executes them. A task definition supplies scene assets, episode sampling, success semantics, scripted demonstration behavior and sensor metadata. `BenchmarkEnv` owns the live scene, robot state, observations, actions, partial resets, success latches and episode records.

## Strict audio in scripted attempts

Strict selection includes the fixed Bench microphone across all modalities, using empirical_reference by default. Each source still needs independent calibration and work evidence. Without strict selection the task modality determines microphone inclusion.

Strict audio is supported for single-world scripted preview and collection. Standard batch evaluation resets worlds by index and keeps independent episode records.

The collector and preview check microphone coverage at each completed control step. A controller failure before the first advance still produces the original failure metrics. Each retry starts a fresh receiver after settling. The [strict audio path](audio_events.md#strict-scripted-runs) sends fixed receiver pressure to the audio sensor module for digitization. Online observations and training share the causal features derived from its full-scale samples.

```mermaid
flowchart LR
    S[Strict selection] --> M[Fixed Bench receiver]
    M --> A[Audited attempt]
    A -->|Failure| F[Report failure without a strict recording]
    F -->|Collection budget remains| R[Reset with the next seed]
    A -->|Success| C{Complete receiver evidence?}
    C -->|Yes| V{Deep validation requested?}
    V -->|Yes| D[Replay in memory]
    D -->|Mismatch| E
    D -->|Match| B[Accept microphone evidence]
    V -->|No| B
    B -->|Persistence enabled| P[Save selected outputs and physical evidence]
    B -->|Dataset and features enabled| H[Write observed ADC features]
    C -->|No| E[Reject recording]
```

## Blind pouring

Each pouring episode owns a fixed-mass position-based fluid (PBF) simulation. Newton supplies vessel motion through one-way coupling. The water reacts to the moving walls and gravity, with no reaction force on the arm. Particle centres inside the cup bore determine retained volume, so the measured prefill is quantized to the nearest particle. The expert begins returning before the measured cup volume reaches the target to allow for residual flow. Spillage and delayed inflow can still cause failure. Scripted and policy scoring both use the retained cup volume, net gain over measured prefill, cutoff evidence and upright recovery.

```mermaid
flowchart LR
    N[Newton vessel poses] -->|Physics interval| P[PBF water]
    P -->|Optional borrowed device arrays| R[Substep observer]
    P --> M[Geometric volume observations]
    P -->|Optional| V[Water surface]
    M --> E[Expert wrist motion] --> N
    M -->|Retained volume and net gain| S[Success]
    N -->|Pitcher orientation| S
```

The observer sees the same particle identities before and after each fluid step, with vessel motion, occupancy and per-projection wall displacements. The arrays are read-only for consumers and valid only during the callback. The solver has no separate wall friction, entrainment or independent energy-loss measurement. Net velocity change includes gravity, pressure and viscosity and cannot stand in for a measured dissipative wall impulse.

### Measured pouring audio

The A01 adapter joins independently validated transfers to borrowed solver intervals by clock and particle identity. The calibration provider must cover every interval, including quiet ones, and attest to the transfer measurements, their spatial registration and installed receiver response. No such measurements ship here.

```mermaid
flowchart LR
    P[PBF observer] --> W[Matched particle windows]
    M[Independent transfer measurements] --> W
    W -->|Wall projection or measured surface crossing| T[Bounded particle transfers]
    W --> A[Replay evidence]
    C[Independent event marks and receiver response] --> A
    C --> R[Causal receiver]
    T --> R --> B[Bench microphone]
    A -->|Rebuild transfers| T
```

Cup entries identify flow through a geometric boundary. A free-surface event additionally needs the same particle to cross a measured moving interface into the liquid. Wall transfers need solver correction evidence and use the vessel velocity at the contact. Each particle can fund at most one transfer per interval. Independent impulse and loss measurements bound normal and shear work together. Entrainment partitions surface work. Repeated transfers account for flow and slosh. The archive preserves the contributing particle windows, measurements and calibration for replay. Provenance labels permit audit but cannot certify the underlying experiment.

## Contact materials

Bench task definitions associate material profiles with each object’s collision shapes. The hanging task starts with a ceramic mug and a wooden rack. The initial mixed rolling resistance length of 0.05 mm is an engineering target for this pair. Task assembly provides collider settings to [simulation](../../sim/README.md#solved-contact-work) and [pair strikes and work](audio_events.md) to the [PBR engine](../../sensors/audio/pbr_engine/README.md#contact-synthesis).

```mermaid
flowchart LR
    P[Content profiles] --> T[Task assembly] --> S[Simulation]
    C[Ceramic mug sweep] --> T
    C --> V[Bench preview] --> D[Contact driver] --> R[PBR replay]
    V --> M[Video with sound]
    R --> M
    S --> O[Bench observer] --> D
```

## Batch execution

The environment uses one Newton `InteractiveSceneWarp` with `num_envs` worlds. It does not compose several single-environment runtimes and does not require an evaluation-only observation or action wrapper. Batch model inference, batch physics and per-environment episode completion therefore remain on one control path. `BenchmarkEnvCfg` adds variant selection, tactile enablement, tactile resolution and the benchmark render statement to the normal manipulation config.

```mermaid
flowchart LR
  TASK[BenchTaskDef] --> CFG
  CFG[BenchmarkEnvCfg] --> ENV
  RENDER[BenchmarkRenderCfg] --> CFG
  ENV --> SCENE[InteractiveSceneWarp]
  ENV --> OBS[policy and sensed observations]
  ENV --> ACT[absolute joint targets]
  ENV --> EVENTS[per-env success records]
  ENV --> AUDIO_EVENTS[shared contact-pair observer and causal audio state]
  AUDIO_EVENTS --> COLLECT
  AUDIO_EVENTS --> PREVIEW
  EVAL[scripts/eval.py] --> ENV
  COLLECT[Bench collector] --> ENV
  PREVIEW[Bench preview] --> ENV
  PREVIEW -->|optional host timings| PROFILE[Capture profile]
  PREVIEW -->|Observer products and sampling request| SIM[Simulation]
  SIM -->|Copied observer frames| PREVIEW
  RENDER --> COLLECT
  RENDER --> PREVIEW
```

The render statement separates the dataset grid from the observer grid. The collector builds its cameras at the dataset resolution; the preview builds its observer cameras at the presentation resolution and writes a montage of the camera views and, when the task has pads, the tactile views. Neither channel rewrites a camera after the environment is built.

## Capture timing

Set `SENSETWIN_CAPTURE_PROFILE=1` before launching a preview or mug sweep to write `capture_profile.json` in each completed capture directory. Profiling is off by default. Each measured stage reports its sample count, total, median and 95th percentile in milliseconds. Video writes and closes count individual stream calls across all outputs. Stages that never run are absent.

The ready pose and each control step report a single joint sensor and observer read under `initial_preview_capture` and `preview_capture`, respectively. Shared rendering prevents separate attribution. Montage composition and camera strip assembly exclude video writes.

Timings measure host wall time without forcing GPU synchronization. A later stage may wait for earlier work. Capture starts at environment construction and ends after environment shutdown, excluding process startup, audio replay and muxing. Stage totals cover selected operations, so they can leave part of capture time unaccounted for.

## Incoming Connections

The configuration retains the selected task definition through scene construction. The registered PINYU task and the ceramic mug sweep share an identifier. The sweep supplies its own materials and timed controller directly so that the registered task stays independent.

Run `python -m sensetwin.envs.sim2real_bench.run_hang_mug --out-dir OUTPUT` to capture the four ceramic mug resistance settings with the same initial conditions and audio seed. Use `--rolling-mm 0.05` to select one setting or `--headless` to omit video. The sweep uses episode seed 0 and audio seed 42. Each case retains the raw mix and stems, a render report and WAV files. One gain covers every track across the selected cases, so separate invocations do not preserve relative playback levels. Video runs also mux the mix into `showcase.mp4`. A failed task returns a nonzero exit status even when rendering completes.

`run_hang_mug.py` applies one gain across all selected mixes and stems, setting the largest sample peak to −3 dBFS. Compare WAV levels within the same sweep. Each setting retains unscaled waveforms in `raw.npz`, the gain in `audio_render.json` and, when rendered, the dubbed montage in `showcase.mp4`.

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

The same environment boundary supplies pre-step body COM twists and raw contact points and normals to the shared Bench contact-pair observer. Collection and preview consume its causal impact events, pair-relative slip activity and compatibility diagnostics through their existing capture paths. The optional impact-event sidecar is an output of that shared boundary, not a second detector.

## Source Ownership

`benchmark_force_binding.py` selects and caches the contact monitors' sampling mode. `benchmark_sampling.py` tracks force peaks and publishes them to task contexts and callbacks.

`benchmark_env.py`, `benchmark_lifecycle.py`, `benchmark_actions.py`, `benchmark_episodes.py`, `benchmark_surfaces.py`, `benchmark_state.py`, `benchmark_scene.py`, `benchmark_config.py` and `benchmark_render.py` own the runtime and render contract. `collector*.py` owns scripted dataset collection and HDF5 writing. `harness*.py` owns scripted preview, capture and report artifacts; `harness_montage.py` owns the observer layout and composition. `observer_product.py` owns the observer reference layer the preview attaches to the loaded native renderer. Task files under `tasks_*.py` own task geometry, controllers, success predicates and episode sampling.

The generic canonical contact-pair observer and the shared pure causal audio state machine own contact-derived Bench impact and activity decisions. The collector and preview own only adaptation, capture and presentation of those decisions; neither owns a separate impact detector.

## Episode scoring

The board insertion mechanism checks blade alignment against the slot guides before moving the latches. A closed latch holds the module in its seated pose while the gripper releases it.

Each active world accumulates evidence from its first control step until reset or completion. Scripted demonstrations and policy rollouts use the same task tracker. The controller chooses actions. The tracker observes motion and contact and can also change the simulated scene, for example by attaching a seated cap or moving a latch. A scripted controller failure or detected divergence overrides the task result.

```mermaid
flowchart TD
  Reset[Reset selected world] --> Fresh[Fresh episode context]
  Fresh --> First[First control after any settling]
  First --> Track[Create task tracker]
   Track --> Begin[Begin control advance]
   Begin --> Before[Observe world before action]
   Before --> Action[Apply scripted or policy targets]
  Action --> Physics[Advance shared physics]
  Physics --> Contact[Optional substep tracking then contact callback]
  Contact --> Automatic[Capture and publish automatic contact audio]
  Automatic -->|Retry pending audio| Automatic
  Automatic --> Post[Publish forces and run scene callbacks]
  Post --> Strict[Publish strict receiver audio when enabled]
  Strict -->|Retry pending audio| Strict
  Strict --> After[Update mechanisms and record world events]
  After --> Result[Evaluate task evidence when requested]
   Result -->|Next active control| Begin
  Result --> Script[Scripted outcome and audit]
  Result -->|First policy success| Frozen[Stop recording for this world]
```

`benchmark_advance.py` owns the physical control interval and coordinates the scoring and contact hooks. `benchmark_scoring.py` owns observation timing and score dispatch. The `score_*.py` family modules select the evidence tracker for each task. A02–A05 each give a physical event one evidence writer. Trackers can read that evidence for scoring, and audio consumers can read it for capture.

### Interpreting success

A policy trial ends at its first passing control step. Only conditions with an explicit dwell requirement establish stability over time. Other worlds continue advancing in the same scene. Scripted runs evaluate the outcome at the end of their trajectory, so later loss of support can change their result.

| Family | Evidence used for scoring | Interpretation |
| --- | --- | --- |
| 3D | Final geometry plus task-specific handling history. A stack needs low releases for both upper blocks. Glasses must fold, lift and rest in the case after release. | The tracker infers handling from poses and solver contacts. Most 3D checks combine contacts across a control interval, so the two pads may touch on different substeps. The flower task counts individual contact ticks. |
| Audio | Pouring measures retained liquid and net transfer and requires cutoff and upright recovery. Counting compares capsule impacts with cup contents. Sorting uses shake motion and placement. Scraping measures blade load and transfer. Tuning checks plucks and pitch after release. | Sound events and pitch are derived from simulated motion and task models. A pass cannot establish whether a policy listened to the microphone. |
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
- Contact-derived impact and activity decisions have one authority shared by collection and preview; `force_n` and `speed_m_s` remain compatibility diagnostics rather than decision inputs.
- A canonical contact pair emits at most one impact while latched, rearms only after sustained pair-relative normal settling, and is not suppressed by a global cooldown.
- Stable contact can dissipate energy through rolling or spin even at zero slip. Motion alone supplies no friction energy.

## Rendering

Read [rendering.md](rendering.md) for capture order, video timing, montage layout and the separation between preview and dataset images.

## Audio Events

Read [audio_events.md](audio_events.md) for the canonical contact-pair observer, the shared causal state machine, impact and activity authority, compatibility diagnostics, optional event export, task-authored event scope and failure modes.

## Online preview audio

This section documents the existing pair renderer. Its fixed tail and first-contact anchors do not carry over to the [graph migration](#a04-and-a05-graph-migration).

`audio_preview.py` publishes current contact-derived features for the single Bench preview microphone at the replay listener position.

```mermaid
flowchart LR
    Reset[Settled episode] --> Initial[Empty microphone history]
    Capture[Complete Newton substeps] --> Pending[One retained interval]
    Pending --> Bind[Trial point binding and pair work]
    Bind --> PBR[Trial pair sessions and tails]
    PBR --> Mel[Trial causal features and microphone read]
    Initial --> Mel
    Mel --> Archive{Recording enabled?}
    Archive -->|Yes| Append[Validate and append one archive frame]
    Archive -->|No| Publish
    Append --> Publish[Commit microphone, driver work and cursors]
    Publish --> Read[Current sensed patch]
    Append -->|Uncertain write| Stop[Abort recording]
    PBR -->|Retry| Pending
    Mel -->|Retry| Pending
    Append -->|Failed before writing| Pending
```

`ControlAdvance` coordinates one physical step, including contact sampling, before-action and after-physics tracker hooks, and observer sampling. The audio lifecycle retains that interval and resumes pending audio on a retry before completing the episode update. The preview shares prepared assets and stages one interval at a time. Explicit A04 verification reads the staged microphone before publication and checks the published read during preview capture. When the optional automatic-contact runtime records substeps, its cumulative sequence also anchors replay. The preview reuses the drained interval on retry and leaves the runtime recording intact. A write that may have changed the archive ends the recording and requires recapture.

After settling, only a complete solver interval can advance the microphone. Missing recorder data, unresolved pairs and stale reads fail. Each pair and mechanism keeps a render session anchored at its first contact. The two-body renderer computes a finite unforced response to each interval. The preview retains up to half a second of that response and adds it to subsequent microphone samples, even in intervals without new excitation. This preview limit and the texture phase chosen per interval can produce differences from whole-episode replay.

### A04 replay

The [A04 solved contact drive](audio_events.md#a04-solved-contact-drive) uses solver-local motion for preview, collection and verified replay. The Bench archive retains the simulation-step observer independently of the rendered solver drive. Spatial verification requires local surface evidence. Fault rows make the signed work report incomplete. The [new recording contract](#recording-and-independent-replay) requires fresh capture.

See the [A04 penetration diagnostic](penetration.md) for the opt-in blade contact check.

The pair accumulator can restart its counter on every drain. Bench checks the incoming counter and pair rows before binding new archives to the continuous solver clock. Verified solver rows retain their original sequence throughout capture and replay.

```mermaid
flowchart LR
    Model[Newton shapes and body ownership] --> Match[Verify authored floor and tine geometry]
    Match --> Ports[Body-local contact ports]
    Solver[Bound point and solver-input poses] --> Ports
    Ports --> Evidence[One spatula owner and one plate owner per world]
```

`audio_ports.py` resolves loaded contact locations for inspection separately from playback. Both tines share the spatula body across all load channels. A force or torque requires a port even when the signed work vanishes. Unloaded proximity rows stay in the binding. A missing pose or unsupported loaded collider prevents a port assignment. The circular stoneware floor requires a supported vector traction model and physical material and support data before these ports can drive a modal trial. The blade assembly also needs its attachment and grip boundary conditions.

A04 exports the online pressure directly after checking video coverage. Select `--verify-a04-preview` on a rendered preview to record solver evidence, verify each archived interval and require an independent replay before export. Each increment preserves the solver point table, including substeps without contact, alongside the measured pair rows, detected strikes, online pressure and the actual sensed microphone patch. The archive includes the resolved shape groups, listener, material and clock needed to interpret the recording.

```mermaid
flowchart LR
    Capture[Validated solver interval] --> Online[Incremental pair renderer]
    Capture -->|Verification requested| Archive[bench_audio.zip]
    Online --> Read[Online pressure and sensed features] -->|Verification requested| Archive
    Online -->|Production pressure| WAV
    Archive --> Restore[Check point counts, pair identities and clocks]
    Capture --> Bind[Bind immutable points to measured task pairs]
    Restore --> Bind
    Bind -.->|Optional| Report[Signed rigid work report]
    Restore --> Work[Reconstruct pair work] --> Replay
    Archive --> Motion[Pre-step motion and measured contacts]
    Motion --> Detector[Fresh observer with approach history]
    Detector --> Check[Compare detected strikes with online events] --> Replay
    Replay[Fresh incremental pair renderer]
    Read --> Compare[Compare each interval]
    Replay --> Compare
    Compare --> WAV[audio.wav]
    WAV --> Video[showcase.mp4]
    Montage[Silent montage] --> Video
```

Bench binds each measured task pair to solver points for one substep, including occupied intervals with zero texture power. The binding retains contributing shape pairs and timing. Acoustic ports and member poses require separate evidence. Capture and replay pass the selected level to [audio diagnostics](../../sensors/audio/README.md#rigid-work-diagnostics) independently of archive verification. Physical work required by the texture model remains part of synthesis.

The online preview requires valid body motion and centers of mass for the observer's approach history. An explicit zero contact count advances history without reading contact buffers. Missing counts or unreadable loaded contact evidence fail the interval. The observer samples once per physics advance, while solver points cover every internal substep.

`audio_replay.py` repeats the same interval boundaries, texture seeds, tail handling and causal feature history. `audio_strike_evidence.py` restores the observer inputs and reconstructs strikes across interval boundaries. Missing evidence, a frame count mismatch or a numerical disagreement fails export. Earlier archives without observer inputs require recapture. The comparison precedes playback gain, PCM conversion and AAC encoding. The shared preview exporter selects the fast AAC coder to keep sparse microphone tracks from stalling export.

## A03 canister sorting

The A03 sorting, motion and fill sources own the [physical fills and expert](aud03.md) within the Bench scene.

## A05 ukulele tuning

The A05 instrument, tuning, motion and sensing sources own [the passive tuner, expert and pitch evaluation](aud05.md). The optional [instrument graph](aud05.md#instrument-graph) supplies instrument connections to [physics](../../sensors/audio/pbr_engine/physics/README.md#time-domain-assemblies) and measured motion to [render](../../sensors/audio/pbr_engine/render/README.md#connected-assembly-execution). The strict microphone consumes completed blocks at the observation deadline. The recorder preserves the graph when supplied.

```mermaid
flowchart LR
    I[Instrument] --> P[Physics]
    M[Measured motion] --> R[Render]
    P --> R --> B[Bench recorder]
    B --> O[Observation and archive]
```

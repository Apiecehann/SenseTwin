# Environments

Environments own task contracts, task-specific physics, scene selection, and assembly of reusable content into runnable scenes.

Source ownership is `sensetwin/envs/`. Task packages are built from content, robots, sensors, assets, and simulation, and label the state they capture with the recording schema's names. The run, its plan, and the archive reach a task as values.

The package's entry surface is `registry.register_all` / `load_cfg` / `load_env` plus `sensed.sensed_specs` / `read_sensed`: register the task families, resolve one typed configuration, build the environment, then read the modalities a run asked for. A caller never assembles a scene by hand — the task config and the sensor entries decide it.

Environments also own the bounded per-environment 3D capture entry used by collection and live policy observations. Its workers consume one immutable sensed snapshot and return results in environment order.

Read [pointcloud-capture.md](pointcloud-capture.md) for the concurrency and retention contract.

Environments use `sensors.vision.camera_frames` when scene construction must read a named camera; live viewer selection belongs to `sim.visualizers`, and replay rendering remains a top-level learning consumer.

## Interval observations

In the Stage 0 target, the environment supplies scene bindings and the observation clock to [audio](../sensors/audio/README.md#approved-interval-boundary). Return the resulting causal observation for the requested window. Keep the mechanical step independent of acoustic output and diagnostic settings.

```mermaid
flowchart LR
    R[Runtime] --> E[Environment observation]
    E -->|Scene bindings and clock| A[Audio]
    A -->|Causal observation| E
    E --> R
```

## Sonic Collide contact materials

Sonic Collide specifies the same sliding coefficient and tangential friction slope for the specimen and support. The task pins the slope to the current Newton default so future backend defaults cannot silently change either block's setting. [Simulation](../sim/README.md#solved-contact-work) owns material mixing.

## Audio Listener Boundary

The approved stage-3 architecture extends existing `kind: audio` entries with `bind`, `pos`, `rot` and `renderer` and permits multiple named microphone instances. Environments resolve those entries through the sensor registry and expose the runtime transforms of their bound frames. The audio tier composes each placement with its bound frame's true world pose and records microphone specifications, poses and frames; environments do not substitute a fixed acoustic receiver for that pose.

Sonic Collide declares two ordered world-frame audio entries, `left` and `right`, using `renderer: pbr`. Its acoustic observer derives `MicrophoneSpec` and `MicrophoneFrame` from those scene entries and their resolved runtime poses. It supplies the ordered, resolved microphone settings and the live acquisition seed to the [observation archive](../learning/recording/replay_audio.md). `AudioKind` remains the only microphone registration mechanism; PBR is an offline strategy on the existing audio kind, not another sensor kind. Collection preserves these declarations and enables the scene's automatic-contact capture, as owned by the [runtime collection boundary](../runtime/README.md#same-run-pbr-audio-collection).

```mermaid
flowchart LR
    CFG["task audio entries<br/>bind · pos · rot · renderer · ordered instances"] --> ENV["environment<br/>sensor assembly"]
    ENV --> AUDIO["audio tier<br/>specification + frame resolution"]
    SIM["runtime bound-frame transforms"] --> AUDIO
    AUDIO --> OBS["CausalSceneObservation<br/>MicrophoneSpec · MicrophonePose · MicrophoneFrame"]
    COLLECT["Sonic Collide collection<br/>preserves entries · enables automatic contacts"] --> ENV
    OBS --> PBR["offline PBR<br/>render_spatial_48k"]
    PBR --> AUTO["automatic pairwise<br/>object/modal-group energy ledger"]
    PBR --> OLD["legacy/statistical<br/>pressure budget"]
    AUTO --> OUT["microphone pressure<br/>pure readout · n_mics × n_samples"]
    OLD --> OUT
    AUDIO --> REC["environment observations<br/>online Log-Mel + telemetry recording"]
    click ENV href="#audio-listener-boundary"
    click COLLECT href="../runtime/README.md#same-run-pbr-audio-collection"
    click AUDIO href="../sensors/audio/README.md"
    click OBS href="../sensors/audio/pbr_engine/core/microphone.md"
    click PBR href="../sensors/audio/pbr_engine/render/README.md"
```

`render_spatial_48k` calculates listener audio directly at the microphone poses. Resolved modal surfaces recompute complex Rayleigh gains there; direct and compact sources use source-to-microphone \(1/r\) amplitude and \(r/c_0\) delay. Legacy/statistical paths retain the independent one-metre budget/regression reference. Automatic pairwise audio instead records vibration, radiated energy and loss per modal owner, with microphones acting as pure readout rather than receiving credit or applying a shared pressure-budget gate. Static microphones keep the scalar fast path; moving microphones evaluate listener pressure through the generic `sdt_pbr_run_jobs` native job ABI, the sole production native entry point.

Microphones are omnidirectional. This boundary adds no room reverb, occlusion or absorption and makes no online Log-Mel algorithm change. `RobotSourceSlot` remains silent. The implemented automatic pairwise ledger is documented in the [audio tier](../sensors/audio/README.md#automatic-pairwise-modal-energy-ledger) and [render contract](../sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger); final full-suite and real-render acceptance metrics remain separate from implementation status. The [microphone contract](../sensors/audio/pbr_engine/core/microphone.md) and [listener contract](../sensors/audio/pbr_engine/physics/listener.md) own the acoustic details.

Read [appearance.md](appearance.md) for the visual domain randomisation a scene can state, its per-episode scope, and when a draw rebuilds the renderer's scene.

Camera entries own two opt-in imaging statements. `isp` selects USD PPISP discovery, an explicit `PpispCfg`, or its file-compatible mapping; its default leaves the existing LDR RGB path unchanged. `record_hdr` asks the recording to retain that camera's float32 HDR as an RRD diagnostic. Neither field changes an observation group, action space or training dataset schema.

Task configurations compose SenseTwin's warp-native MDP terms. Before building a manager environment, the task layer asks `sim` to declare the `sensetwin` package root as a warp-native implementation source; this lets IsaacLab 3.0.0 adapt stable configuration structure without searching for duplicate terms in `isaaclab_experimental`.

The 26 Sim2Real Bench tasks use one native `BenchmarkEnv` and `BenchmarkEnvCfg` contract. Its scene is one `InteractiveSceneWarp` with `num_envs` worlds; it exposes model observations, batch actions, per-environment reset and success records through the same surface as every other task. The Bench collector and evaluator consume that environment rather than constructing their own scene loop. The Bench render statement is part of `BenchmarkEnvCfg`: one dataset resolution for the HDF5 observations and one presentation resolution for the observer montage, both stated before the environment is built. The observer montage uses an OVRTX RenderProduct on the environment's native renderer and is not a policy observation.

Read [sim2real_bench/rendering.md](sim2real_bench/rendering.md) for the dataset and observer render channels.

## Optional device audio source

`SensorsCfg.audio_source` is `None` by default. An `AudioSourceCfg` opts one observed `kind: audio` sensor into the [bounded source coordinator](../sim/audio/README.md#bounded-step-coordinator); this integration deliberately supports one source-to-sensor binding rather than inventing multi-microphone routing. Its material and impulse-threshold settings default to `None`, which inherits the selected sensor's `audio_material` and `impulse_force_threshold_n`; an explicit value overrides only that setting. This pre-step source feeds diagnostics. The [live observer](../sensors/audio/README.md#contact-audio) supplies pressure-derived features to both policy and recording.

```mermaid
flowchart LR
    CFG["SensorsCfg.audio_source<br/>default None"] --> PRE["ManagerTaskEnv pre-step"]
    STATE["device contact force<br/>robot velocity/positions · microphone pose"] --> PRE
    PRE --> RT["AudioStepRuntime<br/>step id + reset generation"]
    RT --> SRC["sim.audio source"]
    SRC --> MIC["AudioSensor device sampler"]
    MIC --> DIAG[Diagnostic views]
    RESET["environment reset"] --> RT
```

Reset invalidates the coordinator and clears the selected source and sampler rows together. Re-preparing the same physics step updates only lanes selected by both the accumulated reset mask and the provider mask; a later step uses the provider mask normally. The adapter also resets its position-fallback history lane-locally, so unselected lanes retain their previous positions and selected lanes start with no displacement history. An empty reset is a no-op.

The device and legacy speed adapters share per-environment selection: each lane uses its body-position displacement over the control duration only when that lane's peak linear velocity is at most `1e-6`; another environment's velocity cannot change the decision. Both adapters retain position history while velocity is usable, preserve velocity when positions are unavailable, and perform their respective Torch or NumPy updates without cross-environment reductions.

`BenchmarkEnv` shares `BenchmarkEnvCfg` with this sensor configuration but does not implement the source coordinator. It rejects a non-`None` `SensorsCfg.audio_source` during construction instead of silently falling back to legacy audio; the supported environment is `ManagerTaskEnv`.

Minimal environments without the opt-in retain the existing automatic audio wiring and do not construct a source or device sampler. When soft pads are declared, the environment must provide a device-resident `contact_force_per_env()` that includes their reaction; the adapter refuses to silently substitute a rigid-only force or introduce a host read.

## Contact Production Boundary

Environments consume contact evidence and acoustic observations; they do not reconstruct acoustic support ports from task state. Simulation supplies control-step Newton solved-contact snapshots plus separately sampled control-step end poses. The audio tier owns label resolution, bounded capture, shape/body mapping, canonical manifold aggregation, motion-first lifecycle classification, manual-joint precedence and preload-window construction. Detailed event/friction history streams to the injected telemetry collaborator; the environment retains only the bounded state needed for the next control step.

```mermaid
flowchart LR
    SIM["simulation<br/>control-step contacts + body poses"] --> RT["audio automatic-contact runtime"]
    SCENE["scene identities and support boundaries"] --> RT
    RT --> ART["episode artifact<br/>manifest + raw numeric evidence"]
    RT --> TEL["injected telemetry<br/>ordered event · friction · motion · cache"]
    ART --> AUDIO["offline automatic-contact producer"]
    OBSART["observation artifact format v4<br/>forward-only event/frame streams"] --> OBS
    AUDIO --> OBS["acoustic observation<br/>holds · supports · preloads · pair sources · diagnostics"]
    OBS --> ENV["environment observations and recording"]
    OBS --> PBR["offline automatic pairwise render<br/>modal energy ledger → microphone readout"]
    MAN["hardcoded glue · weld · bolt declarations"] --> AUDIO
```

`SensorsCfg.automatic_contacts` defaults to `None`; an `AutomaticContactCfg` enables capture and declares the label mappings, external/ignored shapes, radii, member transforms and lifecycle/window policy. Manager environments construct the recorder before the upstream environment, capture once after each completed control interval, reset bounded capture state with the episode and close recorder resources with the environment. Bench collection writes `ep_<index>_automatic_contacts.npz` beside a successful episode's driver; disabled episodes and failed collection attempts write no sidecar. Preview writes `automatic_contacts.npz` when automatic capture is enabled. Minimal environments without `cfg` or `sensors` are treated as disabled. The sidecar uses the versioned ZIP/NPZ schema documented by the [audio tier](../sensors/audio/README.md); long captures may stream complete chunks through the same injected scientific-artifact boundary.

Automatic mode never falls back to analytic statics or redistributes Newton loads. Event-time frames use the pose sampled at that event's control step. Transient collisions stay on the existing event path, and rigid point/area contacts are the only automatic mapping; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Manual declarations are limited to hardcoded glue, weld and bolt joints: an exact duplicate wins with a diagnostic and a conflict is an error. The [automatic contact model](../sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model) is authoritative.

## Task Catalog Consistency

The acoustic coverage catalog and task registry share one resolvability invariant: every catalog task ID resolves through `sensetwin.envs.registry.registration`, and resolving the returned canonical ID yields the same registration. Catalog names are coverage metadata, not a second registration table.

```mermaid
flowchart LR
    CATALOG["acoustic coverage catalog<br/>task IDs"] -->|"every ID"| REGISTRY["task registry<br/>registration + canonical ID"]
    REGISTRY -->|"same registration"| CATALOG
    RETIRED["OSL-AudioPush-Warp-v0<br/>isolated env + contact-meter backend"] -. "retired together" .-> CATALOG
    PUSH["SenseTwin-PushBlock-v0"] --> REGISTRY
    click CATALOG href="../../sensetwin/envs/audio_physical/catalog.py"
    click REGISTRY href="../../sensetwin/envs/registry.py"
```

`OSL-AudioPush-Warp-v0`, its isolated audio-push environment and its dedicated Newton contact-meter backend are retired together. The ordinary `SenseTwin-PushBlock-v0` task remains registered. Registry tests enforce catalog resolvability and the retired entry's absence.

## Incoming Connections

Runtime supplies a task identifier, a typed task configuration, process-level simulation settings, a reset seed, and controller actions. Before constructing the upstream manager environment, environments ask `sim.preflight` to validate a copy of that configuration and its kitless boundary. Scene assembly selects and composes content through `envs.scenes`; task packages own their MDP, success predicate, observations, and task-specific physical bindings.

## Outgoing Connections

[Bench contact sampling](sim2real_bench/README.md#contact-sampling) supplies ordered pair and pad selectors to [simulation](../sim/README.md#solved-rigid-contact-forces).

Environments return observations, rewards, termination information, sensor entities and readings, and task success outcomes. They also expose the live base-frame tool pose and physical gripper opening used by an end-effector policy, convert that opening between metres and the task's normalized gripper command at its configured endpoints, and turn a single end-effector delta into the task's joint/gripper action channel with the existing damped pose servo. Runtime adapts these live values into metrics, diagnostics, and recording rows; writing the archive and choosing a policy belong to the run that drives the environment.

Read [scenes.md](scenes.md) for the scene boundary.

Read [sim2real_bench/README.md](sim2real_bench/README.md) for the batch execution contract shared by Bench collection and policy evaluation.

## Scripted Grip Safety

The scripted controller owns grasp verification for bare fingers and for fingers carrying tactile pads. It consumes each finger's realized position, the robot's published joint stiffness and effort limits, the task's commanded interference, and the environment's independent left/right contact evidence. Bare-finger safety uses the robot's computed finger effort when published and falls back to spring load for fake or legacy environments without computed torque. It emits width-channel commands and a terminal safety outcome; the physical mimic relation, contact assets, density, mass, and task phases remain outside this boundary.

```mermaid
flowchart LR
    GAINS["driven-finger stiffness<br/>passive mimic identified"] --> THRESH["per-active-jaw<br/>grasp threshold"]
    PRESS["task interference"] --> THRESH
    CONTACT["independent left/right<br/>contact force"] --> HYST["contact hysteresis<br/>enter / release / stable steps"]
    POS["realized finger positions<br/>commanded width"] --> LOAD["signed per-jaw<br/>spring load"]
    COMPUTED["computed finger effort<br/>when published"] --> EFFORT["actual effort<br/>legacy fallback: spring load"]
    LOAD -.->|"fake / legacy"| EFFORT
    LIMITS["hardware effort limits<br/>Panda contact fallback only"] --> TRIP["bare-finger safety trip"]
    CONTACT_LIMIT["optional explicit<br/>contact ceiling"] --> TRIP
    CONTACT --> TRIP
    EFFORT --> TRIP
    THRESH --> VERIFY["verification"]
    HYST --> SEEN["per-jaw contact-seen latch<br/>cleared on close entry / reset"]
    SEEN --> VERIFY
    ENDPOINT["commanded width<br/>at closed endpoint"] --> VERIFY
    LOAD --> VERIFY
    TRIP -->|"invalid / effort immediate<br/>one jaw over limit for 3 steps"| OUT["gripper channel<br/>terminal close outcome"]
    VERIFY -->|"both contacts seen · endpoint reached<br/>all driven loads stable for 3 steps"| OUT
    PAD["pad depth<br/>one pad per jaw"] -->|"existing depth criterion"| OUT
```

Bare-finger verification requires each physical contact channel to enter its hysteresis band during the current close, and the commanded width to reach its closed endpoint before every positively driven finger carries its own derived spring load for three consecutive control steps. Contact may switch sides between those observations: a per-jaw latch remembers verified contact while the current hysteresis band keeps moving, so alternating left/right evidence can confirm the grip without requiring simultaneous contact. A channel that never verifies, confirmation before the endpoint, or a load interrupted before three consecutive steps cannot confirm. A safety trip takes priority over confirmation. A passive mimic contributes contact evidence but does not lower the force threshold, supply a mirrored load, or enter an average with the driven finger. One driven finger among two therefore uses the full active-finger threshold; two driven fingers must both satisfy their own thresholds.

During `close` only, the controller can translate the IK reference along the hand's world jaw axis to centre a first asymmetric contact. Contact hysteresis supplies the evidence: the first stable single-sided contact latches left as −1 or right as +1, and later contact switching never reverses that direction. While the latched side remains the only jaw in its hysteresis band and the close has not failed, each step adds `direction × 0.00005 m` to the bias and clamps it to ±0.002 m. No contact, bilateral contact, a switch to opposite-side-only contact, and a safety trip stop accumulation without clearing the latched bias. Close entry and reset clear both direction and bias. The signed bias is mapped onto the realized hand rotation's left-to-right jaw direction with the gripper's convention: Panda uses sign −1 and Robotiq uses sign +1, so a rolled hand still corrects along its actual jaws. It adjusts only the reference sent to IK after in-plane re-aiming; the phase goal, gripper widths, other phases, and physical task constants are unchanged.

```mermaid
flowchart LR
    FORCE["left / right contact force"] --> HYST["independent contact<br/>hysteresis band"]
    HYST --> LOCK["first single-sided contact<br/>left −1 / right +1<br/>latched for this close"]
    LOCK --> BIAS["latched side only and not failed<br/>bias += direction × 0.00005 m<br/>clamp ±0.002 m"]
    BOTH["no contact / bilateral / opposite only"] -->|"hold bias"| BIAS
    TRIP["latched safety trip"] -->|"stop accumulation"| BIAS
    ROT["realized hand rotation<br/>R = [x | y | z]"] --> WORLD["world translation<br/>sign × bias × hand jaw axis<br/>Panda −1 · Robotiq +1"]
    BIAS --> WORLD
    WORLD -->|"close only"| IK["IK reference"]
    REAIM["in-plane re-aim<br/>frozen components"] --> IK
    IK --> PHASE["phase goal unchanged<br/>other phases unchanged"]
```

The optional task setting `grasp_contact_force_max` caps measured contact force. When absent, Panda retains the corresponding hardware effort ceiling as its contact fallback; Robotiq does not inherit an effort ceiling as a contact limit. An explicit ceiling must be finite and greater than the derived grasp threshold. Actual computed finger effort is checked against the active finger's hardware effort ceiling; fake and legacy environments without computed torque use spring load for that comparison. Non-finite contact, spring-load, or effort measurements and invalid published limits fail closed immediately. A single jaw must exceed its contact ceiling for three consecutive control steps before that violation opens the gripper; a safe sample clears that jaw's debounce count without clearing the other jaw's count. The trip opens the gripper on its triggering control step, latches a reason, and marks the close complete; later safe samples cannot clear it.

An all-failed batch terminates at the open close without entering lift. In a mixed batch, successful environments may continue through the shared phase schedule while failed environments hold their measured arm pose and remain open. Close entry and reset clear the per-jaw contact-seen latch, contact history, contact-limit debounce count, failure reasons, and resolved safety limits. Pad-equipped runs retain the existing per-pad depth criterion without an endpoint gate and do not take the bare-finger safety-trip path.

## Online contact audio

The [Bench preview](sim2real_bench/README.md#online-preview-audio) supplies its own single-world sensor from solved contact pairs. Live microphone routing reads its current patch without draining the episode records.

`sensed.py` dispatches observations. `sensed_geometry.py` owns multiview fusion and `audio_sensed.py` owns live microphone routing. Training and recording share the current causal result.

### Rigid contact audio

When collection explicitly requests measured audio and the scene has no receivers, a horizontal kit work surface anchors the existing stereo rig with the empirical_reference microphone model. Declared receivers take precedence. Automatic selection still uses the original scene declarations. Receiver placement supplies no evidence for source eligibility.

`rigid_audio.py` owns the shared capability check for collection, evaluation, online sensing and recorded observations. The observer models a fixed table, a specimen and support, and the Panda hand and fingers. The automatic contact configuration can bind two scene cuboids in specimen and support order to named SI materials. The scene supplies dimensions, mass, mobility, prim labels and contact friction. The observer checks density consistency and rejects extra colliders. The legacy matched USD pair retains its original diagnostic presets. A matched asset establishes model applicability, not independent physical calibration.

```mermaid
flowchart LR
    REQ[Explicit collection] --> RIG[Keep declared receivers or place kit stereo rig]
    RIG --> CFG[Scene declarations]
    CFG --> ASSET[Check matched USD meshes and mass]
    CFG --> BOX[Check cuboid geometry, mass and SI material]
    BOX --> AUTO[Ensure cuboid rig for automatic selection]
    AUTO --> LIVE
    ASSET --> LIVE[Probe recorder labels and robot colliders in one world]
    LIVE --> OBS[Bind member and microphone poses]
    OBS --> AUDIO[Measured contact audio]
```

A scene needs a matching acoustic model for every participating member. The Tap fixture and cylindrical striker lack this binding. A deformable wipe also needs local traction, slip and deformation history. Neither a visual texture nor scalar forces establish this evidence.

```mermaid
flowchart LR
    N[Solved interval] --> A[Contact audio]
    O[Scene observer] --> A
    A --> R[Recording]
    A --> P[Policy]
```

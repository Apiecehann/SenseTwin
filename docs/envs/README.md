# Environments

Environments own task contracts, task-specific physics, scene selection, and assembly of reusable content into runnable scenes.

Source ownership is `sensetwin/envs/`. Task packages are built from content, robots, sensors, assets, and simulation, and label the state they capture with the recording schema's names. The run, its plan, and the archive reach a task as values.

The package's entry surface is `registry.register_all` / `load_cfg` / `load_env` plus `sensed.sensed_specs` / `read_sensed`: register the task families, resolve one typed configuration, build the environment, then read the modalities a run asked for. A caller never assembles a scene by hand — the task config and the sensor entries decide it.

Environments also own the bounded per-environment 3D capture entry used by collection and live policy observations. Its workers consume one immutable sensed snapshot and return results in environment order.

Read [pointcloud-capture.md](pointcloud-capture.md) for the concurrency and retention contract.

Environments use `sensors.vision.camera_frames` when scene construction must read a named camera; live viewer selection belongs to `sim.visualizers`, and replay rendering remains a top-level learning consumer.

## Audio Listener Boundary

The approved stage-3 architecture extends existing `kind: audio` entries with `bind`, `pos` and `rot` and permits multiple named microphone instances. Environments resolve those entries through the sensor registry and expose the runtime transforms of their bound frames. The audio tier composes each placement with its bound frame's true world pose and records microphone specifications, poses and frames; environments do not substitute a fixed acoustic receiver for that pose.

```mermaid
flowchart LR
    CFG["task audio entries<br/>bind · pos · rot · multiple instances"] --> ENV["environment<br/>sensor assembly"]
    ENV --> AUDIO["audio tier<br/>specification resolution"]
    SIM["runtime bound-frame transforms"] --> AUDIO
    AUDIO --> OBS["CausalSceneObservation<br/>MicrophoneSpec · MicrophonePose · MicrophoneFrame"]
    OBS --> PBR["offline PBR<br/>render_spatial_48k"]
    PBR --> AUTO["automatic pairwise<br/>object/modal-group energy ledger"]
    PBR --> OLD["legacy/statistical<br/>pressure budget"]
    AUTO --> OUT["microphone pressure<br/>pure readout · n_mics × n_samples"]
    OLD --> OUT
    AUDIO --> REC["environment observations<br/>online Log-Mel + telemetry recording"]
```

`render_spatial_48k` calculates listener audio directly at the microphone poses. Resolved modal surfaces recompute complex Rayleigh gains there; direct and compact sources use source-to-microphone \(1/r\) amplitude and \(r/c_0\) delay. Legacy/statistical paths retain the independent one-metre budget/regression reference. Automatic pairwise audio instead records vibration, radiated energy and loss per modal owner, with microphones acting as pure readout rather than receiving credit or applying a shared pressure-budget gate. Static microphones keep the scalar fast path; moving microphones use the native listener export while the old ABI remains.

Microphones are omnidirectional. This boundary adds no room reverb, occlusion or absorption and makes no online Log-Mel algorithm change. `RobotSourceSlot` remains silent. The implemented automatic pairwise ledger is documented in the [audio tier](../sensors/audio/README.md#automatic-pairwise-modal-energy-ledger) and [render contract](../sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger); final full-suite and real-render acceptance metrics remain separate from implementation status. The [microphone contract](../sensors/audio/pbr_engine/core/microphone.md) and [listener contract](../sensors/audio/pbr_engine/physics/listener.md) own the acoustic details.

Read [appearance.md](appearance.md) for the visual domain randomisation a scene can state, its per-episode scope, and when a draw rebuilds the renderer's scene.

Camera entries own two opt-in imaging statements. `isp` selects USD PPISP discovery, an explicit `PpispCfg`, or its file-compatible mapping; its default leaves the existing LDR RGB path unchanged. `record_hdr` asks the recording to retain that camera's float32 HDR as an RRD diagnostic. Neither field changes an observation group, action space or training dataset schema.

Task configurations compose SenseTwin's warp-native MDP terms. Before building a manager environment, the task layer asks `sim` to declare the `sensetwin` package root as a warp-native implementation source; this lets IsaacLab 3.0.0 adapt stable configuration structure without searching for duplicate terms in `isaaclab_experimental`.

The 26 Sim2Real Bench tasks use one native `BenchmarkEnv` and `BenchmarkEnvCfg` contract. Its scene is one `InteractiveSceneWarp` with `num_envs` worlds; it exposes model observations, batch actions, per-environment reset and success records through the same surface as every other task. The Bench collector and evaluator consume that environment rather than constructing their own scene loop. The Bench render statement is part of `BenchmarkEnvCfg`: one dataset resolution for the HDF5 observations and one presentation resolution for the observer montage, both stated before the environment is built. The observer montage uses an OVRTX RenderProduct on the environment's native renderer and is not a policy observation.

Read [sim2real_bench/rendering.md](sim2real_bench/rendering.md) for the dataset and observer render channels.

## Contact Production Boundary

Environments consume contact evidence and acoustic observations; they do not reconstruct acoustic support ports from task state. Simulation supplies control-step Newton solved-contact snapshots plus separately sampled control-step end poses. The audio tier owns label resolution, capture history, shape/body mapping, canonical manifold aggregation, lifecycle hysteresis, manual-joint precedence and preload-window construction.

```mermaid
flowchart LR
    SIM["simulation<br/>control-step contacts + body poses"] --> RT["audio automatic-contact runtime"]
    SCENE["scene identities and support boundaries"] --> RT
    RT --> ART["episode artifact<br/>manifest + raw numeric evidence"]
    ART --> AUDIO["offline automatic-contact producer"]
    AUDIO --> OBS["acoustic observation<br/>holds · supports · preloads · pair sources · diagnostics"]
    OBS --> ENV["environment observations and recording"]
    OBS --> PBR["offline automatic pairwise render<br/>modal energy ledger → microphone readout"]
    MAN["hardcoded glue · weld · bolt declarations"] --> AUDIO
```

`SensorsCfg.automatic_contacts` defaults to `None`; an `AutomaticContactCfg` enables capture and declares the label mappings, external/ignored shapes, radii, member transforms and lifecycle/window policy. Manager environments construct the recorder before the upstream environment, capture once after each completed control interval, reset capture history with the episode and close recorder resources with the environment. Bench collection writes `ep_<index>_automatic_contacts.npz` beside a successful episode's driver; disabled episodes and failed collection attempts write no sidecar. Preview writes `automatic_contacts.npz` when automatic capture is enabled. Minimal environments without `cfg` or `sensors` are treated as disabled. The sidecar uses the versioned ZIP/NPZ schema documented by the [audio tier](../sensors/audio/README.md).

Automatic mode never falls back to analytic statics or redistributes Newton loads. Event-time frames use the pose sampled at that event's control step. Transient collisions stay on the existing event path, and rigid point/area contacts are the only automatic mapping; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Manual declarations are limited to hardcoded glue, weld and bolt joints: an exact duplicate wins with a diagnostic and a conflict is an error. The [automatic contact model](../sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model-approved-planned) is authoritative.

## Incoming Connections

Runtime supplies a task identifier, a typed task configuration, process-level simulation settings, a reset seed, and controller actions. Before constructing the upstream manager environment, environments ask `sim.preflight` to validate a copy of that configuration and its kitless boundary. Scene assembly selects and composes content through `envs.scenes`; task packages own their MDP, success predicate, observations, and task-specific physical bindings.

## Outgoing Connections

Environments return observations, rewards, termination information, sensor entities and readings, and task success outcomes. They also expose the live base-frame tool pose and physical gripper opening used by an end-effector policy, convert that opening between metres and the task's normalized gripper command at its configured endpoints, and turn a single end-effector delta into the task's joint/gripper action channel with the existing damped pose servo. Runtime adapts these live values into metrics, diagnostics, and recording rows; writing the archive and choosing a policy belong to the run that drives the environment.

Read [scenes.md](scenes.md) for the scene boundary.

Read [sim2real_bench/README.md](sim2real_bench/README.md) for the batch execution contract shared by Bench collection and policy evaluation.

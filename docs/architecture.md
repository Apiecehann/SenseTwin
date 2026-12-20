# SenseTwin Architecture

SenseTwin is organized by ownership. `runtime` owns the shared execution path, and every production mode enters the same control-step state machine. Ownership fixes what a module knows and what it answers for: the diagram shows what each module is built from, and the contracts after the table say how those pieces compose.

```mermaid
flowchart TD
  CLI[scripts and console entry points] --> RUNTIME[runtime]
  RUNTIME --> ENGINE[WaveExecution]
  CLI --> TOOLING[learning trainer, video and visualization]
  ENGINE --> ENVS
  ENGINE --> POLICY
  ENGINE --> REC
  ENGINE --> RUNS
  RUNTIME --> ENVS[envs]
  RUNTIME --> POLICY[learning policies and export]
  RUNTIME --> REC[learning.recording]
  RUNTIME --> RUNS[sensetwin.runs]
  RUNTIME --> ASSETS[assets]
  RUNTIME --> CONFIG[config]
  ENVS --> CONTENT[content]
  ENVS --> ROBOTS[robots]
  ENVS --> SENSORS[sensors]
  ENVS --> ASSETS
  ENVS --> CONFIG
  SENSORS --> MATH[math]
  ROBOTS --> MATH
  CONTENT --> ASSETS
  CONTENT --> SIM[sim]
  ROBOTS --> ASSETS
  ROBOTS --> SIM
  SENSORS --> CONFIG
  SENSORS --> SIM
  SENSORS --> AUDIO[Shared acoustic evidence]
  SIM -->|solved physical increments| AUDIO
  AUDIO -->|validated live or replay input| PBR[PBR engine]
  PBR -->|listener pressure| AUDIO
  click AUDIO href="sensors/audio/README.md"
  click PBR href="sensors/audio/pbr_engine/README.md"
  SIM --> STACK[IsaacLab, Newton, Warp, OVRTX]
  SIM --> SIM_AUDIO[optional sim.audio source]
  SENSORS -->|"shared excitation + source telemetry"| SIM_AUDIO
  RUNTIME --> TELEMETRY[runtime.telemetry]
  TELEMETRY -. "injected diagnostic/artifact protocols" .-> SENSORS
  TELEMETRY -. "injected diagnostic/artifact protocols" .-> ENVS
  TOOLING --> RUNS
  TOOLING --> RUNTIME
  click RUNTIME href="runtime/README.md"
  click TELEMETRY href="runtime/telemetry/README.md"
  click ENGINE href="runtime/README.md"
  click ENVS href="envs/README.md"
  click SENSORS href="sensors/README.md"
  click SIM href="sim/README.md"
  click SIM_AUDIO href="sim/audio/README.md"
  click CONFIG href="config/README.md"
  click CONTENT href="content/README.md"
  click ROBOTS href="extending.md"
  click MATH href="math/README.md"
  click REC href="learning/recording/README.md"
  click RUNS href="runs/README.md"
  click POLICY href="learning/policies/README.md"
```

## Ownership

| Module | Owns |
|---|---|
| `sensetwin.config` | Typed loading of YAML settings, reached by every layer and built on none of them. |
| `sensetwin.math` | Batched numerical primitives shared by sensors and robots. |
| `sensetwin.runs` | Run identity, run-directory artefacts, and episode metrics. |
| `sensetwin.assets` | Asset manifests, cache state, and path resolution. |
| `sensetwin.sim` | Dependency installation, runtime probing, process-level simulation configuration, physics and rendering backends, and Stage lifecycle. |
| `sensetwin.content` | Reusable procedural USD, scene decoration, object appearance, and geometry generation. |
| `sensetwin.robots` | Robot profiles, USD assembly, kinematics, and motion-planning adapters. |
| `sensetwin.sensors` | Camera, depth, tactile, and audio sensor contracts and implementation backends. |
| `sensetwin.envs` | Task contracts, task-specific physics, scene selection, and scene assembly from content. |
| `sensetwin.runtime` | CLI adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs. |
| `sensetwin.learning.recording` | Archive schema, the `.rrd` writers and readers, without live environment access. |
| `sensetwin.learning.export` | HDF5, Zarr and LeRobot dataset projection, writers and readers over a finished recording. |

The acoustic engine inside `sensetwin.sensors.audio.pbr_engine` is itself organized into `core`, `material`, `evidence`, `physics`, `extraction` and `render`, with a root compatibility facade layer. The engine's own README is the authority for those internal boundaries; the repository-level contract here is only that `sensors` publishes readings and does not know who records them.

## Dependency Contracts

The arrows carry knowledge, not sequence. `paths`, `config` and `math` are leaves; `sim` boots a process and publishes its backends without knowing which task will run in it; `content` builds geometry and stages from the asset manifests and the stage backend; `sensors` publishes readings without knowing who records them; `envs` assembles those into a task. `runtime` is where the plan, the trial and the archive meet.

A module receives its context as arguments and returns values. That is what lets one task implementation serve collection, evaluation, replay and deployment: an environment receives its task configuration and collaborators as arguments, then hands back observations instead of reaching for the run. The same rule lets `learning.export` write a dataset with no simulator attached, and lets `sim.preflight` answer whether a config launches without building it.

What travels upward is an agreed name: a schema path, a channel layout, an observation kind. `envs` labels recorded state with `learning.recording`'s schema names, and `learning.policies` assembles its inputs from the observation contract in `envs.spec`. Both sides import the contract rather than the live object, which is what keeps them importable without a GPU.

Composition happens at the top. `runtime` sequences a run; `learning.trainer` consumes a finished dataset; `learning.visualization` and the video tools read what a run produced, through the runtime interfaces that describe it. New code belongs beside the data it transforms — geometry in `content`, a device protocol in `sensors`, task physics in `envs`, a stored field in `recording` — and a module that needs something from its caller takes it as an argument.

## Control Flow

```mermaid
sequenceDiagram
  participant CLI as scripts
  participant RT as runtime
  participant EX as WaveExecution
  participant SIM as sim
  participant ENV as envs
  participant STORE as learning.recording
  participant RUNS as runs
  CLI->>RT: parse arguments and build a run plan
  RT->>SIM: boot dependencies and apply InstanceCfg
  RT->>ENV: build the selected task and scene
  loop control step
    EX->>ENV: controller action and pre-step capture
    EX->>ENV: environment step and post-step commit
    ENV-->>RT: observations, sensors, outcomes
    EX->>STORE: adapted recording rows and frames
    EX->>RUNS: episode metrics and run artefacts
  end
```

The live-environment boundary is explicit: runtime adapters read environment, sensor, controller, and diagnostic state; `learning.recording` only receives already-converted values.

## Policy Execution

Model inference and action-chunk execution are separate contracts. A policy predicts `M` steps, while `ActionPrefixExecutor` executes the configured prefix before the next prediction. The simulator and `real_world/` deployment share that executor and its default `ceil(M / 2)` execution steps; both values are invariants of the current public contract.

Pi0.5 is a served model rather than a local checkpoint. The policy tier maps each environment's state and two camera frames into OpenPI's msgpack websocket contract, sends requests concurrently through a bounded client pool, and validates the returned chunk for the selected control mode. Absolute joint, relative joint, and delta joint modes reach the controller as absolute qpos8 targets. Delta EEF remains a 7D action in the executor and is converted by the environment to the task's 8D action channel on each emitted control step.

```mermaid
flowchart LR
  CLI[eval / deploy_real] --> CONFIG[pi05_vision.yaml]
  CONFIG --> POLICY[Pi05Policy]
  POLICY --> MAP[state8 + scene/wrist RGB + prompt]
  MAP --> POOL[bounded OpenPI client pool]
  POOL --> SERVER[external OpenPI pi0.5]
  SERVER --> POOL
  POOL --> CHECK[chunk validation and mode decoding]
  CHECK --> CTRL[ModelController]
  CTRL --> EXEC[ActionPrefixExecutor]
  EXEC --> ADAPT[joint or delta-EEF adapter]
  ADAPT --> ROBOT[simulation or real robot]
```

All four declared modes enter this flow in simulation. The deployment contract accepts the three joint modes; `delta_eef` is refused before the websocket pool is opened because the physical arm contract has no Cartesian-delta command. In this checkout `deploy_real.py` supports the dry-run/loopback path; a non-dry-run request returns `2` until a physical hardware driver is wired.

## Acoustic Execution and Telemetry

The acoustic path separates optional source simulation, online sensing, offline rendering and runtime-owned collaborators. `sim.audio` and the legacy sensor share one excitation/material authority; the sensor owns sampling and Log-Mel. Runtime injects telemetry and artifact protocols without making sensors import runtime. Native forced audio is the production authority, while device representative-delay output and the FP32 experiment are explicitly bounded alternatives.

```mermaid
flowchart LR
    EXC["sim.audio<br/>shared excitation · materials · source frame"] -->|"outgoing source telemetry"| AUDIO["sensors.audio<br/>sampling · ring · Log-Mel"]
    RT["runtime.telemetry<br/>diagnostic + scientific-artifact collaborators"] -. "injected protocols" .-> AUDIO
    RT -. "injected protocols" .-> ENV["envs<br/>audio source + automatic-contact wiring"]
    ENV -->|"opt-in preparation"| EXC
    AUDIO --> RENDER["offline render<br/>automatic pairwise modal ledger"]
    NATIVE["native forced audio<br/>current-state production authority"] --> RENDER
    DEVICE["FP64 device accelerator<br/>representative-delay approximation"] -. "explicit device opt-in" .-> RENDER
    FP32["isolated FP32 experiment"] -. "no production dispatch" .-> RENDER
    click EXC href="sim/audio/README.md"
    click AUDIO href="sensors/audio/README.md"
    click RT href="runtime/telemetry/README.md"
    click ENV href="envs/README.md"
    click RENDER href="sensors/audio/pbr_engine/render/README.md"
    click NATIVE href="sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
    click DEVICE href="sensors/audio/pbr_engine/render/README.md#opt-in-forced-device-friction-audio"
    click FP32 href="sensors/audio/pbr_engine/physics/README.md#experimental-fp32-opt-in"
```

Connection behavior stays with the receiving module: [sensors/audio](sensors/audio/README.md#connections) owns injected telemetry and source-frame consumption, [envs](envs/README.md#optional-device-audio-source) owns opt-in source preparation, and the [render contract](sensors/audio/pbr_engine/render/README.md#opt-in-forced-device-friction-audio) owns device scheduling and approximation boundaries. Producers declare outgoing payloads and link here rather than duplicating those rules.

## Sensor Tiers

`sensors` publishes readings and does not know who records them. Its four tiers and their contracts — camera RGB-D, fused geometry, tactile frames, contact audio — are documented from [the sensors module](sensors/README.md). The tactile frame boundary and the simulation-only diagnostics that share its snapshot are stated in the [tactile tier](sensors/tactile/README.md), so this page keeps only the repository-level contract: a sensor reading is a value, and the recorder adapts it.

## Target acoustic execution

The current execution paths above include native jobs, optional device work and Python orchestration. The approved upgrade preserves [both entry points](README.md#approved-acoustic-upgrade). Its unit of parallel work is an independent session. Sessions sharing mutable solver or generator state require isolation before they can run concurrently.

```mermaid
flowchart LR
    R[Timed scene evidence] --> S[Independent audio sessions]
    O[Observation deadlines] --> S
    S --> W[Warp device work]
    S --> C[Native C++ and oneTBB]
    W --> A[Audio measurement and publication]
    C --> A
    S -. explicit verification .-> V[In-memory replay]
    A -. reference readings .-> V
    S -. configured persistence .-> D[Evidence storage]
```

Keep compatible arrays and computation on the Warp device across stages where possible. Transfer only the inputs or results needed across execution boundaries. The [engine](sensors/audio/pbr_engine/README.md#target-physical-output) owns physical computation and the [audio tier](sensors/audio/README.md#target-measurement-and-observation) owns deadlines, measurement state and validation policy. Persistence and deep verification can be enabled independently.

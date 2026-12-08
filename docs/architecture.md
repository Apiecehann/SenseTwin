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
  SIM --> STACK[IsaacLab, Newton, Warp, OVRTX]
  TOOLING --> RUNS
  TOOLING --> RUNTIME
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
| `sensetwin.learning.recording` | Archive schema, writers, readers, and persistent data formats, without live environment access. |

The acoustic engine inside `sensetwin.sensors.audio.pbr_engine` is itself organized into `core`, `material`, `evidence`, `physics`, `extraction` and `render`, with a root compatibility facade layer. The engine's own README is the authority for those internal boundaries; the repository-level contract here is only that `sensors` publishes readings and does not know who records them.

## Dependency Contracts

The arrows carry knowledge, not sequence. `paths`, `config` and `math` are leaves; `sim` boots a process and publishes its backends without knowing which task will run in it; `content` builds geometry and stages from the asset manifests and the stage backend; `sensors` publishes readings without knowing who records them; `envs` assembles those into a task. `runtime` is where the plan, the trial and the archive meet.

A module receives its context as arguments and returns values. That is what lets one task implementation serve collection, evaluation, replay and deployment: an environment receives its task configuration and collaborators as arguments, then hands back observations instead of reaching for the run. The same rule lets `learning.recording` write a dataset with no simulator attached, and lets `sim.preflight` answer whether a config launches without building it.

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

All four declared modes enter this flow in simulation. Real deployment accepts the three joint modes; `delta_eef` is refused before the websocket pool is opened because the physical arm contract has no Cartesian-delta command.

## Tactile Frame Boundary

`TactileFrame` remains the image contract shared by simulation and the real robot. It contains one final `(H, W, 3)` RGB image because GelSight Mini and XenseWS expose an optical image to the host.

```mermaid
flowchart LR
  S[simulation pad and object state] --> R[one SimTactileRead]
  R --> F[TactileFrame RGB]
  R --> D[depth, marker flow and metrics]
  I[real tactile image] --> F
  F --> O[tactile pad observations]
  D --> X[tactile depth and diagnostics]
  O --> T[datasets and policies]
```

Simulation diagnostics are derived from the same captured state as their `TactileFrame`; they are never reconstructed by a second simulation read. The real path has no simulated depth, marker geometry, or metrics. Camera and tactile colour frames use the frame storage path once; only numeric channels enter the recorder's sensed schema. Existing RGB and depth dataset keys remain unchanged.

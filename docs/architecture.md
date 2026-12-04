# SenseTwin Architecture

SenseTwin is organized by ownership. `runtime` owns the shared execution path, and every production mode enters the same control-step state machine. The canonical dependencies are enforced by AST tests.

```mermaid
flowchart TD
  CLI[scripts and console entry points] --> RUNTIME[runtime]
  INSTANCE[SimInstance facade] --> ENGINE[WaveExecution]
  RUNTIME --> ENGINE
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
  TOOLING -.allowed consumer imports.-> RUNTIME
  REC -.forbidden.-> RUNTIME
  POLICY -.forbidden.-> RUNTIME
  LEGACY[legacy import shims] -.forward.-> SIM
  LEGACY -.forward.-> RUNTIME
  LEGACY -.forward.-> REC
```

## Ownership

| Module | Owns |
|---|---|
| `sensetwin.config` | Typed loading of YAML settings without importing tasks, policies, or simulation. |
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

The architecture tests enforce five hard rules: canonical simulation code does not import higher layers, content does not select tasks or execute runs, environments do not import runtime, `learning.recording` and `learning.policies` do not import runtime, and sensors do not import robots. Trainer, video, and visualization remain top-level CLI consumers allowed to use runtime interfaces.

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

## Compatibility

The first boundary-isolation release keeps explicit forwarding modules for `sensetwin.sim.deps`, `sensetwin.sim.runtime`, `sensetwin.sim.logger`, `sensetwin.envs.runner`, `sensetwin.envs.env_scene`, and `sensetwin.envs.scenery`. See [the compatibility contract](sim/compatibility.md).

# SenseTwin Architecture

SenseTwin is organized by ownership rather than by the historical OSL file layout. Dependencies point downward; `runtime` is the only execution orchestration layer.

```mermaid
flowchart TD
  CLI[scripts and console entry points] --> RUNTIME[runtime]
  RUNTIME --> ENVS[envs]
  RUNTIME --> LEARNING[learning]
  ENVS --> CONTENT[content]
  ENVS --> ROBOTS[robots]
  ENVS --> SENSORS[sensors]
  CONTENT --> ASSETS[assets]
  CONTENT --> SIM[sim]
  ROBOTS --> SIM
  SENSORS --> SIM
  SIM --> STACK[IsaacLab, Newton, Warp, OVRTX]
  LEGACY[legacy import shims] -.forward.-> SIM
  LEGACY -.forward.-> RUNTIME
```

## Ownership

| Module | Owns |
|---|---|
| `sensetwin.sim` | Dependency installation, runtime probing, process-level simulation configuration, physics and rendering backends, and Stage lifecycle. |
| `sensetwin.content` | Reusable procedural USD, scene decoration, object appearance, and geometry generation. |
| `sensetwin.envs` | Task contracts, task-specific physics, scene selection, and scene assembly from content. |
| `sensetwin.runtime` | CLI adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs. |
| `sensetwin.learning.recording` | Archive schema, writers, readers, and persistent data formats, without live environment access. |

## Control Flow

```mermaid
sequenceDiagram
  participant CLI as scripts
  participant RT as runtime
  participant SIM as sim
  participant ENV as envs
  participant STORE as learning.recording
  CLI->>RT: parse arguments and build a run plan
  RT->>SIM: boot dependencies and apply InstanceCfg
  RT->>ENV: build the selected task and scene
  loop control step
    RT->>ENV: controller action and environment step
    ENV-->>RT: observations, sensors, outcomes
    RT->>STORE: adapted recording rows and frames
  end
```

The live-environment boundary is explicit: runtime adapters read environment, sensor, controller, and diagnostic state; `learning.recording` only receives already-converted values.

## Compatibility

The first boundary-isolation release keeps explicit forwarding modules for the former `sensetwin.sim.deps`, `sensetwin.sim.runtime`, `sensetwin.sim.logger`, and `sensetwin.envs.runner` import paths. See [the compatibility contract](sim/compatibility.md).

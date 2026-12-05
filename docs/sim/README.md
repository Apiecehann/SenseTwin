# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Canonical implementation in those locations must not import `content`, `envs`, `robots`, `sensors`, `learning`, or `runtime`.

`sim.preflight` is the non-launching validation seam used by every environment entry. It validates a deep copy of the task config against IsaacLab's launch rules, reports whether any component requires Kit, checks that a requested PPISP runtime is installed, and verifies that preflight did not import `omni`, `carb`, or `isaacsim`. The caller keeps its original config; only the environment's real launch resolves and mutates launcher placeholders.

Installation metadata has its own low-level seam: `sim.stack_compat` repairs upstream names, `sim.upstream` resolves third-party symbols, and `sim.install.models` owns model conversion. The install and backend packages consume these modules without importing each other; former backend-owned paths remain forwarding shims.

The simulation stack targets IsaacLab 3.0.0. `sim.upstream` registers `sensetwin` as a Warp-native implementation source before the upstream manager environment adapts a task configuration. This is an origin declaration, not a second implementation: SenseTwin MDP terms already write Warp arrays and must not be mistaken for Torch terms looking for an IsaacLab twin.

OVRTX rendering uses IsaacLab's native per-camera render data, RGB-D products and batched submission. SenseTwin adds the cross-process RTX lifecycle guard, bounded synchronous step, and a narrow runtime bridge for APIs retired by IsaacLab v3; it does not author a second render-product graph or route camera calls through a private context.

PPISP remains an optional backend capability rather than a Kit dependency. The newton-warp and OVRTX paths both consume IsaacLab's `CameraCfg.isp_cfg`; camera calibration and the sensor-only dataset boundary belong to the sensors and recording modules.

Compatibility modules under `sensetwin/sim/deps/` delegate to their canonical owners and are excluded from the simulation implementation boundary. A split legacy module may delegate an individual task-facing symbol to `sensetwin.envs` while its reusable content remains in `sensetwin.content`.

## Incoming Connections

Higher layers ask simulation to preflight a task config, install or verify a runtime, resolve an upstream backend symbol, declare their Warp-native source, apply process-wide physics settings, construct a Stage, or provide a Newton/Warp/OVRTX behavior. Installation requests are validated by the installer and capability checker. Physics requests identify a preset and required sampling margin.

## Outgoing Connections

Simulation returns preflight facts, a booted capability/session record, resolved backend symbols, process-level configuration values, and backend objects or callbacks. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions and [compatibility.md](compatibility.md) for legacy import paths.

Read [rendering.md](rendering.md) for the OVRTX lifecycle and native multi-view boundary.

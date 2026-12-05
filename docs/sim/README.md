# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Canonical implementation in those locations must not import `content`, `envs`, `robots`, `sensors`, `learning`, or `runtime`.

Installation metadata has its own low-level seam: `sim.stack_compat` repairs upstream names, `sim.upstream` resolves third-party symbols, and `sim.install.models` owns model conversion. The install and backend packages consume these modules without importing each other; former backend-owned paths remain forwarding shims.

Deprecated compatibility modules under `sensetwin/sim/deps/` delegate to their canonical owners and are excluded from the simulation implementation boundary. A split legacy module may delegate an individual task-facing symbol to `sensetwin.envs` while its reusable content remains in `sensetwin.content`.

## Incoming Connections

Higher layers ask simulation to install or verify a runtime, resolve an upstream backend symbol, apply process-wide physics settings, construct a Stage, or provide a Newton/Warp/OVRTX behavior. Installation requests are validated by the installer and capability checker. Physics requests identify a preset and required sampling margin.

## Outgoing Connections

Simulation returns a booted capability/session record, resolved backend symbols, process-level configuration values, and backend objects or callbacks. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions and [compatibility.md](compatibility.md) for legacy import paths.

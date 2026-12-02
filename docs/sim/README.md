# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Canonical implementation in those locations must not import `content`, `envs`, `robots`, `sensors`, `learning`, or `runtime`.

Compatibility modules under `sensetwin/sim/deps/` delegate to their canonical owners and are excluded from the simulation implementation boundary. A split legacy module may delegate an individual task-facing symbol to `sensetwin.envs` while its reusable content remains in `sensetwin.content`.

Read [entry.md](entry.md) for requests from higher layers, [exit.md](exit.md) for data returned to them, [physics.md](physics.md) for preset decisions, and [compatibility.md](compatibility.md) for legacy import paths.

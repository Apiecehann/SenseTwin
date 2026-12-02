# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. The package must not import `content`, `envs`, `robots`, `sensors`, `learning`, or `runtime`.

Read [entry.md](entry.md) for requests from higher layers, [exit.md](exit.md) for data returned to them, [physics.md](physics.md) for preset decisions, and [compatibility.md](compatibility.md) for legacy import paths.

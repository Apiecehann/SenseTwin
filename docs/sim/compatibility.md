# Simulation Compatibility

The first refactor keeps old Python import paths as explicit forwarding files. Each shim names exactly one canonical module and exports the same Python objects.

| Legacy namespace | Canonical owner |
|---|---|
| `sensetwin.sim.deps.*` | `sensetwin.sim.install.*`, `sensetwin.sim.backends.*`, `sensetwin.content.*`, task or sensor owners |
| `sensetwin.sim.runtime.*` | `sensetwin.runtime.*` and `sensetwin.sim.config` |
| `sensetwin.sim.logger.*` | `sensetwin.runtime.runlog.*` |
| `sensetwin.envs.runner.*` | `sensetwin.runtime.runner.*` |
| `sensetwin.envs.env_scene` and `sensetwin.envs.scenery` | `sensetwin.envs.scenes.*` |
| former audio geometry modules under `sensetwin.envs.*` | `sensetwin.content.audio_geometry.*` |

Shims remain until a later PR proves zero in-repository callers, publishes the removal in release notes, and updates external migration guidance. Runtime behavior and class identity must not differ between a legacy path and its canonical destination.

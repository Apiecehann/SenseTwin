# Simulation Compatibility

Legacy Python import paths are deprecated explicit forwarding files. A single-owner shim forwards to one canonical module; a split shim maps each exported symbol to its canonical owner. Forwarded classes and functions retain object identity with their canonical definitions.

Importing any forwarding module emits ``DeprecationWarning`` and exposes ``__deprecated__`` with the migration message and ``__replacement__`` with the canonical module. These markers apply automatically to every single-owner and split shim.

| Legacy namespace | Canonical owner |
|---|---|
| `sensetwin.sim.deps.*` | `sensetwin.sim.install.*`, `sensetwin.sim.backends.*`, `sensetwin.content.*`, `sensetwin.envs.*`, `sensetwin.sensors.*` |
| `sensetwin.sim.runtime.*` | `sensetwin.runtime.*` and `sensetwin.sim.config` |
| `sensetwin.sim.logger.*` | `sensetwin.runs.*` |
| `sensetwin.envs.runner.*` | `sensetwin.runtime.runner.*` |
| `sensetwin.envs.env_scene` and `sensetwin.envs.scenery` | `sensetwin.envs.scenes.*` |
| `sensetwin.envs.audio_contents.geometry`, `audio_motion.collide_geometry`, `audio_physical.place_geometry`, `audio_physical.tap_geometry`, `audio_soft.sheet_geometry`, `push.audio_geometry` | `sensetwin.content.audio_geometry.*` |

Split compatibility modules are `sensetwin.sim.deps.stage_audio` and `sensetwin.sim.deps.stage_tap`; their task-scene symbols delegate lazily to `sensetwin.envs.scenes.*`.

Deprecated shims remain until a later PR proves zero in-repository callers, publishes the removal in release notes, and updates external migration guidance. Runtime behavior and forwarded object identity must not differ between a legacy path and its canonical destination.

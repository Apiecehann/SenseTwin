# Runtime

Runtime owns execution orchestration: command-line adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs.

Source ownership is `sensetwin/runtime/`. Runtime may depend on all lower layers and is the only module that coordinates live environments with policies and persistent recordings.

Within runtime, `execution.py` owns the control-step state machine every production mode drives, `plan.py` holds the plan a run resolves to, `wave_warnings.py` answers the static questions about a wave before anything is built, and `record*.py` adapts live state into recording rows.

Collection consumes the environment's contact-force snapshot rather than taking separate tactile, audio and export reads. The recorder gathers arm and finger joints together and target joints with gripper actions together, using device-resident column indices; its before-step state and after-step action timing are unchanged.

Declared sensed streams fail loudly. Audio requires an end-effector speed source, tactile requires a pad world-pose source, and source reads, device-to-host conversions and output shapes cannot degrade to zeros or identity metadata. Showcase collection refuses a missing `audio:mic` reading when audio is enabled and the resolved sensor specification declares that microphone.

Recording adapters retain per-step snapshots until an environment closes or discards its episode. Episode length is not known at recorder construction, and capture streams include variable-size camera, cloud and tactile payloads, so runtime does not preallocate those row buffers or change their lifetime. The audio sensor owns its bounded observation window and chunked episode-driver trace; this keeps its hot-path storage independent of the recorder's lifecycle.

Showcase voxel grids are derived lazily from a retained dense cloud only when that step becomes a best candidate or a 3D video frame. Dense voxel export remains independent and keeps its existing per-step contract. Candidate scoring, snapshot ordering and rendered video content do not depend on when the grid is derived.

Reset invalidates camera freshness through the camera's declared outdated buffer. If that buffer cannot be converted or written, reset raises with the camera and environment ids in the error context instead of continuing with stale state.

## Incoming Connections

Entry points provide command-line arguments, task or checkpoint selectors, simulation presets, recording options, and environment/controller configuration. Runtime resolves these into an explicit plan before building an environment. Dependency checks and task physics requirements are evaluated before construction.

## Outgoing Connections

For evaluation, Runtime sends the ordered world assignments and their trial seeds to [Bench](../envs/sim2real_bench/README.md#incoming-connections).

```mermaid
flowchart LR
  A[Wave assignments] --> C{Environment supports a seeded batch?}
  C -->|Yes| B[Submit wave once]
  C -->|No| S[Reset each world in order]
  B --> D[Drain events and reset controller]
  S --> D
```

Runtime selects the reset path before any world changes. A custom individual reset takes precedence over an inherited batch implementation. Subclasses that preserve batching must explicitly provide both operations when overriding the individual reset. A failed batch aborts evaluation without retry. Collection keeps individual resets and exporter discards.

Runtime returns process exit codes, run directories, episode metrics, terminal summaries, replay assets, and recording adapters supplied to `learning.recording`. The run directory remains the provenance boundary for resolved configuration, dependency state, policy identity, episodes, and recording manifests.

Read [runner.md](runner.md) for the execution-engine split.

Read [cli.md](cli.md) for the command-line surface: entry points, the flag groups that carry a design decision, the shared sensor flags, and the precedence between a flag and a recorded sensor block.

See [profiling.md](profiling.md) for host and CUDA stage timing.

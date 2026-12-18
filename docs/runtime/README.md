# Runtime

Runtime owns execution orchestration: command-line adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs.

Source ownership is `sensetwin/runtime/`. Runtime may depend on all lower layers and is the only module that coordinates live environments with policies and persistent recordings.

Within runtime, `execution.py` owns the control-step state machine every production mode drives, `plan.py` holds the plan a run resolves to, `wave_warnings.py` answers the static questions about a wave before anything is built, and `record*.py` adapts live state into recording rows.

Collection consumes the environment's contact-force snapshot rather than taking separate tactile, audio and export reads. The recorder gathers arm and finger joints together and target joints with gripper actions together, using device-resident column indices; its before-step state and after-step action timing are unchanged.

Showcase voxel grids are derived lazily from a retained dense cloud only when that step becomes a best candidate or a 3D video frame. Dense voxel export remains independent and keeps its existing per-step contract. Candidate scoring, snapshot ordering and rendered video content do not depend on when the grid is derived.

## Incoming Connections

Entry points provide command-line arguments, task or checkpoint selectors, simulation presets, recording options, and environment/controller configuration. Runtime resolves these into an explicit plan before building an environment. Dependency checks and task physics requirements are evaluated before construction.

## Outgoing Connections

Runtime returns process exit codes, run directories, episode metrics, terminal summaries, replay assets, and recording adapters supplied to `learning.recording`. The run directory remains the provenance boundary for resolved configuration, dependency state, policy identity, episodes, and recording manifests.

Read [runner.md](runner.md) for the execution-engine split.

Read [cli.md](cli.md) for the command-line surface: entry points, the flag groups that carry a design decision, the shared sensor flags, and the precedence between a flag and a recorded sensor block.

See [profiling.md](profiling.md) for host and CUDA stage timing.

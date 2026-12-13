# Runtime

Runtime owns execution orchestration: command-line adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, and run logs.

Source ownership is `sensetwin/runtime/`. Runtime may depend on all lower layers and is the only module that coordinates live environments with policies and persistent recordings.

Within runtime, `execution.py` owns the control-step state machine every production mode drives, `plan.py` holds the plan a run resolves to, `wave_warnings.py` answers the static questions about a wave before anything is built, and `record*.py` adapts live state into recording rows. The `telemetry/` subpackage owns structured diagnostic records, bounded live history, single-writer diagnostic output, and complete chunked scientific artifacts; human-readable output remains standard-library `logging`.

## Incoming Connections

Entry points provide command-line arguments, task or checkpoint selectors, simulation presets, recording options, and environment/controller configuration. Runtime resolves these into an explicit plan before building an environment. Dependency checks and task physics requirements are evaluated before construction.

## Outgoing Connections

Runtime returns process exit codes, run directories, episode metrics, terminal summaries, replay assets, and recording adapters supplied to `learning.recording`. The run directory remains the provenance boundary for resolved configuration, dependency state, policy identity, episodes, and recording manifests.

When automatic contacts are enabled for the Sonic Collide acceptance scene, the control-step wave also captures acoustic member and microphone poses and writes `audio_observation.npz` plus `automatic_contacts.npz` before episode reset. These sidecars let the audio tier render offline without rerunning physics; scalar force diagnostics remain a separate recording product. Capture appends internally and takes tuple snapshots only at artifact boundaries; streaming collaborators preserve bounded retained RAM and reject incomplete scientific output.

Runtime owns injected diagnostic and artifact collaborators. Sensor trace intent is explicit and disabled for generic runs without a driver consumer. Trial and environment resets apply the same environment mask to legacy and device audio state and diagnostic traces. Diagnostic collaborator failures do not alter control results; strict scientific artifact failures propagate.

Read [runner.md](runner.md) for the execution-engine split.

Read [cli.md](cli.md) for the command-line surface: entry points, the flag groups that carry a design decision, the shared sensor flags, and the precedence between a flag and a recorded sensor block.

See [profiling.md](profiling.md) for host and CUDA stage timing.

Read [telemetry/README.md](telemetry/README.md) for structured diagnostics, bounded live history, single-writer output, and complete scientific chunk artifacts.

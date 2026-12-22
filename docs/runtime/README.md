# Runtime

Runtime owns execution orchestration: command-line adaptation, run plans, trial assignment, environment lifecycle, diagnostics, recording adapters, post-close audio finalization, and run logs.

## Contact audio lifecycle

Runtime coordinates acquisition, episode reset and finalization. It passes live evidence to [audio](../sensors/audio/README.md#contact-audio) and captured inputs to [visualization](../learning/visualization/README.md#contact-replay). A requested contact product that cannot be rendered must report the failure. Neural dubbing requires a separate explicit request.

```mermaid
flowchart LR
    R[Runtime] -->|start and reset| A[Audio]
    R -->|finalize| V[Visualization] -->|result or error| R
```

### Interval diagnostics

In the Stage 0 target, runtime requests observations and resets through [environments](../envs/README.md#interval-observations). It routes optional [audio reports](../sensors/audio/README.md#approved-interval-boundary) to telemetry independently of evidence storage. Cross-system comparisons require an explicit debug request.

```mermaid
flowchart LR
    R[Runtime] -->|Reset or observe| E[Environment]
    R -.->|Optional diagnostic selection| A[Audio]
    A -.->|Reports| T[Telemetry]
```

## Execution ownership

Source ownership is `sensetwin/runtime/`. Runtime may depend on all lower layers and is the only module that coordinates live environments with policies and persistent recordings.

Within runtime, `execution.py` owns the control-step state machine every production mode drives, `plan.py` holds the plan a run resolves to, `wave_warnings.py` answers the static questions about a wave before anything is built, and `record*.py` adapts live state into recording rows. The `telemetry/` subpackage owns structured diagnostic records, bounded live history, single-writer diagnostic output, and complete chunked scientific artifacts; human-readable output remains standard-library `logging`.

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

When automatic contacts are enabled for a compatible rigid scene, the control-step wave also captures acoustic member and microphone poses and writes `audio_observation.npz` plus `automatic_contacts.npz` before episode reset. These sidecars let the audio tier render offline without rerunning physics; scalar force diagnostics remain a separate recording product. Capture appends bounded state internally and rebuilds the fixed scene plus ordered group/microphone streams sequentially from the durable frame spool; streaming collaborators preserve bounded retained RAM and reject incomplete scientific output. The observation is atomically published before its path is bound for contact provenance, so failed observation writes cannot publish partial sidecars. Ordered event, friction, motion and cache records belong to the telemetry spool rather than a runtime-held episode history.

Runtime owns injected diagnostic and artifact collaborators. Sensor trace intent is explicit and disabled for generic runs without a driver consumer. Trial and environment resets apply the same environment mask to legacy and device audio state and diagnostic traces. Diagnostic collaborator failures do not alter control results; strict scientific artifact failures propagate.

Read [runner.md](runner.md) for the execution-engine split.

Read [cli.md](cli.md) for the command-line surface: entry points, the flag groups that carry a design decision, the shared sensor flags, and the precedence between a flag and a recorded sensor block.

See [profiling.md](profiling.md) for host and CUDA stage timing.

Read [telemetry/README.md](telemetry/README.md) for structured diagnostics, bounded live history, single-writer output, and complete scientific chunk artifacts.

## Same-run PBR audio collection

For Sonic Collide, allow time for the arm to reach the launch pose, strike the specimen and withdraw. The task expert uses 540 control steps by default. An explicit `--max-steps` takes precedence. A shorter recording can end during approach, leaving only static support forces and no collision to render.

```shell
python -m scripts.collect --task SenseTwin-Sonic-Collide-v0 --controller audio_collide --episodes 1 --seed 42 --max-steps 540 --robot franka_panda --no-tactile --audio-renderer pbr --out outputs/sonic_collide_baseline
```

The collection entry point owns the post-close boundary for `--audio-renderer pbr`. It preserves the task's audio entries and enables measured pair and point capture for every solver substep in both automatic and explicit PBR selection, saves the episode-0 acoustic observation and contact evidence under `audio/` before reset, closes the environment, then applies the saved contacts through the streaming apply boundary and invokes the audio tier's bounded physical render session. The resulting `audio/rendered.wav` and `video_pbr.mp4` are render products beside the normal dataset, whose online audio remains Log-Mel. PBR collection retains the success term as a per-step evidence update but suppresses its termination result, and keeps the episode timeout beyond the requested wave so automatic reset cannot discard the final captured state. The fixed-horizon episode retains the task’s latched success for reporting, dataset labels and success filtering. The maximum step limit describes why recording stopped, independently of success.

```mermaid
flowchart LR
    TASK["Scene assets and observed microphones"] --> CHECK["Verify rigid graph and receiver coverage"] --> ENV["environment<br/>resolved microphone poses"]
    CLI["collect --audio-renderer pbr"] --> CAP["same-run audio capture<br/>episode 0 · before reset"]
    CLI --> CONTACT["automatic-contact capture<br/>enabled for this scene"]
    ENV --> CAP
    CONTACT --> CAP
    CAP --> SIDE["audio sidecars<br/>audio_observation.npz · automatic_contacts.npz"]
    ENV --> CLOSE["environment close"]
    SIDE --> FINAL["post-close PBR finalization<br/>apply contacts · render listener pressure"]
    CLOSE --> FINAL
    FINAL --> WAV["audio/rendered.wav"]
    FINAL --> MP4["video_pbr.mp4"]
    ENV --> DATA["dataset audio<br/>causal PBR Log-Mel"]
    click TASK href="../envs/README.md#audio-listener-boundary"
    click CAP href="../sensors/audio/README.md#audio-renderer-strategies"
    click FINAL href="../sensors/audio/README.md#audio-renderer-strategies"
```

PBR finalization returns the replay report's additive encoded-WAV and energy fields under `audio.render` in `summary.json`: per-channel/full peak and dBFS, full RMS, 25 ms non-overlap gated RMS with a -60 dBFS gate, gated duration/fraction, event summary/timing, captured friction work, resampled allowance, signed modal input work, radiated/loss/vibration/residual energy and allowance-utilization diagnostics. Existing render fields remain present. Finite digital silence is legal. Unavailable energy attributions in the measured point report are null. The [replay report](../learning/visualization/README.md) defines signed work and storage accounting. The explicit benchmark requires finite, non-clipping output, positive source energy, explicit funding, continuity, channel independence and provenance; loudness and RMS are informational rather than hard scene gates.

`scripts/collect_contact_audio.py` configures the capture horizon and solver evidence. The collection CLI checks [scene capabilities](../envs/README.md#rigid-contact-audio) before enabling measured capture. Automatic selection omits audio on scenes without the necessary physical declarations. A declared cuboid pair can use the simulated stereo rig in the kit table frame. Explicit requests report missing inputs. Invalid assets and failures during live binding or synthesis abort the run. Optional WorldSonus postprocessing uses `scripts/dub_audio_worker.py` to read the PBR stereo WAV and write a separate `worldsonus.wav`. The isolated model environment receives the original pressure channels as peak controls.

## Online evaluation and optional per-step rendering

The current evaluation control path consumes the causal online audio features and performs no per-step PBR render. Control therefore does not wait for acoustic synthesis. A caller that opts into current-core PBR can use `RenderSession.render_core` on a bounded observation, advance the absolute cursor and submit rendering asynchronously; the render core does not wait for a future decay tail. Full-clip PBR finalization remains the separate post-close or replay path above. The audio tier owns both boundaries; runtime continues to own control timing and artifact lifecycle.

```mermaid
flowchart LR
    CONTROL["runtime control step"] --> ONLINE["online audio features<br/>causal · eval default"]
    CONTROL -->|"explicit opt-in"| CORE["bounded render_core<br/>current core only"]
    CORE --> ASYNC["optional asynchronous render consumer"]
    ONLINE --> NEXT["next control step"]
    CONTROL --> CAPTURE["full-episode capture<br/>Sonic Collide collection"]
    CAPTURE --> FINAL["post-close PBR finalization"]
    FINAL --> PBRWAV["audio/rendered.wav<br/>physical listener pressure"]
    click CORE href="../sensors/audio/pbr_engine/render/README.md#per-step-rendering-boundary"
    click FINAL href="#same-run-pbr-audio-collection"
```

## WorldSonus model boundary

The optional model receives stereo pressure from the same physical rendering used for export. It writes a separate WAV and dubbed video.

```mermaid
flowchart LR
    OBS[Contact evidence] --> PBR[PBR listener rendering]
    PBR --> REF[audio/rendered.wav]
    REF --> PEAK[Peak controls] --> WS[WorldSonus]
    WS --> OUT[audio/worldsonus.wav]
```

# Sim2Real Bench

## A05 candidate boundary

Bench supplies [timed instrument observations](../../sensors/audio/pbr_engine/render/README.md#candidate-session) and the initial scene. It accepts committed pressure at the current observation deadline for tasks that consume live microphone input. A05 mechanical control and nominal pitch scoring can proceed with [drive recording alone](aud05.md#drive-selection).

```mermaid
flowchart LR
    P[Physics clock] --> D[Raw instrument motion]
    D --> S[Render session]
    S -->|Online pressure| O[Bench observation]
    D -->|Record only| A[Independent drive]
```

`sensetwin.envs.sim2real_bench` owns the 26 Bench task definitions and the native batch environment that executes them. A task definition supplies scene assets, episode sampling, success semantics, scripted demonstration behavior and sensor metadata. `BenchmarkEnv` owns the live scene, robot state, observations, actions, partial resets, success latches and episode records.

## Strict audio in scripted attempts

Strict selection includes the fixed Bench microphone across all modalities, using empirical_reference by default. Each source still needs independent calibration and work evidence. Without strict selection the task modality determines microphone inclusion.

The collector and preview check microphone coverage at each completed control step. A controller failure before the first advance still produces the original failure metrics. Each retry starts a fresh receiver after settling. The [strict audio path](audio_events.md#strict-scripted-runs) sends fixed receiver pressure to the audio sensor module for digitization. Online observations and training share the causal features derived from its full-scale samples.

```mermaid
flowchart LR
    S[Strict selection] --> M[Fixed Bench receiver]
    M --> A[Audited attempt]
    A -->|Failure| F[Report failure without a strict recording]
    F -->|Collection budget remains| R[Reset with the next seed]
    A -->|Success| C{Complete receiver evidence?}
    C -->|Yes| V{Deep validation requested?}
    V -->|Yes| D[Replay in memory]
    D -->|Mismatch| E
    D -->|Match| B[Accept microphone evidence]
    V -->|No| B
    B -->|Persistence enabled| P[Save selected outputs and physical evidence]
    B -->|Dataset and features enabled| H[Write observed ADC features]
    C -->|No| E[Reject recording]
```

## Blind pouring

The single-world pouring task owns one fixed-mass position-based fluid (PBF) simulation. Newton supplies vessel motion through one-way coupling. The water reacts to the moving walls and gravity, with no reaction force on the arm. Particle centres inside the cup bore determine retained volume, so the measured prefill is quantized to the nearest particle. The expert begins returning before the measured cup volume reaches the target to allow for residual flow. Spillage and delayed inflow can still cause failure.

```mermaid
flowchart LR
    N[Newton vessel poses] -->|Physics interval| P[PBF water]
    P -->|Optional borrowed device arrays| R[Substep observer]
    P --> M[Geometric volume observations]
    P -->|Optional| V[Water surface]
    M --> E[Expert wrist motion] --> N
    M -->|Retained volume and net gain| S[Success]
    N -->|Pitcher orientation| S
```

The observer sees the same particle identities before and after each fluid step, with vessel motion, occupancy and per-projection wall displacements. The arrays are read-only for consumers and valid only during the callback. The solver has no separate wall friction, entrainment or independent energy-loss measurement. Net velocity change includes gravity, pressure and viscosity and cannot stand in for a measured dissipative wall impulse.

### Measured pouring audio

The A01 adapter joins independently validated transfers to borrowed solver intervals by clock and particle identity. The calibration provider must cover every interval, including quiet ones, and attest to the transfer measurements, their spatial registration and installed receiver response. No such measurements ship here.

```mermaid
flowchart LR
    P[PBF observer] --> W[Matched particle windows]
    M[Independent transfer measurements] --> W
    W -->|Wall projection or measured surface crossing| T[Bounded particle transfers]
    W --> A[Replay evidence]
    C[Independent event marks and receiver response] --> A
    C --> R[Causal receiver]
    T --> R --> B[Bench microphone]
    A -->|Rebuild transfers| T
```

Cup entries identify flow through a geometric boundary. A free-surface event additionally needs the same particle to cross a measured moving interface into the liquid. Wall transfers need solver correction evidence and use the vessel velocity at the contact. Each particle can fund at most one transfer per interval. Independent impulse and loss measurements bound normal and shear work together. Entrainment partitions surface work. Repeated transfers account for flow and slosh. The archive preserves the contributing particle windows, measurements and calibration for replay. Provenance labels permit audit but cannot certify the underlying experiment.

## Contact materials

Bench task definitions associate material profiles with each object’s collision shapes. The hanging task starts with a ceramic mug and a wooden rack. The initial mixed rolling resistance length of 0.05 mm is an engineering target for this pair. Task assembly provides collider settings to [simulation](../../sim/README.md#solved-contact-work) and [pair strikes and work](audio_events.md) to the [PBR engine](../../sensors/audio/pbr_engine/README.md#contact-synthesis).

```mermaid
flowchart LR
    P[Content profiles] --> T[Task assembly] --> S[Simulation]
    C[Ceramic mug sweep] --> T
    C --> V[Bench preview] --> D[Contact driver] --> R[PBR replay]
    V --> M[Video with sound]
    R --> M
    S --> O[Bench observer] --> D
```

## Batch execution

The environment uses one Newton `InteractiveSceneWarp` with `num_envs` worlds. It does not compose several single-environment runtimes and does not require an evaluation-only observation or action wrapper. Batch model inference, batch physics and per-environment episode completion therefore remain on one control path. `BenchmarkEnvCfg` adds variant selection, tactile enablement, tactile resolution and the benchmark render statement to the normal manipulation config.

```mermaid
flowchart LR
  TASK[BenchTaskDef] --> CFG
  CFG[BenchmarkEnvCfg] --> ENV
  RENDER[BenchmarkRenderCfg] --> CFG
  ENV --> SCENE[InteractiveSceneWarp]
  ENV --> OBS[policy and sensed observations]
  ENV --> ACT[absolute joint targets]
  ENV --> EVENTS[per-env success records]
  ENV --> AUDIO_EVENTS[shared contact-pair observer and causal audio state]
  AUDIO_EVENTS --> COLLECT
  AUDIO_EVENTS --> PREVIEW
  EVAL[scripts/eval.py] --> ENV
  COLLECT[Bench collector] --> ENV
  PREVIEW[Bench preview] --> ENV
  PREVIEW -->|optional host timings| PROFILE[Capture profile]
  PREVIEW -->|Observer products and sampling request| SIM[Simulation]
  SIM -->|Copied observer frames| PREVIEW
  RENDER --> COLLECT
  RENDER --> PREVIEW
```

The render statement separates the dataset grid from the observer grid. The collector builds its cameras at the dataset resolution; the preview builds its observer cameras at the presentation resolution and writes a montage of the camera views and, when the task has pads, the tactile views. Neither channel rewrites a camera after the environment is built.

## Capture timing

Set `SENSETWIN_CAPTURE_PROFILE=1` before launching a preview or mug sweep to write `capture_profile.json` in each completed capture directory. Profiling is off by default. Each measured stage reports its sample count, total, median and 95th percentile in milliseconds. Video writes and closes count individual stream calls across all outputs. Stages that never run are absent.

The ready pose and each control step report a single joint sensor and observer read under `initial_preview_capture` and `preview_capture`, respectively. Shared rendering prevents separate attribution. Montage composition and camera strip assembly exclude video writes.

Timings measure host wall time without forcing GPU synchronization. A later stage may wait for earlier work. Capture starts at environment construction and ends after environment shutdown, excluding process startup, audio replay and muxing. Stage totals cover selected operations, so they can leave part of capture time unaccounted for.

## Incoming Connections

The configuration retains the selected task definition through scene construction. The registered PINYU task and the ceramic mug sweep share an identifier. The sweep supplies its own materials and timed controller directly so that the registered task stays independent.

Run `python -m sensetwin.envs.sim2real_bench.run_hang_mug --out-dir OUTPUT` to capture the four ceramic mug resistance settings with the same initial conditions and audio seed. Use `--rolling-mm 0.05` to select one setting or `--headless` to omit video. The sweep uses episode seed 0 and audio seed 42. Each case retains the raw mix and stems, a render report and WAV files. One gain covers every track across the selected cases, so separate invocations do not preserve relative playback levels. Video runs also mux the mix into `showcase.mp4`. A failed task returns a nonzero exit status even when rendering completes.

`run_hang_mug.py` applies one gain across all selected mixes and stems, setting the largest sample peak to −3 dBFS. Compare WAV levels within the same sweep. Each setting retains unscaled waveforms in `raw.npz`, the gain in `audio_render.json` and, when rendered, the dubbed montage in `showcase.mp4`.

Runtime entry points supply a Bench task id, a batch width, the requested simulation device and reset seeds. They also supply the benchmark render statement: the dataset camera resolution, the presentation camera resolution, the observer render mode and its samples. The collector supplies scripted controller targets through the environment's common `advance` path. Policy evaluation supplies absolute joint and gripper targets with one row per environment.

For each requested capture, Bench consumes one fresh set of copied observer frames from Simulation. The preview uses these frames for presentation and keeps the sensor RGB-D views for diagnostics and point clouds. A missing view or a stale result fails the capture.

## Outgoing Connections

Before reading the sensors, the preview declares its observer products and sampling request to [Simulation](../../sim/README.md#incoming-connections). The [Vision](../../sensors/vision/README.md) sensor interface stays unchanged.

The environment returns the standard task spec, observation manager and action manager surfaces, device-resident camera and tactile observations, per-environment episode records, and current scene state. Collection converts those values into its existing HDF5 schema; evaluation converts them into its existing trial and summary records. The preview returns the observer montage and its `presentation.json`, whose observer frames are not policy observations.

The same environment boundary supplies pre-step body COM twists and raw contact points and normals to the shared Bench contact-pair observer. Collection and preview consume its causal impact events, pair-relative slip activity and compatibility diagnostics through their existing capture paths. The optional impact-event sidecar is an output of that shared boundary, not a second detector.

## Source Ownership

`benchmark_env.py`, `benchmark_lifecycle.py`, `benchmark_actions.py`, `benchmark_episodes.py`, `benchmark_surfaces.py`, `benchmark_state.py`, `benchmark_scene.py`, `benchmark_config.py` and `benchmark_render.py` own the runtime and render contract. `collector*.py` owns scripted dataset collection and HDF5 writing. `harness*.py` owns scripted preview, capture and report artifacts; `harness_montage.py` owns the observer layout and composition. `observer_product.py` owns the observer reference layer the preview attaches to the loaded native renderer. Task files under `tasks_*.py` own task geometry, controllers, success predicates and episode sampling.

The generic canonical contact-pair observer and the shared pure causal audio state machine own contact-derived Bench impact and activity decisions. The collector and preview own only adaptation, capture and presentation of those decisions; neither owns a separate impact detector.

## Sensors

Camera and tactile data use the normal sensor configuration and `read_sensed` path. Bench tactile hardware uses rigid Robotiq or ALOHA finger assets with the calibrated optical tactile renderer and native pair-force monitors; it does not substitute VBD soft-pad entries. The credit-card checkpoint therefore keeps the `scene`, `wrist`, `pad_left` and `pad_right` names and axis order it was trained with.

## Invariants

- A reset touches only the requested environments and does not rebuild the scene.
- A completed episode is drained once, even if later steps continue in the same batch.
- Franka state and action order matches the collected dataset: 22 state channels and 8 absolute joint-target channels.
- ALOHA state and action order matches the collected dataset: 40 state channels and 14 absolute joint-target channels.
- Observed camera names and order are stable for checkpoint validation.
- Tactile names are `pad_left` and `pad_right`; the live tensor includes the batch environment axis.
- Collector width remains one, but uses the same `BenchmarkEnv`, reset, sensor and advance path as multi-environment evaluation.
- The dataset resolution and the observer resolution are stated once in `BenchmarkRenderCfg`; no channel rewrites a built camera's width or height.
- The observer montage is not a dataset: its frames are rendered for a person and do not enter the observation group or HDF5.
- The observer channel uses the OVRTX backend and a RenderProduct on the existing native renderer; it is not a second rendering stack.
- Contact-derived impact and activity decisions have one authority shared by collection and preview; `force_n` and `speed_m_s` remain compatibility diagnostics rather than decision inputs.
- A canonical contact pair emits at most one impact while latched, rearms only after sustained pair-relative normal settling, and is not suppressed by a global cooldown.
- Stable contact can dissipate energy through rolling or spin even at zero slip. Motion alone supplies no friction energy.

## Rendering

Read [rendering.md](rendering.md) for capture order, video timing, montage layout and the separation between preview and dataset images.

## Audio Events

Read [audio_events.md](audio_events.md) for the canonical contact-pair observer, the shared causal state machine, impact and activity authority, compatibility diagnostics, optional event export, task-authored event scope and failure modes.

## Online preview audio

`audio_preview.py` publishes current contact-derived features for the single Bench preview microphone at the replay listener position.

```mermaid
flowchart LR
    Reset[Settled episode] --> Initial[Empty microphone history]
    Capture[Complete Newton substeps] --> Pending[One retained interval]
    Pending --> Bind[Trial point binding and pair work]
    Bind --> PBR[Trial pair sessions and tails]
    PBR --> Mel[Trial causal features and microphone read]
    Initial --> Mel
    Mel --> Archive{Recording enabled?}
    Archive -->|Yes| Append[Validate and append one archive frame]
    Archive -->|No| Publish
    Append --> Publish[Commit microphone, driver work and cursors]
    Publish --> Read[Current sensed patch]
    Append -->|Uncertain write| Stop[Abort recording]
    PBR -->|Retry| Pending
    Mel -->|Retry| Pending
    Append -->|Failed before writing| Pending
```

`benchmark_advance.py` coordinates control advances and contact sampling. A retry of the control advance resumes the retained interval before completing the episode update. Physics and observer sampling run once. The preview shares prepared assets and stages one interval at a time. Explicit A04 verification reads the staged microphone before publication and checks the published read during preview capture. When the optional automatic-contact runtime records substeps, its cumulative sequence also anchors replay. The preview reuses the drained interval on retry and leaves the runtime recording intact. A write that may have changed the archive ends the recording and requires recapture.

After settling, only a complete solver interval can advance the microphone. Missing recorder data, unresolved pairs and stale reads fail. Each pair and mechanism keeps a render session anchored at its first contact. The two-body renderer computes a finite unforced response to each interval. The preview retains up to half a second of that response and adds it to subsequent microphone samples, even in intervals without new excitation. This preview limit and the texture phase chosen per interval can produce differences from whole-episode replay.

### A04 replay

The [A04 solved contact drive](audio_events.md#a04-solved-contact-drive) uses solver-local motion for preview, collection and verified replay. The Bench archive retains the simulation-step observer independently of the rendered solver drive. Earlier recordings preserve their supplied event energies and pair-level playback. Spatial verification is unavailable without the local surface evidence. Fault rows remain in the archive and make the signed work report incomplete.

See the [A04 penetration diagnostic](penetration.md) for the opt-in blade contact check.

The pair accumulator can restart its counter on every drain. Bench checks the incoming counter and pair rows before binding new archives to the continuous solver clock. Verified solver rows retain their original sequence throughout capture and replay.

```mermaid
flowchart LR
    Model[Newton shapes and body ownership] --> Match[Verify authored floor and tine geometry]
    Match --> Ports[Body-local contact ports]
    Solver[Bound point and solver-input poses] --> Ports
    Ports --> Evidence[One spatula owner and one plate owner per world]
```

`audio_ports.py` resolves loaded contact locations for inspection separately from playback. Both tines share the spatula body across all load channels. A force or torque requires a port even when the signed work vanishes. Unloaded proximity rows stay in the binding. A missing pose or unsupported loaded collider prevents a port assignment. The circular stoneware floor requires a supported vector traction model and physical material and support data before these ports can drive a modal trial. The blade assembly also needs its attachment and grip boundary conditions.

A04 exports the online pressure directly after checking video coverage. Select `--verify-a04-preview` on a rendered preview to record solver evidence, verify each archived interval and require an independent replay before export. Each increment preserves the solver point table, including substeps without contact, alongside the measured pair rows, detected strikes, online pressure and the actual sensed microphone patch. The archive includes the resolved shape groups, listener, material and clock needed to interpret the recording.

```mermaid
flowchart LR
    Capture[Validated solver interval] --> Online[Incremental pair renderer]
    Capture -->|Verification requested| Archive[bench_audio.zip]
    Online --> Read[Online pressure and sensed features] -->|Verification requested| Archive
    Online -->|Production pressure| WAV
    Archive --> Restore[Check point counts, pair identities and clocks]
    Capture --> Bind[Bind immutable points to measured task pairs]
    Restore --> Bind
    Bind -.->|Optional| Report[Signed rigid work report]
    Restore --> Work[Reconstruct pair work] --> Replay
    Archive --> Motion[Pre-step motion and measured contacts]
    Motion --> Detector[Fresh observer with approach history]
    Detector --> Check[Compare detected strikes with online events] --> Replay
    Replay[Fresh incremental pair renderer]
    Read --> Compare[Compare each interval]
    Replay --> Compare
    Compare --> WAV[audio.wav]
    WAV --> Video[showcase.mp4]
    Montage[Silent montage] --> Video
```

Bench binds each measured task pair to solver points for one substep, including occupied intervals with zero texture power. The binding retains contributing shape pairs and timing. Acoustic ports and member poses require separate evidence. Capture and replay pass the selected level to [audio diagnostics](../../sensors/audio/README.md#rigid-work-diagnostics) independently of archive verification. Physical work required by the texture model remains part of synthesis.

The online preview requires valid body motion and centers of mass for the observer's approach history. An explicit zero contact count advances history without reading contact buffers. Missing counts or unreadable loaded contact evidence fail the interval. The observer samples once per physics advance, while solver points cover every internal substep.

`audio_replay.py` repeats the same interval boundaries, texture seeds, tail handling and causal feature history. `audio_strike_evidence.py` restores the observer inputs and reconstructs strikes across interval boundaries. Missing evidence, a frame count mismatch or a numerical disagreement fails export. Earlier archives without observer inputs require recapture. The comparison precedes playback gain, PCM conversion and AAC encoding. The shared preview exporter selects the fast AAC coder to keep sparse microphone tracks from stalling export.

## A03 canister sorting

The A03 sorting, motion and fill sources own the [physical fills and expert](aud03.md) within the Bench scene.

## A05 ukulele tuning

The A05 instrument, tuning, motion and sensing sources own [the passive tuner, expert and pitch evaluation](aud05.md). The optional [instrument graph](aud05.md#instrument-graph) supplies instrument connections to [physics](../../sensors/audio/pbr_engine/physics/README.md#time-domain-assemblies) and measured motion to [render](../../sensors/audio/pbr_engine/render/README.md#connected-assembly-execution). The strict microphone consumes completed blocks at the observation deadline. The recorder preserves the graph when supplied.

```mermaid
flowchart LR
    I[Instrument] --> P[Physics]
    M[Measured motion] --> R[Render]
    P --> R --> B[Bench recorder]
    B --> O[Observation and archive]
```

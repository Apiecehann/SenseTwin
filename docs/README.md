# SenseTwin Documentation

Welcome to the SenseTwin technical documentation:

1. **[Installation & Verification (`installation.md`)](installation.md)** — System prerequisites, `uv` environment provisioning, headless / raytraced GPU setup, and SHA-256 asset management.
2. **[Multisensory Physics & Calibration (`sensors_and_calibration.md`)](sensors_and_calibration.md)** — the reviewer-facing tour: 2D pinhole & fisheye optics, RealSense stereo depth & 3D point-cloud / voxel exports, calibrated GelSight Mini (`640×480`) and XenseWS (`400×700`) optical LUTs, real-time physics-driven contact audio, and how a run records the sensor block it resolved.
3. **[Multimodal Encoder & Representation Analysis (`encoder_analysis.md`)](encoder_analysis.md)** — Spatiotemporal feature probing, Cross-Encoder CKA / Mutual $k$-NN alignment, and AJIVE cumulative modality scaling across vision, 3D, tactile, and audio backbones.
4. **[System Architecture (`architecture.md`)](architecture.md)** - Ownership-based modules, dependency direction, and execution flow.
5. **[Usage, Python API & Dataset Schema (`usage_and_data.md`)](usage_and_data.md)** — the quick start: one `env` driven by `step()`, three `bench.py` / `collect.py` / `eval_scaling.py` recipes, the dataset at a glance, and the policy presets; flag precedence, the archive layout and the preset contract live in the module docs.
6. **[Adding Custom Tasks, Robots & Policies (`extending.md`)](extending.md)** — Registering custom manipulation tasks, robot profiles, and multimodal policy architectures.
7. **[Sim-to-Real Deployment (`../real_world/README.md`)](../real_world/README.md)** — Hardware driver protocols, `SenseTwinObservationAligner`, and 30 Hz closed-loop execution on Franka, Flexiv, and bimanual ALOHA 2.
8. **[Policy Models (`learning/policies/README.md`)](learning/policies/README.md)** - Local ACT, DP, DP3, ODE and VLA/WAM families, and the remotely served OpenPI Pi0.5 adapter.

## Native Acoustic Execution Architecture

The completed oneTBB refactor replaces the 13 legacy native exports with one synchronous C ABI, `sdt_pbr_run_jobs`, while preserving Python renderer signatures, output shapes, metadata and listener `ContextVar` behavior. Production `pbr_principled` and `pbr_sdt` each export exactly this entry point; instrumented and test-only entry points are separate from the production ABI. C++ is the sole native dispatcher. The engine-level preparation domain performs compile-only, ordered source preparation without importing another engine domain; render consumes those plans. Each render channel then serially materializes listener gains and other `ContextVar`/listener/`ComponentRadiationCache`-dependent inputs before submitting read-only job descriptors. Automatic pairwise rendering may run at most two isolated channel workers concurrently. oneTBB tasks execute native work only and never call Python. Recorded refactor acceptance is dated [2026-12-13](sensors/audio/pbr_engine/regression.md#onetbb-refactor-recorded-acceptance), and [uniform-push acceptance](sensors/audio/pbr_engine/regression.md#uniform-push-final-acceptance-2026-12-15) records the completed optimization.

```mermaid
flowchart LR
    PY["Python renderer<br/>stable public API + metadata"] --> COMPILE["preparation domain<br/>ordered compile-only source plans"]
    PY --> WORKER["per-channel materialization<br/>listener ContextVars · component gains · descriptors"]
    COMPILE --> WORKER
    WORKER --> ABI["sdt_pbr_run_jobs<br/>synchronous generic C ABI"]
    ABI --> DISP["C++ dispatcher<br/>fixed P = 8 native config"]
    DISP --> WAVE["K = 8 mode blocks<br/>B = min(8, remaining blocks, scratch admission)"]
    WAVE --> TBB["oneTBB tasks<br/>native work only"]
    TBB --> MERGE["ascending block-order merge<br/>double-precision partials"]
    MERGE --> COMMIT["all-or-nothing batch commit<br/>lowest failing descriptor index"]
    COMMIT --> OUT["stable audio · energy · summary · checkpoint outputs"]
    DISP --> SDT["pure-SDT batch<br/>one SdtSession · serial"]
    click PY href="sensors/audio/pbr_engine/render/README.md#native-execution-boundary"
    click COMPILE href="sensors/audio/pbr_engine/render/README.md#uniform-push-preparation-and-channel-execution"
    click WORKER href="sensors/audio/pbr_engine/render/README.md#automatic-channel-parallelism"
    click ABI href="sensors/audio/pbr_engine/README.md#native-execution-architecture"
    click DISP href="sensors/audio/pbr_engine/README.md#native-execution-architecture"
    click TBB href="sensors/audio/pbr_engine/regression.md#onetbb-refactor-recorded-acceptance"
```

The [engine architecture](sensors/audio/pbr_engine/README.md#native-execution-architecture) owns the native job and scheduling contract. The new render-to-preparation connection is one-directional: preparation supplies ordered compiled source plans and imports no engine domain; the [render boundary](sensors/audio/pbr_engine/render/README.md#uniform-push-preparation-and-channel-execution) owns per-channel materialization, channel isolation and output stability. [Refactor acceptance](sensors/audio/pbr_engine/regression.md#onetbb-refactor-recorded-acceptance) and [uniform-push acceptance](sensors/audio/pbr_engine/regression.md#uniform-push-final-acceptance-2026-12-15) record the passed gates. Existing goldens remain unchanged; numerical equivalence is double-precision mathematical agreement against analytic/reference tolerances and physical invariants, not bitwise equality.

## Shared Excitation, Telemetry and Device Boundaries

The optional `sim.audio` source stage and the legacy online sensor share the pure excitation, duration, energy and linear-spectrum functions in `sim.audio.excitation`; material profiles live in `sim.audio.materials`. The source stage publishes source telemetry, while the sensor owns sampling, ring history and Log-Mel conversion. The receiving sensor contract is in [sensors/audio](sensors/audio/README.md), and the producing source boundary is in [sim/audio](sim/audio/README.md).

Runtime owns concrete telemetry and scientific-artifact collaborators and injects their duck-typed protocols into lower-layer producers. Sensors accept those collaborators without importing runtime; diagnostic failures stay isolated from control, while incomplete scientific artifacts fail finalization. The receiving audio behavior is in [sensors/audio connections](sensors/audio/README.md#connections), and runtime's producer boundary is in [runtime telemetry](runtime/telemetry/README.md).

Native forced-ZOH dynamics and current-state readout are the production authority. The opt-in FP64 device friction path is an accelerator with representative-delay approximation for moving banks; the isolated FP32 radiation experiment has no production dispatch. The public renderer signatures are unchanged. The [render device boundary](sensors/audio/pbr_engine/render/README.md#opt-in-forced-device-friction-audio) owns execution and commit, and the [physics authority boundary](sensors/audio/pbr_engine/physics/README.md#execution-authority-and-approximation-boundaries) owns numerical acceptance.

```mermaid
flowchart LR
    SIMAUDIO["sim.audio<br/>shared excitation + source telemetry"] -->|"outgoing source frame"| SENSORS["sensors.audio<br/>sampling · ring · Log-Mel"]
    RUNTIME["runtime telemetry<br/>diagnostic + artifact collaborators"] -->|"injected protocols"| SENSORS
    RUNTIME -->|"injected protocols"| ENVS["envs<br/>audio wiring + capture"]
    NATIVE["native forced audio<br/>production authority"] --> PRESSURE["automatic pairwise pressure"]
    DEVICE["FP64 device accelerator<br/>representative-delay approximation"] --> PRESSURE
    FP32["isolated FP32 experiment"] -. "no production dispatch" .-> PRESSURE
    click SIMAUDIO href="sim/audio/README.md"
    click SENSORS href="sensors/audio/README.md"
    click RUNTIME href="runtime/telemetry/README.md"
    click ENVS href="envs/README.md"
    click NATIVE href="sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
    click DEVICE href="sensors/audio/pbr_engine/render/README.md#opt-in-forced-device-friction-audio"
    click FP32 href="sensors/audio/pbr_engine/physics/README.md#experimental-fp32-opt-in"
```

## Automatic-Contact Boundary

Simulation supplies control-step solved-contact snapshots and separately sampled control-step end poses. The audio runtime streams bounded CPU evidence into a versioned artifact or an injected chunk spool; offline application selects one world, maps contacts to acoustic members, external kinematic supports or ignored ground, and constructs sustained-contact evidence. The acoustic engine consumes that evidence through its existing observation, physics and bounded render-session boundaries. Detailed event and friction history belongs to ordered telemetry, not benchmark-held arrays.

```mermaid
flowchart LR
    SIM["Simulation<br/>latest contacts + poses"] --> RT["Audio runtime<br/>bounded capture + artifact/spool"]
    SUB["Simulation<br/>per-pair occupancy bits + pair_impact_runs"] --> RT
    RT --> AUDIO["Audio<br/>offline automatic-contact producer"]
    AUDIO --> CORE["Acoustic core<br/>contact · preload · coordinate contracts"]
    AUDIO -->|"pairwise continuous friction sources"| CORE
    AUDIO -->|"manifest world → group frame"| CORE
    CORE --> PHYS["Acoustic physics<br/>group geometry + bilateral vector traction"]
    PHYS --> RENDER["Acoustic render<br/>object/modal-group energy ledger"]
    RENDER --> MIC["Microphones<br/>pure pressure readout"]
    PHYS -->|"bilateral friction apertures + poses"| PREP["Prepared friction render<br/>component radiation cache boundary"]
    PREP -->|"cached static projections · retarded moving tracks"| RENDER
    LEGACY["Legacy/statistical sources<br/>unchanged pressure-budget path"] --> BUDGET["Independent source-domain budget"]
    AUDIO --> ENV["Environments<br/>observations + diagnostics"]
    RT --> TEL["runtime telemetry<br/>ordered event/friction/cache records"]
    click SIM href="sim/README.md"
    click RT href="runtime/README.md"
    click AUDIO href="sensors/audio/README.md"
    click CORE href="sensors/audio/pbr_engine/core/README.md"
    click PHYS href="sensors/audio/pbr_engine/physics/README.md"
    click RENDER href="sensors/audio/pbr_engine/render/README.md"
    click PREP href="sensors/audio/pbr_engine/render/README.md#component-radiation-cache"
    click ENV href="envs/README.md"
```

The [automatic contact model](sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns mapping, lifecycle, manual precedence, preload integrity, event-time poses and unsupported-scope rules. Its observation carries the artifact policy's rigid world-to-group frame: microphones, event positions and registered anchors remain world-space, while group objects, ports and apertures are group-space. The render entry creates a group-space event view once, and the listener boundary transforms microphone poses independently; source and anchor APIs then stay in group coordinates without a second transform. An absent frame is identity; the [core contract](sensors/audio/pbr_engine/core/README.md) owns the transform and the [contact-group contract](sensors/audio/pbr_engine/physics/contact_groups.md#coordinate-frames) owns its evaluation boundary. Sustained-contact groups require complete measured preload evidence; analytic statics and load redistribution are removed, while telemetry without sustained-contact evidence stays on the two-body path. Per-contact Coulomb diagnostics are independent of grounded equilibrium evaluation, and grounded groups mark residuals unevaluated rather than balanced.

Schema v5 requires exact per-shape-pair substep occupancy in every pair summary, a separate `pair_impact_runs` table for representative-first-positive and peak evidence, and per-member start/end linear and angular motion. Schema v4 remains readable with `member_motion=None`; v5 impact detection requires known motion evidence rather than inventing it. The offline producer is motion-first: a qualifying impact requires closing motion and measured pre/post member-motion change, while sustained pushing records `push_onset` only. Captures with pair evidence require complete v5 summaries and runs; captures without pair evidence use the raw-contact hold/preload path rather than a compatibility conversion. Pairwise friction emits one source per `(source_id, segment_id)`: a stable `source_id` follows the pair across recontacts, while `segment_id` identifies a producer segment. Each segment freezes a vector-traction group graph and measured preload, applies equal-and-opposite force to both acoustic members, and consumes measured traction with the graph's modal traction maps in that frozen assembly/group frame. Explicit member pose tracks update only radiation geometry as the bodies move; the force realization stays in the frozen graph frame. The approved automatic pairwise path assigns energy to independent radiating modal owners and evaluates microphones as pure readout. See [contact groups](sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model), the [render boundary](sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) and [render physics](sensors/audio/pbr_engine/render/physics.md#object-level-modal-energy-ledger).

## Bounded Audio Benchmark and State Boundary

The v5 benchmark composes lazy observation/contact readers, streaming contact application, ordered telemetry and a bounded render session. Each render session carries absolute sample position and fixed modal state across consecutive windows; pre-roll reconstructs retarded receiver history without retaining the clip. Encoded PCM16 output, per-window scalar metrics and scalar energy summaries stream to disk. Processing-array retention must be independent of clip length, and the 18 s versus 180 s check requires the warmed short-run peak RSS to exceed the long-run peak by no more than 256 MiB. Formal `--bounded-render-seconds` runs repeat both artifact readers through the same apply/render boundary; `--bounded-apply-seconds` remains apply-only and the two modes are mutually exclusive.

Observation artifact format v3 keeps event, droplet, group-frame and microphone-frame rows in ordered streams consumed by a forward-only cursor with fixed overlap retention. Writers require explicit stream and audio-block iterators and serialize only the fixed scene, never streaming history. Readers require streamed microphone frames and reject manifests that retain them. Legacy observation formats fail fast; benchmark acceptance never hides that failure by materializing old stream rows.

```mermaid
flowchart LR
    OBS["lazy observation reader"] --> APPLY["streaming apply<br/>bounded windows"]
    CONTACT["lazy v4/v5 contact reader"] --> APPLY
    APPLY --> TEL["ordered telemetry<br/>events · friction · motion · cache"]
    APPLY --> SESSION["render session<br/>absolute time + modal state"]
    SESSION --> PCM["ordered PCM16 writer<br/>atomic commit"]
    SESSION --> METRICS["fixed scalar/window metrics<br/>energy · activity · state checksum"]
    PCM --> BENCH["v5 benchmark<br/>hash binding + acceptance"]
    METRICS --> BENCH
    TEL --> BENCH
    BENCH -->|"accepted only"| WAV["published WAV + report"]
    click APPLY href="sensors/audio/README.md"
    click TEL href="runtime/telemetry/README.md"
    click SESSION href="sensors/audio/pbr_engine/render/README.md#streaming-render-session"
    click BENCH href="sensors/audio/pbr_engine/render/README.md#sonic-collide-setup-and-full-render-benchmark"
```

The benchmark binds observation, contact, policy, code, input, apply/render manifest and per-channel PCM identities. Its active-friction engineering gates are RMS `[-65, -55]` dBFS and peak `[-50, -38]` dBFS, with active friction spanning at least two windows and one contiguous run; these are not absolute-pressure calibration claims. Funding is explicitly `funded`, `unfunded` or `not-applicable`, so a zero allowance cannot pass vacuously. Impact acceptance consumes the bounded physical direct-source ledger: at least one owner must have direct radiation above the numerical noise floor relative to its `impact_cap_j`, and every owner's reserved-modal plus direct energy must fit its own cap. Direct radiation is the compiled physical model's output, not a fixed efficiency target; actual efficiency is diagnostic. Scalar modal radiation, reserved modal energy, direct radiation, event energy, cap and efficiency are reported without event history; zero-impact scenes are not applicable, while positive impacts without valid ledger evidence fail. General caches are limited to 64 entries and 64 MiB, pair plans to 16 entries and facet plans to 64 entries. Failed validation leaves an existing WAV untouched; accepted WAV and report publication use atomic replacement. Device use and CPU fallback counts remain visible in the report.

Production has no full-episode render entry. Bounded windows and the stateful session own rendering, with modal state and absolute time carried across boundaries. Automatic-contact friction transport likewise preserves stable pair/segment ownership and cumulative continuity across bounded chunks; transport splitting never creates a new contact or repeats its work. The [audio contracts](sensors/audio/README.md) own these receiving boundaries, and the [render boundary](sensors/audio/pbr_engine/render/README.md#streaming-render-session) owns window/state behavior.

## Object-Level Modal Energy Ledger

The approved automatic pairwise design owns vibration, radiated energy and physical loss per independent radiating `ModalBank` or compiled group. Multiple contacts on one group share that owner's ledger, and a shared bench has one ledger rather than one per contacting body. Bilateral contact records signed port work on each side; the pair transfers work without creating a shared pressure allowance. A group switch keeps the old bank decaying and starts the new bank at zero modal state, while cumulative radiated and loss energy remains attached to the stable physical member identity and is never reset by recontact.

```mermaid
flowchart LR
    CONTACT["signed bilateral port work"] --> OWNER["stable physical member identity"]
    OWNER --> OLD["old modal owner<br/>continues decay"]
    OWNER --> NEW["new modal owner<br/>zero initial modal state"]
    OLD --> VIB["vibration energy"]
    NEW --> VIB
    VIB --> RAD["radiated energy"]
    VIB --> LOSS["physical modal loss"]
    RAD --> META["modal_energy<br/>per object metadata"]
    LOSS --> META
    OWNER --> PRESSURE["modal radiation pressure"]
    PRESSURE --> MIC["microphone channels<br/>pure readout · no credit"]
    LEGACY["legacy/statistical pressure budget<br/>unchanged"] --> REF["budget-only reference"]
```

The [engine architecture](sensors/audio/pbr_engine/README.md#automatic-pairwise-and-legacy-accounting) owns the path split. The [physics contract](sensors/audio/pbr_engine/physics/README.md#modal-group-energy-ownership) owns radiation resistance and stable ownership; the [render contract](sensors/audio/pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) owns accumulation, metadata and microphone independence. Native exact zero-order-hold forced drive, signed port-work checkpoints and streaming object-energy summaries are implemented. The final full-suite and serial/TBB correctness results are recorded in [regression acceptance](sensors/audio/pbr_engine/regression.md#onetbb-refactor-recorded-acceptance); real external SDT and the physical 562 Hz measurement remain separate pending validations.

The [physics](sensors/audio/pbr_engine/physics/README.md) and [render](sensors/audio/pbr_engine/render/README.md) contracts specify the shared radiation and legacy accounting corrections: one free-field \(\rho_0\omega/(4\pi)\) gain, coherent far-field solid-angle radiation damping, exact loaded acceleration, coordinate/SI-unit modal inertia, and the unchanged independent one-metre source-domain pressure budget for legacy/statistical public group/assembly/timeline paths. [Regression](sensors/audio/pbr_engine/regression.md) separates current contracts, recorded verification and the remaining physical measurement; historical baseline records remain intact. The [GPU automatic-contact runtime acceptance](sensors/audio/pbr_engine/regression.md#gpu-automatic-contact-runtime-acceptance) now records a real RTX 5070 acquisition-to-render run. The real 562 Hz load-removal measurement remains pending.

## Component-Level Radiation Reuse

The approved bilateral-friction design gives each `PreparedFrictionRender` its own component radiation cache. A cached entry combines the immutable authored component identity, the exact frequency array and the exact local receiver coordinates; sources without component identity use aperture object identity. Entries hold strong references and read-only full coordinate Rayleigh projections, so assembled modes can still combine component coordinates coherently. The cache ends with its prepared render: there is no global or cross-render reuse.

With a static listener and fixed components, each distinct projection is computed once and reused for matching listener evaluations within that source plan's lifetime. A mixed group reuses its static components while moving components retain retarded `gain_track` evaluation. A moving microphone keeps per-sample evaluation because its local receiver geometry changes. Fixed-geometry reuse is confined to the source's active span, with zero gains outside it; the moving-microphone path retains full-clip gain evaluation for its decay tail. The native stride contract is unchanged, and the cache stores no forces, modal state, pressure or events. The [listener contract](sensors/audio/pbr_engine/physics/listener.md#component-radiation-cache) and [render contract](sensors/audio/pbr_engine/render/README.md#component-radiation-cache) own the detailed boundaries.

## Stage-3 Listener Architecture

The listener architecture is implemented and its native execution boundary is the generic job ABI. Existing `kind: audio` entries gain `bind`, `pos`, `rot` and `renderer` and may have multiple named instances. The runtime records true world poses, and offline PBR receives `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame` in `CausalSceneObservation`.

```mermaid
flowchart LR
    CFG["audio entries<br/>bind · pos · rot"] --> SPEC["MicrophoneSpec"]
    SIM["runtime world transforms"] --> POSE["MicrophonePose"]
    SPEC --> OBS["CausalSceneObservation<br/>+ MicrophoneFrame"]
    POSE --> OBS
    OBS --> RENDER["render_spatial_48k<br/>n_mics × n_samples"]
    STATIC["static microphones<br/>fixed gains · stride 0"] --> RENDER
    MOVING["moving microphones<br/>gain tracks · stride n"] --> RENDER
    RENDER --> AUDIO["direct listener pressure<br/>per-channel limiting"]
    REF["legacy/statistical 1m source-domain<br/>power budget + regression"] --> META["legacy budget metadata"]
    AUTO["automatic pairwise<br/>object/modal-group energy"] --> LEDGER["modal_energy per owner"]
    LEDGER --> MIC_ONLY["microphone pressure<br/>pure readout"]
```

Resolved modal surfaces recompute complex Rayleigh gains directly at each microphone pose with absolute propagation phase. Direct and compact sources use source strength and source-to-microphone geometry for \(1/r\) amplitude and \(r/c_0\) delay. Legacy/statistical paths retain an independent one-metre budget/regression reference, never a waveform intermediate. Automatic pairwise audio instead accounts for vibration, radiation and loss per modal owner; its microphones are pure readout with no listener credit or shared pressure-budget gate. Phase-free statistical sources retain the power-versus-coherence scheduler, use stable shared-event identity for coherent branches, and require anchors.

The [microphone contract](sensors/audio/pbr_engine/core/microphone.md) and [listener contract](sensors/audio/pbr_engine/physics/listener.md) own the detailed boundaries. The online Log-Mel algorithm is unchanged; the later reviewed modal-inertia correction upgrades the exact-float32 baseline to `golden_v10` with v9 preserved; the real desktop 562 Hz measurement remains pending by user decision; `RobotSourceSlot` remains silent. Microphones are omnidirectional, with no room reverb, occlusion or absorption.

## Same-run PBR collection connection

Audio renderer strategy is a property of `kind: audio`: `worldsonus` preserves the existing default and opt-in `--dub-audio` path, while `pbr` selects the physical renderer. Sonic Collide declares ordered world-frame `left` and `right` PBR entries; its acoustic observer derives microphone specifications and frames from those scene entries and resolved runtime poses. `AudioKind` remains the sole microphone registration mechanism.

```mermaid
flowchart LR
    ENVS["envs<br/>Sonic Collide audio entries + automatic-contact scene wiring"] -->|"ordered entries + resolved poses"| AUDIO["sensors.audio<br/>entry resolution + acoustic observation"]
    CLI["runtime collect<br/>--audio-renderer pbr"] -->|"preserve entries + enable capture"| ENVS
    CLI -->|"episode-0 lifecycle · save before reset · close"| CAP["same-run capture<br/>audio observation + automatic contacts"]
    AUDIO --> CAP
    CAP -->|"saved sidecar payload"| FINAL["runtime post-close finalization"]
    FINAL -->|"apply contacts + render request"| PBR["sensors.audio PBRPhysicalRenderer"]
    PBR -->|"listener pressure"| FINAL
    FINAL --> SIDE["audio/rendered.wav<br/>video_pbr.mp4"]
    AUDIO --> DATA["dataset / HDF5<br/>online Log-Mel unchanged"]
    click ENVS href="envs/README.md#audio-listener-boundary"
    click AUDIO href="sensors/audio/README.md#audio-renderer-strategies"
    click CLI href="runtime/cli.md#audio-renderer-selection"
    click CAP href="runtime/README.md#same-run-pbr-audio-collection"
    click FINAL href="runtime/README.md#same-run-pbr-audio-collection"
    click PBR href="sensors/audio/pbr_engine/render/README.md"
```

The receiving lifecycle belongs to [runtime](runtime/README.md#same-run-pbr-audio-collection): it saves `audio/audio_observation.npz` and `audio/automatic_contacts.npz` for episode 0 before reset, closes the environment, applies contacts and renders the WAV/MP4. The producing scene and payload contracts belong to [envs](envs/README.md#audio-listener-boundary) and [sensors/audio](sensors/audio/README.md#audio-renderer-strategies). Collection writes no RRD and does not use the recording-dependent replay API. Both consumers use the streaming apply/render boundary while retaining their distinct recording and same-run lifecycles. PBR is a sidecar/render product, not a replacement for dataset Log-Mel.

## Module Documents

- [Configuration](config/README.md)
- [Simulation](sim/README.md)
- [Content](content/README.md)
- [Environments](envs/README.md)
- Robots — profiles, USD assembly, kinematics and motion-planning adapters; registration is covered in [extending.md](extending.md).
- [Runtime](runtime/README.md) · [Telemetry](runtime/telemetry/README.md)
- [Recording](learning/recording/README.md)
- [Visualization](learning/visualization/README.md) — lazy observation reading, shared duration-bounded PBR finalization and replay reports.
- [Policies](learning/policies/README.md)
- [Runs](runs/README.md)
- [Math](math/README.md)
- [Sensors](sensors/README.md)
  - [Vision](sensors/vision/README.md) · [Geometry](sensors/geometry/README.md) · [Tactile](sensors/tactile/README.md) · [Audio](sensors/audio/README.md)
  - [Acoustic Engine](sensors/audio/pbr_engine/README.md)
    - [Core](sensors/audio/pbr_engine/core/README.md) · [Microphone observation](sensors/audio/pbr_engine/core/microphone.md) · [Material](sensors/audio/pbr_engine/material/README.md) · [Evidence](sensors/audio/pbr_engine/evidence/README.md)
    - [Physics](sensors/audio/pbr_engine/physics/README.md) · [Listener evaluation](sensors/audio/pbr_engine/physics/listener.md) · [Extraction](sensors/audio/pbr_engine/extraction/README.md) · [Render](sensors/audio/pbr_engine/render/README.md)

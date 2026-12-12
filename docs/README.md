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

## Automatic-Contact Boundary

Simulation supplies control-step solved-contact snapshots and separately sampled control-step end poses. The audio runtime retains the CPU evidence in a versioned artifact; offline application selects one world, maps contacts to acoustic members, external kinematic supports or ignored ground, and constructs sustained-contact evidence. The acoustic engine consumes that evidence through its existing observation, physics and render boundaries.

```mermaid
flowchart LR
    SIM["Simulation<br/>latest contacts + poses"] --> RT["Audio runtime<br/>capture history + artifact"]
    SUB["Simulation<br/>per-pair substep summaries"] --> RT
    RT --> AUDIO["Audio<br/>offline automatic-contact producer"]
    AUDIO --> CORE["Acoustic core<br/>contact · preload · coordinate contracts"]
    AUDIO -->|"pairwise continuous friction sources"| CORE
    AUDIO -->|"manifest world → group frame"| CORE
    CORE --> PHYS["Acoustic physics<br/>group geometry + bilateral vector traction"]
    PHYS --> RENDER["Acoustic render<br/>pose-aware radiation · shared budget · finite · clip"]
    AUDIO --> ENV["Environments<br/>observations + diagnostics"]
```

The [automatic contact model](sensors/audio/pbr_engine/physics/contact_groups.md#automatic-production-contact-model-approved-planned) owns mapping, lifecycle, manual precedence, preload integrity, event-time poses and unsupported-scope rules. Its observation carries the artifact policy's rigid world-to-group frame: microphones, event positions and registered anchors remain world-space, while group objects, ports and apertures are group-space. The render entry creates a group-space event view once, and the listener boundary transforms microphone poses independently; source and anchor APIs then stay in group coordinates without a second transform. An absent frame is identity; the [core contract](sensors/audio/pbr_engine/core/README.md) owns the transform and the [contact-group contract](sensors/audio/pbr_engine/physics/contact_groups.md#coordinate-frames) owns its evaluation boundary. Sustained-contact groups require complete measured preload evidence; analytic statics and load redistribution are removed, while telemetry without sustained-contact evidence stays on the two-body path. Per-contact Coulomb diagnostics are independent of grounded equilibrium evaluation, and grounded groups mark residuals unevaluated rather than balanced.

Schema v2 adds optional device-accumulated pair summaries for each canonical pair and control step. The offline automatic-contact producer classifies impacts and contact lifecycle, joins the measured pair to acoustic ports and materials, and suppresses jitter only when attribution to one sustained pair is unique. Artifacts without pair summaries, including schema v1, retain the legacy hold/preload path. Pairwise friction emits one source per `(source_id, segment_id)`: a stable `source_id` follows the pair across recontacts, while `segment_id` identifies a producer segment. Each segment freezes a vector-traction group graph and measured preload, applies equal-and-opposite force to both acoustic members, rotates measured traction into that graph's first-pose frame, and uses explicit member pose tracks to update radiation as the bodies move. Continuous friction work and discrete impact energy are each counted once in the shared final pressure budget. See [contact groups](sensors/audio/pbr_engine/physics/contact_groups.md#pairwise-continuous-friction) and [render physics](sensors/audio/pbr_engine/render/physics.md#continuous-bilateral-friction).

The [physics](sensors/audio/pbr_engine/physics/README.md) and [render](sensors/audio/pbr_engine/render/README.md) contracts now specify the approved corrections: one free-field \(\rho_0\omega/(4\pi)\) gain, coherent far-field solid-angle radiation damping, exact loaded acceleration, coordinate/SI-unit modal inertia, an independent one-metre source-domain budget reference, and one full-space pressure-budget finalizer for every public group/assembly/timeline path. [Regression](sensors/audio/pbr_engine/regression.md) separates current contracts from pending code corrections and baseline work; the correction documentation does not itself claim new test results or a new golden version. The [GPU automatic-contact runtime acceptance](sensors/audio/pbr_engine/regression.md#gpu-automatic-contact-runtime-acceptance) now records a real RTX 5070 acquisition-to-render run. The real 562 Hz load-removal measurement remains pending.

## Approved Stage-3 Listener Architecture

WP0 documents the approved listener design without changing code or tests and without claiming implementation acceptance. Existing `kind: audio` entries gain `bind`, `pos` and `rot` and may have multiple named instances. The runtime records true world poses, and offline PBR receives `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame` in `CausalSceneObservation`.

```mermaid
flowchart LR
    CFG["audio entries<br/>bind · pos · rot"] --> SPEC["MicrophoneSpec"]
    SIM["runtime world transforms"] --> POSE["MicrophonePose"]
    SPEC --> OBS["CausalSceneObservation<br/>+ MicrophoneFrame"]
    POSE --> OBS
    OBS --> RENDER["render_spatial_48k<br/>n_mics × n_samples"]
    STATIC["static microphones<br/>scalar fast path · old ABI"] --> RENDER
    MOVING["moving microphones<br/>new native listener export"] --> RENDER
    RENDER --> AUDIO["direct listener pressure<br/>per-channel limiting"]
    REF["independent 1m source-domain<br/>power budget + regression"] --> META["budget metadata"]
```

Resolved modal surfaces recompute complex Rayleigh gains directly at each microphone pose with absolute propagation phase. Direct and compact sources use source strength and source-to-microphone geometry for \(1/r\) amplitude and \(r/c_0\) delay. The one-metre reference is an independent budget/regression quantity, never a waveform intermediate; spatial rendering performs one extra reference render for top-level source-domain metadata while each channel reports its own listener energy and geometry-corrected credit. Phase-free statistical sources retain the power-versus-coherence scheduler, use stable shared-event identity for coherent branches, and require anchors.

The [microphone contract](sensors/audio/pbr_engine/core/microphone.md) and [listener contract](sensors/audio/pbr_engine/physics/listener.md) own the detailed boundaries. The online Log-Mel algorithm is unchanged; the later reviewed modal-inertia correction upgrades the exact-float32 baseline to `golden_v10` with v9 preserved; the real desktop 562 Hz measurement remains pending by user decision; `RobotSourceSlot` remains silent. Microphones are omnidirectional, with no room reverb, occlusion or absorption.

## Module Documents

- [Configuration](config/README.md)
- [Simulation](sim/README.md)
- [Content](content/README.md)
- [Environments](envs/README.md)
- Robots — profiles, USD assembly, kinematics and motion-planning adapters; registration is covered in [extending.md](extending.md).
- [Runtime](runtime/README.md)
- [Recording](learning/recording/README.md)
- [Policies](learning/policies/README.md)
- [Runs](runs/README.md)
- [Math](math/README.md)
- [Sensors](sensors/README.md)
  - [Vision](sensors/vision/README.md) · [Geometry](sensors/geometry/README.md) · [Tactile](sensors/tactile/README.md) · [Audio](sensors/audio/README.md)
  - [Acoustic Engine](sensors/audio/pbr_engine/README.md)
    - [Core](sensors/audio/pbr_engine/core/README.md) · [Microphone observation](sensors/audio/pbr_engine/core/microphone.md) · [Material](sensors/audio/pbr_engine/material/README.md) · [Evidence](sensors/audio/pbr_engine/evidence/README.md)
    - [Physics](sensors/audio/pbr_engine/physics/README.md) · [Listener evaluation](sensors/audio/pbr_engine/physics/listener.md) · [Extraction](sensors/audio/pbr_engine/extraction/README.md) · [Render](sensors/audio/pbr_engine/render/README.md)

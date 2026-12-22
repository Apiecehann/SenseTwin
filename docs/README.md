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

## Evaluation wave reset

```mermaid
flowchart LR
  E[Evaluation] -->|Trial assignments| R[Runtime]
  R -->|Ordered worlds and trial seeds| B[Sim2Real Bench]
  R -->|Individual resets| O[Other environments]
  click R "./runtime/"
  click B "./envs/sim2real_bench/"
```

## Bench Preview Rendering

```mermaid
flowchart LR
  B["Sim2Real Bench"] -->|Observer products and sampling request| S["Simulation · OVRTX scheduler"]
  B -->|Sensor read| V["Vision"]
  V -->|Native camera batch| S
  S -->|RGB-D| V
  V -->|Sensed views| B
  S -->|Copied observer frames| B
  click B "./envs/sim2real_bench/"
  click V "./sensors/vision/"
  click S "./sim/"
```

[Bench](envs/sim2real_bench/) chooses the presentation views and writes the videos. [Simulation](sim/) coordinates their rendering with the existing [Vision](sensors/vision/) camera batch.

## Module Documents

- [Configuration](config/README.md)
- [Simulation](sim/README.md)
- [Content](content/README.md)
- [Environments](envs/README.md)
  - [Sim2Real Bench](envs/sim2real_bench/README.md)
- Robots — profiles, USD assembly, kinematics and motion-planning adapters; registration is covered in [extending.md](extending.md).
- [Runtime](runtime/README.md)
- [Recording](learning/recording/README.md)
- [Policies](learning/policies/README.md)
- [Runs](runs/README.md)
- [Math](math/README.md)
- [Sensors](sensors/README.md)
  - [Vision](sensors/vision/README.md) · [Geometry](sensors/geometry/README.md) · [Tactile](sensors/tactile/README.md) · [Audio](sensors/audio/README.md)
  - [Acoustic Engine](sensors/audio/pbr_engine/README.md)
    - [Core](sensors/audio/pbr_engine/core/README.md) · [Material](sensors/audio/pbr_engine/material/README.md) · [Evidence](sensors/audio/pbr_engine/evidence/README.md)
    - [Physics](sensors/audio/pbr_engine/physics/README.md) · [Extraction](sensors/audio/pbr_engine/extraction/README.md) · [Render](sensors/audio/pbr_engine/render/README.md)

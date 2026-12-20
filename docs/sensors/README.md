# Sensors

One-sentence responsibility: turn a task's `sensors:` entries into per-step readings — camera RGB-D, fused 3D geometry, tactile frames and contact audio — and publish them as values, leaving the choice of who records them to `envs`.

`robots` is what a task commands; this module is what it can observe about the robot beyond its own joint state. An entry names a **kind**, the kind declares the fields an entry of it may state and turns one into a scene entity, and a **tier** beside the registry produces the reading that entity publishes. The registry and the tiers are different things: four kinds are registered, three kind-bearing tiers plus the derived-geometry layer serve them, and the tactile tier owns two kinds (`tactile` for a pad, `contact` for jaw forces).

```mermaid
flowchart TB
  SHEET["task config — `sensors:` entries"] --> REG["kinds — registry, declared fields, entity build"]
  STUDY["sensor concern file — roles"] --> ROLE["views — observe / record, panel order"]
  REG --> CAM["vision — kind: camera"]
  REG --> PAD["tactile — kind: tactile, kind: contact"]
  REG --> AUD["audio — kind: audio<br/>bind · pos · rot · renderer · multiple instances"]
  AUD --> WAVE["causal Log-Mel patch + contact/listener telemetry"]
  AUD --> STRAT["offline strategy<br/>worldsonus default · pbr"]
  STRAT --> RENDER["offline render products"]
  SIM["runtime bound-frame transforms"] --> MPOSE["true world microphone poses"]
  MPOSE --> WAVE
  CAM --> RGBD["RGB-D frame, pose, acquisition time"]
  RGBD --> GEO["geometry — unproject, fuse, voxels, FPS"]
  PAD --> TAC["TactileFrame + simulation-only diagnostics"]
  RGBD --> OBS["observations and recorded views"]
  GEO --> OBS
  TAC --> OBS
  WAVE --> OBS
  OBS --> ENVS["envs — observation contract, recording rows"]
```

## Source ownership

| Concern | Files |
|---|---|
| The registry, an entry's identity, the roles it offers | `kinds.py` |
| The role file a study writes | `views.py` |
| The resolved block a run stores and restores | `config_snapshot.py` |
| Measured device presets shipped as data (mounts, pads, audio policy) | `presets/` |
| The four reading paths | `vision/`, `geometry/`, `tactile/`, `audio/` |

## Contracts

**A sensor is a statement, not an inheritance.** An entry names a kind, a name and the fields its kind declares; a field belonging to another kind is refused by name. Nothing in the tier is a calibration a task inherits — the two camera mounts, both tactile pads and the audio policy are measured data in a shipped preset, a sheet or `assets/` — so resizing a pad or moving a camera is an edit to a statement rather than to code. The approved stage-3 audio extension keeps `kind: audio` and adds `bind`, `pos`, `rot` and `renderer`; multiple named instances represent multiple microphones, and `worldsonus` / `pbr` select offline strategies rather than sensor kinds.

**The audio tier publishes listener telemetry as well as the online patch.** The runtime records true world microphone poses. Offline PBR receives `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame` through `CausalSceneObservation` and returns `(n_mics, n_samples)` from `render_spatial_48k`. Sonic Collide declares ordered world-frame `left` and `right` audio entries with the PBR strategy; its acoustic observer derives microphone specifications and frames from those scene entries and resolved runtime poses. The [audio tier](audio/README.md#audio-renderer-strategies) owns entry resolution and recording; [core](audio/pbr_engine/core/microphone.md) owns the observation contract and [render](audio/pbr_engine/render/README.md) owns direct listener evaluation. The online Log-Mel algorithm is unchanged, and PBR sidecars do not become dataset audio.

**A kind answers three questions.** What an entry of it becomes in a scene, which field of the scene carries it, and what a per-step read of it is when a recording stores a view of it. A kind added later answers those three itself instead of being branched on in the runner — including kinds a study cannot decline, which declare no roles and are therefore always built (`kind: contact` is one, because the controller reads its forces).

**A study decides roles; the task decides sensors.** The task config says which sensors exist on the robot and in the scene. A separate sensor concern file says what a particular run does with each of them — observe, record, or neither — and the order of those entries is the panel order of a recording and the axis order of the observation group.

**The module publishes readings and does not know who records them.** Nothing here imports a recorder, a run or a policy; `envs` turns a reading into an observation and a recorded row.

**A run stores the block it resolved.** Collection snapshots the effective sensor block after task defaults, CLI overrides, renderer selection, entry construction and role resolution, and stores it in the dataset manifest under `source.sensor_config`. The snapshot carries entries and block-level recording settings only — never rendered samples — and omits empty optional settings so the typed builder restores their declared defaults. Keeping this provenance means a checkpoint carries the camera resolution, mounts, pads, audio policy and roles it was trained under, without changing the HDF5, Zarr, LeRobot, `Episode` or `Row` schema. Evaluation restores the block before building the environment; the policy loader then compares the checkpoint's recorded `spec_hash` with the rebuilt environment's, so a block that describes a different observation contract is caught rather than silently applied. The snapshot itself carries no hash.

## Connections

**Incoming.** `envs` states the entries, the roles and the update period; `sim` provides the stage, model and backend lifecycle a reading is produced on.

**Outgoing.** The module depends on typed settings from `config`, numerical primitives from `math`, path resolution from `paths` and the asset cache, and publishes readings to `envs`, which is the only consumer of per-step readings. For same-run PBR collection it also publishes the saved acoustic observation/contact payload and offline listener pressure to [runtime finalization](../runtime/README.md#same-run-pbr-audio-collection); that receiving boundary owns artifact saving, environment close and render ordering.

The acoustic engine inside `audio/pbr_engine` is organized into six domains whose import graph is enforced by test. Its own README is the authority for those boundaries; this page is only the tier's contract with the rest of the framework.

## Documents

- [Vision tier](vision/README.md) — mounts, lenses, renderers, RGB-D products.
- [Geometry tier](geometry/README.md) — depth to point cloud, voxels, FPS, exports.
- [Tactile tier](tactile/README.md) — pads, gel, optical render, `TactileFrame`, contact forces.
- [Audio tier](audio/README.md) — causal Log-Mel, placed microphones and offline `48 kHz` listener pressure.
- [Acoustic engine](audio/pbr_engine/README.md) — the physical synthesis behind the audio tier.
  - [Microphone observation](audio/pbr_engine/core/microphone.md) · [Listener evaluation](audio/pbr_engine/physics/listener.md)

## Extending

A new kind is a `SensorKind` subclass implemented beside its subject, its instance added to the registry tuple, and its fields, roles and frame read stated on the class. That is the whole extension path: the runner, the binder and the recorder resolve a kind through the registry rather than through a name test.

A new measured device is data — a mount, a pad grid, a calibration LUT, a network file — plus an entry that points at it. A new *model* of a device is a tier change, and belongs in that tier's own document.

## Failure modes

A kind no registry entry carries is refused with the list of kinds that do exist, so a misspelt kind is a message rather than a sensor a scene quietly does not have. A field or a role a kind does not offer is refused by name. A restored snapshot is applied before the environment is built, and the policy loader then refuses a checkpoint whose recorded `spec_hash` disagrees with the rebuilt environment, because a recovered sensor block that describes another observation contract is worse than a missing one.

## Target microphone configuration

Today the [microphone contract](audio/pbr_engine/core/microphone.md) describes named instances and their poses. The approved upgrade adds a shared microphone model library owned by sensors. Both collection paths resolve models here.

```mermaid
flowchart LR
    M[Named microphone model] --> R[Resolve each declared instance]
    I[Placement and instance overrides] --> R
    R -->|ordered effective configuration| A[Audio tier]
```

A model supplies the common response and acquisition settings. Instance overrides take precedence for that microphone alone. Preserve identity, binding, order and the effective settings for replay. Reject unknown models and incompatible overrides before capture. A named empirical reference model makes uncalibrated behavior explicit and carries no claim of measured hardware accuracy. The outgoing configuration feeds [audio measurement](audio/README.md#target-measurement-and-observation).

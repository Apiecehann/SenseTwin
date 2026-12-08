# Causal extraction

One-sentence responsibility: turn authored telemetry, scene evidence and material hints into a prefix-causal observation, including granular event scheduling.

```mermaid
flowchart TD
    CTX[context] --> SETUP[setup]
    SETUP --> JOIN[scene_join]
    JOIN --> PIPE[pipeline]
    PIPE --> A[branches a–g]
    PIPE --> GRAN[granular/ solver]
    A --> OBS[observation]
    GRAN --> OBS
    DSP[dsp · meters · debounce] --> A
    PATHS[evidence_paths · evidence_index] --> A
```

## Source ownership

| File group | Owns |
|---|---|
| `pipeline.py`, `extract.py`, `context.py` | The staged extraction coordinator, scene context and public entry point. |
| `setup.py`, `scene_join.py`, `setup_driver.py` | Observation factories, the document/geometry join and driver clock alignment. |
| `branches/` | Mechanism branches a–g: rigid, events, joints, wood spin, granular, deformation and fluid. |
| `granular/` | Scene fields, contact setup, pose tracking, pour/metered-strike scheduling. |
| `dsp.py`, `debounce.py`, `contact_meter.py`, `channels.py`, `kinematics.py` | Causal resampling, debounce, contact-work metering, channel layout and joint kinematics. |
| `evidence_paths.py`, `evidence_index.py`, `materials.py`, `regex.py` | Evidence lookup, cache indices, contact-material merge and extraction-side regexes. |

## Contracts

- The output is one `CausalSceneObservation`; each branch raises `StageFinished` with its result instead of threading a sentinel.
- Every channel is prefix-causal: sample `k` uses only information available up to `k`.
- Extraction depends on evidence, material and core; it does not import physics or render.

## Incoming and outgoing connections

Incoming: the public `layer1_extractor` facade and WorldSonus scripts. Outgoing: core, material, evidence.

## Documents

- [Engine architecture](../README.md)
- [Extraction physics](physics.md)
- [Core observation contract](../core/README.md)

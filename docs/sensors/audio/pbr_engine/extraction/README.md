# Causal extraction

One-sentence responsibility: turn authored telemetry, scene evidence and material hints into a prefix-causal observation, including granular event scheduling.

```mermaid
flowchart TD
    CTX[context] --> SETUP[setup]
    SETUP --> JOIN[scene_join]
    JOIN --> PIPE[pipeline]
    PIPE --> BRANCH[branches: one package per mechanism]
    PIPE --> GRAN[granular/ solver]
    BRANCH --> OBS[observation]
    GRAN --> OBS
    STRIKE[physics/strike event completion] --> OBS
    DSP[dsp · meters · debounce] --> BRANCH
    PATHS[evidence discovery · convention · io · sha · index] --> BRANCH
```

## Source ownership

| File group | Owns |
|---|---|
| `pipeline.py`, `extract.py`, `context.py` | The staged extraction coordinator, scene context and public entry point. |
| `setup.py`, `scene_join.py`, `setup_driver.py` | Observation factories, the document/geometry join and driver clock alignment. |
| `branches/` | One mechanism per package, except `wood_spin.py`, the planar rotational case. `contact/` reads rich npz kinematics and closes rolling, slide and the rigid tail; `impact/` gates the branch, parses event packets and compiles the plan; `joint/` covers archive, mechanisms, families and latch; `granular_arrival/` covers scene, budget, arrivals and water; `deformation/` covers setup, fracture, soft families, finish and motion; `fluid/` covers channels, trace, gate, body, vessel, pour, shake and lift. |
| `granular/` | Scene fields, contact setup, pose tracking, pour/metered-strike scheduling. |
| `dsp.py`, `debounce.py`, `contact_meter.py`, `channels.py`, `kinematics.py` | Causal resampling, debounce, contact-work metering, channel layout and joint kinematics. |
| `evidence_paths.py`, `evidence_convention.py` | Evidence folder discovery and the file-name convention that assigns each authored file its role. |
| `evidence_io.py`, `evidence_sha.py`, `evidence_index.py` | Tolerant document loading, the SHA-addressed corpus indices and the lookups that resolve a document. |
| `materials.py`, `regex.py` | Contact-material merge and extraction-side regexes. |

## Contracts

- The output is one `CausalSceneObservation`; each branch raises `StageFinished` with its result instead of threading a sentinel.
- Every channel is prefix-causal: sample `k` uses only information available up to `k`.
- Extraction depends on evidence, material, core and the event-kinematics helper in physics; it never compiles a plan or imports render.
- An evidence document is identified by declared identity (SHA or path), never by task or variant naming. Loading is tolerant: an unreadable or malformed document counts as absent, and each corpus is indexed once per directory.
- A file earns its role from the naming convention, never from being the first near match: the exact variant slot beats a sibling variant that merely shares a prefix.

## Incoming and outgoing connections

Incoming: `extract_scene_observation` from `sensetwin.sensors.audio` and the WorldSonus scripts. Outgoing: core, material, evidence.

## Documents

- [Engine architecture](../README.md)
- [Extraction physics](physics.md)
- [Core observation contract](../core/README.md)

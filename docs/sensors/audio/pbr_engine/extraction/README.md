# Causal extraction

One-sentence responsibility: turn authored telemetry, scene evidence and material hints into a prefix-causal observation, including granular event scheduling.

## Graph input target

For the approved full-spectrum path, receive live trial segments or committed replay segments with their original physical times. Reconstruct smooth motion from poses and velocities. Preserve collision events, interval impulses and material pairing across subdivision. Endpoints alone cannot determine impact history. Report insufficient coverage to the coordinator for possible online refinement. Offline gaps fail with the missing evidence identified. Carry measured and estimated provenance into the [render trial](../render/README.md#graph-session-target) without selecting a frequency band.

```mermaid
flowchart LR
    S[Solved substeps] --> T[Validate chronology and surface binding]
    B[Prescribed boundaries] --> T
    T --> C[Core drive records]
    C --> R[Render session]
```

Use [audio](../../README.md#graph-observation-target) evidence through the current deadline only. Preserve actual contact positions, signed motion of both surfaces, simultaneous impact and friction evidence, identities and measurement gaps. Distinguish solved loads from prescribed motion so one interaction cannot drive the graph twice. Reject missing required evidence before submitting [timed inputs](../render/README.md#graph-session-target). Leave event isolation, onset memory and texture evolution to the graph. Synthesized pressure is a readout and cannot supply a force.

Under the [native execution contract](../README.md#native-migration-contract), Python retains evidence lookup and event scheduling. Native computation owns kinematics, causal filtering, contact metering, resampling and excitation budgets. Preserve the time order and funding of measured events.

## Recorded contact evidence

When recorded impacts are supplied, retain their time, location and energy through extraction. Preserve simultaneous measured friction and its mechanism coverage in the [core observation](../core/README.md#mechanism-evidence). Keep motion-based authored effects separate from measured contact evidence.

```mermaid
flowchart LR
    D[Recorded events] --> O[Observation]
    F[Measured friction] --> O
```

## Extraction ownership

```mermaid
flowchart TD
    CTX[context] --> SETUP[setup]
    SETUP --> JOIN[scene_join]
    JOIN --> PIPE[pipeline]
    PIPE --> BRANCH[branches: one package per mechanism]
    PIPE --> GRAN["granular/ common solver entry<br/>authored friction resolution"]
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
| `granular/` | The common `solver_contacts` entry, authored contact-friction resolution, scene fields, contact setup, pose tracking and pour/metered-strike scheduling. |
| `dsp.py`, `debounce.py`, `contact_meter.py`, `channels.py`, `kinematics.py` | Causal resampling, debounce, contact-work metering, channel layout and joint kinematics. |
| `evidence_paths.py`, `evidence_convention.py` | Evidence folder discovery and the file-name convention that assigns each authored file its role. |
| `evidence_io.py`, `evidence_sha.py`, `evidence_index.py` | Tolerant document loading, the SHA-addressed corpus indices and the lookups that resolve a document. |
| `materials.py`, `regex.py` | Authored contact-material document merging and extraction-side regexes; automatic pair-summary material joining belongs to the automatic-contact producer. |
| `branches/friction/` | Compatibility exports for core-owned friction resampling and validation only. |

## Contracts

- The output is one `CausalSceneObservation`; each branch raises `StageFinished` with its result instead of threading a sentinel.
- Every channel is prefix-causal: sample `k` uses only information available up to `k`.
- Extraction depends on evidence, material, core and the event-kinematics helper in physics; it never compiles a plan or imports render.
- The granular solver's common `solver_contacts` entry validates explicit contact friction or resolves it from authored contact-material SI priors before scene, contact or scheduling stages. It preserves an explicit coefficient and its provenance, including authored zero friction; invalid values, missing authored materials or unresolvable material priors fail at that boundary. Material-derived friction uses the geometric mean of the two dynamic coefficients and records material provenance, so every later solver stage consumes one resolved contact value without repeating fallback logic.
- An evidence document is identified by declared identity (SHA or path), never by task or variant naming. Loading is tolerant: an unreadable or malformed document counts as absent, and each corpus is indexed at most once per directory until stale rescan, explicit clearing or LRU eviction. SHA index caches retain at most eight canonical roots/directories per corpus; adapter instances retain at most four resource-root pairs. These process-local LRU bounds affect preparation cost, never lookup precedence or extraction output. Explicit clearing is idempotent and closes cached adapters that provide `close`, including adapters evicted by the bound.

```mermaid
flowchart LR
    ROOT[canonical root or evidence directory] --> KEY[root key]
    KEY --> LRU[SHA index LRU<br/>8 roots per corpus]
    LRU -->|hit| LOOKUP[unchanged SHA lookup]
    LRU -->|miss| INDEX[tolerant corpus scan]
    INDEX --> LRU
    RES[canonical + contacts roots] --> ADAPTERS[adapter LRU<br/>4 resource pairs]
    ADAPTERS -->|hit| COMPILE[unchanged channel compile]
    ADAPTERS -->|miss or eviction| OPEN[adapter creation]
    OPEN --> COMPILE
    EVICT[eviction or explicit clear] --> CLOSE[adapter close when available]
    CLOSE --> ADAPTERS
```
- A file earns its role from the naming convention, never from being the first near match: the exact variant slot beats a sibling variant that merely shares a prefix.

## Continuous friction extraction

The friction package only re-exports core's prefix-causal zero-order-hold resampling and immutable track-validation API. It does not classify contact lifecycle, convert pair summaries into sources, join materials, or invent missing position evidence; those automatic-production responsibilities belong to the offline automatic-contact producer. When measured ScrapeMaterials strips are absent, SI material priors provide the tangential stiffness and damping inputs, while measured force, load, slip and power tracks drive the rendered realization. Observations without pair sources keep the legacy scalar slide path.

## Incoming and outgoing connections

Incoming: `extract_scene_observation` from `sensetwin.sensors.audio` and the WorldSonus scripts. Outgoing: core, material, evidence.

## Documents

- [Engine architecture](../README.md)
- [Extraction physics](physics.md)
- [Core observation contract](../core/README.md)

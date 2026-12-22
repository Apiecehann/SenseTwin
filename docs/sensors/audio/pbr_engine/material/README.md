# Material data

One-sentence responsibility: provide SI material priors, perceptual knobs, authored presets and the measured-strip library.

Under the [candidate execution contract](../README.md#native-migration-contract), Python retains authored catalogs and preset selection. Native computation owns SI projection, measured-strip smoothing and derived calibration values. Supply physical properties to the [element compiler](../physics/README.md#candidate-element-contract).

```mermaid
flowchart LR
    KNOBS[si/knobs] --> KNOBTYPES[si/knob_types]
    KNOBS --> KNOB_PROJ[si/knob_projection]
    KNOB_PROJ --> PRIOR_KNOBS[si/prior_knobs]
    KNOBTYPES --> PRIOR_KNOBS
    KNOBTYPES --> PRIOR[si/prior]
    PRIOR_KNOBS --> PRIOR
    KNOBS --> PRIOR
    KNOBTYPES --> CATALOG[si/catalog]
    PRIOR --> CATALOG
    PRESET[preset/material_preset] --> PCAT[preset/catalog]
    PCAT --> LIB[preset/library]
```

## Source ownership

| Package | Owns |
|---|---|
| `si/` | The authoritative dimensionless-to-SI material prior: elastic moduli, density, Poisson ratio, loss, porosity, roughness, friction, fracture, viscosity and grain radius. Knob projection lives here. |
| `preset/` | Authored `PBRMaterialPreset` records and `PBRAcousticLibrary`, which caches measured scrape-strip samples used by the renderer's LuGre voices. |

## Contracts

- `SIMaterialPrior` is the single physical material record; `resolve_si_material` maps names and aliases to it.
- `PrincipledAcousticKnobs` stays in `[0, 1]`; `to_knobs`/`from_knobs` round-trip through the SI prior.
- Presets are tribology and library data, not a second physics model. The SI prior remains authoritative for modal and contact physics.
- The library's default asset root is resolved relative to the engine root or `SENSETWIN_PBR_ASSETS_ROOT`; the measured strips can also be pointed at explicitly with `SENSETWIN_SCRAPE_MATERIALS_DIR`.
- Measured-strip and grain-envelope preparation are independent source-local LRU caches. Each retains at most 64 entries and 64 MiB of array payload, so fixed asset libraries retain their normal working set while dynamic scrape directories remain bounded. A single oversized entry is used for the current call without being retained. Eviction or an oversized entry changes preparation cost only; heights, spacing, fallback selection and grain envelopes are unchanged. Clearing either cache is explicit and idempotent.

```mermaid
flowchart LR
    NAME[requested strip] --> RESOLVE[unchanged canonical resolution]
    RESOLVE --> RAW[raw-height LRU<br/>64 entries / 64 MiB]
    RAW -->|miss| LOAD[read and validate bytes]
    LOAD --> RAW
    RAW --> GRAIN[grain LRU<br/>64 entries / 64 MiB]
    GRAIN -->|miss| DERIVE[derive envelope]
    DERIVE --> GRAIN
    RAW --> EVAL[unchanged spatial / grain evaluation]
    GRAIN --> EVAL
    OVERSIZE[oversized entry] -->|current call only| EVAL
    CLEAR[explicit clear] -->|release arrays| RAW
    CLEAR -->|release arrays| GRAIN
```

## Incoming and outgoing connections

Incoming: evidence, extraction, physics and render resolve materials. Outgoing: core.

## Documents

- [Engine architecture](../README.md)

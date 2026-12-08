# Material data

One-sentence responsibility: provide SI material priors, perceptual knobs, authored presets and the measured-strip library.

```mermaid
flowchart LR
    KNOBS[si/knobs] --> PRIOR[si/prior]
    PRIOR --> CATALOG[si/catalog]
    CATALOG --> KNOBTYPES[si/knob_types]
    PRESET[preset/material_preset] --> ENTRIES[preset/entries]
    ENTRIES --> PCAT[preset/catalog]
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
- The library's default asset root is resolved relative to the engine root or `SENSETWIN_PBR_ASSETS_ROOT`.

## Incoming and outgoing connections

Incoming: evidence, extraction, physics and render resolve materials. Outgoing: core.

## Documents

- [Engine architecture](../README.md)

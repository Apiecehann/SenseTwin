# Scene evidence

One-sentence responsibility: read authored USD and scene documents, resolve body geometry and materials, and join them into addressable scene evidence.

Under the [candidate execution contract](../README.md#native-migration-contract), Python retains document parsing, identity resolution and provenance. Native numerical preparation covers scene transforms, scaling, geometric inference and derived physical quantities. Preserve the authored source of each estimate.

```mermaid
flowchart TD
    USD[usd/ parser] --> BODIES[bodies · body_shapes]
    DOCS[materials/numbers] --> ASSETS[assets]
    ASSETS --> SELECT[selectors]
    SELECT --> APPLY[apply]
    APPLY --> PROJ[projection]
    APPLY --> SCALE[scaling]
    WARN[warnings] --> APPLY
    DEFORM[deformation] --> APPLY
    RELEASE[release] --> APPLY
```

## Source ownership

| File group | Owns |
|---|---|
| `usd/` | ASCII/binary USD reading, regex masking, prim blocks, transforms, bounds and primitive metadata. |
| `assets.py`, `scaling.py` | Asset inventory, archived-asset merge and spawn scale. |
| `bodies.py`, `body_shapes.py` | The rigid and rail-fixture fields of a scene body, and the per-role shape and envelope resolution those fields come from. |
| `materials.py`, `numbers.py`, `selectors.py` | Material-name resolution, numeric coercion and contact-pair selection. |
| `vessels.py`, `joints.py` | Vessel, funnel, seam and joint-drive evidence. |
| `apply.py`, `projection.py` | Project authored bodies onto the observation: shapes, masses, materials, seam panels, vessels, targets. |
| `warnings.py` | `GeometryFallbackWarning` and `GeometryAuditWarning`; declared shapes are authoritative, fallbacks warn. |
| `deformation.py`, `release.py` | Deforming-stock dimensions and release-description material hints. |

## Contracts

- `scene_bodies` returns Cartesian SI envelopes; `apply_scene_geometry` writes the observation's geometry provenance fields.
- A declared shape is never rejected; an unknown declared shape is reported only when `audit_geometry` is set.
- Evidence never imports physics or render.

## Incoming and outgoing connections

Incoming: extraction joins documents and contact parameters; render reads contact-pair and material evidence. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)

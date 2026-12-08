# Physics compilation

One-sentence responsibility: compile body geometry, material pairs and authored assemblies into modal banks, contact laws, impact/slide plans and the held-receiver response.

```mermaid
flowchart TD
    BODIES[bodies] --> BANK[bank]
    MODAL[modal/ plate · rail · shell] --> BANK
    MODAL --> GRAPH[graph/ assembly compiler]
    SPEC[AssemblySpec] --> GRAPH
    GRAPH --> BANK
    BANK --> BODY[body/ compiler]
    BODY --> IMPACT[impact/ plan]
    BODY --> SLIDE[slide/ plan]
    LAW[contact law] --> IMPACT
    LAW --> SLIDE
    LOADED[loaded/ receiver] --> RENDER[render]
    STRIKE[strike] --> RENDER
```

## Source ownership

| File group | Owns |
|---|---|
| `bodies.py` | `BodyGeometrySpec` and material binding for a body. |
| `bank.py` | `ModalBank` and its damping-load update. |
| `contact.py` | The pair-level contact law: Hertz coefficient, Hunt–Crossley coefficient and elastic contact time for two materials and bodies. |
| `modal/` | Kirchhoff plate and shell eigenmodes, the Ritz wall and orthotropic rail models, rail aperture radiation and support coupling, plus the weighted quadrature helper. |
| `body/` | Body resonator compilation: geometry stages, mode families and radiation resistance. |
| `graph/` | Authored assembly graphs: element models, junction assembly, constraint reduction, assembled damping/radiation and the preset topologies. |
| `impact/`, `slide/` | Per-event contact law resolution, volume radiator terms, mode banks, assembled plans and their stage modules. |
| `loaded/` | Held-receiver state stepping and disk-delay residual radiation. |
| `strike.py` | Complete missing event speeds and contact times from the observation. |

## Contracts

- Plans are immutable records consumed by render; physics does not read evidence or extraction.
- `compile_body_resonator` normalizes modes to unit modal mass and exposes per-event force pickups.
- `compile_assembly` reduces an authored element/junction graph to one `ModalBank`. Kinematic junctions become constraint rows and spring/fluid junctions become energy blocks at compile time; the runtime bank has no edge dimension.
- The assembly path is opt-in. A `shape` observation still compiles through `compile_body_resonator`, and the two paths share `ModalBank` rather than implementation.
- `ModalBank.with_damping_load` is the single RT60/loss re-derivation for a parallel damping load.

## Incoming and outgoing connections

Incoming: render compiles plans from an observation, render's assembly entry compiles an authored spec, and extraction completes event kinematics through `strike.py`. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)
- [Physical models](physics.md)
- [Assembly graph](assembly_graph.md)
- [Render](../render/README.md)

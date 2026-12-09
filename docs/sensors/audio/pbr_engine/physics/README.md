# Physics compilation

One-sentence responsibility: compile body geometry, material pairs, scene definitions and authored assemblies into modal banks, contact laws, impact/slide plans and the held-receiver response.

```mermaid
flowchart TD
    BODIES[bodies] --> BANK[bank]
    MODAL[modal/ plate · rail · shell] --> BANK
    MODAL --> GRAPH[graph/ assembly compiler]
    SCENE[scene templates] --> SPEC[AssemblySpec]
    SPEC --> GRAPH
    BODY[body/ legacy compiler] --> BANK
    RAD[radiation.py] --> GRAPH
    RAD --> BODY
    GRAPH --> BANK
    BANK --> IMPACT[impact/ plan]
    BANK --> SLIDE[slide/ plan]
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
| `radiation.py` | The coherent Rayleigh apertures: rectangular plate (with an optional off-axis receiver), circular plate, cylinder wall, spherical cap, tube mouths and preset gain, with the surface quadrature each one needs. |
| `faces.py` | The radiating-face vocabulary: a face's kind, geometry, receiver and mode index, and the one aperture it builds. Both compilers read it, so a radiating surface is described once. |
| `contact.py` | The pair-level contact law: Hertz coefficient, Hunt–Crossley coefficient and elastic contact time for two materials and bodies. |
| `modal/` | Kirchhoff plate and shell eigenmodes, the mode-shape vocabulary in `shapes.py` that both compilers radiate (panel, beam, disk, one-dimensional cosine, shell lobe), the Ritz wall and orthotropic rail models, rail aperture radiation and support coupling, plus the weighted quadrature helper. |
| `body/` | Body resonator compilation: geometry stages, mode families, structural loss and radiation resistance. A rectangular panel body takes its complex gain from `radiation.py`. |
| `body/families.py` | The legacy compiler's family contract: every emitted mode label, the face it radiates from, and whether the compiler tracks its shape (coherent) or only its magnitude (diffuse). |
| `graph/` | The framework vocabulary and compiler (element models, junction assembly, constraint reduction, assembled damping/radiation) plus scene templates that calibrate a generic graph to a legacy object. `graph/assemble.py` sums the elements' complex modal gains. Plate and contact calibration profiles are scene data; the compiler never reads an object name. |
| `impact/`, `slide/` | Per-event contact law resolution, volume radiator terms, mode banks, assembled plans and their stage modules. |
| `loaded/` | Held-receiver state stepping and disk-delay residual radiation. |
| `strike.py` | Complete missing event speeds and contact times from the observation. |

## Contracts

- Plans are immutable records consumed by render; physics does not read evidence or extraction.
- `compile_body_resonator` normalizes modes to unit modal mass and exposes per-event force pickups.
- `compile_assembly` reduces an authored element/junction graph to one `ModalBank`. Kinematic junctions become constraint rows and spring, fluid (compliance and optional air inertia), support and contact junctions become energy blocks at compile time; the runtime bank has no edge dimension.
- `ModalBank.radiation_gain` is one complex value per mode: its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel. Every aperture lives in `radiation.py`; a rectangular panel body and a graph plate element both take their gain from it, and the remaining families fall back to their diagonal radiation resistance. A surface that two impact banks both carry is summed once as a phasor, so the shared bench renders once.
- The element vocabulary now includes a circular plate planform, a spherical-cap shell for bowls, solid bulk bases for blocks and spheres, thin rods and rectangular beams, thick plates for treads, a porous pad, a compliant layer and a clamped-free wall, plus open-cylinder shells, air volumes, open air columns and ducts. Line ports and `line_support` carry rail and edge bearings. Each is a reduced modal model, not a mesh. A cavity cross-section is an equivalent area and height, not an element kind.
- The graph is the model interface for new scenes. A scene template chooses generic elements and calibration values; the framework compiler never reads a `shape` name and never imports a scene template.
- Scene parity is measured on rendered pressure. A legacy `shape` scene moves to the graph only when its template passes the parity test; until then the legacy compiler remains the fallback.
- The legacy path is quarantined: a `shape` observation still compiles through `compile_body_resonator`, and the two paths share `ModalBank` rather than implementation.
- `ModalBank.with_damping_load` is the single RT60/loss re-derivation for a parallel damping load.

## Incoming and outgoing connections

Incoming: render compiles plans from an observation, render's assembly entry compiles an authored spec, and extraction completes event kinematics through `strike.py`. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)
- [Physical models](physics.md)
- [Complex radiation](radiation.md)
- [Exact-integral target](radiation_exact.md)
- [Assembly graph](assembly_graph.md)
- [Scene definitions](scene_definitions.md)
- [Render](../render/README.md)

# Physics compilation

One-sentence responsibility: compile body geometry and material pairs into modal banks, contact laws, impact/slide plans and the held-receiver response.

```mermaid
flowchart TD
    BODIES[bodies] --> BANK[bank]
    MODAL[modal/ plate · rail · shell] --> BANK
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
| `impact/`, `slide/` | Per-event contact law resolution, volume radiator terms, mode banks, assembled plans and their stage modules. |
| `loaded/` | Held-receiver state stepping and disk-delay residual radiation. |
| `strike.py` | Complete missing event speeds and contact times from the observation. |

## Contracts

- Plans are immutable records consumed by render; physics does not read evidence or extraction.
- `compile_body_resonator` normalizes modes to unit modal mass and exposes per-event force pickups.
- `ModalBank.with_damping_load` is the single RT60/loss re-derivation for a parallel damping load.

## Incoming and outgoing connections

Incoming: render compiles plans from an observation, and extraction completes event kinematics through `strike.py`. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)
- [Physical models](physics.md)
- [Render](../render/README.md)

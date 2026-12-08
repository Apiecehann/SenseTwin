# Core contracts

One-sentence responsibility: define the engine-wide contracts that every other module may depend on, and depend on no engine module itself.

```mermaid
flowchart LR
    CONST[constants] --> ALL[every engine module]
    SHAPES[shapes] --> ALL
    FLOW[flow] --> PHYS[physics stages]
    FLOW --> REND[render stages]
    OBS[observation] --> PHYS
    OBS --> REND
    LAW[contact_law] --> EXT[extraction]
    LAW --> PHYS
    CAL[calibration] --> EXT
    CAL --> REND
```

## Source ownership

| File | Owns |
|---|---|
| `constants.py` | Sample rate, air properties, gravity and the RT60 amplitude ratio. |
| `shapes.py` | Body shape and support-boundary vocabulary. |
| `flow.py` | `StageFinished`, the signal a staged computation raises to return its result. |
| `observation.py` | `CausalSceneObservation` and `DiscreteStrikeEvent`, the only payload extraction hands to physics and render. |
| `contact_law.py` | Reduced modulus, curvature radius, Hertz duration and the Hunt-Crossley inversion used by extraction, granular scheduling and physics. |
| `calibration.py` | Pinned L40 solver calibration tables, loaded by SHA-256. |

## Contracts

- `CausalSceneObservation` is the boundary object. Producers fill it; physics and render only read it.
- `StageFinished` carries a result out of a stage instead of returning early through every caller.
- Contact-law primitives are shared so extraction does not need to import the physics plan compiler.
- The calibration table path resolves from the engine root; the SHA-256 pin is part of the contract.

## Incoming and outgoing connections

Incoming: every engine module. Outgoing: none.

## Documents

- [Engine architecture](../README.md)
- [Contact and modal formulas](physics.md)
- [Extraction](../extraction/README.md) · [Physics](../physics/README.md) · [Render](../render/README.md)

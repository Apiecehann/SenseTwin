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
    REC[contact_record] --> OBS
    REC --> PHYS
    REC --> REND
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
| `observation.py` | `CausalSceneObservation`, the payload physics and render read, with the optional authored assembly spec. `DiscreteStrikeEvent` is one strike and the contact it caused; its measured-load, load-interval and port fields are views of that contact record. |
| `contact_record.py` | One contact: its two ports, the direction it drives the ported body, its kind and its force history. |
| `contact_law.py` | Reduced modulus, curvature radius, Hertz duration and the Hunt-Crossley inversion used by extraction, granular scheduling and physics. |
| `calibration.py` | Pinned L40 solver calibration tables, loaded by SHA-256. |

## Contracts

- `CausalSceneObservation` is the boundary object. Producers fill it; physics and render only read it.
- An assembly spec is absent on telemetry observations. When present it selects the assembly render path; the legacy shape fields are not consulted. The graph is the model interface for new scenes; a legacy `shape` field is compatibility input that the scene layer may translate into a graph.
- A contact record is the one statement of a contact. It names the two `element.port` references and the direction the contact drives the ported body; a contact that names a port must state that direction, because a port's own normal belongs to the face, not to the force. A telemetry contact names no port and is resolved by the body model it feeds.
- A measured contact carries its impulse, duration and peak force together or not at all; its load intervals are ordered in time.
- A contact record declares its kind. A strike states one impulse and no force history, a hold states a force history and no impulse, and a measurement states a load with no port identity. The kind is declared by the record's constructor, never inferred from a force or a duration, so no threshold can reclassify a sustained contact as a transient one. A strike owns the hold records that follow it, so each role travels as its own record instead of one packet whose meaning depends on which field a consumer reads. A payload the kind contradicts is rejected.
- The extraction producer splits a measured load packet where it is built: the bin that starts no later than the event becomes the strike's summary, and the bins that follow become hold records owned by that strike. No consumer decides which half of the packet it is looking at.
- `DiscreteStrikeEvent.measured_load`, `.load_intervals` and `.port_id` are read-only views of its record, so no producer can set a force history the record does not hold.
- `StageFinished` carries a result out of a stage instead of returning early through every caller.
- Contact-law primitives are shared so extraction does not need to import the physics plan compiler.
- The calibration table path resolves from the engine root; the SHA-256 pin is part of the contract.

## Incoming and outgoing connections

Incoming: every engine module. Outgoing: none.

## Documents

- [Engine architecture](../README.md)
- [Contact record](contact_record.md)
- [Contact and modal formulas](physics.md)
- [Extraction](../extraction/README.md) · [Physics](../physics/README.md) · [Render](../render/README.md)

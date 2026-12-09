# Contact record

One-sentence responsibility: state one contact — its two ports, the direction it drives the ported body, and its measured force history — so that every consumer reads the same contact instead of reconstructing it from render-side fields.

```mermaid
flowchart LR
    EXT["extraction<br/>measured load packet"] --> REC["ContactRecord<br/>time · ports · direction · force history"]
    SCENE["authored scene<br/>assembly port + face"] --> REC
    REC --> VIEWS["legacy views<br/>measured_load · load_intervals · port_id"]
    REC --> ROW["port row and drive sign"]
    VIEWS --> PLAN["impact and loaded plans"]
    ROW --> RENDER["assembly render"]
```

## Identity is two ports and a direction

A contact names each end as an `element.port` reference. The reference is the identity: it carries the object and the place on it, so a top face and a bottom face at the same coordinate are different ports because their references and their declared face normals differ.

The port's normal belongs to the face it sits on. The contact's direction belongs to the force, and a contact that names a port must state it. Mixing the two up is the failure this separation prevents: a scene that leaves the direction out cannot silently press on the wrong side, because the resolver rejects the record instead of guessing a sign.

A contact pressed against the port's face drives that port with a positive sign; the same force against the opposite face drives it negatively. Both are physical, and which one applies follows from the record, not from the caller's convention. A contact that is not normal to the declared face is rejected: a face port carries one channel, so a tangential contact has nowhere to go.

## Force history is the measured packet

A measured contact reports its impulse, duration and peak force together, and the load intervals that packet was built from in time order. An unmeasured contact reports no summary and may still carry intervals, which is how a hold that starts after the strike keeps its own timing without pretending to be the strike.

## Telemetry contacts name no port

The telemetry path knows the measured packet and nothing about a graph port, so its records leave both ends empty. The body model it feeds resolves the two bodies itself. A record with a direction must name the port it presses on; a record with neither is a measurement, not an identity.

## The legacy views stay read-only

`measured_load`, `load_intervals` and `port_id` on a strike event project its record. A producer therefore cannot set a force history the record does not hold, and the transition from the old fields leaves every reader unchanged: the plans keep consuming the same triples, and the port tag keeps naming the row it names today.

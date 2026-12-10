# Contact record

One-sentence responsibility: state one contact — its two ports, the direction it drives the ported body, its kind and its measured force history — so that every consumer reads the same contact instead of reconstructing it from render-side fields.

```mermaid
flowchart LR
    EXT["extraction<br/>measured load packet<br/>split into strike + holds"] --> REC["ContactRecord<br/>time · ports · direction · kind · force history"]
    SCENE["authored scene<br/>assembly port + face"] --> REC
    REC --> VIEWS["legacy views<br/>measured_load · load_intervals · port_id"]
    REC --> ROW["port row and drive sign"]
    REC --> KIND["kind<br/>strike · hold · measurement"]
    VIEWS --> PLAN["impact and loaded plans"]
    ROW --> RENDER["assembly render"]
    KIND --> GROUP["contact groups"]
```

## Identity is two ports and a direction

A contact names each end as an `element.port` reference. The reference is the identity: it carries the object and the place on it, so a top face and a bottom face at the same coordinate are different ports because their references and their declared face normals differ.

The port's normal belongs to the face it sits on. The contact's direction belongs to the force, and a contact that names a port must state it. Mixing the two up is the failure this separation prevents: a scene that leaves the direction out cannot silently press on the wrong side, because the resolver rejects the record instead of guessing a sign.

A contact pressed against the port's face drives that port with a positive sign; the same force against the opposite face drives it negatively. Both are physical, and which one applies follows from the record, not from the caller's convention. A contact that is not normal to the declared face is rejected: a face port carries one channel, so a tangential contact has nowhere to go.

## The record declares its kind

The record states whether the contact is a strike, a hold or a measurement. The kind is declared by the constructor that builds the record and checked against the payload, so nothing is inferred from a force, a duration or an amplitude. A threshold is the one thing that can silently turn a sustained contact into a transient one, and the record does not offer one.

| Kind | Payload | What it is |
|---|---|---|
| `strike` | one impulse — impulse, duration and peak force — and no force history | a transient contact: it changes one event's excitation, never a mode |
| `hold` | a force history over a span, and no impulse summary | a sustained contact: it becomes a junction, so it changes the modes of whatever holds it |
| `measurement` | a load with no impulse and no port pair | a reading, not a contact: the legacy path may read its force, and a contact group refuses it |

The kinds exist because the same measured packet used to carry both roles. A telemetry packet is a strike plus the load intervals that follow it, and a single record holding both leaves each consumer to guess which half it is looking at. The producer therefore splits the packet where it is built, so the strike record states the impulse and the hold records state the spans that follow. A strike of the extraction path owns those holds: each is a record of its own kind with its own time, and the strike's load-interval view projects them back into the rows a render already reads, each start measured from the strike. The split therefore changes no consumer — the summary stays on the strike and the spans stay where the kernel expects them.

A record whose kind disagrees with its payload is rejected: a strike with a force history, a hold with an impulse summary, a hold that names no ends, or a measurement that names both. Each of those is a record that cannot say what it is, and a consumer that accepted it would have to re-derive the classification the kind was meant to state.

## Telemetry contacts name no port

The telemetry path knows the measured packet and nothing about a graph port, so its strike records leave both ends empty and the body model they feed resolves the two bodies itself. A record with a direction must name the port it presses on. A load interval that names no ends is a measurement: it is evidence about a force, not an identity for a contact, and nothing may build a junction from it.

## The legacy views stay read-only

`measured_load`, `load_intervals` and `port_id` on a strike event project its record. A producer therefore cannot set a force history the record does not hold, and the transition from the old fields leaves every reader unchanged: the plans keep consuming the same triples, and the port tag keeps naming the row it names today.

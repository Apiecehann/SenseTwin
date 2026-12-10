# Contact groups

One-sentence responsibility: turn the sustained contacts of one interval into the assembled groups a render listens to, solve each group's static pre-load before its modes, and state what a group cannot express.

A render used to hold two banks: the struck body's, and the bank of whatever it rests on, with the bench folded in as rows the two banks share. That plan answers one contact pair. It cannot answer a third object, an object put down mid-clip, or two objects that touch the same bench without touching each other. This page is the stage-2 contract for the layer that replaced it. A group is compiled by the same `compile_assembly` the scene templates already use, so every statement about a bank carries over unchanged: silence is an answer, a negative eigenvalue is an error, and radiated power cannot exceed the credited input.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        OBJ["object<br/>id · scene · pose"]
        HOLD["hold record"]
        STRIKE["strike record"]
        LOAD["declared boundary load"]
    end
    subgraph BUILD["Group construction"]
        CC["sustained-contact graph<br/>connected components"]
        MEM["group members"]
        COMP["compose<br/>namespaced elements · unique ports"]
        STAT["static pre-solve<br/>free-body closure"]
        PROF["pre-load per contact<br/>→ Hertz tangent stiffness"]
        OBJ --> COMP
        HOLD --> CC --> MEM --> COMP
        COMP --> STAT --> PROF --> COMP
        LOAD --> STAT
    end
    subgraph RUN["Compile and route"]
        BANK["compile_assembly<br/>spec-keyed cache"]
        ROUTE["event → group + port or port pair"]
        PLAN["group plan"]
        COMP --> BANK --> PLAN
        STRIKE --> ROUTE --> PLAN
    end
    OUT["one native call per group<br/>pressure summed"]
    PLAN --> OUT
```

## A group is one contact set, assembled whole

The sustained records of one interval form an undirected graph on the objects they name, and each connected component is one group: its members, the contacts between them and the boundary loads acting on them. A chain is one group, and two blocks resting on one table are one group too, with the table as a single member. A contact record's direction says which face an event drives; it does not decide which group a member joins.

Every member contributes the elements of its own scene. Composition rewrites each element and port reference into the group's namespace — object, then element, then port — so a port name is unique across objects and a contact can name its two ends without a lookup table. A duplicate object id, a repeated port reference, a reference to a port the scene does not declare, and a contact that names a port the scene has not opened for binding are all rejected, never resolved by nearest match.

A scene states its support ports in its own frame: the places where another object may meet it. The group places every member at its pose before it pairs those ports, and a member with no pose sits at the identity. A contact point is the ported member's face, and its curvature radius is the series combination of the radii the two support ports state: a flat port contributes none, and a pair that states no radius is rejected rather than given a guessed contact size. A scene that declares no support port cannot be bound to anything: it stays a single-object group instead of having a contact point guessed for it. The telemetry adapter gives its members the identity pose, because a telemetry observation states no relative placement, while an authored group states one. A single object with no contact is therefore the degenerate group, and it is what `assembly_impact` renders today.

Inside a group, a member's own supports stay supports, a sustained contact between two members becomes a `contact` junction linearized at the pre-solved load, and a member resting on a body that is only a kinematic obstacle becomes a `support` junction with the same contact profile. A support on a rectangular rim point must state its local footprint; a footprintless rim point is rejected before compilation rather than left with a zero nodal map. Interior point and area foundations keep their existing forms. A pair of `line` support ports becomes a `line_contact` junction instead: a distributed spring whose stiffness per unit length is the series of the two faces' stated line stiffnesses, sampled at the line's own points. The line contact is what binds the rail slab to its baseplate and the baseplate to the bench, and it is not a point Hertz contact: the pre-load changes the modes only through the scene's own bearing formula.

A `ring` support port can meet one scalar point or area port through a `ring_contact`. The scalar face's displacement is broadcast explicitly to every sampled ring channel, and the pair's total Hertz stiffness and damping are divided over those channels. Uniform ring translation therefore keeps the stated total stiffness, while non-uniform rim motion retains its distributed shape. A ring's geometric radius is not a contact curvature; the scalar face supplies the curvature radius. Two rings cannot be joined by this reduced contract. One group produces one assembly, one bank, and one entry in the spec-keyed cache. Time is not part of that key: the members, their poses, the contact set and the solved pre-loads decide it, so an interval that keeps its contact set compiles once and the number of eigensolves is bounded by the number of distinct contact sets rather than by the number of events.

A degenerate single-object group keeps the support its own scene states. A block's four corner feet are `support` junctions with the same contact profile, each pre-loaded with its quarter of the weight. A cap keeps the indentation and Hertz foot its resting boundary already expresses in the shell kernel, because that foot is a boundary condition of the shell, not a port another object meets; the scene states the table it stands on and the kernel adds the two stiffnesses in series. A scene that is only a member of a group composes the object alone and leaves the foot to the group's contact.

## The record states which contact it is

A contact record declares its kind, and the constructor checks the kind against the payload. Nothing is inferred from a force, a duration or an amplitude, so no threshold can silently reclassify a contact.

| Kind | Payload | Role |
|---|---|---|
| `strike` | one impulse: impulse, duration and peak force, with no force history | transient — changes one event's excitation, never a mode |
| `hold` | a force history over a span, with no impulse summary | sustained — makes a contact junction, so it changes the group's modes |
| `measurement` | a load with no port identity | evidence, not a contact: the legacy single-body path reads it, and a group refuses it because a junction needs two named ports |

The producer splits the measured packet at its source into the strike and the holds that follow it, instead of leaving one record to carry both roles and asking each consumer to guess which half of it applies. A strike that also states a force history and a hold that also states an impulse are both contradictions, and the record rejects them.

## The static pre-solve runs before the modes

A contact's tangent stiffness depends on the load it carries, so the load has to be known before the modes are solved. The pre-solve takes the group's free body — every member's weight at its pose, plus the declared boundary loads: a gripper preload, a rope or spring preload, an external push — and solves the contact reactions and the friction that balances it. Those reactions are unknowns, not inputs.

| | Collision force | Static load |
|---|---|---|
| Source | impulse divided by duration | the balance of weights and declared loads |
| Duration | a few milliseconds | the whole sustained contact |
| Used for | the contact law and pulse shape of the strike | the linearized stiffness of the sustained contact, and therefore the modes |
| Magnitude | tens of times the weight | the weight |

The two are not interchangeable. Hertz gives \(k \propto N^{1/3}\), so substituting a collision's average force for the static load would raise the stiffness severalfold and the modes with them, by more than 60%. The pre-solve therefore never reads an impulse, and the render keeps the two force histories apart: one sets the modes, the other sets the excitation.

```mermaid
flowchart TD
    WEIGHT["member weights at their poses<br/>+ declared boundary loads"] --> EQ["group free body"]
    EQ --> UNK["contact reactions and friction<br/>unknown"]
    UNK --> SET["compression-only contact set"]
    SET -->|"set unchanged"| PRE["pre-load per contact"]
    SET -->|"one contact lost compression"| PASS["re-solve once<br/>with the new set"]
    PASS --> PRE
    PASS -->|"still inconsistent"| DIAG["load-carrying contact<br/>with no declared pre-load → report"]
    PRE --> K["k ∝ N^⅓"]
    K --> MODES["contact junctions<br/>→ group modes"]
    IMP["strike impulse"] -. "never enters" .-> K
```

Three cases are exact, so the pre-solve adds no calibration where one contact carries everything. One contact point carries the weight plus the normal component of the declared loads, which is the `mg` today's support heave already uses. A symmetric set of equal-stiffness points splits it evenly, which is the mean the bench uses. Those two reproduce today's arithmetic. An eccentric load puts more on the corner nearer the load, and that is the only case the pre-solve has to distribute.

The contact set is re-solved at most once, after a contact that the first pass loaded loses compression. Two passes is the bound of this algorithm, not a tuning constant: a third pass would be a different solver with its own convergence claim, and the contract does not pretend to one. A contact the pre-solve cannot load is marked as not supporting and reported. It is never quietly given zero stiffness, because a zero-stiffness contact is a floating object with the modes of a free body. Friction that cannot hold the tangential load reports the group as sliding. A sliding contact is not linearized as static friction, so the group states that it does not hold rather than pretending it does.

## A strike between two members is a relative drive

A port row is one-ended: it answers a force on one face with that face's motion. Inside a group both ends of a contact are members, so a strike between them drives the pair with the difference of the two rows — the relative motion at the contact — and each row keeps the sign its own face normal gives it. Driving only one side would drop the reaction and load the group with a one-sided force.

A strike whose two ports belong to different groups is the other case: each side is driven in its own group with its own sign, and both pressures come from the same event, so they stay coherent at the receiver. A record that names one port only has no internal pair, and the group path rejects it for an internal strike rather than inventing the far end. The legacy single-ended path keeps today's behaviour for as long as it exists.

## A member belongs to one group per interval

A group is a connected component, so a member belongs to exactly one group in an interval. Two blocks resting on the same bench are one group, the bench is one member of it, and the bench's surface is rendered once because it exists once. There is no member to fold at one instant.

A member that moves between contact sets over time is the group switch, not a shared member: each interval's contacts compile their own group, and no state crosses between them.

The old two-bank plan needed a numeric bench fold because its skeleton forced two banks, one per body, even when both rested on the same table. The group model does not: the table is in the one group its contacts connect, so its modes and its surface occur once. The fold's purpose — the table renders once — is met directly, and the `gain/mass` conversion goes with the skeleton it belonged to.

## A group switch is a stated approximation

Routing sends each event to the group that owns its port at the event's time. A group's modes are those of its contact set: when an object is put down, the group that held it keeps ringing with the modes it was compiled with, and the group that now holds it starts from rest. Energy does not cross.

```mermaid
flowchart LR
    T0["t < t1<br/>group {A, bench}"] -->|"t1: the contact set changes"| T1["t ≥ t1<br/>group {A, gripper}"]
    T0 -.->|"old bank keeps its old modes"| RING["ring"]
    T1 -.->|"new bank starts from rest"| NEW["new excitation"]
    RING -. "no cross-group energy" .-> NEW
```

A real body would carry its state across the change. This model cannot express a mid-clip change of modes without a stateful bridge, and it states the gap instead of hiding it: the old mode's frequency is still observable after the switch and the new one only appears from the new excitation. The render test pins exactly that, so the approximation is a recorded behaviour rather than an accident.

## Failure modes and limits

- Contacts inside a group are linear and permanent, like the `contact` junction they are built from. Lift-off dynamics, opening, and per-sample friction stay out of scope.
- A contact that loses compression within an interval is a new interval the scene states, not a runtime branch. The group is compiled for one contact set.
- Cost is one eigensolve per distinct contact set, so sharing depends on identical members, poses, contact sets and pre-loads. A scene that moves a pose per frame invalidates the key; that is recorded rather than worked around with a time key that would hide the compile.
- A load-carrying contact with no declared pre-load is reported instead of defaulted, and a non-positive pre-load is reported instead of zeroed.
- A group with no audio-band mode is silent and legal, which is the empty-bank contract. A group that was never built is an error.
- A `measurement` record has no port identity, so a group rejects it. It remains readable on the legacy path.
- Slide's receiver bank is still a single calibrated body. Stage 2 replaces the impact pair and its bench fold, not the slide path.

## Relation to the two-body plan

The two-bank plan is this contract at one member pair with one shared bench, so it is the case the group layer had to reproduce before it could be used everywhere. It now is the implementation for every family whose scene can bind another object; the bench fold helpers are deleted with the skeleton they belonged to, and `assembly_impact` is the single-group case.

No family is left on the two-bank plan for want of a scene: every rule can now state the contact, so the vessels and the rail slab are groups like the rested bodies. What still keeps a render on it is a property of the clip rather than of the family — a support that is metered (the body seats and lifts within the clip, which a single compiled set cannot express), a bank-level calibration that acts on both banks at once, a striker that is itself seated, or events that merged onto one sample. Each render records the reason its events were not grouped (`two_bank_reason` in its metadata), so the remaining fallback is stated where it happens rather than inferred from the family.

## Documents

- [Physics](../README.md)
- [Assembly graph](assembly_graph.md)
- [Scene definitions](scene_definitions.md)
- [Regression baseline](../regression.md)

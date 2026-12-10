# Contact groups

One-sentence responsibility: turn the sustained contacts of one interval into the assembled groups a render listens to, solve each group's static pre-load before its modes, and state what a group cannot express.

A render today holds two banks: the struck body's, and the bank of whatever it rests on, with the bench folded in as rows the two banks share. That plan answers one contact pair. It cannot answer a third object, an object put down mid-clip, or two objects that touch the same bench without touching each other. This page is the stage-2 contract for the layer that replaces it. A group is compiled by the same `compile_assembly` the scene templates already use, so every statement about a bank carries over unchanged: silence is an answer, a negative eigenvalue is an error, and radiated power cannot exceed the credited input.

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

The sustained records of one interval form a graph on the objects they name. Each connected component is one group: its members, the contacts between them, and the boundary loads acting on them. Two objects that both rest on a bench but not on each other are two groups that share the bench.

Every member contributes the elements of its own scene. Composition rewrites each element and port reference into the group's namespace — object, then element, then port — so a port name is unique across objects and a contact can name its two ends without a lookup table. A duplicate object id, a repeated port reference, a reference to a port the scene does not declare, and a contact that names a port the scene has not opened for binding are all rejected, never resolved by nearest match.

A scene states its support ports in its own frame: the places where another object may meet it. The group places every member at its pose before it pairs those ports, and a member with no pose sits at the identity. A scene that declares no support port cannot be bound to anything: it stays a single-object group instead of having a contact point guessed for it. The telemetry adapter gives its members the identity pose, because a telemetry observation states no relative placement, while an authored group states one. A single object with no contact is therefore the degenerate group, and it is what `assembly_impact` renders today.

Inside a group, a member's own supports stay supports, a sustained contact between two members becomes a `contact` junction linearized at the pre-solved load, and a member resting on a body that is only a kinematic obstacle becomes a `support` junction with the same contact profile. One group produces one assembly, one bank, and one entry in the spec-keyed cache. Time is not part of that key: the members, their poses, the contact set and the solved pre-loads decide it, so an interval that keeps its contact set compiles once and the number of eigensolves is bounded by the number of distinct contact sets rather than by the number of events.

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

## Shared members render once

A member belongs to more than one group when the interval's contacts do not connect it to everything it touches: two blocks resting on the same bench are two groups, and the bench is a member of both. That surface must render once, so one group owns it. The owner is explicit; the default is the first group by id.

The owner keeps the member's rows and is the one driven. Every other group's rows for that member are converted into the owner's convention by the ratio of their `gain/mass` values, added to the owner's rows and then zeroed. A ratio that is not real means the two banks describe different surfaces, which is an error rather than a phase a pickup could carry. This is the same algebra as the two-bank bench fold, stated for one member instead of for the table by name.

Members that are shared across time rather than at one instant — an object put down and later picked up — are not folded. They are the group switch.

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

The two-bank plan is this contract at one member pair with one shared bench, so it is the case the group layer must reproduce before the group layer is used everywhere. The group plan replaces `CompiledImpactPlan.body_a`/`body_b`, `assembly_impact` becomes a single-group plan, and the bench fold helpers are deleted together with the skeleton they belong to. Until that commit lands, the two-bank plan is the implementation and this page is the contract it is being moved to.

## Documents

- [Physics](../README.md)
- [Assembly graph](assembly_graph.md)
- [Scene definitions](scene_definitions.md)
- [Regression baseline](../regression.md)

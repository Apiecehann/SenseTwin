# Contact groups

One-sentence responsibility: turn an authored N-object contact timeline into assembled groups, route events at half-open interval boundaries, and define the static pre-resolution and group-switch limits.

`group_impact` handles any number of authored objects. Each connected component of sustained contacts becomes one assembly compiled by `compile_assembly`, so every existing bank contract still applies: silence is an answer, a negative eigenvalue is an error, and radiated power cannot exceed credited input. `assembly_impact` is the single-object, no-sustained-contact special case and has no direct radiation term. WP0 records this design; static pre-resolution cases and the formal 562 Hz measurement are next-round implementation and acceptance work.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        OBJ["authored objects<br/>id · scene · mass · pose"]
        HOLD["group_holds<br/>half-open intervals"]
        STRIKE["strike record<br/>both endpoint identities"]
        LOAD["group_loads<br/>declared boundary loads"]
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
        BANK["compile_assembly<br/>state-keyed cache · immutable port_rows"]
        ROUTE["event → interval group + port or port pair"]
        PLAN["group plan<br/>one full-clip render per group"]
        COMP --> BANK --> PLAN
        STRIKE --> ROUTE --> PLAN
    end
    DIRECT["direct radiation<br/>once per clip · independent of bank silence"] --> OUT
    OUT["sum all group clips<br/>then one pressure budget"]
    PLAN --> OUT
```

## A group is one contact set, assembled whole

The sustained records of one interval form an undirected graph on the objects they name, and each connected component is one group: its members, the contacts between them and the declared boundary loads acting on them. A chain is one group, and two blocks resting on one table are one group too, with the table as a single member. A contact record's direction says which face an event drives; it does not decide which group a member joins.

Every member contributes the elements of its own scene. Composition rewrites each element and port reference into the group's namespace — object, then element, then port. A group's identity is the escaped join of all its member ids, so an id containing a separator cannot alias a different component. Duplicate object ids, repeated `contact_ports`, self-referential contacts, undeclared ports and contacts on ports the scene has not opened for binding are rejected, never resolved by nearest match.

A scene states its support ports in its own frame: the places where another object may meet it. Port position, normal and direction remain local object coordinates for modal sampling, boundary recognition and pickup construction. A stated pose derives separate group-frame port coordinates for contact checks and boundary-load placement; it never rewrites the local modal geometry. Authored point or area holds must have coincident endpoint positions in the group frame, and the record's contact normal must be collinear with both group-frame face normals. The authored face normals need not use opposite signs, because existing support-port conventions differ. Radiating face position and normal are placed in the same group frame, while the receiver remains the fixed group/global microphone position. The telemetry adapter retains its historical abstract port pairing through an explicit compatibility switch, because those observations do not state relative placement; that exception does not apply to authored group timelines. A single object with no contact is the degenerate group and is what `assembly_impact` renders without direct radiation.

Each strike derives its collision law from the two endpoint ports: element materials and dimensions, the `GroupObject` mass, contact curvature and static flag. These are event-specific inputs, not a shape inferred from an object name. If the endpoint model cannot support a required capability, the group path raises an explicit unsupported-capability error. Missing curvature or contact geometry is not replaced by a guessed shape or size.

Inside a group, a member's own supports stay supports, a sustained contact between two members becomes a `contact` junction linearized at the pre-solved load, and a member resting on a body that is only a kinematic obstacle becomes a `support` junction with the same contact profile. A support on a rectangular rim point must state its local footprint; a footprintless rim point is rejected before compilation rather than left with a zero nodal map. Interior point and area foundations keep their existing forms. A pair of `line` support ports becomes a `line_contact` junction instead: a distributed spring whose stiffness per unit length is the series of the two faces' stated line stiffnesses, sampled at the line's own points. The line contact is what binds the rail slab to its baseplate and the baseplate to the bench, and it is not a point Hertz contact: the pre-load changes the modes only through the scene's own bearing formula.

A `ring` support port can meet one scalar point or area port through a `ring_contact`. The scalar face's displacement is broadcast explicitly to every sampled ring channel, and the pair's total Hertz stiffness and damping are divided over those channels. Uniform ring translation therefore keeps the stated total stiffness, while non-uniform rim motion retains its distributed shape. A ring's geometric radius is not a contact curvature; the scalar face supplies the curvature radius. Two rings cannot be joined by this reduced contract. One group produces one assembly, one bank, and one entry in the spec-keyed cache. Time is not part of that key: the members, their poses, the contact set and the solved pre-loads decide it, so an interval that keeps its contact set compiles once and the number of eigensolves is bounded by the number of distinct contact sets rather than by the number of events.

A degenerate single-object group keeps the support its own scene states. A block's four corner feet are `support` junctions with the same contact profile, each pre-loaded with its quarter of the weight. A cap keeps the indentation and Hertz foot its resting boundary already expresses in the shell kernel, because that foot is a boundary condition of the shell, not a port another object meets; the scene states the table it stands on and the kernel adds the two stiffnesses in series. A scene that is only a member of a group composes the object alone and leaves the foot to the group's contact.

## The record states which contact it is

A contact record declares its kind, and the constructor checks the kind against the payload. Nothing is inferred from a force, a duration or an amplitude, so no threshold can silently reclassify a contact.

| Kind | Payload | Role |
|---|---|---|
| `strike` | optional all-or-none impulse summary, with no force history | transient — changes one event's excitation, never a mode; energy may come from `DiscreteStrikeEvent` when the summary is absent |
| `hold` | a force history over a span, with no impulse summary | sustained — makes a contact junction, so it changes the group's modes |
| `measurement` | a load with no port identity | evidence, not a contact: the legacy single-body path reads it, and a group refuses it because a junction needs two named ports |

The producer splits the measured packet at its source into the strike and the holds that follow it, instead of leaving one record to carry both roles and asking each consumer to guess which half of it applies. A strike that also states a force history and a hold that also states an impulse are both contradictions, and the record rejects them.

## Static pre-resolution is next-round acceptance

The next implementation round completes the static pre-solve and verifies horizontal force/moment balance, side-gripper friction, and A-resting-on-B support pre-load. A contact's tangent stiffness depends on the load it carries, so the intended pre-solve takes the group's free body — every member's weight at its pose plus declared gripper, rope, spring and external loads — and solves contact reactions and friction as unknowns. It never reads a strike impulse. The cases below are design acceptance targets, not measurements claimed by WP0.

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
    SET --> CHECK{"force and moment<br/>balance in compression?"}
    CHECK -->|"yes"| PRE["pre-load per contact"]
    CHECK -->|"one contact loses compression"| DROP["remove that contact<br/>and re-solve"]
    DROP --> CHECK
    CHECK -->|"no feasible contact set"| ERROR["GroupStaticsError"]
    PRE --> K["k ∝ N^⅓"]
    K --> MODES["contact junctions<br/>→ group modes"]
    IMP["strike impulse"] -. "never enters" .-> K
```

Three cases provide exact acceptance references without new calibration constants. One contact point carries the weight plus the normal component of declared loads, matching the support-heave arithmetic. A symmetric set of equal-stiffness points splits it evenly. An eccentric A-on-B load must distribute pre-load to the supporting contacts instead of inheriting an even split.

Next-round acceptance requires force-and-moment balance within load-scaled tolerances, removal of pulling contacts until a feasible compression set remains, and an explicit sliding result when friction cannot hold the tangential load. A compatible rank-deficient support set is valid; a load outside the support hull or an unbalanced group raises `GroupStaticsError`. A sliding contact is not linearized as static friction.

## A strike between two members is a relative drive

A port row is one-ended: it answers a force on one face with that face's motion. Inside a group both ends of a contact are members, so a strike between them drives the pair with the difference of the two rows — the relative motion at the contact — and each row keeps the sign its own face normal gives it. Driving only one side would drop the reaction and load the group with a one-sided force.

A strike whose two ports belong to different groups is the other case: each side is driven in its own group with its own sign, and both pressures come from the same event, so they stay coherent at the receiver. A record that names one port only has no internal pair, and the group path rejects it for an internal strike rather than inventing the far end. The legacy single-ended path keeps today's behaviour for as long as it exists.

## Hold boundaries define half-open intervals

Hold start and end times automatically partition the clip into half-open intervals. An event exactly on a boundary belongs to the interval beginning at that boundary. Routing therefore selects the group that owns the event's port in the new interval, without a duration threshold or a per-event classification guess.

Every distinct interval group renders a complete clip buffer, including its decaying tail. The old group's complete clip and the new group's complete clip are added sample by sample; neither is truncated at the boundary. This makes a group switch audible as the old modes continuing while new excitation enters the new modes.

```mermaid
flowchart LR
    T0["interval [t0, t1)<br/>old group"] -->|"boundary t1"| T1["interval [t1, t2)<br/>new group"]
    T0 --> OLD["old group<br/>complete clip + tail"]
    T1 --> NEW["new group<br/>complete clip + excitation"]
    OLD --> SUM["samplewise sum"]
    NEW --> SUM
    SUM --> BUDGET["one pressure budget"]
```

## Failure modes and limits

- Contacts inside a group are linear and permanent, like the `contact` junction they are built from. Lift-off dynamics, opening, and per-sample friction stay out of scope.
- A contact that loses compression within an interval is a new interval the scene states, not a runtime branch. The group is compiled for one contact set.
- Cost is one eigensolve per distinct group state, so sharing depends on identical members, poses, contact sets and pre-loads. A scene that moves a pose per frame invalidates the cache; a time key must not hide the compile.
- A load-carrying contact with no declared pre-load is reported instead of defaulted, and a non-positive pre-load is reported instead of zeroed.
- A group with no audio-band mode is silent and legal, which is the empty-bank contract. That silence suppresses only the group's modal pressure; direct radiation from its events still renders. A group that was never built is an error.
- A `measurement` record has no port identity, so a group rejects it. A summary-free strike is legal when both endpoint identities are present and its energy comes from `DiscreteStrikeEvent`.
- After all full-clip group renders are summed, one pressure budget enforces `radiated ≤ input`, finite float32 samples and absolute normalized PCM at most one.
- The group switch is an explicit approximation: no state crosses between old and new groups, but both complete clips are summed, so the old tail remains audible.

## Relation to the single-object assembly

The single-object assembly is the degenerate group with no sustained contact and no direct radiation. `group_impact` extends that same compilation and routing model to authored N-object timelines; it does not add a second modal vocabulary or infer contact geometry from family names.

## Documents

- [Physics](../README.md)
- [Assembly graph](assembly_graph.md)
- [Scene definitions](scene_definitions.md)
- [Regression baseline](../regression.md)

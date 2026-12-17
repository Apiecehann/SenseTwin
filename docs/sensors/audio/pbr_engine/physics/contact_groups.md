# Contact groups

One-sentence responsibility: turn an authored N-object contact timeline into assembled groups, route events at half-open interval boundaries, and define the static pre-resolution and group-switch limits for legacy pressure accounting and the approved automatic pairwise modal energy ledger.

`group_impact` handles any number of authored objects. Each connected component of sustained contacts becomes one assembly compiled by `compile_assembly`, so every bank contract still applies: silence is an answer and a negative eigenvalue is an error. Legacy/statistical group renders keep source-domain radiated power within credited input; automatic pairwise renders use the approved object-level modal energy ledger instead. `assembly_impact` is the single-object, no-sustained-contact special case and has no direct radiation term. Sustained-contact groups require complete measured support-port loads; missing evidence rejects compilation. Analytic statics is removed, and telemetry without sustained-contact evidence stays on the two-body path. The formal desktop 562 Hz load-removal measurement remains pending.

<a id="automatic-production-contact-model"></a>

## Automatic production contact model

This section is the authoritative contract for production automatic-contact evidence. The implemented producer combines the control-step recorder, audio runtime, portable artifact IO and offline mapping. Automatic mode remains a stricter producer and not a second statics solver. Its approved pairwise renderer uses object-level modal energy accounting, while the authored group path, required measured-preload bridge and legacy solver-substep collector retain their existing contracts. The object ledger and native forced SI drive are implemented; the [current verification layers](../regression.md#verification-layers) record their checks.

```mermaid
flowchart TD
    IN["control-step Newton solved-contact snapshots<br/>+ separate control-step end poses"] --> MAP["shape/body mapping"]
    SCENE["acoustic members · support boundaries"] --> MAP
    MAP --> ROLE{"mapped role"}
    ROLE -->|"acoustic member pair"| PAIR["canonical port-pair aggregation"]
    ROLE -->|"external kinematic support"| EXT["external support contact"]
    ROLE -->|"ignored ground"| DROP["no acoustic contact"]
    PAIR --> LIFE["candidate → sustained → released<br/>independent absence / low-force timers"]
    LIFE --> SEG["stable source identity<br/>new segment on port/group-state or frozen-pose drift"]
    SEG --> HOLD["object-object hold"]
    EXT --> SUP["support-boundary evidence"]
    HOLD --> PRE["coherent measured preload windows"]
    SUP --> PRE
    IN --> POSE["event-time sampled GroupObject frame"]
    POLICY["capture world → group frame"] --> OBS["automatic observation"]
    PRE --> OBS
    POSE --> OBS
    HOLD --> OBS
    SUP --> OBS
    MAN["manual glue · weld · bolt declarations"] --> RESOLVE["exact duplicate wins + diagnostic<br/>conflict is an error"]
    HOLD --> RESOLVE
    SUP --> RESOLVE
    RESOLVE --> OBS
    PAIR --> PAIRWISE["pair impacts + friction segments<br/>signed bilateral port work"]
    PAIRWISE --> OBS
    OBS --> DIAG["mapping · lifecycle · coverage · residual diagnostics"]
    OBS --> LEGACY["legacy/statistical render<br/>pressure budget unchanged"]
    OBS --> AUTO["automatic pairwise render<br/>modal_energy per object"]
    AUTO --> MIC["microphone pressure<br/>pure readout"]
```

### Evidence clock and identity

Production acquisition uses immutable Newton solved-contact snapshots drained once at completed control steps. A device-resident latest-snapshot recorder refreshes at solved-substep boundaries with the pre-step body poses that own the solved force and contact geometry; the drain occurs outside CUDA Graph. This is not the solver-substep ring. Contact points are raw body-local points without friction-anchor offsets, and torque is about the contact midpoint. Forces are instantaneous solved wrenches, not impulses over the control duration. Schema version 5 requires exact per-shape-pair substep occupancy, separate validated pair impact runs for representative-first-positive and peak evidence, and per-member start/end linear and angular motion. Schema v4 remains readable with absent motion; v5 impact detection fails explicitly when that evidence is missing.

`AutomaticContactRuntime` resolves configured scene labels to the batch's shape/body indices, rebinds when label order changes, ignores repeated reads at the same control time, and retains bounded CPU batches until reset or close. The environment captures once after each completed control interval and saves the episode's raw batches as a versioned artifact. The artifact is a ZIP-format `.npz` sidecar containing `manifest.json` and `arrays.npz`; schema v5 is current and v4 remains readable without member motion. It records configuration, policy, units, control-end time semantics, world/static-id semantics, batch clocks and identity maps, pair-summary and impact-run counts and units, endpoint sample/sequence indices, missing-capture diagnostics, exact substep occupancy and representative impact evidence. Loading is pickle-free and rejects unsupported schemas, malformed widths, non-finite values, invalid quaternions, inconsistent identity/world maps and disordered samples. Captures with pair evidence require complete version-matched summaries and runs; captures without pair evidence use the raw-contact hold/preload path rather than a compatibility conversion.

Event-time member poses are sampled separately from the control-step end state. They place acoustic members for the event but never retroactively transform the solved contact geometry. A missing pose or contact snapshot makes the affected capture incomplete; it is not filled from a neighboring step. Rotation-matrix conversion returns a unit quaternion for every principal axis, including the Y-axis branch; a 180° rotation about Y is `(0, 1, 0, 0)`, not a non-unit `(0, 1, 0, 1)`.

The producer maps Newton shape/body identities to one of three roles: an acoustic member, an external kinematic support, or ignored ground. Member identity and support-port identity remain explicit scene facts. Every Newton manifold point that belongs to a supported contact contributes to exactly one canonical port pair per capture. Canonical ordering is independent of Newton's endpoint order, while the recorded force and moment retain their physical direction. Both raw-contact and summary-only mapping require exactly one port-pair match within the configured capture tolerances. A pair summary with zero normal impulse, tangential impulse and friction work is an unloaded placeholder: occupancy, slip and closing speed alone do not authorize acoustic excitation. Both mapping paths skip these rows before port matching and report their shape pairs through `ignored_contacts`; this diagnostic denotes absent load, traction and work rather than ignored ground. Ambiguous or unsupported mappings are reported and never resolved by nearest-match guessing. A member pair may migrate between canonical port pairs within or across captures. Within a capture, each run retains its own mapped ports; across captures, migration starts a new friction segment without discarding the stable member-pair identity or resetting its impact latch. When a run's own geometry has no compatible port pair, the mapper may use the summary's unique canonical ports only if the run-to-summary position drift is within `capture_radius_m + graph_position_drift_m` and both port normals remain within `graph_normal_drift_deg` of the run normal. This bounded approximation covers missing first-positive-substep poses; the run's event position, normal and impulse stay unchanged, while ambiguity or drift beyond those limits remains an error.

`SensorsCfg.automatic_contacts` is opt-in and defaults to `None`. `AutomaticContactCfg` declares shape and body labels, external and ignored shape labels, one positive curvature radius per external shape, body-to-member position/quaternion transforms, an optional world-to-group frame, and the force, speed, duration, capture-radius, preload-window and frozen-graph drift policy values. Configuration validation refuses missing transform coverage, duplicate labels, external/ignored overlap, non-positive radii and invalid drift thresholds. An artifact may contain captures from multiple Newton worlds; application selects one world explicitly. The versioned policy persists the rotation, normal and position drift policy with the rest of the policy and rejects missing values rather than supplying defaults. Contact mapping first filters that world's acoustic members and ignores worlds whose contacts cannot involve them, such as an external-external-only world. Such a world preserves capture cadence without inventing contacts and does not require poses for nonmembers. Filtering an empty world likewise preserves the cadence without inventing contacts.

### Lifecycle and emitted contacts

Each canonical pair is classified independently with hysteresis. A candidate must satisfy the sustained-entry criterion before it emits a hold; a sustained pair remains held until either independent release timer reaches its threshold: continuous absence or continuously insufficient normal load. Satisfying one timer releases the contact even if the other is below threshold, and each timer resets only when its own condition is violated. Candidate expiry and release close the contact without turning it into preload. Threshold values are producer policy, not record semantics, and every transition is diagnosable.

For a canonical port pair, multiple shape-pair summaries contribute to the substep occupancy union before absence is evaluated. Occupied duration is the union's exact duration, and internal absence is the longest consecutive unoccupied substep run inside the occupied span. Aggregating per-shape longest absences by minimum is invalid because complementary shape pairs can cover one another. Every current summary supplies an exact occupancy mask; a missing mask is invalid evidence rather than a request for conservative absence bounds.

Version-4 impact rows are joined to the same capture and canonical unordered shape pair. The producer rejects duplicate runs, missing summaries, clock disagreement and inconsistent first-positive, peak or rise witnesses before advancing lifecycle state. Shape-pair occupancy is unioned within each canonical port pair before deriving maximal runs; an internal gap at least `macro_separation_s` ends one macro-run and permits a later impact. The earliest first-positive substep in each macro-run is the representative. All shape-pair rise impulses at that substep and port pair are summed before qualification, and the longest rise duration is used. Contributors to that substep must agree on midpoint, oriented contact normal and event-time member poses. The largest rise contributor supplies representative geometry, with the lexicographically smallest canonical shape pair breaking an equal-rise tie. Each resulting candidate carries the canonical port pair that mapped its own run. Within that macro contact, directed measured closing evidence may be taken from the representative or a later positive run of the same shape pair; the largest such value is used for classification. Later runs never supply rise/peak strength, and post-peak relative velocity is not closing evidence. When the capture contains one macro contact, each representative shape pair's measured cumulative normal impulse is summed once into a separate momentum-consistency witness. That witness never changes event impulse, duration or energy.

Peak impulse is a classification witness only. A representative qualifies when representative impulse, measured rise and measured peak normal force are finite and positive, not both members are static, and at least one threshold is reached: representative closing speed, measured rise impulse, or measured peak normal force. Peak normal force is the completed pair-substep peak impulse divided by the captured substep duration; representative and peak single-substep impulse thresholds no longer qualify. The rise impulse is the cumulative positive-run impulse through the first strict peak, not the pair's capture-total impulse; rise duration is the inclusive substep count from first positive through peak. A run starting at substep zero without an observed entering transition is left-censored: peak-force-only qualification is suppressed and diagnosed unless prior candidate state proves entry, while rise impulse or closing speed may still qualify. Strike time, position, normal and ports belong to the first-positive representative. Strike impulse and duration use the aggregated measured rise impulse and longest rise duration, and energy is `J² / (2 m_reduced)`.

The preceding force-qualified rule is schema-v4 semantics. Current v5 production adds the motion-first and actuation-specific witnesses below; v4 readability does not make those qualification rules current.

Impact onset consumption is latched per canonical member pair and macro-run. The lifecycle consumes only the first first-positive onset from every mapped port row for that pair in time order, without a global time-window deduplication. A later positive run in the same macro may complete that onset's measured closing evidence, but strength failure still evaluates the push outcome and consumes the onset. Once consumed as either `push_onset` or `impact`, micro-dropout, subsequent stronger candidates and port/pose drift cannot upgrade or restrike the same macro-run. Only macro release clears the latch. Friction keeps one track per member pair and uses the capture's earliest-mapped row as its representative; equal first-contact times are broken by canonical port order. This latch is independent of friction segment splitting, so measured friction work and slip continue while the onset remains latched. It does not alter the measured-event merge or prefix-causal extraction rules.

Schema v5 makes impact qualification motion-first. A closing witness alone is insufficient: the producer requires known member motion and a measured change on a passive member, with impulse/momentum consistency checked against the actuation-specific expected scale. Closing evidence is directed and measured at a positive run's first substep; separation speed and post-peak relative velocity cannot qualify an impact. Stationary body-state samples fall back to bounded event-pose finite differences. Tangential uniform sliding, constant normal velocity and sustained pushing without a transient velocity change emit `push_onset`, never an impact. Unknown motion remains a diagnostic and cannot be upgraded to an impact by force evidence.

The motion witness is selected by explicit member roles and event semantics. MotionView retains passive, static and actuated member sets; a missing motion record is never interpreted as an actuated role. Every member velocity change is projected onto the mapped row normal directed from canonical port A to canonical port B, independent of the raw Newton shape endpoint order. A free-free primary collision uses the macro momentum impulse together with an event-local passive momentum jump and the pair inverse-mass scale; post-peak tangential velocity need not point along the normal. A static-passive collision uses `J_macro / m_passive` with residual limit `0.5`. An actuated hand-object collision uses only the passive object's velocity change, compares it with `J_macro / m_passive`, and permits residual limit `1.0` for external hand work. The actuated hand's mass does not enter the expected scale. If a capture contains multiple macro contacts, its summary total cannot be assigned to one macro without inventing an allocation, so momentum consistency falls back to that candidate's measured rise impulse and never shares the capture total across macros. Sustained actuated pushing without the transient witness remains `push_onset`. A particular capture time or artifact identity never changes this classification rule.

```mermaid
stateDiagram-v2
    [*] --> Open
    Open --> Deferred: first first-positive onset
    Open --> PushConsumed: onset fails strength or motion
    Deferred --> ImpactConsumed: next capture confirms momentum
    Deferred --> PushConsumed: one-capture window expires
    PushConsumed --> Open: macro release
    ImpactConsumed --> Open: macro release
```

The deferred state retains one motion capture and the original contact-onset row. A consecutive capture either confirms only an impact at the qualifying candidate's first-positive time or emits a push backdated to the retained onset. A capture gap, absent next candidate or failed momentum check closes the deferral as that original push; it never starts another lookahead in the same macro-run.

Friction chunks retain producer ownership across transport. Each bounded chunk belongs to one canonical pair and stable producer segment over its half-open applied interval. Window splitting preserves source identity, activity/work accumulation and impact-latch continuity; it neither duplicates interval ownership nor resets the physical contact. Render consumes the shared bounded chunk contract and does not reconstruct producer windows or lifecycle history.

The producer emits two sustained-contact roles:

- **Object-object holds** connect acoustic members and participate in group construction.
- **External kinematic support contacts** carry measured load through a member's declared support boundary; they do not invent an acoustic ground object.

Ignored ground produces no acoustic contact. Transient collisions remain on the existing event path, keep their event timing and never become static preload. Automatic mode supports rigid point and area mapping only. Line/ring auto mapping, dynamic robot reaction, and soft/VBD contacts are explicitly unsupported.

### Automatic event attribution and isolation

Each automatic interval first selects its events and sustained holds under the half-open boundary rule. Active holds are screened with the existing point/area face-coincidence and normal-collinearity checks before attribution. An invalid hold and its measured preload evidence are excluded; the remaining valid holds keep the usual contact-capability and measured-preload requirements.

An event belongs to a valid active hold only when both name the same canonical member pair and either their exact unordered port pair agrees or a different port alias is justified by contact position. Exact port identity owns the hold without a separate position test; a different alias rebinds to the hold only when the event position is within `1e-9 m` of the hold's measured contact position, or its placed ported-face position when no measurement is available. A missing event position cannot justify an alias. Reversed aliases retain the physical force direction by reversing the contact normal when one is present. An unmatched event keeps its original contact and is routed by its endpoint members without rebinding.

```mermaid
flowchart TD
    EV["interval events<br/>half-open boundary selection"] --> MATCH{"same member pair and<br/>exact ports or alias position within 1e-9 m?"}
    HOLD["active holds + measured contact positions"] --> GEO{"hold face geometry valid?"}
    GEO -->|"no"| DROP["exclude invalid hold<br/>and its measured evidence"]
    GEO -->|"yes"| INDEX["exact port index<br/>single-valued 3D spatial index"]
    INDEX --> MATCH
    MATCH -->|"yes"| KEEP["attribute to active hold<br/>rebind alias if needed"]
    KEEP --> GROUPS["sustained groups<br/>measured preloads + existing face checks"]
    MATCH -->|"no"| UNMATCHED["retain original event<br/>route by endpoint members"]
    UNMATCHED --> REMAIN{"valid holds remain?"}
    REMAIN -->|"yes"| MIXED["valid sustained groups<br/>+ unmatched event"]
    REMAIN -->|"no"| EVENT_ONLY["event-only interval plan<br/>standalone endpoint components"]
    DUP["duplicate index key"] --> FAIL["immediate ambiguity error"]
    INDEX --> DUP
    MULTI["multiple positional matches"] --> FAIL
    MATCH --> MULTI
```

An unmatched event does not clear valid holds. Those holds still form sustained groups, while the event keeps its original timing, ports, energy and speed and is routed to the group or groups owning its endpoint members. Only when no valid active holds remain does the interval become an event-only plan compiled from the event endpoints; unrelated objects, contacts, loads, preloads and supports do not enter that compile-only scope. Invalid holds are excluded by geometry screening rather than admitted through a relaxed check.

The attribution index has one exact-port entry and one spatial-cell entry per valid active hold. Spatial cells use a side length of `1e-9 m`, and a cell holds at most one hold for a member pair: a duplicate exact port pair or occupied cell fails before event matching. Each event performs one exact lookup and, for an alias, at most 27 fixed neighboring-cell probes before the distance check. With single-valued cells there is no candidate-list scan, so geometry screening and attribution are `O(H + E)` in active holds `H` and events `E`; downstream group compilation remains separate from this bounded lookup cost.

### Manual declarations and precedence

Manual declarations are reserved for hardcoded glue, weld and bolt joints. They do not provide a general-purpose way to author arbitrary observed contacts. If a manual declaration exactly duplicates the automatic joint's identity, endpoints and definition, the manual declaration wins and the producer emits a duplicate diagnostic. If the two conflict, production fails with an error rather than silently choosing one. Telemetry-sourced holds and preloads are replaced by automatic evidence; already-automatic records are rejected to prevent double application. A local authored support junction suppresses a duplicate automatic external support at the same port.

### Coordinate frames

The observation carries one optional rigid `AcousticFrame` from the capture policy. Its origin is a world-space point and its orthonormal rotation maps world vectors into group coordinates; there is no scale or shear. An absent frame means identity. Automatic application round-trips this frame through the versioned artifact manifest and attaches it to the observation without changing its origin or rotation.

```mermaid
flowchart LR
    WORLD["world<br/>microphones · event.position_m<br/>registered anchors"] --> FRAME["AcousticFrame<br/>translate points · rotate vectors"]
    GROUP["group<br/>objects · ports · apertures"] --> CONSUME["contact geometry and radiation<br/>listener pressure"]
    FRAME --> CONSUME
```

Group object poses, contact ports and radiating apertures are group-space geometry. Microphone positions and orientations, `DiscreteStrikeEvent.position_m` and registered physical anchors remain world-space evidence. Consumers therefore transform positions as points, directions as vectors and orientations by rotation composition while preserving those distinctions; a microphone or event must never be interpreted as group-local merely because it participates in a group evaluation. The render entry creates the group-space event view once, and listener evaluation transforms microphone poses independently, so group-space source and anchor APIs do not apply the frame again.

### Event-time frames and preload windows

Every event-time `GroupObject` frame uses the body-pose sample from that event's own control-step end state. Poses are not interpolated across events and are not treated as continuous time-varying modes. Hold intervals still define the group timeline, while pose and contact identity select the compiled state. These end poses are separate from the pre-step pose association carried by solved contact evidence. Pairwise friction additionally carries explicit member pose tracks for each producer segment. Those tracks update radiation geometry only; measured traction and the frozen graph's modal traction maps remain in the same assembly/group frame. They are distinct from the event-time `GroupObject` frames used to construct interval groups.

Manual `group_impact` ignores `group_object_frames`. Moving member poses at event time therefore require `group_auto_measured=True`, the exact event frames and coherent measured preloads; supplying frames to the manual path does not enable moving event geometry. This restriction concerns group-member poses, not the independent microphone pose tracks used by moving-listener evaluation.

An automatic event with sustained contacts requires coherent measured preload windows. Each window contains complete consecutive control-step captures for the same world and contact state and ends at the event or its sampled capture end. An interior impact keeps its physical event time but uses its sampled capture-end state for poses, active-set selection and the preload-window endpoint; later captures cannot change that earlier event's window. Object-object and external-support loads in one window share that capture interval and frame convention. Window summaries integrate instantaneous solved wrenches over their actual control durations; no individual sample is treated as an impulse over the whole control step. Consecutive captures satisfy `after.time_s == before.time_s + after.duration_s`, using the following capture's duration so variable-duration windows remain valid. Window publication is atomic: all required rows and their provenance become visible together, and a partial window is never emitted. Missing captures, mixed windows, incomplete coverage, a changing active set or unsupported contacts reject the whole event window. A `capture_sequence` jump between otherwise consecutive control steps represents solver substeps and is not a capture gap; a `sample_index` or control-time discontinuity is.

Group compilation uses measured loads directly. Internal member-member Newton preloads are used only to linearize junction stiffness; they are internal forces and are never summed as external reactions. Only external-support reactions enter group equilibrium, compared there with member weights and declared boundary loads. No mode falls back to analytic statics or redistributes, rescales or rebalances Newton loads. Provenance, coverage and external-reaction force/moment residuals remain diagnostics only.

### Diagnostics and limits

Diagnostics report mapped and ignored shapes, unmapped or ambiguous contacts, unsupported mechanisms, candidate/sustained/released transitions, canonical-pair aggregation, manual duplicates and conflicts, telemetry replacement, missing captures, incomplete preload coverage and equilibrium residuals. A diagnostic explains a decision; it does not authorize a fallback.

The authored path keeps its line and ring junction support. Those capabilities do not extend automatic mode; neither path has an analytic preload fallback. The automatic contact contract adds no dynamic robot reaction model, soft/VBD contact adaptation, interpolated event-pose stream or transient-to-static conversion. Pairwise friction's explicit sample-aligned member pose tracks and the separate microphone pose tracks remain available for pose-aware radiation. Synthetic CPU coverage exercises automatic acquisition and application through production wiring, CUDA Graph capture, artifact save/load, offline mapping, measured-support/preload application and legacy group rendering. The [current verification layers](../regression.md#verification-layers) own automated checks and their scope. The formal desktop 562 Hz load-removal measurement remains pending.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        OBJ["authored objects<br/>id · scene · mass · pose"]
        HOLD["group_holds<br/>half-open intervals"]
        STRIKE["strike record<br/>both endpoint identities"]
        LOAD["group_loads<br/>declared boundary loads"]
        PRE["group_preloads<br/>required measured support-port loads"]
    end
    subgraph BUILD["Group construction"]
        CC["sustained-contact graph<br/>connected components"]
        MEM["group members"]
        COMP["compose<br/>namespaced elements · unique ports"]
        HAS{"measured preload supplied?"}
        COV{"complete support-port coverage?"}
        MEAS["measured preloads"]
        DIAG["force/moment residual diagnostics"]
        PROF["pre-load per contact<br/>→ Hertz tangent stiffness"]
        OBJ --> COMP
        HOLD --> CC --> MEM --> COMP
        COMP --> HAS
        PRE --> HAS
        HAS -->|"no"| REJECT["reject sustained-contact group"]
        HAS -->|"yes"| COV
        COV -->|"yes"| MEAS --> DIAG --> PROF
        COV -->|"no"| ERROR["invalid measured set"]
        PROF --> COMP
    end
    subgraph RUN["Compile and route"]
        BANK["compile_assembly<br/>state-keyed cache · immutable port_rows"]
        ROUTE["event → interval group + port or port pair"]
        PLAN["legacy group plan<br/>source-domain budget metadata"]
        COMP --> BANK --> PLAN
        STRIKE --> ROUTE --> PLAN
    end
    DIRECT["legacy direct source data<br/>once per clip · independent of bank silence"] --> OUT
    OUT["legacy sum<br/>listener pressure + independent 1m budget"]
    PLAN --> OUT
    OBS["microphone specs · true poses"] --> OUT
    PAIR["automatic pair sources<br/>signed bilateral port work"] --> LEDGER["modal_energy per object<br/>native forced ledger"]
    LEDGER --> AUTO_MIC["microphone pressure<br/>pure readout"]
    OBS --> AUTO_MIC
```

## A group is one contact set, assembled whole

The sustained records of one interval form an undirected graph on the objects they name, and each connected component is one group: its members, the contacts between them and the declared boundary loads acting on them. A chain is one group, and two blocks resting on one table are one group too, with the table as a single member. A contact record's direction says which face an event drives; it does not decide which group a member joins.

Every member contributes the elements of its own scene. Composition rewrites each element and port reference into the group's namespace — object, then element, then port. A group's identity is the escaped join of all its member ids, so an id containing a separator cannot alias a different component. Duplicate object ids, repeated `contact_ports`, self-referential contacts, undeclared ports and contacts on ports the scene has not opened for binding are rejected, never resolved by nearest match.

A scene states its support ports in its own frame: the places where another object may meet it. Port position, normal and direction remain local object coordinates for modal sampling, boundary recognition and pickup construction. A stated pose derives separate group-frame port coordinates for contact checks and boundary-load placement; it never rewrites the local modal geometry. Authored point or area holds must have coincident endpoint positions in the group frame, and the record's contact normal must be collinear with both group-frame face normals. The authored face normals need not use opposite signs, because existing support-port conventions differ. Radiating face position and normal are placed in the group frame, while listener evaluation uses the true world pose of each microphone; the legacy one-metre reference remains an independent source-domain quantity. The telemetry adapter retains abstract port pairing through an explicit compatibility switch, because those observations do not state relative placement; that exception does not apply to authored group timelines. A single object with no contact is the degenerate group and is what `assembly_impact` renders without direct radiation.

Each strike derives its collision law from the two endpoint ports: element materials and dimensions, the `GroupObject` mass, contact curvature and static flag. These are event-specific inputs, not a shape inferred from an object name. If the endpoint model cannot support a required capability, the group path raises an explicit unsupported-capability error. Missing curvature or contact geometry is not replaced by a guessed shape or size.

Inside a group, a member's own supports stay supports, a sustained contact between two members becomes a `contact` junction linearized at the pre-solved load, and a member resting on a body that is only a kinematic obstacle becomes a `support` junction with the same contact profile. A support on a rectangular rim point must state its local footprint; a footprintless rim point is rejected before compilation rather than left with a zero nodal map. Interior point and area foundations keep their existing forms. A pair of `line` support ports becomes a `line_contact` junction instead: a distributed spring whose stiffness per unit length is the series of the two faces' stated line stiffnesses, sampled at the line's own points. The line contact is what binds the rail slab to its baseplate and the baseplate to the bench, and it is not a point Hertz contact: it needs line stiffness but no Hertz curvature radius. The pre-load changes the modes only through the scene's own bearing formula.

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

## Static pre-resolution

A contact's tangent stiffness depends on the load it carries, so complete measured preloads must be known before the group eigensolve. Analytic statics is removed for both authored and automatic modes.

| | Collision force | Static load |
|---|---|---|
| Source | impulse divided by duration | stable pre-impact measured contact window |
| Duration | a few milliseconds | the whole sustained contact |
| Used for | the contact law and pulse shape of the strike | the linearized stiffness of the sustained contact, and therefore the modes |
| Magnitude | tens of times the weight | the supported load |

The two are not interchangeable. Hertz gives \(k \propto N^{1/3}\) and \(f\propto N^{1/6}\). When contact stiffness dominates and the load increases by tens of times, the frequency rise can exceed 60%: a tenfold load ratio gives about 46.8%, while twentyfold gives about 64.9%. Other modal stiffness reduces the shift. Static pre-resolution therefore never reads a strike impulse, and the render keeps the two force histories apart: one sets the modes, the other sets the excitation.

```mermaid
flowchart TD
    PRE["MeasuredContactPreload<br/>support-port loads"] --> HAS{"measurement supplied?"}
    HAS -->|"no"| REJECT["reject sustained-contact group"]
    HAS -->|"yes"| COV{"complete support-port coverage?"}
    COV -->|"no"| BAD["invalid measured set"]
    COV -->|"yes"| MEAS["measured pre-load per contact"]
    MEAS --> DIAG["external force/moment residual diagnostics"]
    DIAG --> K["k ∝ N^⅓"]
    K --> MODES["contact junctions<br/>→ group modes"]
    IMP["strike impulse"] -. "never enters" .-> K
```

A supplied measurement must name every load-carrying support contact in the group. Statics does not mix measured and analytic values within one group: incomplete coverage, unknown ports, duplicate entries or non-positive supporting loads invalidate the measurement instead of triggering a silent partial fallback.

For measured loads, statics compares the observed resultant force and moment with the resultant expected from member weights and declared boundary loads. The residual is diagnostic evidence of model mismatch, an omitted external load, a bad contact-to-port association or capture noise; it does not rescale or redistribute the measured preloads. Force and moment both use the `contact − external` convention over the complete three-dimensional wrench.

Friction is a per-contact Coulomb-cone diagnostic: each oriented contact must satisfy \(\lVert\mathbf F_{t,i}\rVert\le\mu N_i\). A resultant tangential check cannot replace it because opposite tangential forces can cancel while every contact slides. Authored and automatic measured paths share the same per-contact records; `slip` is their group-level summary and never changes the measured load, junction stiffness or rendered pressure.

Measured loads are never replaced by weight-derived reactions. Incomplete coverage, unknown ports, duplicate entries or non-positive supporting loads reject the group. Force-and-moment residuals against member weights and declared boundary loads are diagnostics, not correction inputs; a sliding contact is not linearized as static friction.

When any member is grounded, the group does not have the complete external free-body boundary needed to evaluate equilibrium. Its force and moment fields are zero placeholders accompanied by `residual_evaluated=False` and membership in `unevaluated_statics_groups`; they are not evidence of balance. Per-contact friction remains evaluated in that case.

The formal desktop 562 Hz load-removal measurement remains pending and is explicitly outside this change.

## A strike between two members is a relative drive

A port row is one-ended: it answers a force on one face with that face's motion. Inside a group both ends of a contact are members, so a strike between them drives the pair with the difference of the two rows — the relative motion at the contact — and each row keeps the sign its own face normal gives it. Driving only one side would drop the reaction and load the group with a one-sided force.

A strike whose two ports belong to different groups is the other case: each side is driven in its own group with its own sign, and both pressures come from the same event, so they stay coherent at each true microphone pose. Coherence is preserved per listener; it does not imply a fixed shared receiver or a one-metre intermediate waveform. A record that names one port only has no internal pair, and the group path rejects it for an internal strike rather than inventing the far end. The legacy single-ended path keeps today's behaviour for as long as it exists.

## Hold boundaries define half-open intervals

Hold start and end times automatically partition the clip into half-open intervals. An event exactly on a boundary belongs to the interval beginning at that boundary. Routing therefore selects the group that owns the event's port in the new interval, without a duration threshold or a per-event classification guess.

Every distinct interval group renders a complete, unfinalized clip buffer, including its decaying tail. Python prepares one shared read-only force-pulse and derivative table without full-clip audio, force or derivative dummy buffers, then submits one ordered bank job per group through `sdt_pbr_run_jobs`. C++ executes the batch under the fixed native scheduler and commits results only if every descriptor succeeds. The old group's complete clip and the new group's complete clip are added sample by sample; neither is truncated at the boundary. Gain, float32 conversion, finite-value rejection and normalized PCM clipping run once on the completed linear sum. This makes a group switch audible as the old modes continuing while new excitation enters the new modes.

```mermaid
flowchart LR
    T0["interval [t0, t1)<br/>old group"] -->|"boundary t1"| T1["interval [t1, t2)<br/>new group"]
    T0 --> PREP["one shared pulse + derivative table"]
    T1 --> PREP
    PREP --> OLD["old group bank<br/>complete unfinalized clip + tail"]
    PREP --> NEW["new group bank<br/>complete unfinalized clip + excitation"]
    OLD --> SUM["samplewise linear sum<br/>no per-interval limiting"]
    NEW --> SUM
    SUM --> BUDGET["legacy one pressure budget"]
    BUDGET --> FINAL["one final gain → float32 → finite → clip"]
```

The automatic pairwise ledger uses the same stable physical identity across a switch: the old bank continues decaying, the new bank starts at zero modal state, and cumulative radiated and loss energy is never reset. See the [render contract](../render/README.md#automatic-pairwise-modal-energy-ledger).

## Pairwise continuous friction

Pairwise friction is a separate radiating source, not a `hold` record and not a static-friction modification of the measured preload. Its measured tangential work and slip come from substep pair summaries; the offline producer classifies impact, micro-dropout and macro separation before constructing the source. Candidate-period work is retained, while an absent interval contributes zero new excitation. Occupied spans start at the first occupied substep of each summary, including after a leading gap, and release follows the configured absence or low-force timer. First-contact, promotion and release boundaries belong only to their canonical contact pair: unrelated pairs cannot split or retime a source. Each occupied row carries that capture's measured contact normal and midpoint together with its event-time member poses. Aggregation forms the canonical port-pair substep occupancy union and selects the earliest first-positive representative under the versioned impact rules above. If another shape pair occupies that same earliest substep with conflicting representative geometry, mapping rejects the summary rather than mixing times. When one member pair maps to several port pairs in a capture, friction uses the earliest-mapped row as its single representative while impacts retain every run's own ports. During an absent interval, the last measured geometry is retained for continuity while new traction and power are zero.

Strike excitation is impulse-authoritative. For the representative first-positive substep, normal impulse `J` is the aggregated measured rise impulse over each contributing shape pair's rise interval, and energy is `E = J² / (2 m_reduced)`. Schema v5 additionally requires measured member-motion evidence before this impulse can qualify an impact. Rendered impact speed uses the macro-local directed measured closing evidence when present and otherwise falls back to `|J| / m_reduced`; the fallback remains explicit in event provenance. The separate macro momentum impulse is used only for passive momentum consistency. Total capture impulse and accumulated tangential impulse still measure friction over the whole occupied capture. Strike duration is the longest contributing rise duration, not a same-substep representative impulse divided by duration or a contiguous occupancy span.

A source names two acoustic members and ports. Both sides must exist in the acoustic graph; an external support alone cannot provide the second radiating body. A stable `source_id` follows the canonical member pair across recontacts and sticky continuity, independently of port identity. `segment_id` identifies each producer segment and changes whenever either canonical port changes, group state changes, or frozen-pose drift crosses policy. A port migration therefore creates a new segment and graph without treating the continued contact as a new strike. Each sustained segment freezes its group graph and measured preload at its first capture, then applies equal-and-opposite vector traction at the two ports. Pose and contact drift are checked only at capture boundaries: default rotation limit is 15°, normal limit is 10°, and position limit is `max(2 * capture_radius_m, 0.001 m)`; exceeding any limit starts a new segment without a new strike. Render consumes measured traction and modal traction maps in the same frozen assembly/group frame while explicit member pose tracks update radiation geometry. The two ports record signed work on their respective modal owners; neither a shared source-work budget nor listener credit is created. The automatic pairwise path rejects `friction_direct` because no calibrated pressure-per-force coefficient or audited owner/work allocation exists. Default structural friction remains supported; impact direct radiation stays under its separate existing event-cluster allowance.

Isolated measured impacts and authored friction fallback compile only the contact components reachable from the event endpoints or source pair. All authored members and contacts in those components remain in the assembly; unrelated objects and their loads, preloads and supports are excluded from compile-only validation, metadata, banks and native jobs.

### Friction sleep and shared host windows

Friction activity is decided in the core track layer before graph planning. A source with no overlap with the audio clip, or with neither positive power nor nonzero traction in its overlapping samples, is skipped. Zero power with nonzero traction remains active. Skipped sources create no graph, bank, owner, energy audit entry or native job; clip-external silence is not an error. Prepared rendering and legacy credit/work consumption use this same activity decision, and render metadata reports friction as inactive when no friction source survives. Discrete impacts remain independent of friction sleep.

```mermaid
flowchart LR
    SRC["source tracks + clip"] --> ACT{"overlap with power<br/>or traction?"}
    ACT -->|"no"| SLEEP["skip graph · bank · credit · job"]
    ACT -->|"yes"| PLAN["frozen bilateral plan"]
    PLAN --> RENDER["active drive + one RT60"]
    PLAN -->|"listener available"| HIST["bounded retarded geometry history"]
    RENDER --> GAIN["CPU or device gain backend"]
    HIST --> GAIN
    GAIN --> TRIM["trim history to output span"]
```

CPU gain preparation owns the shared host retarded-window contract used by prepared friction drive trimming and designated for the device backend. The active-plus-RT60 output span and propagation-history margin are separate quantities. Bank and listener tracks use the same absolute geometry window and source offset; only the propagation prefix is trimmed before readout. The helper exposes the render span, bank/listener context, geometry start, offset and trim so later device integration can replace the gain backend without duplicating window rules. This host preparation does not change the automatic pairwise object-energy ledger or microphone independence.

```mermaid
flowchart LR
    SRC["pair source<br/>ports · traction · slip · work"] --> ROUTE["bilateral traction routing"]
    ROUTE -->|"same group"| PAIR["difference of vector port projections"]
    ROUTE -->|"different groups"| SIDES["opposite single-ended projections"]
    PAIR --> MODES["group modes<br/>boundary and edge conduction"]
    SIDES --> MODES
    MODES --> RAD["pose-aware radiation"]
    SRC --> WORK["signed port work<br/>one ledger per modal owner"]
    RAD --> LEDGER["vibration + radiated + loss<br/>modal_energy per object"]
    WORK --> LEDGER
    LEDGER --> MIC["microphone pressure<br/>pure readout · no credit"]
```

Tangential drive requires real vector traction channels and the corresponding in-plane, lever-arm or boundary coordinates. A normal-only port rejects it. SI material priors and measured load/slip set finite tangential stiffness and damping; measured traction, load, slip and power tracks drive the realization. Sliding uses measured slip and a dissipative tangential coupling; it is not silently converted to a static no-slip junction. The independent impact/friction path requires measured pair summaries; artifacts without them use the raw-contact hold/preload path rather than a compatibility conversion. Ambiguous port mapping and unsupported graph capabilities are errors when that path is present. The [modal-ledger render boundary](../render/README.md#automatic-pairwise-modal-energy-ledger) owns accumulation, group-switch continuity and microphone independence; its native forced SI drive and streaming ledger use the [current verification layers](../regression.md#verification-layers).

## Failure modes and limits

- Contacts inside a group are linear and permanent, like the `contact` junction they are built from. Lift-off dynamics, opening, and per-sample friction stay out of scope.
- A contact that loses compression within an interval is a new interval the scene states, not a runtime branch. The group is compiled for one contact set.
- Cost is one eigensolve per distinct group state, so sharing depends on identical members, poses, contact sets and pre-loads. A scene that moves a pose per frame invalidates the cache; a time key must not hide the compile.
- A load-carrying contact with no measured pre-load rejects sustained-contact compilation instead of being defaulted, and a non-positive supporting pre-load is rejected instead of zeroed.
- Incomplete support-port coverage is rejected rather than synthesized analytically. Missing evidence is always an error for sustained-contact groups. Resultant force/moment residuals remain visible diagnostics and do not alter the measured loads; telemetry without sustained-contact evidence uses the two-body path.
- A group with no audio-band mode is silent and legal, which is the empty-bank contract. That silence suppresses only the group's modal pressure; direct radiation from its events still renders. A group that was never built is an error.
- A `measurement` record has no port identity, so a group rejects it. A summary-free strike is legal when both endpoint identities are present and its energy comes from `DiscreteStrikeEvent`.
- Legacy/statistical public group/assembly/timeline paths keep the full-space `radiated ≤ input` budget as independent one-metre source-domain metadata. Continuous friction work and discrete impact energy are each counted once in that shared final budget, and listener channels retain their own energy/credit checks. Automatic pairwise audio instead records `modal_energy` per object/modal owner, with signed port work, vibration, radiated energy and physical loss. Its microphones are pure readout: no listener credit, budget-only reference render or shared pressure-budget gate applies. Both paths retain finite-value rejection and normalized PCM clipping as representation checks, and no one-metre waveform is converted into listener audio.
- Listener gains are materialized serially within each channel before native submission: static microphones supply fixed retargeted gains with internal stride `0`, and moving microphones supply per-sample gain tracks with internal stride equal to the sample count. The generic `sdt_pbr_run_jobs` ABI executes the work; oneTBB tasks never call Python. The [regression baseline](../regression.md#verification-layers) owns current verification.
- Listener scope is omnidirectional and free field, with no room reverb, occlusion or absorption. The online Log-Mel algorithm is unchanged, `RobotSourceSlot` remains silent, and statistical sources retain their power/coherence scheduler with required physical anchors. Ordinary canaries use the **current pinned golden** selected by [tests/sensors/pbr_engine/golden.py](../../../../../tests/sensors/pbr_engine/golden.py). The real desktop 562 Hz load-removal measurement remains pending.
- The legacy group switch is an explicit approximation: no state crosses between old and new groups, but both complete unfinalized clips are summed before one finalizer, so the old tail remains audible. The automatic pairwise ledger retains cumulative radiated and loss energy under stable member identity while the new bank starts at zero modal state.

## Relation to the single-object assembly

The single-object assembly is the degenerate group with no sustained contact and no direct radiation. `group_impact` extends that same compilation and routing model to authored N-object timelines; it does not add a second modal vocabulary or infer contact geometry from family names.

## Documents

- [Physics](../README.md)
- [Assembly graph](assembly_graph.md)
- [Scene definitions](scene_definitions.md)
- [Regression baseline](../regression.md)

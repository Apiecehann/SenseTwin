# Core contracts

One-sentence responsibility: define the engine-wide contracts that every other module may depend on, and depend on no engine module itself.

Under the [native execution contract](../README.md#native-migration-contract), core retains shared measurement definitions. Native numerical work includes frame transformations, contact work, friction motion and microphone response. Preserve the distinction between missing and unloaded measurements.

## Physical evidence for the unified graph

For full-spectrum trials retain a common physical clock, moving surface geometry and material correspondence across subdivisions. Distinguish [pair impulse constraints](contact_force.md#interval-loads) from static preload and independent imposed motion. A stationary `Fixed` boundary is a special case of `PrescribedMotion`. A disconnected optional port imposes no condition. Reject absent mandatory drives. The [compiler](../physics/assembly_graph.md#static-reference-and-support) resolves the selected mechanical directions.

The target contract distinguishes two inputs at each physical time. Solved contact evidence identifies a pair, its oriented ports, the measured action and its interval. A boundary submitted for coupling identifies the motion or free state still awaiting a reaction. Preserve physical identity across a change of solver, sampling grid or compiled layout. Keep the measurement frame, units, reference configuration and provenance with the evidence. A missing reaction carries no claim of zero force.

```mermaid
flowchart LR
    S[Solved pair] --> E[Timed evidence]
    B[Boundary awaiting reaction] --> E
    E -->|Known drive| D[Forced response]
    E -->|Unknown reaction| C[Coupled trial]
```

These roles describe the intended shared vocabulary. [Physics](../physics/README.md#unified-graph-design) owns the models and energy accounting. The current measurement paths below retain their individual contracts.

## Shared native binding

Core owns the synchronous batch descriptors and the numerical submission interface. Domain callers supply operation inputs and receive completed results or a native error. The binding keeps buffers alive until completion and reuses the loaded batch for the selected library unless the caller supplies one.

```mermaid
flowchart LR
    Domains[Acoustic domains] --> Numeric[Core numerical submission]
    Numeric --> Batch[Core batch binding]
    Render[Renderer] --> Batch
    Batch --> Native[Native job execution]
```

## Interval evidence

Core defines a versioned physical timeline shared by [audio](../../README.md#approved-interval-boundary), [physics](../physics/README.md#interval-models) and [render](../render/README.md#interval-execution). Preserve the two sides of each contact, their stable surface coordinates, the common wrench reference, the measured interval, validity and lifecycle. Distinguish a valid unloaded contact, separation and an unknown measurement. An episode reset ends continuity.

```mermaid
flowchart LR
    B[Raw batches] --> I[Ordered physical intervals]
    I --> M[Measured motion and wrench]
    I --> L[Surface identity and lifecycle]
    M & L --> H[Response model and interval solve]
    M -.-> D[Optional rigid work comparison]
```

Signed rigid work describes the prescribed motion. It is distinct from work done on the high-frequency system. Preserve its provenance for [comparison](../render/intervals.md#independent-energy-audit) without turning it into an excitation allowance.

## Microphone settings

Core owns the immutable acquisition model and its empirical reference in `microphone_model.py`. The [audio tier](../../README.md#standalone-acquisition) selects a model and applies channel overrides before capture.

```mermaid
flowchart LR
    Reference[Core reference model] --> Resolution[Audio channel resolution]
    Resolution --> Spec[Core microphone specification]
    Replay[Archived channel settings] --> Spec
```

## Point ownership

The observation carries ordered multi-source bindings on the session clock separately from the single-segment point event. An empty binding sequence indicates absent evidence. A measured silent increment retains its full clock even without projected sources. The model retains one immutable copy of the [producer evidence](../../README.md#point-ownership-adapter) per increment. A point keeps its measured orientation and signed work even when ignored. A world and unordered shape pair identify the physical interaction independently of source lifecycle and modal bank selection. The caller supplies only the current funding interval so replay context and decay cannot earn work twice.

```mermaid
flowchart LR
    O[Automatic observation] --> I[Increment]
    I --> R[Absolute source intervals with original shape pairs and ports]
    I --> M[World and member mapping with policy and pose references]
    R & M --> D[Detached projection against a frozen scene]
    I --> C[Ordered clock including empty steps]
    C --> P[Original point ordinals and signed work]
    P --> A[Active source and segment]
    P --> Z[Zero-power source and segment]
    P --> U[Ignored or outside funding interval]
    I --> G[Unoccupied lifecycle intervals without points]
```

Sliding and rolling work pair tangential loads with tangential midpoint motion. Keep signed rigid work separate from vibrational work. Generated voices may require measured dissipation as a model input.

### Coupled solve evidence

Validate units, finite values, orientation, geometry, timing, ownership, coverage, capacity and uniqueness before projection. Reject missing synthesis evidence that cannot be derived. A load and its equivalent representation share one owner under the [engine rules](../README.md#load-provenance). Retain certified support geometry with its original solve.

The producer may attest that one simultaneous contact solve covered the normal and friction rows of every participating point in a physical interaction. The attestation identifies the producer solve, capture, completed substep, world and unordered pair, and retains the exact ordered point evidence. Only verification against solved rows can establish this provenance. Matching clocks, ownership or work signs alone are insufficient. Core passes the optional evidence to [joint event feasibility](../physics/README.md#joint-event-feasibility).

```mermaid
flowchart LR
    R[Verified simultaneous rows] --> A[Interaction attestation]
    A --> F[Optional certified face]
    G[Independent support geometry] --> F
    F --> S
    P[Bound points and capture clock] --> A
    A --> S[Completed step]
    P --> S
    S --> V[Validated physical inputs]
```

Absolute sample positions tolerate up to 0.1 ns of endpoint rounding from cumulative capture times and session clock rebasing. The tolerance stays fixed as the session advances.

### Incremental normal evidence

A completed substep owns the measured normal impulse of each participating point once. The point retains signed work through compression and restitution. An eligible point without a friction lifecycle contributes only its normal channel. An ignored interaction or replay context contributes nothing. The point identity combines the capture, absolute substep interval and original ordinal. Contact continuity follows consecutive occupied steps of the same physical interaction. The interaction retains its first occupied time separately from [first compression eligibility](../../README.md#point-ownership-adapter), which is shared by all points at the opening of a substep.

```mermaid
flowchart LR
    P[Bound point] --> F[Owned friction and normal channels]
    P --> N[Eligible normal channel alone]
    F & N --> S[One measured increment per point]
    S --> T[Completed step on session clock]
    T --> H[Bounded history of references]
    H --> C[Classification at confirmation]
    R[Original rise intervals] --> C
```

Classification links to measured increments and supplies no additional impulse or work. A reconstructed drive must consume the same increment in place of the raw drive. A late classification cannot change a published increment.

## Signed contact work

The [audio producer](../../README.md#shared-contact-evidence) supplies contact measurements in a common world frame. Each point pairs the wrench on the first body with its motion relative to the second at the same location and physical time. The free couple excludes the moment already represented by contact point velocity.

```mermaid
flowchart LR
    E[Validated point measurements] --> L[Linear power along and across normal]
    E --> A[Angular power across and along normal]
    L --> W[Integrate over measured interval]
    A --> W
    W --> S[Signed normal, sliding, rolling and spin work]
```

Positive work returns energy to mechanical motion. Preserve both signs through aggregation over a physical interaction before computing any dissipative budget. The core has no dependency on a simulation backend.

## Mechanism evidence

Each canonical pair carries time-aligned sliding, rolling and spin evidence. Relative translational speed and angular speeds describe motion. Nonnegative dissipated work bounds excitation. The three contributions are additive and their total is a summary. Impact energy belongs to a separate event. Supply independent tracks and events to [render](../render/README.md#contact-drive).

```mermaid
flowchart LR
    W[Work and speed tracks] --> O[Observation]
    E[Impact events] --> O --> R[Render]
```

## Core ownership

```mermaid
flowchart LR
    CONST[constants] --> ALL[every engine module]
    SHAPES[shapes] --> ALL
    FLOW[flow] --> PHYS[physics stages]
    FLOW --> REND[render stages]
    FRAME["acoustic_frame<br/>world ↔ group rigid transform"] --> OBS
    OBS["observation<br/>contacts + coordinates + microphones"] --> PHYS
    OBS --> REND
    REND --> CHECK[validate group and robot slots]
    REC[contact_record] --> OBS
    REC --> PHYS
    REC --> REND
    FORCE[contact_force] --> OBS
    LAW[contact_law] --> EXT[extraction]
    LAW --> PHYS
    FRICTION["friction_stream<br/>bounded pair chunks + pair aggregation"] --> REND
    FRICTION --> PRODUCER["audio automatic-contact producer"]
    CAL[calibration] --> EXT
    CAL --> REND
    VAL["validation policy<br/>debug · release"] --> BOUND["public pose/plan boundaries"]
    BOUND --> PHYS
    BOUND --> REND
```

## Source ownership

| File | Owns |
|---|---|
| `constants.py` | Sample rate, air properties, gravity and the RT60 amplitude ratio. |
| `validation.py` | Debug/release validation policy shared by public acoustic boundaries. |
| `shapes.py` | Body shape and support-boundary vocabulary. |
| `flow.py` | `StageFinished`, the signal a staged computation raises to return its result. |
| `acoustic_frame.py` | `AcousticFrame`, the optional rigid world-to-group transform carried by the observation. |
| `observation.py` | `CausalSceneObservation`, the boundary payload physics and render read: authored objects and their contact timeline, required measured evidence for sustained-contact groups, optional assembly spec, the coordinate frame of group geometry, `MicrophoneSpec`/`MicrophonePose`/`MicrophoneFrame`, optional independent `ContinuousFrictionSource` records, and a provenance-only robot source slot. `DiscreteStrikeEvent` is one strike and the contact it caused; its measured-load, load-interval and port fields are views of that contact record. |
| `friction_source.py` | Immutable pair-segment identity and measured friction-track validation. |
| `friction_tracks.py` | Prefix-causal zero-order-hold resampling and immutable track handling. |
| `friction_stream.py` | Bounded friction chunk and pair-evidence contracts plus canonical contact-row adaptation and pair aggregation. |
| `contact_record.py` | One contact: its two ports, the direction it drives the ported body, its kind and its force history. |
| `contact_force.py` | `MeasuredContactPreload`, the required static-load evidence for sustained-contact group compilation and equilibrium diagnostics. |
| `contact_law.py` | Reduced modulus, curvature radius, Hertz duration and the Hunt-Crossley inversion used by extraction, granular scheduling and physics. |
| `calibration.py` | Pinned L40 solver calibration tables, loaded by SHA-256. |

## Contracts

- `CausalSceneObservation` is the boundary object. Producers fill it; physics and render only read it. Core declares the payload and depends on no physics module.
- Public acoustic boundaries validate once in `debug` mode and skip those checks in `release` mode. The default is `debug`; `SENSETWIN_PBR_VALIDATION=release` or `set_validation_mode("release")` selects unchecked boundaries. Internal render windows reuse trusted read-only pose views and do not repeat public validation. Release mode trusts caller-provided shapes, finite values and unit quaternions.
- `AcousticFrame` is a rigid, finite affine transform from world coordinates to group coordinates, with a world-space origin and an orthonormal `world_to_group_rotation`. Point and vector transforms are distinct: translation applies only to points. The observation's frame defaults to `None`, meaning identity, and group geometry uses group coordinates while microphones, strike positions and registered anchors remain in world coordinates. Core owns the frame contract; automatic-contact producers attach the capture policy's frame without moving listener or event coordinates.
- `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame` carry resolved microphone identity, true time-stamped world geometry and the aligned per-microphone sample clip. They describe listener input, not a fixed receiver constant. Core owns the [microphone contract](microphone.md); render owns direct listener evaluation.
- The observation's authored group timeline carries objects, holds, declared group loads and measured group preloads required for sustained contacts. These are inputs to contact-group construction and rendering, not a solver owned by core. Render validates their identities, timeline and pose/contact consistency at the boundary before dispatch; physics consumes the validated plan inputs.
- `MeasuredContactPreload` is stable pre-impact evidence indexed by support port. It must cover every load-carrying contact in a sustained-contact group; physics uses it directly and reports force/moment residuals. Missing evidence rejects that group, analytic statics is removed, and telemetry without sustained-contact evidence stays on the two-body path. Core never imports Newton or physics to fill missing loads.
- A minimal `RobotSourceSlot` reserves the source's object, port and time provenance (`source_id`, `object_id`, `port`, `time_s`, `provenance`). It records provenance only: this round neither resolves it into a contact nor synthesizes sound.
- An authored assembly spec selects the single-object assembly path. The graph is the model interface for new scenes; shape compatibility input belongs to the scene layer, never to group rendering.
- A contact record is the one statement of a contact. It names the two `element.port` references and the direction the contact drives the ported body; a contact that names a port must state that direction, because a port's own normal belongs to the face, not to the force. A telemetry contact names no port and is resolved by the body model it feeds.
- A measured contact carries its impulse, duration and peak force together or not at all; its load intervals are ordered in time. The all-or-none measurement summary is optional on a strike: without it the strike remains legal and may take energy from its `DiscreteStrikeEvent`.
- A contact record declares its kind. A strike states one impulse and no force history, a hold states a force history and no impulse, and a measurement states a load with no port identity. The kind is declared by the record's constructor, never inferred from a force or a duration, so no threshold can reclassify a sustained contact as a transient one. A strike owns the hold records that follow it, so each role travels as its own record instead of one packet whose meaning depends on which field a consumer reads. A payload the kind contradicts is rejected.
- The extraction producer splits a measured load packet where it is built: the bin that starts no later than the event becomes the strike's summary, and the bins that follow become hold records owned by that strike. No consumer decides which half of the packet it is looking at.
- A contact-group strike must name both endpoint identities. A summary-free strike may obtain event energy from `DiscreteStrikeEvent`; a measurement remains evidence and cannot supply a group junction.
- `DiscreteStrikeEvent.measured_load`, `.load_intervals` and `.port_id` are read-only views of its record, so no producer can set a force history the record does not hold. An optional stable `shared_event_id` links multiple radiation branches of one physical event; absent identity means independent processes, and neither equal time nor equal role implies coherence.
- `StageFinished` carries a result out of a stage instead of returning early through every caller.
- Contact-law primitives are shared so extraction does not need to import the physics plan compiler.
- The calibration table path resolves from the engine root; the SHA-256 pin is part of the contract.

## Continuous friction sources

Resampling compares audio ticks and measurements in the same time frame. For sample-aligned windows, the episode tick is converted to seconds before subtracting the window origin. This preserves half-open contact spans and ensures a measurement between ticks takes effect at the next tick, regardless of how captures are grouped.

```mermaid
flowchart LR
    Tick[Episode audio tick] --> Local[Window-relative comparison time]
    Origin[Window origin] --> Local
    Local --> Hold[Latest available measurement inside contact span]
    Measurements[Local friction measurements] --> Hold
    Hold --> Tracks[Audio tracks]
```

The observation may additionally carry independent `ContinuousFrictionSource` records. Each source names one acoustic contact pair, its causal sample-aligned contact geometry, measured normal load, tangential traction and power, slip and material identity. A stable `source_id` follows the canonical pair across recontacts; `segment_id` identifies the producer segment, including a change of acoustic port or compiled graph. Each `(source_id, segment_id)` identifies exactly one emitted source, so `source_id` alone is not unique. Positions and forces remain world-space evidence, while member and port identities address group-space acoustic geometry.

Automatic batches carry per-member start/end linear and angular motion. That evidence qualifies impacts before strike construction: known closing motion and passive-member change are required, while sustained velocity without a transient change remains a `push_onset`. The producer classifies explicit passive, static and actuated member roles and projects their motion along the canonical port-A-to-port-B normal. Core treats this as producer evidence crossing the observation boundary; it does not infer motion from force or synthesize missing motion. Bounded render windows retain absolute sample time and only the configured pre-roll/tail needed by physics and retarded listener evaluation.

```mermaid
flowchart LR
    SRC["continuous friction sources<br/>pair · ports · pose · traction · power"] --> OBS["CausalSceneObservation"]
    OBS --> PHYS["physics<br/>bilateral vector-port drive"]
    OBS --> REN["render<br/>automatic pairwise modal ledger<br/>legacy/statistical pressure budget"]
```

A stable `source_id` may span several recontact segments; each `(source_id, segment_id)` pair is unique. Tangential force and the source normal act on `member_b`/`port_b`, with the opposite reaction on `member_a`/`port_a`, matching the existing contact-record drive convention. Render adapts an authored hold to that source orientation even when its port pair is stored in reverse order; a missing hold normal falls back to the source normal. Source geometry declares exactly one world or body-local position track, and render reuses the shared contact-position adapter rather than assuming world coordinates. Optional member pose tracks state their frame explicitly; automatic producers use group-frame acoustic member poses, while other callers may provide world poses. Core owns immutable track validation and prefix-causal zero-order-hold resampling. The active render span retains the union of positive sampled power and nonzero sampled traction, so leading or terminal zero-power force remains visible to the renderer's funding audit instead of being trimmed away. Core does not classify contacts, join materials, compile graphs, choose material fallbacks or own energy accounting. The [render boundary](../render/README.md#automatic-pairwise-modal-energy-ledger) assigns automatic pairwise work to object-level modal ledgers and treats microphones as pure readout. Legacy pressure credit is diagnostic. The legacy global continuous channels remain available for older observations; they are not a substitute for pair identity in automatic acoustic mode.

The audio automatic-contact producer and render share the bounded friction chunk and canonical pair-evidence contract in `core/friction_stream.py`. Core owns row adaptation and aggregation; the producer owns window grouping, while render consumes only the shared contract. This keeps render independent of the audio producer and preserves one aggregation authority.

## Incoming and outgoing connections

Incoming: every engine module and the audio automatic-contact producer. Outgoing: none.

## Documents

- [Engine architecture](../README.md)
- [Contact record](contact_record.md)
- [Microphone observation](microphone.md)
- [Measured contact preload](contact_force.md)
- [Contact and modal formulas](physics.md)
- [Extraction](../extraction/README.md) · [Physics](../physics/README.md) · [Render](../render/README.md)

## Discrete point evidence

The pre-step velocity paired with solved impulse measures first-order work only. An isolated unit mass brought from unit speed to rest illustrates the distinction. The pre-step product is −1 J while kinetic energy changes by −0.5 J. For the [physics constraint](../physics/README.md#discrete-friction-work), the producer binds a validated clock increment to one source segment and one world and shape pair. It must additionally supply both end velocities at the same frozen contact arms in the same world frame.

```mermaid
flowchart LR
    P[Pre and post relative motions] --> M[Endpoint mean]
    M --> W[Signed impulse work per channel]
    I[Solved wrench and step duration] --> W
    W --> F[Physics]
```

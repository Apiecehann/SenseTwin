# Audio Tier (`sensetwin.sensors.audio`)

The audio tier turns contact evidence into listener pressure and causal Log-Mel observations.

## Graph observation target

The approved full-spectrum design routes the same physical input and read-only device options through live and offline observation. The entry point passes the complete physical scene to the [engine](pbr_engine/README.md#full-spectrum-contract). Mode selection, pressure thresholds and device bandwidth cannot limit internal dynamics. Window requests only select committed samples. Preserve physical history across disabled windows and reconstruct any required device history before resuming.

The task coordinator supplies the original clock, accepted segments, initial state, material and scene versions. Driver-only capture suffices when hearing, acoustic refinement and reaction forces cannot influence motion. Otherwise solve the trajectory-dependent part online. Offline generation requires neither recorded audio nor debug traces. Report missing evidence and incompatible versions. Keep original policy observations separate from [alternative receiver configurations](pbr_engine/physics/listener.md#read-only-observation).

For A04 and A05 the approved [graph migration](pbr_engine/README.md#unified-graph-target) preserves distinct physical, audio and observation clocks. Bind timestamped substeps and boundary motion to the declared scene. One-way collection can batch the known prefix through the requested deadline. Feedback requires each [physical step](../../sim/README.md#acoustic-step-coordination-target) to settle first.

```mermaid
flowchart LR
    L[Accepted live history] --> V[Validate identity and time coverage]
    D[New Bench archive] --> V
    V --> X[Causal extraction] --> R[Graph session]
    R -->|Committed arrivals| M[Microphone and Mel history]
    M --> O[Indexed observation]
    O -->|Delivery retry| O
```

Supply physical evidence to [extraction](pbr_engine/extraction/README.md#graph-input-target) and accepted input history to [Bench](../../envs/sim2real_bench/README.md#a04-and-a05-graph-migration). Keep the microphone, noise cursor and overlapping feature windows aligned with the [session checkpoint](pbr_engine/render/README.md#graph-session-target). Offline reconstruction starts without a live session or Newton callbacks. Require a fresh capture for incompatible or incomplete graph inputs. The existing summary and point formats below describe their own paths only.

## Approved interval boundary

The strict point session consumes [ordered contact intervals](pbr_engine/README.md#interval-synthesis) in live and replay observations. Other adapters below retain their own evidence contracts.

```mermaid
flowchart LR
    S[Simulation batches] --> A[Order by physical time and preserve gaps]
    V[Replay evidence] --> A
    E[Environment clock and bindings] --> A
    A --> C[Core interval evidence] --> H[High-frequency synthesis]
    H --> O[Pressure and causal observation]
    A --> D[Versioned recording]
    H -.-> Q[Independent audit]
    C -.->|Timing and provenance| Q
```

At each observation, consume the elapsed [simulation batches](../../sim/README.md#interval-capture) in time order, including quiet steps. Preserve the original measurements, geometry, validity and lifecycle separately from any predicted motion. Give [core](pbr_engine/core/README.md#interval-evidence) the same evidence on replay. Keep the observation clock independent of batch size, and advance each elapsed interval once across drains and retries.

Publish observations to [environments](../../envs/README.md#interval-observations), evidence to [recording](../../learning/recording/README.md#contact-evidence) and optional diagnostic results to [runtime](../../runtime/README.md#contact-audio-lifecycle). The [energy audit](pbr_engine/render/intervals.md#independent-energy-audit) has no control path into synthesis. Existing rigid work reports below describe only the macro side.

### Point continuity

Automatic audio substep capture uses point stream version 3. The raw stream includes both surface anchors and their solver frames, optional gap evidence with explicit availability, and separately partitioned invalid rows. Version 2 remains readable for legacy point playback. Interval replay requires version 3.

```mermaid
flowchart LR
    B[Validated clock and raw point evidence] --> D[Archive]
    B --> C[Point binding]
    C --> M[Measured loads and lifecycle]
    C --> F[Invalid contacts]
    M --> H[Last compatible measured surface state]
    H --> P[Short prediction]
    F --> P
    P -->|Up to 1 ms| S[Prescribed load renderer]
    M --> S
    S --> R[Accepted continuation]
    R --> H
```

Prediction transports the last compatible wrench with the moving surface and updates its application point from the two material anchors. Ambiguous histories and expired predictions supply no drive. A valid separation ends continuity. Unknown intervals preserve a continuing contact's onset without contributing measured impulse or rigid work. The renderer advances stored vibration and other sources throughout. A failed observation leaves the opening available for retry.

## Contact audio

Grouped contact replay uses measured interval boundaries to align observation windows and publish audio. A capture index identifies the interval, while elapsed time comes from the capture clock so unequal durations preserve the same audio boundaries as individual replay.

```mermaid
flowchart LR
    Captures[Timed captures] --> Groups[Bounded capture groups]
    Groups --> Clock[Measured core and context boundaries]
    Clock --> Audio[Observation audio samples]
    Audio --> Apply[Streaming contact application]
    Groups --> Apply
    Audio -->|First sample time| Local[Local friction timeline]
    Apply -->|Measured friction times| Local
```

Live and replay friction use the first audio sample of the observation window as their common origin. Measurements keep their fractional timing relative to that sample, so a measurement between ticks can first affect the next tick.

### Session balance and debug comparison

`strict_session.py` accumulates the [vibration balance](pbr_engine/render/intervals.md#independent-energy-audit) from rest across committed intervals. The report separates signed normal and friction work, parameter work, contact loss and storage, modal loss and storage, radiation, residual and numerical tolerance. It counts the interaction between a contact spring and its banks once, inside the system. It continues through separation and free decay. Multiple microphones share the same report.

Enable the optional connected-system audit on the strict renderer to inspect the latest committed observation and check the session after publication. `system_audit.py` groups banks by physical links active during each substep. A later link in the same native batch cannot combine earlier balances. A spring removed at the opening has a separate release balance so its former endpoints can decay independently. A spring expiring inside a substep belongs to that substep's coupled system through release.

```mermaid
flowchart LR
    M[Accepted bank and link evidence] --> G[Current connected components]
    M --> R[Springs removed at opening]
    G & R --> B[Local work, storage, loss and radiation]
    B --> C[Check each balance and loss sign]
    C --> O[Latest observation and session counts]
    O --> P[Explicit post-commit check]
```

Each component uses its own opening storage, signed port work, stiffness changes, decay and closing storage. The diagnostic preserves the first failed balance even if errors cancel in the totals or subsequent observations. Missing evidence leaves the check unavailable. The check can report a proven failure independently of gaps elsewhere. Disabling it skips component accounting and retains the ordinary session totals.

`transfer_audit.py` owns an optional debug comparison, disabled by default and independent of the [rigid work report](#rigid-work-diagnostics). Supply independent mechanical evidence for an isolated interaction. Match world, pair, capture, elapsed samples, frame, sign convention and energy boundary. Account for external work, the change in recoverable storage and uncertainty when estimating the upper bound on mechanical energy transferred. Only a proven excess of signed vibration input including parameter work can fail an explicit check after commit. Missing, mixed, ambiguous, predicted or faulty evidence leaves the comparison unavailable.

```mermaid
flowchart LR
    S[Committed interval] --> V[Signed vibration input]
    E[Independent mechanical evidence] --> M{Comparable interval}
    S --> M
    M -->|No| U[Unavailable]
    M -->|Yes| B[Mechanical upper bound]
    B & V --> D[Explicit debug check]
```

### Rigid work diagnostics

General collection, Sim-26 and replay select the same read-only report independently of evidence recording. The [engine](pbr_engine/README.md#load-provenance) receives identical synthesis inputs at every level.

```mermaid
flowchart LR
    E[Timed evidence] --> S[Stage synthesis]
    S -->|Accepted| C[Commit motion and publish pressure]
    S -->|Failed| X[Discard staged interval]
    E -->|Archive enabled| A[Raw archive]
    E -.-> D[Optional signed rigid work]
    C -.->|Commit once| D
    D --> R[Pair totals or substep report]
```

- `off` skips rigid work reductions and trace storage. Capture and the vibration ledger remain active.
- `summary` accumulates signed normal, friction and net rigid work by contact pair.
- `trace` records committed substeps once, including on retry. Distinguish zero load from separation and report unknown contact status when geometry is insufficient.

Report missing diagnostic evidence as unavailable. Evaluate synthesis coverage separately. Positive rigid work cannot quantify upstream error or change a drive. Upstream artifacts can affect loudness even when the acoustic balance closes.

### Solve provenance

The automatic adapter binds the [recorded solve](../../sim/README.md) to the capture clock and ordered measurements. The archive preserves solver row order and checks verified increments against their capture checksums. Optional [planar support evidence](../../sim/physics.md#planar-support-evidence) describes the original solve without modifying loads.

```mermaid
flowchart LR
    C[Verified export and control clock] --> I[Sealed point increment]
    I --> A[Archive] --> V[Validate identity and coverage]
    I --> V
    V --> A1[Bind friction or select normal channels]
    A1 --> B[Separate unloaded proximity from solve participants]
    B -->|All participants verified in one solve, world and shape pair| S[Core coupled solve]
    S --> F[Retain available geometry]
    B -->|Incomplete proof| P[Keep individual point evidence]
```

The binding carries the last measured solver endpoint into the next capture after validating it against the control clock. Within one substep, world and shape pair, a verified participant lets the binding set aside unsolved rows with exactly zero force and torque. Their original ordinals, measurements and lifecycle evidence remain available on every channel selection. Any unsolved participant applying a wrench prevents a coupled claim.

### Member pose evidence

Optional Newton integration evidence follows the same registered body selection, solve seal and frozen clock as opening poses.

The automatic audio adapter selects registered bodies from the Newton frame history before spooling. Each point uses its own step's opening frame. The separate control endpoint can establish final placement only. Moving evaluation requires complete frozen evidence even for quiet members. Missing, mistimed or inconsistent tracks require recapture.

```mermaid
flowchart LR
    D[Newton drain] --> R[Select registered bodies]
    R --> C[Bind to point clock]
    C --> A[Archive] --> V[Validate]
    C --> V
    V --> B[Frozen point binding]
    B --> S[Paired solver endpoints and integration evidence]
    B --> P[Step opening poses]
    B --> E[Control endpoint]
```

### Point ownership adapter

`automatic_contact_point_motion.py` prepares the measured alternative for independent members with a fixed mechanical model. It requires solver frames throughout the interval, including silence. The next solver input closes each step except the last, which closes at the recorded control endpoint. A resolved moving microphone needs measured world positions at each step boundary relative to the observation origin. A sparse control track cannot establish intervening motion. Explicit world microphones can supply a fixed diagnostic readout. The stationary adapter below handles sustained constraints.

```mermaid
flowchart LR
    O[Complete selected world] --> A[Compile independent members once]
    F[Raw solver frames] -->|Normalize rotations once| S[Measured step openings]
    S --> P[Place authored ports]
    S --> T[Pair adjacent poses]
    E[Normalized control endpoint] -->|Validate and preserve| T
    M[World microphone evidence] --> T
    A & P & T --> R[Stage each completed step]
    R --> V[Verified motion and pending arrivals]
    V -->|Require exact continuity| R
```

`automatic_contact_point_scene.py` builds a detached scene for the selected world from the complete member inventory. All available step frames and both snapshots of every core capture must agree in the effective group frame. A change of member placement, partial constraint coverage or missing ownership fails before rendering. The same stationary contract applies across accepted intervals. Unloaded members keep their banks through quiet captures. Constraint timing uses the absolute observation origin. Measured loads must already be available at the opening and their constraints must span the entire interval. Stationary microphone tracks supply world poses unless the caller selects separate diagnostic receivers.

```mermaid
flowchart LR
    C[Frozen identities and poses] --> W[Place all members in the selected world]
    O[Observation members and constraints] --> W
    W --> G[Compile connected components once per interval]
    G --> S[Stationary scene with world microphones]
    S --> P[Point interval renderer]
```

`automatic_contact_point_stream.py` stages the impact history for a complete observation and passes its absolute core bindings, original ports and frozen scenes to the [point renderer](pbr_engine/render/README.md#detached-trial-continuity). Callers retain the last accepted step for continuation or retry. Optional original confirmations classify measured impulses in their capture. Legacy event audio stays outside this path.

```mermaid
flowchart LR
    O[Observation core] --> M[Map each capture]
    P[Last accepted step] -->|Impact history| M
    P -->|Motion| R[Render every completed substep]
    M --> R
    R -->|Entire interval accepted| A[Pressure, evidence and next state]
    R -->|Failure| D[Discard staged interval]
```

For detached trials, `automatic_contact_normal_ports.py` identifies bilateral interactions from the capture registry and the frozen group's authored support ports. Ignored shapes and contacts within a member remain inactive. Inconsistent identities stop the trial even for unloaded points. Each unclaimed load must match the original position and normal under the automatic contact policy. Unavailable bilateral ports and ambiguous geometry stop the trial. The [renderer](pbr_engine/render/physics.md#fixed-point-histories) receives oriented port references and the corresponding bound increments.

The stationary and measured point adapters accept indexed triangle meshes by capture shape, aligned with the selected element in member coordinates. The asset supplies the local vertical side and may restrict the eligible edges. The adapter discovers [mesh candidates](pbr_engine/physics/README.md#mesh-support-candidates) once per shape and prepares a member copy over the complete interval. Each compressed, unclaimed bilateral measurement on a supplied shape must match one candidate. Missing or ambiguous matches stop preparation. Existing point and area ports participate in the usual ambiguity checks. Each generated port is eligible only for measurements that established it on that shape.

Coincident observations can share a geometric port while retaining distinct forces and arms on the shared trajectory. Friction-owned points retain their original references. Detached points and unloaded rim portions contribute no pressure. Summary mapping alone cannot establish a bearing range.

```mermaid
flowchart LR
    Step[Solved interval] --> Select[Select unclaimed compressed points by shape]
    Pose[Stationary pose or measured substep opening and capture frame] --> Local[Transform into member coordinates]
    Select --> Local
    Mesh[Aligned shape mesh] --> Fit[Match mesh candidates]
    Local --> Fit
    Fit --> Member[Member copy with measured point ports]
    Member --> Mapping[Shape restricted support mapping]
    Step -->|Original loads| Mapping
```

The automatic impact adapter emits [normal increments](pbr_engine/core/README.md#incremental-normal-evidence) from original point forces at each completed substep for eligible physical interactions. Unloaded proximity preserves occupancy while leaving the first compression eligible for [pulse reconstruction](pbr_engine/render/intervals.md). All points of an interaction share that first positive substep. A subsequent zero load or invalid measurement preserves the onset across captures. After an unknown interval, the adapter requires evidence of separation before allowing a new pulse.

Classification is independent of reconstruction. The adapter retains one preceding capture because the detector can defer confirmation by one capture. Each contributing shape pair keeps its own rise interval. Missing measurements, inconsistent impulse totals or duplicate rise claims fail before cursor publication.

```mermaid
flowchart LR
    B[Core binding] -->|Unclaimed bilateral point| G[Check member identities]
    G --> Z{Force and free couple both exactly zero?}
    Z -->|Yes| U[Retain point and timing without a drive]
    Z -->|No| M[Match physical point geometry to frozen ports]
    U & M --> N[Eligible normal observations]
    B -->|Friction owned| N
    N --> I[Completed substeps]
    I -->|First compression after separation| P[Eligible for pulse reconstruction]
    I --> H[Current and previous references]
    D[Motion detector] --> R[Original shape rises and capture of confirmation]
    H & R --> V[Verified classification only]
```

Automatic application binds each point-bearing capture to its original absolute friction rows before continuous source projection. Grouped windows bind only core captures, so overlapping context cannot claim work twice. The transport leaves playback unchanged. Rows may carry capture-wide shape lists. Measured pairs identify contributors at each occupied step. Without pair evidence each listed pair must have points at every occupied step. Missing contributors, inconsistent bodies, partial occupied steps and competing claims fail the join.

```mermaid
flowchart LR
    C[Capture clock and points] --> J[Join by world, unordered shapes and whole substep]
    M[Measured pairs] --> J
    F[Original friction rows] --> J
    J --> B[Immutable point ownership]
    R[Resolved registry and effective geometry policy] --> B
    P[Capture identity maps and body poses] --> B
    B --> O[Observation]
    J -->|After binding| S[Continuous source projection]
    S --> O
```

`automatic_contact_point_context.py` attaches the selected world, resolved identities, pose evidence and port-derived matching limits to the [core bindings](pbr_engine/core/README.md#point-ownership) before publication. Online and replay use the same adapter, including during measured silence.

### Shared contact evidence

`strict_session.py` offers an opt-in measured point renderer for independent moving members. Each live or [replay](../../learning/visualization/README.md#contact-replay) episode starts with a fresh session. A complete control interval must cover every pressure sample for every observed microphone. Missing poses, unsupported constraints and failed work checks abort the trial. Pair summaries and projected sounds never add a second drive.

```mermaid
flowchart LR
    A[Accepted state] --> T[Trial interval and scene]
    T --> P[Measured point solver]
    P --> M[Ordered pressure and causal Mel]
    M --> S[Publish whole interval]
    S -->|Success| A
    S -->|Failure| D[Discard trial]
```

Each live or replay session can receive its own renderer from `online_pbr.contact_renderer`. An explicit [modal resolution](pbr_engine/render/README.md#contact-resolution) affects that solve alone. Both sessions default to the full authored basis. A replay can therefore use full resolution after a reduced live solve without recapture.

Online sensing and automatic replay share the interval clock and application state in `online_pbr.py`. They translate the capture clock into episode time without modifying the evidence, use the two observed boundary poses and advance one control interval per render. Sample boundaries round the sum of accepted simulation durations at 48 kHz, including unequal intervals. Wall time and processing delays have no role in that clock. A repeated live read returns the last pressure block without advancing either the renderer or the causal Log-Mel overlap. A new episode requires a fresh session.

The audio tier owns automatic contact batches, evidence validation and replay. General collect and Sim-26 retain their own scene setup. Both can supply the same physical increments through the simulation adapter, which owns solver conventions and timing.

```mermaid
flowchart LR
    S[Simulation adapter] -->|one control interval| V[Validate increment]
    V -->|original precision| A[Evidence archive]
    A -->|replay| V
    V -->|ordered point measurements| C[Core contact work]
    C -->|signed work| R[Stateful rendering]
    R -->|current pressure| O[Listener observations]
    click C href="pbr_engine/core/README.md"
```

The archive reader offers a single pass for transactional rendering. It checks the declared evidence before processing, validates batches in order and confirms total duration on exhaustion. Consumers that expose feature blocks immediately retain a separate preflight check.

The strict path requires coverage of every scheduled substep, including measured empty intervals. Capture preserves the full point measurements needed for the highest supported precision regardless of online settings. Replay checks the same evidence requirements independently of file version. Missing measurements require recapture. Pair summaries alone cannot recover signed work. The session supplies its next expected interval and advances only once per accepted increment. A quiet input can still have a ringing output.

The runtime binds measured substep durations to the control clock before exposing the live batch. The main archive declares a separate, ordered point stream for the whole capture. Each increment retains its native array precision, including empty point sets. Point stream version 2 requires both endpoints of world-frame relative linear and angular motion at the [same frozen contact geometry](../../sim/README.md). Earlier point streams require recapture because a later contact may have a different reference point. Replay validates continuity and coverage before returning each batch. Capture retains the number of measured points at each scheduled step, including empty steps. Replay checks these counts against the point stream and matches measured pairs by step, world, shapes and bodies. Several points may belong to one pair. Unloaded points can survive pair filtering. For earlier captures without separate counts, pair summaries establish the step count and the capture sequence covers quiet intervals. These earlier archives cannot prove the original multiplicity of a surviving pair. Strict replay requires both the declared point stream and its measured pair sidecar, with at least one control interval and a total duration matching the observation to the nearest audio sample. Summary-only archives remain readable for inspection and require recapture for strict replay. Reset discards unpublished point measurements and restarts the session cursor.

### Existing summary transport

Simulation supplies solved work and motion to the automatic-contact producer. [Bench](../../envs/sim2real_bench/audio_events.md) binds its own detected impacts and measured work directly to PBR voices. The automatic-contact adapters join evidence by world, pair and time, preserving each impact once with its measured position and energy even during friction. If a later capture completes a pending impact, streaming application schedules the strike at the confirming rise peak in the unpublished interval. When the impulse threshold requires a whole summary, the last contributing occupied substep determines availability. The measured onset remains available for audit. Grouping captures into larger reader windows leaves this schedule unchanged. Split intervals partition work. When detailed substeps are available the summary checks their work without contributing additional energy. Summary-only captures use measured totals and occupancy.

Streaming application clips each validated friction interval at the observation start and omits intervals that have already ended. Measurement times retain their relative positions, so the last measurement before the boundary can drive the first audio sample even when clock rounding places it just before the window.

The current summary reader accepts v6 automatic contacts and, when recorded, v2 solved substeps. Both require complete sliding, rolling and spin work and motion evidence. These formats alone lack the point measurements required for strict replay.

Submit aligned sources to the [PBR engine](pbr_engine/README.md#contact-synthesis). Online observations and training use causal Log-Mel from digitized microphone samples. Replay and export use the same synthesis contract. Missing required PBR inputs or render failure must surface explicitly. Neither WorldSonus nor generated noise substitutes for a failed render.

```mermaid
flowchart LR
    S[Solved contacts] --> J[Evidence join]
    I[Impact events] --> J
    D[Recorded contacts] --> J
    J --> P[PBR] -->|Pa| A[Acquisition] --> M[Causal Log-Mel]
    P --> W[Listener audio]
    J --> T[Coverage diagnostics]
```

## Legacy telemetry

The optional simulation source and device sampler expose diagnostic spectra. `audio_diagnostics.py` validates scalar trace inputs. Scalar force and speed traces cannot supply policy or recording features.

Collection and replay use bounded windows or a stateful render session. Authored assembly graphs and physical reference tracks for explicit neural postprocessing remain separate products.

## Audio renderer strategies

Each named audio entry registers a microphone. Physical contact synthesis and separately requested neural postprocessing have distinct products.

The kit stereo rig uses two ordered world-frame microphone entries, `left` and `right`, with `renderer: pbr`. The scene's acoustic observer derives `MicrophoneSpec` and `MicrophoneFrame` from those entries and their resolved runtime poses. It does not own a parallel microphone registry.

```mermaid
flowchart LR
    ENTRIES["placed microphones"] --> RESOLVE["audio entry resolution<br/>ordered microphone identity"]
    POSES["resolved runtime world poses"] --> OBSDATA["CausalSceneObservation<br/>specifications · poses · frames"]
    RESOLVE --> OBSDATA
    WS["WorldSonus<br/>explicit --dub-audio opt-in"] --> DUB["neural Foley product"]
    PHYS["physical reference audio<br/>physical.wav + peak controls"] --> WS
    SAME["same-run measured sidecars<br/>observation + automatic contacts"] --> APPLY["apply automatic contacts"]
    OBSDATA --> APPLY
    APPLY --> PBR["Measured point solver"]
    PBR --> WAV["audio/rendered.wav"]
    PBR --> MP4["video_pbr.mp4"]
    PBR -->|Pa| ADC[Microphone acquisition] --> DATA["causal Log-Mel observations"]
    click ENTRIES href="#contracts"
    click RESOLVE href="#contracts"
    click OBSDATA href="pbr_engine/core/README.md"
    click SAME href="../../runtime/README.md#same-run-pbr-audio-collection"
    click PBR href="pbr_engine/render/README.md"
```

For collection, runtime owns capture, validation and finalization order; the receiving lifecycle is documented in [runtime](../../runtime/README.md#same-run-pbr-audio-collection), and the public flags are in the [CLI](../../runtime/cli.md#audio-renderer-selection). PBR consumes the same-run acoustic observation and automatic-contact evidence without WorldSonus or manual event/PCM edits. Live features, replay features and automatic WAV export use the same measured point solver with independent session history. Each session retains a bounded ledger of verified modal work, loss, radiation and terminal storage for [replay reporting](../../learning/visualization/README.md). The dataset stores causal PBR Log-Mel patches and exports the reference waveform separately.

WorldSonus computes peak controls from the stereo PBR reference in `audio/rendered.wav` and writes `audio/worldsonus.wav` separately.

## Evaluation and per-step use

For online contact features, render the current core without future samples. Compiled rigid bank templates use a bounded `ByteLRU`, so repeated control-step impacts can reuse preparation without sharing mutable acoustic state. The [render boundary](pbr_engine/render/README.md#per-step-rendering-boundary) owns scheduling and reuse; full-clip collection and replay still use the bounded streaming session.

```mermaid
flowchart LR
    STEP["control step"] --> CORE["current PBR core"]
    CORE --> FEATURES["causal online features"]
    FEATURES --> NEXT["next control step"]
    CORE --> STATE["carry modal state"]
    CORE --> CACHE["bounded compiled-bank reuse"]
    CORE --> AUDIO["pressure result<br/>sync or async consumer"]
    click CORE href="pbr_engine/render/README.md#per-step-rendering-boundary"
```

The approved stage-3 listener architecture extends the existing `kind: audio` with `bind`, `pos` and `rot`, allowing multiple named microphone instances. The runtime records each microphone's true world pose, and offline PBR consumes microphone specifications, poses and frames through `CausalSceneObservation`. `render_spatial_48k` returns `(n_mics, n_samples)` in stable entry order; the existing mono renderer remains the static one-microphone path.

The offline engine can also receive raw Newton contact-force snapshots through `newton_contact.py`. The legacy adapter maps solver-substep contact manifolds onto the support ports declared by a PBR scene and produces measured static preload evidence. It preserves the solver's contact-midpoint torque reference rather than translating it to the centre of mass. Production joins solved substeps with separately sampled end poses for live and recorded synthesis. Task force aggregation remains independent.

```mermaid
flowchart LR
  T["Scalar force and speed"] --> D["Diagnostic traces"]
  A --> LIVE["Streaming contact application"]
  LIVE --> CORE["Current PBR core"]
  CORE --> M["Causal microphone patches"]
  CFG["kind: audio instances<br/>bind · pos · rot · renderer"] --> RES["audio entry resolution"]
  SIM["runtime frame transforms"] --> POSE["true world MicrophonePose"]
  RES --> SPEC["MicrophoneSpec"]
  SPEC --> OBS["CausalSceneObservation<br/>microphone specs · poses · frames"]
  POSE --> OBS
    N["Solved substeps and control-step snapshots<br/>+ separate end-state pose samples"] --> A["automatic-contact runtime<br/>bounded state · versioned artifact"]
  A --> OFF["offline producer<br/>mapping · lifecycle · canonical pairs"]
  L["legacy solver-substep trace"] --> LA["legacy newton_contact adapter<br/>measured-preload bridge"]
  OFF --> OBS
  LA --> OBS
  OBS --> P["render_spatial_48k"]
  P --> AUTO["automatic pairwise<br/>object/modal-group energy ledger"]
  P --> OLD["Legacy source and listener diagnostics"]
  AUTO --> MIC["microphone pressure<br/>pure readout"]
  OLD --> MIC
  MIC --> W["SonicBench renders and WorldSonus conditioning"]
  click OBS href="pbr_engine/core/README.md"
  click P href="pbr_engine/render/README.md"
  click AUTO href="pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
```

## Source ownership

| Concern | Files |
|---|---|
| Optional device-resident vibration/audio source simulation; no ring or Log-Mel | `sensetwin/sim/audio/` |
| Device-resident source-frame ring and Log-Mel sampling; no excitation or spectrum synthesis | `sampler.py` |
| Device-only tensor access and placed-microphone pose resolution; no host tensor reads | `device.py`, `pose_device.py` |
| Microphone state, diagnostic traces and pressure-derived features | `audio_sensor.py`, `audio_diagnostics.py`, `online_pbr.py`, `online_stage.py`, `audio_entry.py` |
| Offline physical acoustic synthesis and listener evaluation | `pbr_engine/` |
| Newton contact-to-PBR adaptation: legacy measured-preload bridge and automatic-contact runtime/producer | `newton_contact.py`, `automatic_contact_*.py` |
| Automatic-contact public records and their shared value validation | `automatic_contact_model.py`, `automatic_contact_model_validation.py` |
| Versioned artifact constants, manifest serialization, numeric row codecs and cross-row validation | `automatic_contact_io_schema.py`, `automatic_contact_io_manifest.py`, `automatic_contact_io_rows.py`, `automatic_contact_io_validation.py`, `automatic_contact_io_validation_evidence.py`, `automatic_contact_io_validation_order.py` |
| Motion-first impact-run validation, shape-pair occupancy union, macro-local measured closing/impulse aggregation, explicit member-role motion confirmation, bounded onset/lookahead state and strike construction; no artifact IO or friction lifecycle state | `automatic_contact_impact_evidence.py`, `automatic_contact_impact_macro.py`, `automatic_contact_impact_motion.py`, `automatic_contact_impact_onset.py` |
| Lazy artifact readers, bounded contact windows, streaming apply and ordered event/friction sinks | `automatic_contact_io_reader.py`, `automatic_contact_stream.py`, `automatic_contact_stream_apply.py`, `automatic_contact_impact_stream.py`, `automatic_contact_friction_stream.py` |
| Offline ObjectFolder/AudioNet and modal oscillator voices | `audio_object.py`, `audio_modal.py` |
| Offline synthetic voices: impacts, pouring, bubbles | `acoustics.py`, `audio_pouring.py`, `audio_bubbles.py` |

## Contracts

**Audio entries are placed microphones with an offline strategy.** The existing `kind: audio` extends its declared fields with `bind`, `pos`, `rot` and `renderer`; multiple named instances may coexist. The audio tier resolves each entry to a microphone specification and records the bound frame's true runtime world pose. A static binding still has a measured world pose; it is not replaced by an assumed receiver location. Sonic Collide's ordered `left` and `right` entries are world-frame PBR microphones, and its acoustic observer derives specifications and frames from those entries rather than registering microphones separately.

**Offline listener data crosses the core observation.** `CausalSceneObservation` carries `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame`. Specifications preserve stable microphone identity and order, poses supply time-stamped world geometry, and frames align every microphone channel to one sample interval. The [microphone contract](pbr_engine/core/microphone.md) owns these roles.

**Spatial pressure is calculated at the microphone.** Resolved modal surfaces recompute their complex Rayleigh projection directly at each microphone pose. Direct and compact sources use source strength and source-to-microphone geometry for \(1/r\) amplitude and \(r/c_0\) delay. Legacy/statistical paths retain an independent one-metre budget/regression reference, never a waveform intermediate. Automatic pairwise audio uses an object-level modal energy ledger and treats microphone pressure as pure readout. `render_spatial_48k` returns `(n_mics, n_samples)` in entry order.

**Listener evaluation has static and moving paths.** Static microphones use the scalar fast path. A moving microphone evaluates listener pressure at the audio sample rate through the generic native job ABI, `sdt_pbr_run_jobs`, which is the sole production native entry point. The [listener contract](pbr_engine/physics/listener.md) owns the split.

**Free-field pressure.** Measured points also support first-order directional acquisition. The listener architecture adds no room reverb, occlusion or absorption. Phase-free statistical sources keep the power-versus-coherence scheduler and require physical source anchors.

**Diagnostic history.** Scalar force and speed update a separate diagnostic ring. Only measured pressure publishes the policy patch.

**Device sampling is ring/Log-Mel only.** `AudioMelSampler` performs no force sampling, impulse/activity calculation, energy decay or spectrum synthesis. It validates the source frame's device and shapes, converts `clip(2*log10(max(1e-8, spectrum)), -8, 0)`, shifts only valid environment rows and writes the newest frame. Repeating the latest `step_id` and source generation returns the same output view without advancing; a changed source generation is accepted as a new sample even at the same step id. The opt-in coordinator clears the ring itself whenever it observes a reset, so generation awareness is a stale-reference guard rather than a replacement for reset. Invalid environments retain their ring history. The float32 `(E, n_mels, n_frames, 1)` output is a view on the sampler device and is valid only until the next `sample` or `reset`. `reset(env_mask)` fills selected rows with `-8`, clears the duplicate-step guard and increments `generation`. `AudioSensor.ingest_device`, `frames_mel_device` and `reset_device` lazily create this sampler without changing the legacy `ingest`, `frames_mel` or `pose_w` contracts.

**Logged features.** Each microphone publishes a float32 Log-Mel history with environment, frequency, time and channel axes. Only complete analysis windows contribute. Reset starts with silence.

**World selection.** Offline application selects a world from the archive. Live rigid audio requires a single world, the scene observer and uninterrupted solved evidence.

**Online pressure.** `online_pbr.py` applies consecutive measured batches and microphone poses through the streaming contact transformer. Each control interval advances one shared PBR session. Repeated reads reuse the latest microphone patches. Reset discards contact history and spectral overlap.

`online_stage.py` isolates one live interval so the caller can retry the same evidence and boundary poses after a failure. The last accepted contact state, pressure and microphone patches remain available until all channels succeed. The capture spool retains the original evidence independently.

```mermaid
flowchart LR
    Evidence[Measured batch and poses] --> Trial[Trial clock, detector, tracks and sinks]
    Live[Accepted state] --> Trial
    Trial --> Render[Trial render]
    Render -->|Pa| Acquire[Filter and digitize] --> Mel[All microphone features]
    Mel -->|publish together| Live
    Trial & Render & Acquire & Mel -->|failure| Drop[Discard trial]
```

**Source simulation is optional and pre-step.** `AudioSourceSimulator.update` runs only when a caller requests source telemetry. It does not run implicitly from physics, alter environment/policy/recording behavior, or create a second sensor observation. Its latest frame remains valid until the next update or reset; the [source contract](../../sim/audio/README.md) defines that lifetime.

**Driver export.** Scalar traces support diagnostics only. WorldSonus consumes exported PBR pressure.

**Long captures stream through injected artifact storage.** The audio and automatic-contact boundaries accept duck-typed diagnostic, chunk-spool, record-factory and framed-reader collaborators from runtime; sensors never import runtime implementations. Canonical policy, code and file provenance helpers are pure producer-owned functions. In streaming mode the spool is the complete scientific artifact and retained RAM stays bounded by one batch. Missing or altered chunks fail finalization instead of producing a trusted partial artifact. Diagnostic failures are counted by the collaborator and never change control; scientific-artifact failures propagate. Contact windows retain control-step indices; applied render windows and friction chunks are converted to the observation audio-sample clock, and the final core is clipped to the episode boundary. Group timelines compile on the absolute capture clock, then their events, holds, supports and preload windows are shifted and clipped into each observation window's local clock. The bounded NPZ writer serves short collection, evaluation and benchmark products, and offline application accepts one bounded window rather than an episode.

**Measured preload is required for sustained-contact groups.** The legacy Newton adapter emits `MeasuredContactPreload` only from a stable pre-impact solver-substep window. Evidence must cover every load-carrying support port in its group; missing or incomplete evidence rejects sustained-contact compilation, and analytic statics is removed. The automatic producer integrates coherent control-step windows using each following capture's duration and never redistributes Newton loads. Telemetry without sustained-contact evidence remains on the two-body path.

**Automatic contacts have a narrower scope than authored groups.** Automatic mode supports observed rigid point and area contacts only. Line/ring auto mapping, dynamic robot reaction, and soft/VBD contacts are explicitly unsupported. Transient collisions stay on the existing event path and never become static preload. Manual declarations are reserved for hardcoded glue, weld and bolt joints; an exact duplicate manual declaration wins with a diagnostic, while a conflict is an error. Telemetry holds and telemetry preloads are replaced by automatic evidence. The [automatic contact model](pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns these rules.

**Automatic capture is label-configured and opt-in.** `SensorsCfg.automatic_contacts` is `None` by default. An `AutomaticContactCfg` declares shape/body-to-member labels, external and ignored shapes, external curvature radii, body-to-member transforms, the optional world-to-group frame, and the entry/release, motion, capture-radius and preload-window thresholds. Model ids are resolved from those labels at capture time; missing or duplicate labels are errors.

**Automatic pose conversion is representation-safe.** Rotation matrices map to unit quaternions on every principal-axis branch, including 180° about Y; invalid quaternions are rejected rather than propagated to contact placement.

**Automatic capture keeps bounded append-only state.** The runtime exposes immutable tuple snapshots at save/observation boundaries while appending internally in constant time. Reset, close, and completed artifact finalization release retained batches; an injected sequential spool can stream each batch instead of retaining the episode. Repeated same-time reads still return the last batch without advancing the recorder. Benchmark and replay consumers open lazy readers and process bounded windows rather than materializing the episode.

**Automatic artifacts contain raw evidence, not a rendered timeline.** The `.npz` sidecar is a ZIP archive with `manifest.json` and `arrays.npz`. Every batch declares its motion record and exact summary occupancy. Impact runs require per-member start and end motion. Raw contact batches can omit motion estimates when no impact is recorded. The manifest records configuration, policy, units, control-end time semantics, world/static-id semantics, per-batch identity maps and clocks, pair-summary and impact-run counts and units, endpoint indices/sequences, and missing-capture diagnostics. Numeric arrays hold contacts, contact-associated pre-step poses, event-time end poses, exact pair summaries and positive impact runs. Every summary carries packed per-substep occupancy; representative impulse, closing speed and geometry belong to impact runs rather than the aggregate summary. Each impact row also carries mandatory measured rise normal impulse in N.s and measured peak normal force in N. The automatic-contact runtime owns control-frame identity: it binds every drained impact run to its enclosing batch's `sample_index` while constructing the audio record, and the artifact retains that mandatory sample column. The device accumulator retains 256 occupancy bits per canonical pair; a capture beyond that bound is rejected explicitly rather than silently truncating the mask. Loading is pickle-free and validates the versioned schema, widths, finite values, quaternion norms, identity maps, worlds, evidence joins and ordering. Offline application selects one world from a mixed-world artifact, filters acoustic membership before requiring member poses, and ignores external-external-only worlds while preserving capture cadence. Captures with pair evidence require complete version-matched summaries and runs; captures without pair evidence use the raw-contact hold/preload path rather than a compatibility conversion.

**Two clocks.** The policy consumes control-rate features. Physical synthesis advances on the audio sample clock, preserving the episode time origin across control boundaries.

## Connections

**Incoming.** `envs` states the audio entries, placements, renderer strategies and update period; the tactile tier's Newton coupling publishes the contact state the audio tier reads, so the two tiers hear and feel the same contact rather than each computing one. Simulation publishes raw solver-substep contact snapshots for the legacy Newton adapter, control-step solved-contact snapshots plus separately sampled control-step end poses for the automatic runtime, the bound frames' true world poses for microphone evaluation, and an optional on-demand acoustic source frame. `AudioSensor.ingest` remains the legacy force/speed sampling boundary; `AudioSensor.ingest_device` accepts the source frame for device-resident ring/Log-Mel sampling. For same-run rigid collection, runtime supplies the saved acoustic observation and automatic-contact evidence to the offline PBR finalization boundary after environment close; the [runtime collection contract](../../runtime/README.md#same-run-pbr-audio-collection) owns that lifecycle. Runtime may inject a duck-typed diagnostic telemetry collaborator and strict per-environment artifact-spool collaborators; sensors never import runtime implementations. Diagnostic failures are isolated from control, while incomplete scientific artifacts fail finalization. The receiving behavior is owned here and the producer boundary is linked from [runtime telemetry](../../runtime/telemetry/README.md).

**Outgoing.** The tier publishes the spectrogram to `envs` for observation and recording, exposes the device sampler's current Log-Mel view to device consumers, and writes the driver and microphone telemetry as run artefacts. Streaming automatic application publishes a scalar apply manifest and ordered event/friction/motion records to the injected telemetry collaborator; the render session returns ordered PCM16 plus fixed metrics and a state checksum bound to that manifest. For same-run PBR collection it also supplies listener pressure for the final WAV and presentation video; [runtime](../../runtime/README.md#same-run-pbr-audio-collection) owns saving and finalizing those sidecar products. The [source coordinator](../../sim/audio/README.md#bounded-step-coordinator) exposes device diagnostics separately. Offline spatial rendering returns `(n_mics, n_samples)` listener pressure. The acoustic engine's own contracts are documented at [pbr_engine](pbr_engine/README.md) and are not restated here.

## Extending

A new diagnostic source material is a row in `MATERIAL_PROFILES` in [`sensetwin/sim/audio/materials.py`](../../../sensetwin/sim/audio/materials.py); an unknown `audio_material` currently falls back to `plastic_hard_2`, so a study that needs a distinct timbre must add the row. `audio_driver` re-exports these shared profiles for compatibility rather than owning a second table. The offline engine is separate: it resolves `SI_MATERIALS` and refuses an unknown name rather than guessing.

A new offline contact mechanism is a new extraction branch and, if it radiates differently, a new voice in the renderer — the engine's dependency direction is enforced by test, so a voice may read the observation payload and the material priors and nothing above them.

A new observation shape is an entry field for `n_mels` and `sample_rate`; the frame window is not yet an entry field and would need one before a study could state it.

## Automatic pairwise modal energy ledger

Automatic acoustic production combines sustained holds/preloads with an independent impact-and-friction lifecycle. The offline producer validates and joins version-matched pair impact runs to their canonical shape-pair evidence, maps measured pairs to acoustic ports and materials, classifies first impact, micro-contact dropout and macro separation, and preserves candidate-period friction work. Schema v6 impact classification is motion-first: directed measured closing evidence and a measured passive-member velocity change are required, and sustained pushing without that transient witness emits `push_onset`. Within one macro contact, the first-positive run retains authority for rise/peak strength, event time and geometry, while a later positive run of the same shape pair in that macro may supply measured closing evidence. Post-peak separation velocity, unrelated runs and other macro contacts cannot supply that evidence. The first first-positive onset of each canonical pair and macro-run is consumed even when strength or motion qualification fails, so a later stronger candidate in the same macro-run cannot upgrade it. Motion lookahead retains at most one capture: a deferred onset either confirms one impact or falls back to a push backdated to its original onset when the window expires. Stationary body-state samples fall back to the separately captured event poses, so coupled proxy motion is not lost. It suppresses force-jitter events only when exactly one sustained pair is attributable; ambiguous matches are retained for diagnosis. The existing hold/preload producer remains responsible for group modes and measured-load evidence.

The approved automatic pairwise render path tracks vibration, radiated energy and physical loss for each independent radiating modal owner. Bilateral sides receive signed port work; contacts sharing a group share one ledger, and a shared bench owns one ledger. Switching groups preserves the old bank's decay and starts the new bank at zero modal state, while cumulative radiation and loss stay with stable physical member identity across switches and recontacts. Metadata reports `modal_energy` per object/modal owner. Microphones only read the resulting pressure: they receive no energy credit and do not gate the path through the legacy shared pressure budget. The uncalibrated `friction_direct` opt-in is rejected; default structural friction remains supported, while generated impacts have collision-specific work checks.

Measured impacts use the captured event-time `GroupObject` sequence. Exact samples retain the captured frame; an event between samples uses linear position and shortest-arc SLERP over matching members, at \(O(\log F)+O(B)\) per event for \(F\) frames and \(B\) members. This placement step does not alter pre-step contact evidence or explicit friction pose tracks. The [render physics](pbr_engine/render/physics.md#automatic-contact-observations) owns the interpolation contract.

Native forced SI drive, object-owned streaming energy summaries and cumulative-work checkpoints are implemented. Without friction sources, only all-measured impact-only automatic observations route to the forced object ledger; sustained group evidence keeps legacy mono/spatial group rendering, and a mixture of measured and authored impact-only events is rejected explicitly. The [regression baseline](pbr_engine/regression.md#verification-layers) owns current verification. The [engine architecture](pbr_engine/README.md#automatic-pairwise-and-legacy-accounting), [physics ownership contract](pbr_engine/physics/README.md#modal-group-energy-ownership) and [render boundary](pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) own the detailed design.

Schema v6 separates motion-first impact classification from sustained-load evidence. `pair_impact_runs` identifies the first positive representative substep, its measured rise impulse through the peak, and a later peak classification witness for each shape pair; aggregate pair summaries retain occupancy and friction evidence. The producer joins runs to matching shape-pair summaries, validates their identities and clocks, and unions exact occupancy before deriving maximal occupied runs. Aggregation remains local to each canonical port pair. Rise impulses from shape pairs at the same representative substep are summed before gating, and the longest rise duration wins. Conflicting geometry at that substep is rejected, while the largest rise contributor supplies representative geometry with a lexicographic shape-pair tie-break. Event impulse and duration use the aggregated measured rise impulse and longest rise duration. Event time, position, normal and ports remain those of the first-positive representative. Directed measured closing evidence may be shared by positive runs of the same shape pair inside one macro contact, and post-peak separation is excluded. A pending passive onset can use the next capture�s same-macro strength for qualification alone. For a single macro contact, representative shape pairs' measured cumulative normal impulse is retained separately for passive momentum consistency; it never replaces event rise impulse or energy. A peak alone never becomes event time, impulse or geometry. Impact qualification requires known member start/end motion and passive-member change; directed sustained velocity alone remains a push and never supplies impact momentum.

Impact semantics follow the event's actuation rather than a single velocity rule. Member roles are explicit passive, static or actuated roles, and all motion projections use the canonical row normal directed from port A to port B. A free-free primary collision is confirmed by first-positive rise strength and an event-local passive momentum jump consistent with the same macro contact's measured cumulative normal impulse; it does not require post-peak tangential velocity to align with the contact normal. An actuated hand-object collision requires the passive object's velocity change and compares it with that macro impulse divided by `m_passive`; the hand's mass and external hand work do not enter that expected scale. A static-passive collision uses the same macro-impulse scale with the static-member `+0.5` residual allowance. The event's own impulse and energy still use first-positive rise impulse. These witnesses distinguish an impact from sustained actuated pushing, not one artifact timestamp from another. The [contact-group contract](pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns classification and evidence joins.

Friction evidence is grouped into bounded chunks by canonical pair and stable producer segment. Each chunk owns the half-open interval of its current applied window; the producer's stable pair identity survives window boundaries and recontacts. A chunk split is a transport boundary, not a new contact or a reset of work, activity or impact-latch state. The [render boundary](pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) consumes those intervals without recreating producer history.

The [impact ledger](pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) separates prescribed pulses from generated strikes. Direct pressure follows the compiled contact model. The [Sonic Collide benchmark](pbr_engine/render/README.md#sonic-collide-setup-and-full-render-benchmark) checks recorded scalar evidence separately from synthesis.

## Device acceleration and production authority

Native forced-ZOH dynamics and current-state readout remain the production authority for automatic pairwise audio. The opt-in `device=True` friction accelerator keeps the public renderer signatures unchanged and adds no device parameter to `PBRPhysicalRenderer`. It shares the CPU active/decay host window, runs supported bank windows on independent streams, and merges them in source order with one synchronization and one merged D2H. Moving retarded geometry and fused mode-by-sample component gain stay on CUDA.

The FP64 device chain uses representative-delay readout for moving banks, so nonzero-delay output is an approximation rather than native parity. The standalone FP32 radiation experiment has no production dispatch. The [render device boundary](pbr_engine/render/README.md#opt-in-forced-device-friction-audio) owns scheduling and commit, and the [physics authority boundary](pbr_engine/physics/README.md#execution-authority-and-approximation-boundaries) owns the numerical distinction.

```mermaid
flowchart LR
    NATIVE["native forced audio<br/>current-state authority"] --> AUDIO["automatic pairwise pressure"]
    DEVICE["FP64 device accelerator<br/>representative-delay approximation"] --> AUDIO
    FP32["isolated FP32 experiment"] -. "no production dispatch" .-> AUDIO
    click NATIVE href="pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
    click DEVICE href="pbr_engine/render/README.md#opt-in-forced-device-friction-audio"
    click FP32 href="pbr_engine/physics/README.md#experimental-fp32-opt-in"
```

## Offline replay audio

A physics-only `run_task` recording of the Sonic Collide acceptance scene carries a pickle-free `audio_observation.npz` sidecar containing the causal acoustic observation, group graph, microphones and clip metadata, alongside `automatic_contacts.npz`, saved before episode reset. `python -m sensetwin.learning.visualization.replay_audio --recording <run> --task-config <config> --out <audio.wav>` loads the recording and sidecars without stepping physics, applies automatic contact evidence, renders 48 kHz stereo pressure, and writes a finite PCM16 WAV. Its result metadata is printed as JSON to stdout; it does not write a JSON metadata file or invoke FFmpeg. Scalar force diagnostics alone are insufficient to reconstruct contact geometry; the observation sidecar is the explicit producer contract. Combining the replay presentation video and WAV into the final H.264/AAC MP4 is a separate FFmpeg step.

Replay uses lazy artifact readers and the same bounded streaming apply/render session as collection and the v6 benchmark. Observation artifact format v4 stores event, droplet, group-frame and microphone-frame rows in ordered streams and reads them through a forward-only cursor with fixed overlap retention; older formats fail explicitly rather than being materialized as a compatibility shortcut. The incremental writer accepts single-pass record and audio-block iterables, writes the fixed scene first, and atomically publishes the completed archive without retaining episode history. Render output is strictly the observation's declared sample count; any final decay tail beyond that clip is discarded. Absolute sample position and modal state cross window boundaries, while per-window PCM and scalar metrics stream to the ordered writer. Detailed event and friction records remain in telemetry, and artifact/policy/input identities remain bound to the rendered product.

Replay summaries report applied automatic-contact work and onsets rather than inferring them from the unapplied base scene. Captured friction work and its allowance come from scalar apply metrics, while the base observation remains the fallback for older or non-automatic renders. Impact counts retain their existing meaning; additive contact-impact and push-onset counts distinguish generated contact activity without changing rendered event semantics.

Same-run `collect.py --audio-renderer pbr` uses the equivalent capture lifecycle directly and finalizes after environment close, as described in [runtime](../../runtime/README.md#same-run-pbr-audio-collection). It does not create an RRD or load a recording through the replay API. Collection, recorded replay and the benchmark converge on the shared `finalize_observation_render` boundary for contact application, bounded listener rendering and atomic PCM publication; runtime retains same-run sidecar ownership while the [visualization module](../../learning/visualization/README.md#streaming-finalization-contract) owns finalization.

## Failure modes

A quiet interval before excitation contributes silence. Missing evidence, unsupported scene geometry and gaps in capture fail explicitly.

## Empirical listening diagnostics

- [Impact listening](impact_listening.md)
- [Slide listening](slide_listening.md)

## Target measurement and observation

### Standalone acquisition

`microphone_models.py` resolves the [sensor library](../README.md#target-microphone-configuration) into [immutable core settings](pbr_engine/core/README.md#microphone-settings) for each declared channel. The caller retains channel identity and placement. Select `empirical_reference` explicitly for an uncalibrated omnidirectional receiver with a flat response. Unknown models and invalid overrides fail before sampling.

```mermaid
flowchart LR
    M[Effective settings per channel] --> D[Relative polar response per arrival]
    D --> P[Coherent unclipped pressure in Pa]
    P --> F[Common causal frequency response]
    N[Independent equivalent pressure noise] --> S[Sensitivity and preamp]
    F --> S
    M --> F & S & Q
    S --> Q[Round and saturate to signed ADC codes]
    Q --> A[Samples relative to peak full scale]
    A --> L[Causal feature input]
```

`acquisition.py` consumes the pressure sum at 48 kHz. The physical branch applies only the relative directional response. If a measured path filter already includes the common frequency response, select a unity acquisition filter. Sensitivity converts the filtered pressure plus equivalent white noise into volts. Preamp gain precedes quantization. Dividing signed codes by the magnitude of the negative rail preserves the asymmetric positive limit and keeps feature levels independent of block peaks.

Each session retains filter tails and independent noise streams derived from the episode seed and channel order. Process contiguous blocks in order, including quiet intervals. Only a complete finite block advances all channels. Reset starts the same sequence from rest.

### Integration target

Automatic online audio uses the episode seed and declaration order to initialize independent channel noise streams. The feature session requires unclipped pressure in pascals. It rejects renderers that supply delivery samples or leave their output units unspecified. Measured point rendering retains raw Pa and supplies a separate first-order pressure sum to acquisition for directional channels. Live and replay use the same reception geometry. Renderers exposing only summed pressure accept omnidirectional models only. Each interval advances the acquisition filters, noise generators and feature history together. A failed publication discards the interval, and repeated reads reuse the committed pressure and features. Reset reconstructs the measurement state. The point solver supplies relative polar gains only. Acquisition owns the common frequency response.

```mermaid
flowchart LR
    I[Timed evidence and poses] --> B[Batch to earliest observer deadline]
    O[Stateful observers] -->|next required sample| B
    B --> P[Physical engine]
    P -->|unclipped arrivals in Pa| R[Directional response per arrival]
    M[Resolved microphone] --> R
    R --> S[Coherent pressure sum in Pa]
    S --> F[Stateful acquisition filters and sensitivity]
    M --> F
    F --> A[ADC]
    A --> L[Causal features]
    A --> G[Listening copy with playback gain]
    L --> O
    I -. retained for explicit checks .-> V[Strict replay observer]
    V -->|verification deadline when enabled| B
    F -->|filter deadline| B
```

Use the [resolved microphone](../README.md#target-microphone-configuration) and the receiver pose at arrival. Express the direction toward the incident path in microphone coordinates. Apply the directional response once before summation, including when the engine evaluates it on behalf of the sensor. A preweighted contribution bypasses that operation. An unresolved mixture cannot support a new directional response. Reject incompatible measurements. Preserve linear pressure beyond unit magnitude. Convert pressure to electrical signal and then digital samples using the model. Only the acquisition and delivery stages may saturate according to their own ranges. Listening gain never affects features, evidence or mechanical energy.

An observer includes any stateful filter or enabled strict validator that needs an intermediate result. Advance through consecutive intervals only to the earliest required boundary. Preserve pending arrivals, filter state and feature history across batches. Publish only completed causal outputs. A future input must leave earlier outputs unchanged. Batching must match the unbatched causal reference within the applicable numerical tolerances.

Production keeps solver and energy constraints, input completeness and time ordering, finite results and failure protection. Reject invalid intervals before publication. Production does not require a second solve or sample-by-sample comparison. Development or explicit deep validation retains enough raw evidence, configuration and initial state to recompute the complete measurement in memory and compare pressure, ADC and features. Missing replay evidence fails that check. Writing evidence is a separate configuration choice.

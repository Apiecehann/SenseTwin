# Principled Physical Acoustic Engine

## Unified graph target

The engine turns physical scene descriptions and timed drives into listener pressure and work evidence. The approved A04 and A05 target replaces separate structural and instrument identities with one graph. Existing native strategy A and point sessions below describe the baseline.

```mermaid
flowchart LR
    C[Core identities and ports] --> P[Physics graph]
    M[Material] --> P
    P -->|Equilibrium and port maps| J[Prepared operators]
    E[Observed geometry and motion] --> X[Extraction]
    X -->|Core records| R[Render session]
    J --> R
    R -->|Pressure and evidence| A[Audio]
    R -.->|Candidate wrench| B[Injected coupling port]
```

[Physics](physics/README.md#unified-graph-design) receives geometry, materials, connections and loads. Stationary anchors use ordinary glue to `Fixed`. The compiled plan may fuse elements while preserving a single owner for each state, shared bridge and radiation load. Reuse prepared operators only under identical geometry, basis, material, support and load conditions. Wait for pending preparation before use and rebuild invalid dependencies. Preserve instance motion, contacts, delays and random streams in [render](render/README.md#graph-session-target).

Keep preparation independent of live scheduling. Physics depends only on core and material within the engine. Render consumes records without importing extraction. No engine module imports simulation or dispatches on task identity. Return pressure to [audio](../README.md#graph-observation-target) and provisional loads through the [injected port](../../../sim/README.md#acoustic-step-coordination-target). Reject unsupported combinations before advancement.

## Full spectrum contract

This approved design governs migration. Existing implementations and historical regressions below document their own limits. A production claim requires independent convergence evidence for each coupled path.

```mermaid
flowchart TD
    T[Task coordinator] -->|Physical trial or archived drive| X[Extraction]
    X -->|Timed physical evidence| R[Render trial]
    P[Physics compilation] -->|Equilibrium and port operators| R
    R --> S[Continuous structure and local contact]
    S <-->|Pressure and normal velocity| A[Shared air]
    A --> V[State, event and work checks]
    S --> V
    V -->|Residuals and optional reaction| T
    V -->|Accepted by all participants| C[Committed history]
    V -->|Unresolved| D[Discard trial and refine or fail]
    C --> M[Read-only observations]
```

The [task](../../../envs/sim2real_bench/README.md) owns joint decisions. [Extraction](extraction/README.md#graph-input-target) supplies [core evidence](core/README.md#physical-evidence-for-the-unified-graph). [Physics](physics/README.md#continuum-scope) returns a physical model to [render](render/README.md#graph-session-target). The same solver handles recorded drives without a simulator callback. Report the interval, failed checks and refinement history at exhaustion. Publish neither failed pressure nor a successful archive for that interval. Retain the last verified state and original one-way inputs.

### Truncation inventory

| Baseline limitation | Required replacement and discriminating test |
| --- | --- |
| Graph and legacy banks select frequencies before projection, including 20 kHz and the instrument body at 1.8 kHz | Preserve valid coordinates and degenerate groups. Test ultrasonic contributions to static compliance and low-frequency nonlinear response. |
| Fixed root tables, candidate grids and orders, including 5 or 12 modes for scraping | Refine geometry, basis and quadrature independently at fixed physical contact width. Check port response and work. |
| Thirteen string segments and nodal picking | Use material positions and [continuous evolution](render/strings.md#continuous-string-target). Recompute equilibrium and tuning, then freeze calibration during refinement. |
| Strongest 128 friction modes, 16 texture waves and impact or sliding frequency caps | Compare native and Warp work above 128 modes. Resolve texture spatially with physical correlation length and footprint averaging. |
| Cavity and radiation bands, fixed integration order, two reflections and timed decay | Refine wave and boundary integrals. Check passivity, later returns, tails across windows and output alias rejection. |

Resource limits may terminate a trial with evidence. They cannot establish convergence or trigger a silent return to a truncated path.

### Integration status

At `5d2991b3` both Bench tasks still use their existing renderers by default. The [coupled trials](render/intervals.md#bench-integration-evidence) stop at unresolved refinement checks. Selecting a trial explicitly does not authorize substitution of the default output after rejection.

| Scope | Evidence since `f807b743` | Remaining limit |
| --- | --- | --- |
| Structure | [Port refinement](../../../../tests/sensors/pbr_engine/test_structural_refinement.py) exercises repeated eigenspaces, free motion, finite footprints and unresolved tails. The A04 graph no longer requests 5 or 12 modes. | Complete projection covers the supplied discrete basis. A04 still samples rectangular faces on a three-by-three grid and disks at a centre and three rings. Refining its air grid leaves the structural model fixed. Establish independent spatial convergence at the loaded ports. |
| Contact and pressure | [LuGre comparisons](../../../../tests/sensors/pbr_engine/test_lugre_bank.py) include 129 and 257 modes. [Panel tests](../../../../tests/sensors/pbr_engine/test_spectrum_contact.py) check traction, work sharing and spatial projection. [Receiver tests](../../../../tests/sensors/pbr_engine/test_forced_receiver.py) cover forced motion. | Mode count alone cannot qualify the texture spectrum, physical correlation length, footprint or local transitions through a complete scrape. The statistical texture and material priors still require physical calibration. |
| Instrument | The [isolated string and distributed pick](render/string_trials.md#continuous-operator-comparison) have independent references. | The default instrument retains 13 spans, nodal contact and the 1.8 kHz reference soundbox. Bridge velocity in the isolated comparisons is a pressure proxy. |
| Propagation | [Shared air checks](../../../../tests/sensors/pbr_engine/test_shared_air_audit.py) compare field and work under refinement. | The separate image path solver defaults to two reflections and bounds the reflection tree. Cavity banks retain a frequency cutoff. Verify late returns, feedback and uninterrupted tails for the coupled scenes before using finite windows as evidence. |

The [regression baseline](regression.md) tracks output changes. Pinned samples and successful rejection tests establish neither continuum accuracy nor measured material properties.

## Graph migration coverage

The Bench adapters own task selection. The engine receives physical descriptions and timed loads. The current routes have different limits.

```mermaid
flowchart LR
    P[Measured A04 points] --> G[Mounted body graph]
    G --> M[Modal pressure and work]
    U[Unmeasured Bench events] --> V[Equivalent body voices]
    S[A05 shaft and string properties] --> T[Loaded pitch probe]
    T --> B[Shared bridge and vented soundbox]
    D[Pick motion] --> B
    B --> R[Coupled string response]
```

Both online preview and whole-clip rendering route [measured A04 events](../../../envs/sim2real_bench/audio_events.md) to the graph before voice selection. Preview continues the graph through quiet intervals. The former solved-strike and equivalent-body surface responses are unreachable through these measured entry points. The local roughness regression in `test_benchmark_audio_solver.py` still constructs a surface voice directly. Migrate that check to graph contact paths before removing the fixture. Preserve surface path advancement used by the graph and the separate unmeasured event path.

The [A05 adapter](../../../envs/sim2real_bench/aud05.md) probes the loaded instrument to correct opening tension. The passive-string experiment shares the bridge, cavity and radiation load. It tests coupling without establishing physical calibration.

### Specialized models awaiting migration

Keep each model separate until the graph can represent its state, exchange power through its ports and account for the same stored and dissipated energy. This inventory grants no additional graph coverage.

| Existing model | Reusable response | Required before migration |
| --- | --- | --- |
| A01 pouring (`aud01_adapter`) | Jet, bubble and liquid column | Track flux, mixing history and retained volume. |
| A03 container (`empirical_a03`) | Shell, lid and air modes | Resolve fill loading, rolling and shear history. |
| Joint motion (`joint/mixin`) | Beam and LuGre friction | Carry preload and resolve seal and latch transitions. |
| Soft materials (`soft`) | Plate response and fragment impacts | Update fracture topology and distribute mass among fragments. |
| Basin (`fluid/basin`) | Film and droplet responses | Account separately for continuous film power and discrete droplet events. |
| Granular media (`granular`) | Particle and fluid sources | Locate dry grains, wet slaps, bubbles and set-downs independently. |

## Native migration contract

Numeric operations 900–903 are permanently retired. Never reuse these identifiers. They encoded the former four-mode nylon preview and its opening compensation. Reject batches containing them during layout validation before publishing any result. The general passive radiation fit remains available. The batch layout stays at ABI v3.

The [string session](render/strings.md#production-sample-policy) uses FP64 strategy A. The [paired trial](render/string_trials.md#paired-results) identifies the measured build and the frozen baseline by library digest. Rebuild the native library with the matching bindings. A missing or incompatible native job fails before publication. Historical solvers and Python numerical backends are unavailable.

```mermaid
flowchart LR
    P[Python declarations and resource handles] --> Binding[Shared core binding]
    Binding --> B[Synchronous batch ABI v3]
    B --> C[Compile immutable model]
    C --> I[Prepare private instance]
    I --> W[Advance in call workspace]
    W --> T{All results ready?}
    T -->|Yes| S[Publish and snapshot committed state]
    T -->|No| E[Discard and report failure]
    S --> I
```

The engine retains the single batch entry and fixed oneTBB scheduling. See [installation](../../../installation.md#native-acoustic-libraries) for Eigen, Windows x64 OpenBLAS and runtime distribution. Use strict FP64 and deterministic reductions. Preflight library compatibility, resource bounds, buffer ownership and staging capacity before execution. Missing libraries, incompatible ABI and unsupported sizes fail explicitly. Staged output limits alone do not bound all temporary allocations inside numerical jobs. Only recording raw observations can bypass acoustic preparation entirely.

The migration targets C++ for CPU numerical work, including preparation on either side of device transfers. Python still selects exterior poles, checks fit errors and coordinates retarded-time convergence. Native jobs cover calibration, graph reduction, host geometry and contraction, impact packet preparation, propagation, modal filtering, listener mixing, PCM conversion and string response. Python retains declarations, validation of records, resource lifetime, archive I/O, device scheduling and publication. Warp retains existing device operations and synchronization contracts. Simulation capture, robot control, downstream pitch estimation and offline experiment statistics stay outside this migration.

The engine turns timed physical observations, geometry and material priors into 48 kHz listener pressure and source-specific energy reports.

### Migration verification map

Use these existing test families under `tests/sensors/pbr_engine` as starting points. Extend coverage and verify which backend actually ran. A passing instrument trajectory alone cannot qualify the engine.

| Owner and numerical scope | Representative tests | Required comparison |
| --- | --- | --- |
| Native batch, model preparation and snapshots | `test_native_abi`, `test_native_batch`, `test_native_zero_length_alias` | Old library rejection, alias checks, staged memory limits and failure in a later batch |
| Physics graph, strings, static calibration and constraints | `test_graph_compile`, `test_boundary_constraint_modes`, `test_instrument_graph`, `test_response_tuning` | Full nullspace rank, repeated eigenspaces, moving equilibrium, zero modes, nonzero starts, disconnected ports and detuning |
| Material, evidence and common calculations | `test_principled_knobs`, `test_evidence_and_materials`, `test_usd_reading`, `test_contact_record` | Geometry, calibration, coordinate conventions and signed work |
| Cavity, exterior, loaded contact, body, modal and impact physics | `test_cavity_modes`, `test_exterior`, `test_loaded_state_derivatives`, `test_free_disk`, `test_physical_impact_plans` | Generalized modes, boundary elements, matrix functions, special functions and nonnegative fits against original cases |
| Extraction, group, slide, friction, fluid, particles and deformation | `test_extraction_power_causality`, `test_group_render`, `test_slide_physics`, `test_friction_budget`, `test_fluid_energy`, `test_granular`, `test_soft` | Causal filtering, interpolation, event order and available energy |
| Propagation, point loads, rooms, receivers and publication | `test_propagation_window`, `test_point_flight`, `test_room_paths`, `test_listener_projection`, `test_publication`, `test_system_audit` | Delays, pressure, filter tails and independent balances |
| Warp preparation and transfer | `test_forced_device`, `test_posed_pose_warp`, `test_radiation_device_budget`, `test_lugre_lifetime` | Existing device tolerances, stream dependencies, memory budgets and failed transfers |
| Render continuity and archives | `test_response_session`, `test_response_recording` | Single and multiple strings, limits, same-backend sample identity, new round trips and old format rejection |

```mermaid
flowchart LR
    C[C++ host preparation] --> D[Device inputs]
    D --> W[Warp kernels on selected stream]
    W -->|Device consumer| W
    W -->|Required readback| H[Host staging]
    H --> T[Call transaction]
```

Trace modal impact, continuous and forced banks, pose sampling, static and moving geometry, radiation projection and delayed readout, and optional friction. Keep device-resident intermediates where supported. Account separately for uploads and readbacks, including returned modal velocities and accelerations. Preserve existing device selection and failure policy. CPU alternatives belong in C++. Offline A05 requires no GPU.

Run Release CTest with `PBR_BUILD_NATIVE_TESTS` enabled, both sensor suites under `tests/sensors/pbr_engine` and `tests/sensors/audio`, A05 tests under `tests/envs` and the [seed 42 replay and separate A/B trials](render/string_trials.md#episode-reproduction). Record skipped paths and inspect remaining host calls, including engine-level contact, geometry and supplemental helpers.

## Interval synthesis

The [strict point session](../README.md#approved-interval-boundary) advances ordinary contacts over the elapsed substeps on a fixed modal basis with load-dependent links. Explicit nonlinear patches use a separate [native solve](render/README.md#interval-execution). Other event and trial paths retain their own contracts.

```mermaid
flowchart LR
    A[Audio observations] --> C[Core · time-ordered evidence]
    C --> P[Physics · compile response]
    C --> R[Render · advance intervals]
    P --> R
    R -->|Pressure| A
    R -.-> D[Read-only audit]
    D -.->|Reports| A
```

[Core](core/README.md#interval-evidence) defines the shared evidence. [Physics](physics/README.md#interval-models) selects the response from the physical mechanism. [Render](render/README.md#interval-execution) returns pressure and independent reports. A successful energy check on an existing path cannot certify this transfer.

## Contact synthesis

The engine accepts independent event and continuous evidence from [audio](../README.md#contact-audio). The [core](core/README.md#mechanism-evidence) observation preserves both on a common clock. [Physics](physics/README.md#friction-excitation) supplies excitation plans to [render](render/README.md#contact-drive), which returns ordered listener pressure and energy diagnostics.

```mermaid
flowchart LR
    E[Accepted impacts] --> O[Observation]
    W[Measured friction] --> O
    O --> P[Physics] --> R[Render]
    O --> R
```

## Engine organization

The engine is organized by domain. Each domain may import only the domains below it; the module-level import graph is enforced by `tests/sensors/pbr_engine/test_architecture.py`. Extraction is the one consumer of a physics helper: it calls `resolve_strike_kinematics` to complete event speeds and contact times, but it never compiles a plan and never imports render.

```mermaid
flowchart TD
    subgraph CORE["core/ — contracts"]
        C1[constants · shapes · flow]
        C2[observation payload<br/>objects · hold timeline · loads · robot slot]
        C3[contact law]
        C4[calibration]
    end
    subgraph MAT["material/ — data"]
        M1[si prior · knobs]
        M2[preset · library]
    end
    subgraph EV["evidence/ — scene evidence"]
        E1[usd parser]
        E2[assets · bodies · scaling]
        E3[apply · projection]
        E4[warnings · deformation · release]
    end
    subgraph PHY["physics/ — compilation"]
        P1[bodies · bank]
        P2[modal]
        P3[body · group timeline · impact · slide]
        P4[loaded · strike]
    end
    subgraph EXT["extraction/ — observation"]
        X1[branches per mechanism]
        X2[granular]
        X3[pipeline · dsp]
    end
    subgraph REN["render/ — pressure"]
        R1[dispatch]
        R2[rigid · slide · joint · soft · fluid · granular · assembly · group]
        R3[kernels]
    end
    NATIVE["native/ C ABI"]
    SUP["supplement.py"]

    MAT --> CORE
    EV --> CORE
    EV --> MAT
    PHY --> CORE
    PHY --> MAT
    EXT --> CORE
    EXT --> MAT
    EXT --> EV
    EXT --> PHY
    REN --> CORE
    REN --> MAT
    REN --> EV
    REN --> PHY
    REN --> NATIVE
    SUP --> CORE

    click CORE "core/README.md" "core module"
    click MAT "material/README.md" "material module"
    click EV "evidence/README.md" "evidence module"
    click PHY "physics/README.md" "physics module"
    click EXT "extraction/README.md" "extraction module"
    click REN "render/README.md" "render module"
```

## Modules

| Module | Responsibility | Documents |
|---|---|---|
| `core/` | Shared contracts: constants, shape vocabulary, staged signal, observation payload, contact law, bounded friction chunks/pair aggregation and calibration. | [core](core/README.md) |
| `material/` | SI material priors, knobs, authored presets and the measured-strip library. | [material](material/README.md) |
| `evidence/` | USD parsing, asset inventory, geometry/material join and shape warnings. | [evidence](evidence/README.md) |
| `physics/` | Modal banks with coordinate/SI-unit inertia metadata, the generic element/junction graph compiler, scene templates, contact laws, impact/slide plans, held receiver with exact acceleration, required measured preloads and strike completion. | [physics](physics/README.md) |
| `extraction/` | Prefix-causal observation extraction, including granular scheduling. | [extraction](extraction/README.md) |
| `render/` | Per-mechanism 48 kHz listener pressure at true microphone poses, radiation kernels, the approved automatic pairwise modal energy ledger, statistical friction emission and expectation, legacy source-domain accounting and native binding. | [render](render/README.md) |
| `supplement.py` | Controlled WorldSonus neural fluid texture blended onto a physical track. | This page |
| `native/` | The native execution boundary: the generic synchronous job ABI, fixed-oneTBB dispatcher, transactional outputs and optional SDT session policy. Production libraries export only `sdt_pbr_run_jobs`. | This page |

The formulas behind the physical models are recorded next to the code that owns them: [contact and modal formulas](core/physics.md), [physics models](physics/physics.md), [rendering physics](render/physics.md) and [extraction physics](extraction/physics.md).

## Shared modal work

The native batch dispatcher accepts a shared force history per physical bank and returns energy prefixes, source work and terminal motion to the [renderer](render/README.md#shared-modal-work). All banks participate in the same transactional batch.

```mermaid
flowchart LR
    R[Renderer] -->|Bank histories and prior motion| B[Native batch]
    B -->|Independent banks in oneTBB| S[Shared forced integrator]
    S -->|Next measured substep from previous close| S
    S -->|Prefixes, sampled motion and boundary states| B
    B -->|Joint success| R
```

## Dependency direction

| From \ To | core | material | evidence | physics | extraction | render |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| **core** | — | ✗ | ✗ | ✗ | ✗ | ✗ |
| **material** | ✓ | — | ✗ | ✗ | ✗ | ✗ |
| **evidence** | ✓ | ✓ | — | ✗ | ✗ | ✗ |
| **physics** | ✓ | ✓ | ✗ | — | ✗ | ✗ |
| **extraction** | ✓ | ✓ | ✓ | ✓ | — | ✗ |
| **render** | ✓ | ✓ | ✓ | ✓ | ✗ | — |

The event-kinematics helper in `physics/strike.py` is the only physics surface extraction reads; contact-law primitives stay in `core/`, so extraction never needs the plan compiler.

A few function-local imports remain for lazy registry lookups and optional heavy dependencies; the architecture test allows them only when they follow the same matrix.

## Automatic pairwise and legacy accounting

Automatic pairwise audio assigns signed work, vibration, radiation and physical loss to independent modal owners. Statistical friction measures emitted energy at the source and reports the material plan's expected radiation separately. Legacy group, assembly and timeline readouts report reference and listener energy independently. These diagnostics leave pressure unchanged.

```mermaid
flowchart TD
    OBS["automatic pair sources<br/>signed bilateral port work"] --> OWNER["stable physical member identity"]
    OWNER --> GROUP["independent ModalBank / compiled group<br/>shared bench = one owner"]
    GROUP --> LEDGER["object-level modal energy ledger<br/>vibration + radiated + loss"]
    GROUP --> PRESSURE["pose-aware modal pressure"]
    PRESSURE --> MIC["microphone channels<br/>pure readout"]
    LEDGER --> META["modal_energy per owner"]
    OLD["Legacy sources"] -.-> BUDGET["One-metre diagnostics"]
    OLD --> OLD_OUT["Signed superposition"]
    OLD_OUT --> OLD_MIC["legacy microphone pressure"]
    STAT["statistical friction<br/>measured pair work + dynamic excitation"] --> SLIDE["physics material-pair slide plan<br/>compile once per canonical pair"]
    SLIDE --> CAL["plan-derived pressure + efficiency<br/>click and structural shares"]
    CAL --> STAT_PCM["Source pressure"]
    STAT_PCM -.-> STAT_CAP["Realized emission and expected yield"]
    STAT_PCM --> STAT_OUT["Statistical listener pressure"]
```

The [physics contract](physics/README.md#modal-group-energy-ownership) defines stable owner identity across group changes. The [render contract](render/README.md#automatic-pairwise-modal-energy-ledger) describes signed load attribution, generated impact checks and direct emission. The [statistical friction contract](render/README.md#statistical-friction-energy-and-activity) separates measured work, expected yield and emitted energy.

## Listener and legacy-reference separation

The spatial contract evaluates microphone pressure directly from resolved source/radiation geometry at the true world pose of each omnidirectional microphone. Moving geometry uses \(R=\lVert x_s(\tau)-x_r(t)\rVert\), \(\tau=t-R/c_0\): source emission and current receiver evaluation are distinct, negative emission times clamp only the source, and the fallback bracket bounds source speed only. Within each channel, Python serially materializes fixed gains for static microphones and per-sample gain tracks for moving microphones, including every `ContextVar` and component-cache dependency, before submitting native listener jobs. Approved automatic pairwise rendering may run up to two channels concurrently with isolated contexts and caches. The generic `sdt_pbr_run_jobs` ABI carries these prepared values; TBB tasks do not evaluate Python listeners. The one-metre reference remains independent source-domain budget/regression metadata and is never converted into listener audio. Automatic pairwise rendering does not invoke that reference path.

The [native execution architecture](#native-execution-architecture) owns dispatch and scheduling. The [microphone observation contract](core/microphone.md), [listener evaluation contract](physics/listener.md) and [render contract](render/README.md) own geometry, per-channel serial materialization and output behavior. The [regression baseline](regression.md) owns the current verification entry points.

## Contracts

`core/observation.py` defines the payload crossing from extraction into physics and render. It carries authored `group_objects`, `group_holds` and `group_loads`, measured group and support preloads, event-time `GroupObject` frames, external-support records, the automatic-mode flag, geometry provenance fields, and the minimal `RobotSourceSlot` (`source_id`, `object_id`, `port`, `time_s`, `provenance`). The slot records provenance only and produces no sound this round. Core declares these contracts and does not depend on physics; render validates group identities, intervals and posed contact geometry at the boundary before dispatch.

The [radiation contract](physics/radiation.md) defines the common free-field gain, modal damping and loaded acceleration. The [render contract](render/README.md#spatial-rendering) separates source energy from receiver diagnostics. Physical pressure retains its signed value through finite float32 conversion. Encoding belongs to the [delivery boundary](render/README.md#encoded-audio).

A contact's impulse, duration and peak force form an optional all-or-none measurement summary. A summary-free strike is legal and may take energy from `DiscreteStrikeEvent`; the group path still requires both endpoint identities. The contact record remains the single statement of contact kind, ports and direction.

`core/flow.py` carries `StageFinished`. A staged computation raises it instead of returning early, so a coordinator can turn the tail of a computation back into a normal return without threading a sentinel through every stage.

`physics/graph` is the framework's model interface. Linear assemblies compile to a `ModalBank`. The [time-domain extension](physics/README.md#time-domain-assemblies) also supplies connected elements to [render](render/README.md#connected-assembly-execution). `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` are self-describing numeric values paired with a generalized coordinate and SI unit: m/kg for the existing length-referred mechanical coordinates and m³/(kg/m⁴) for a duct's volume-displacement coordinate \(Q\). Scene templates calibrate a generic graph to a specific object and are the only layer that may know a legacy `shape` name. The scene-first interface is complete: every accepted body resolves through `body_scene.RULES`, and an unmatched description raises `SceneUnavailable`.

## Contact-group timeline

`group_impact` composes authored N-object contact sets. Hold boundaries automatically partition time into half-open intervals, and an event on a boundary belongs to the new interval. Every interval group renders a complete, unfinalized clip; old and new group clips are summed linearly so the old decay tail remains audible. Convert the final sum to finite float32 pressure once. `assembly_impact` is the single-object, no-sustained-contact special case with no direct radiation.

```mermaid
flowchart LR
    OBS["CausalSceneObservation<br/>objects · holds · loads · events"] --> BOUNDARY["render boundary<br/>identity · interval · posed contact validation"]
    BOUNDARY --> GROUPS["physics group plans<br/>escaped ids · immutable port rows"]
    GROUPS --> OLD["old interval group<br/>complete unfinalized clip"]
    GROUPS --> NEW["new interval group<br/>complete unfinalized clip"]
    OLD --> SUM["samplewise linear modal sum<br/>no per-interval limiting"]
    NEW --> SUM
    OBS --> DIRECT["event endpoint collision law<br/>direct radiation once"]
    SUM --> PRESSURE["modal + direct source geometry<br/>at true microphone poses"]
    DIRECT --> PRESSURE
    PRESSURE --> LISTENER["direct listener pressure"]
    PRESSURE -.-> BUDGET["Independent one-metre energy diagnostic"]
    LISTENER --> FINAL["Finite float32 pressure"]
    LISTENER -.-> CREDIT["Listener energy diagnostic"]
    AUTO["automatic pairwise modal pressure"] --> AUTO_MIC["microphone pressure<br/>pure readout"]
    AUTO --> LEDGER["modal_energy per owner<br/>vibration · radiated · loss"]
```

Each event derives its collision law from both endpoint ports' element materials and dimensions, `GroupObject` mass, curvature and static flag. Unsupported capabilities raise explicitly; the group path never guesses a shape. A silent bank suppresses only its modal contribution, not direct radiation. The [contact-group contract](physics/contact_groups.md) owns the detailed identity and timeline rules.

Sustained-contact compilation requires complete Newton-derived measured preloads and uses them directly for contact stiffness. Analytic statics is removed: missing measured evidence rejects a sustained-contact group instead of synthesizing loads, while telemetry without sustained-contact evidence remains on the two-body path through `render/rigid/telemetry.py`. Internal member-member preloads set junction stiffness only; external-support reactions alone enter force/moment residual diagnostics against weights and declared loads. No path redistributes measured loads. Per-contact friction is diagnostic in both authored and automatic modes; grounded groups mark equilibrium residuals unevaluated rather than claiming zero imbalance. The formal desktop 562 Hz load-removal measurement remains pending.

Contact-pulse integration has one authority: `render/rigid/pulse.py` submits the native contact-pulse job, whose positive contact relaxation time and oversample-dependent capacity checks define the accepted input contract. The independent Warp contact-pulse wrapper, kernels and their dedicated parity test are retired rather than maintained as a second implementation.

## Spatial listener scope

The spatial path is omnidirectional and free field. It adds no room reverb, occlusion or absorption and does not change the online sensor's causal `64`-bin Log-Mel algorithm or observation shape. `RobotSourceSlot` remains provenance-only and silent. Phase-free statistical sources keep their existing power-versus-coherence scheduling and require physical anchors; independent random-event processes add expected power, while tracks sharing one event remain coherent. Missing anchors are errors rather than implicit receiver placements.

Ordinary canaries use the **current pinned golden**, selected by [tests/sensors/pbr_engine/golden.py](../../../../tests/sensors/pbr_engine/golden.py). The real desktop 562 Hz load-removal measurement remains pending by user decision. Direct listener behavior is part of the public contract and uses the generic native ABI. The [regression baseline](regression.md#verification-layers) distinguishes automated verification from the pending physical measurement.

## Automatic-contact production boundary

The engine continues to consume objects, holds, events and measured preload evidence; it does not import simulation or classify Newton contacts inside physics or render. The implemented producer lives in the audio tier and crosses the existing observation boundary. `AutomaticContactRuntime` resolves configured labels against each control-step batch, retains bounded CPU capture state and saves a versioned artifact or streams complete chunks. Offline loading and application select one Newton world, map shape/body identities to acoustic members, external kinematic supports or ignored ground, aggregate manifold points by canonical port pair, and classify candidate, sustained and released states with hysteresis before constructing records. The [audio producer](../README.md#contact-audio) requires closing motion and measured passive-member change for automatic impacts. Bench supplies independent voices for each pair and mechanism, with measured strikes and continuous work on the same clock.

The audio producer and render both consume the bounded friction chunk, row-adaptation and pair-aggregation contract in `core/friction_stream.py`. The producer retains window grouping and render retains statistical pressure synthesis; neither direction imports the other. A chunk owns one canonical pair's current half-open applied interval under a stable producer segment, while source identity and cumulative activity/work continuity survive window boundaries. Render does not infer a new contact or restart its accounting merely because transport split the interval.

```mermaid
flowchart LR
    SIM["simulation<br/>control-step solved contacts + separate end poses"] --> RT["audio automatic-contact runtime<br/>label resolution · bounded CPU state"]
    RT --> IO["versioned artifact<br/>manifest + numeric arrays"]
    IO --> AUTO["offline producer<br/>world filter · mapping · lifecycle"]
    MAN["manual declarations<br/>hardcoded glue · weld · bolt only"] --> AUTO
    AUTO --> OBS["core observation<br/>event-time GroupObject frames · holds · supports · preloads · diagnostics"]
    OBS --> PHYS["physics<br/>contact groups + signed bilateral port work"]
    OBS --> REN["automatic pairwise render<br/>object/modal-group energy ledger"]
    REN --> MIC["microphone pressure<br/>pure readout"]
    REN --> META["modal_energy per owner"]
    OBS --> LEGACY["Legacy pressure and emission diagnostics"]
    AUTO -. "transient collision" .-> EV["pairwise impact and segment producer"]
    EV --> OBS
    RT --> TEL["ordered telemetry<br/>events · friction · motion · cache"]
    OBS --> SESSION["bounded render session<br/>absolute sample position + modal state"]
    SESSION --> PCM["ordered PCM16 stream<br/>declared clip length"]
```

## Streaming render-session boundary

The streaming session owns the connection between bounded applied windows and ordered PCM output. It requires consecutive absolute sample boundaries, carries modal state across windows, reconstructs only configured pre-roll, and publishes exactly the observation's declared sample count. A final decay tail beyond the clip is discarded. Window metrics and state checksums stream alongside PCM; no consumer needs a full-clip audio, work, radiated-energy or event array.

The [render session contract](render/README.md#streaming-render-session) owns window/state behavior and failure atomicity. The [physics boundary](physics/README.md#modal-group-energy-ownership) owns stable energy identity, while [runtime telemetry](../../../runtime/telemetry/README.md#automatic-contact-audio-connection) owns detailed record history. The v6 physical benchmark retains provenance, device/fallback, cache and 18 s/180 s boundedness gates without changing ordinary renderer signatures.

Automatic mode supports rigid point/area auto mapping only; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Event-time poses are sampled snapshots, not continuous time-varying modes. Exact duplicate manual declarations win with a diagnostic and conflicts are errors. Telemetry holds and preloads are replaced. Each preload window is atomic: all active contacts must share complete consecutive control captures, and a gap or active-set change rejects the whole window. The [automatic contact model](physics/contact_groups.md#automatic-production-contact-model) is authoritative for production evidence. The approved [modal-ledger render boundary](render/README.md#automatic-pairwise-modal-energy-ledger) covers automatic pairwise audio. Its native SI drive integration and streaming ledger use the [current verification layers](regression.md#verification-layers). [Regression.md](regression.md) records current gates and remaining physical-validation limits.

## Load provenance

Live captures, recordings and manual measurements use the same [core contract](core/README.md#coupled-solve-evidence). Determine each component's origin from the evidence or require an explicit declaration when ambiguous. Work signs cannot establish origin.

| Input | Prescribed component | Acoustic model responsibility |
|---|---|---|
| Point or impact | Force, free couple or measured pulse | Reconstruct impulse-only evidence causally with conserved impulse when supported. Constrain generated Hertz pulses separately. |
| Distributed contact | Supplied pressures or resultant | Justify an inferred distribution and preserve the resultant. Count equivalent representations once. |
| Friction | Measured traction and moments | Check generated sliding, rolling and spin texture separately. |
| Robot | External reactions | Enforce motor and structural coupling laws. |
| Soft contact and vented gaps | Supplied loads | Account for internal compression, air exchange and direct radiation under their own laws. |

Static preload establishes the operating state. Geometry locates the load. Only designated dynamic excitation drives vibration. [Physics](physics/README.md#joint-event-feasibility) governs internal constraints and [render](render/README.md#shared-modal-work) evaluates the common trajectory. [Rigid work reports](../README.md#rigid-work-diagnostics) have no control path to either.

## Native execution architecture

Python prepares validated observations, stages publication and handles optional reports. For [automatic reconstruction](render/README.md#interval-execution), the native job evaluates independent material paths in parallel and returns one envelope per participating point. Python projects the resulting wrench once. C++ integrates the shared trajectory and returns signed modal work, energy histories and terminal motion. Warp retains batched transfers without an extra synchronization per substep.

```mermaid
flowchart LR
    E[Completed point evidence] --> H[Native contact reconstruction]
    H -->|Unit-mean envelopes| R[Point renderer]
    R -->|Banks and prescribed drives| N[Native batch]
    N -->|Common motion and work| V[Acoustic balance]
    V -->|Valid| C[Commit state and pressure]
    V -->|Invalid| X[Keep last checkpoint]
```

The implemented production surface exposes one generic synchronous C ABI, `sdt_pbr_run_jobs(const PbrJob*, int, const PbrBatchOptions*, int32_t*)`; the 13 legacy exports are removed from both production `pbr_principled` and `pbr_sdt`. Instrumented and test-only entry points remain separately named and are not production exports. Job kinds cover impact, continuous/forced banks, moving retarded distance, direct listener readout, fluid and friction voices, modal-energy/summary/checkpoint work and coupled string trajectories. Single and coupled string trajectories use the same [native session contract](render/strings.md#coupled-block-execution). Public Python renderer signatures, returned audio/metadata and listener `ContextVar` semantics do not change.

C++ is the sole native dispatcher. Within each channel, Python keeps its existing orchestration and validation but serially materializes every gain or source value that depends on the active listener `ContextVar`, registered listener sources or a `ComponentRadiationCache` before native submission. Python thread pools are confined to compile-only preparation and the bounded automatic pairwise channel dispatcher: preparation returns source-index-ordered results, while rendering runs at most two channels with copied `ContextVar` environments and channel-local caches. Submitted job inputs are read-only for the synchronous call, and oneTBB tasks never enter Python or mutate Python context.

```mermaid
flowchart TD
    subgraph PY["Python boundary — per-channel workers"]
        API["stable renderer API<br/>ordered float32 audio + metadata"]
        CTX["serial listener/source materialization<br/>ContextVars · registered sources · component caches"]
        API --> CTX --> DESC["ordered PbrJob descriptors<br/>read-only native inputs"]
    end
    DESC --> ABI["sdt_pbr_run_jobs<br/>synchronous batch boundary"]
    subgraph CPP["C++ native execution"]
        ABI --> VALIDATE["validate entire batch<br/>classify SDT policy"]
        VALIDATE -->|"moving distance"| MOVING["FP64 distances · int32 flags<br/>node-sample tasks"]
        VALIDATE --> POLICY{"batch composition"}
        POLICY -->|"SDT and non-SDT"| REJECT["reject mixed batch"]
        POLICY -->|"pure SDT"| SERIAL["one SdtSession<br/>serial execution"]
        POLICY -->|"non-SDT"| SCHED["fixed P = 8 scheduler<br/>compiled native configuration"]
        SCHED --> RECON["Independent point envelopes"]
        SCHED --> WAVE["K = 8 mode blocks<br/>B = min(8, remaining blocks, scratch admission)"]
        WAVE --> TASK["oneTBB native tasks<br/>independent mode blocks"]
        TASK --> PARTIAL["double block partials"]
        PARTIAL --> MERGE["merge ascending block order"]
        SERIAL --> RESULT["private result buffers"]
        RECON --> RESULT
        MOVING --> RESULT
        MERGE --> RESULT
    end
    RESULT --> COMMIT{"all jobs valid and complete?"}
    COMMIT -->|"no"| FAIL["commit nothing<br/>lowest descriptor index failure wins"]
    COMMIT -->|"yes"| OUT["publish audio · energy · summary · checkpoints"]
    OUT --> API
```

### Scheduling and memory contract

- Fixed \(P=8\) is compiled into native configuration, not exposed as a Python or runtime tuning option.
- Modes are partitioned into fixed \(K=8\) mode blocks; the final block contains the remaining modes. A wave admits \(B=\min(8,\text{remaining blocks},\text{scratch admission})\) blocks, so block width \(K\) and scheduler/wave width \(P\) are separate constants. The wave does not oversubscribe the fixed scheduler or admit work that cannot fit scratch.
- Each block produces a double-precision partial. The native merge visits block indices in ascending order, making accumulation order independent of task completion order.
- The default scratch cap is 256 MiB. If the cap prevents admission, execution uses the deterministic serial fallback with the same logical block order and output contract; scratch exhaustion is not a batch failure.
- The call is synchronous and transactional: any job failure publishes no audio, energy, summary or checkpoint output. When several descriptors fail, the lowest descriptor index determines the reported failure.
- Audio rendering and every energy, streaming-summary and cumulative-work-checkpoint path use this dispatcher. TBB parallelism never crosses into Python.

### SDT boundary

A pure-SDT batch runs serially under one `SdtSession` because SDT keeps sample-rate and generator state in process globals. A batch containing both SDT and non-SDT jobs is rejected before execution; callers split those workloads into separate batches. This replaces the previous per-export session model and its process-image mutex as the concurrency boundary.

### Numerical and build contract

Double precision is the numerical policy: equivalent serial and scheduled results must agree within analytic/reference tolerances and satisfy physical invariants, rather than match bitwise. Ordinary canaries use the current pinned golden as a separate exact regression gate. The native scalar floating-point controls remain MSVC `/fp:strict` and GCC `-ffp-contract=off`; fast-math and `-march=native` remain excluded.

The default build requires auto-discovered oneTBB in addition to CMake 3.20+ and a C++17 compiler. `scripts/build_native.py` drives CMake for `pbr_principled` and the optional `pbr_sdt` bridge and verifies that production libraries export exactly `sdt_pbr_run_jobs`. `scripts/render_sonic_bench_pbr.py` builds through CMake rather than direct compiler invocation. The SDT bridge remains optional and requires externally supplied SDT sources. [Installation](../../../installation.md#native-acoustic-libraries) records the build boundary, and the [regression baseline](regression.md#verification-layers) records the current gates.

## Compatibility facades

The root modules `evidence_geometry.py`, `distributed_contact.py`, `presets.py`, `si_materials.py`, `usd_geometry.py`, `loaded_contact.py`, `granular_evidence.py`, `deformation_evidence.py`, `release_materials.py`, `geometry_warnings.py`, `sim_bridge.py` and `flow.py` remain importable for external callers. They are the only compatibility layer: engine subpackages must import concrete modules, never these facades. The extraction, physics and render surfaces have no facade of their own; import them from their domain packages.

The acoustic coverage catalog and the task registry share one resolvability invariant: every catalog task ID resolves through `sensetwin.envs.registry.registration`. The unregistered `OSL-AudioPush-Warp-v0` coverage entry, its isolated audio-push environment and its dedicated Newton contact-meter backend are retired together. The ordinary `SenseTwin-PushBlock-v0` task remains registered; catalog consistency is enforced in the registry tests.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` constructors (`PBRAcousticLibrary`, `PBRPhysicalRenderer`, `extract_scene_observation`), lazy observation/contact readers for the streaming session, and the WorldSonus conditioning scripts (`scripts/render_sonic_bench_pbr.py`, which builds the native library and renders the 364-slot release).

Outgoing: ordered 48 kHz finite float32 listener pressure clipped to normalized PCM \([-1,1]\), plus path-appropriate metadata: object-owned modal energy for automatic pairwise audio or independent source-domain credited work for legacy/statistical callers. The streaming session additionally publishes ordered PCM16 bytes, fixed window/scalar metrics and a modal-state checksum bound to its apply manifest. `render_mono_48k` remains the legacy static one-microphone interface, with automatic measured observations selecting their object-ledger route. The engine never writes datasets or videos itself.

## Verification

```bash
pytest -q tests/sensors/pbr_engine/
```

`tests/sensors/pbr_engine/test_architecture.py` enforces the dependency matrix, the absence of wildcard imports and eager domain initializers, the import-breadth budget and the 300-line file limit (one authored preset table, `material/preset/catalog.py`, is exempt because splitting it would invent a boundary the data does not have). The regression baseline and its pinned environment are documented in [regression.md](regression.md). Three fluid comparisons and the native-fluid ordering check skip when the externally distributed SDT binary is absent; the native parity tests use the kernel built by the bridge gate or by `scripts/build_native.py`. Focused direct-listener coverage lives in `test_native_listener.py` and `test_spatial_render.py`; the canonical [verification layers](regression.md#verification-layers) distinguish focused coverage, the engine regression and the pending physical measurement.

The [full-render benchmark contract](render/README.md#sonic-collide-setup-and-full-render-benchmark) defines current real-artifact acceptance. Qualifying impact events, physically real capture geometry, repeat PCM identities and bounded long/short evidence are required for complete physical acceptance. Push-only evidence or approximate capture geometry cannot establish impact-radiation acceptance, and an unaccepted diagnostic render is not published.

## Documents

- [Core](core/README.md) · [Material](material/README.md) · [Evidence](evidence/README.md)
- [Physics](physics/README.md) · [Extraction](extraction/README.md) · [Render](render/README.md)
- [Regression baseline](regression.md)
- [Task coverage and calibration gaps](coverage.md)

## Target physical output

The current spatial and streaming PCM contracts below describe existing delivery paths. The approved physical boundary separates those outputs from receiver pressure.

```mermaid
flowchart LR
    X[Timed mechanical evidence] --> V[Vibration and energy balance]
    V --> R[Radiation and propagation]
    G[Receiver geometry] --> R
    R -->|signed pressure and arrival geometry| A[Audio tier]
    R -. reserved segment intersections .-> Q[Future RTX backend]
    R -. reserved whole path batches .-> Q
```

Receive ordered physical inputs and receiver geometry from audio. Preserve source energy ownership across receiver counts, retain travel time and distinguish incoming directions until microphone weighting. Deliver finite, unclipped Pa with timing and response provenance to the [measurement boundary](../README.md#target-measurement-and-observation). Keep empirical delivery gain and PCM clipping outside physical synthesis.

The [string session](render/strings.md#coupled-block-execution) requires the FP64 native response solver. The native job accepts resolved bridge maps for a complete trajectory through the existing transactional job boundary. Preserve energy checks, pending radiation and resumable state. Use oneTBB for independent complex native work under the [session isolation policy](../../../architecture.md#target-acoustic-execution). RTX support is limited to the two reserved interfaces in the diagram. Neither requires a live RTX backend.

# Principled Physical Acoustic Engine

One-sentence responsibility: turn authored simulation telemetry, USD/config geometry and SI material priors into 48 kHz listener pressure directly at true microphone poses, with an object-level modal energy ledger for automatic pairwise audio, plan-derived per-pair allowance caps for statistical friction and unchanged legacy pressure-budget accounting, without task identifiers or variant-letter branches in the physics.

## Interval synthesis

The Stage 0 target gives [audio](../README.md#approved-interval-boundary) one observation-driven interval path. Existing event, budget and trial paths described below do not establish interval support.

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
| `render/` | Per-mechanism 48 kHz listener pressure at true microphone poses, radiation kernels, the approved automatic pairwise modal energy ledger, plan-derived statistical-friction allowance caps, legacy source-domain accounting and native binding. | [render](render/README.md) |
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

The approved automatic pairwise path and the legacy/statistical path share source compilation and direct microphone propagation, but not energy accounting. Automatic pairwise audio assigns vibration, radiated energy and physical loss to independent radiating modal owners; microphones are pure pressure readout. Statistical friction derives pressure calibration and acoustic efficiency from a physics-compiled material-pair slide plan, then caps actual projected PCM energy by the resulting per-pair allowance. Legacy/statistical paths retain their one-metre source-domain pressure budget and listener-credit checks around those source outputs. Their authored group timeline sums unfinalized interval-group clips and applies the shared gain → float32 → finite → normalized PCM clip finalizer once to the completed clip; interval groups are not individually limited or normalized. The automatic path performs no budget-only reference render and grants no listener credit.

```mermaid
flowchart TD
    OBS["automatic pair sources<br/>signed bilateral port work"] --> OWNER["stable physical member identity"]
    OWNER --> GROUP["independent ModalBank / compiled group<br/>shared bench = one owner"]
    GROUP --> LEDGER["object-level modal energy ledger<br/>vibration + radiated + loss"]
    GROUP --> PRESSURE["pose-aware modal pressure"]
    PRESSURE --> MIC["microphone channels<br/>pure readout"]
    LEDGER --> META["modal_energy per owner"]
    OLD["legacy/statistical sources"] --> BUDGET["unchanged one-metre pressure budget"]
    BUDGET --> OLD_OUT["legacy listener credit + finalizer"]
    OLD_OUT --> OLD_MIC["legacy microphone pressure"]
    STAT["statistical friction<br/>measured pair work + dynamic excitation"] --> SLIDE["physics material-pair slide plan<br/>compile once per canonical pair"]
    SLIDE --> CAL["plan-derived pressure + efficiency<br/>click and structural shares"]
    CAL --> STAT_PCM["actual microphone PCM projection"]
    STAT_PCM --> STAT_CAP["per-pair acoustic allowance cap<br/>energy measured from committed PCM"]
    STAT_CAP --> STAT_OUT["statistical listener pressure<br/>+ scalar pair ledger"]
```

A stable owner keeps cumulative radiated and loss energy across group switches and recontacts. A switch leaves the old bank decaying and starts the new bank at zero modal state; it does not reset cumulative physical output. The uncalibrated `friction_direct` opt-in is rejected because it has no audited owner/work allocation; default structural friction remains supported, and impact direct radiation keeps its separate physical event allowance. Measured impacts compile direct radiation from projected-body impedance and contact force, while modal radiation is reserved first. Each owner's `impact_cap_j` sums its measured event energies, and reserved modal plus coherent direct self-energy must fit that cap. Direct output is not calibrated to a fixed fraction; impact efficiency is diagnostic only and does not drive synthesis or funding. Overlapping direct sources for one owner are measured coherently, and double counting or exceeding the cap is an error. Native forced SI drive and the streaming object ledger use the [current verification layers](regression.md#verification-layers), separately from the pending physical measurement. The [render boundary](render/README.md#automatic-pairwise-modal-energy-ledger) owns accumulation, direct-source compilation and microphone independence; the [physics ownership contract](physics/README.md#modal-group-energy-ownership) owns stable modal-group identity and radiation resistance. The [statistical-friction contract](render/README.md#statistical-friction-energy-and-activity) owns runtime modulation, plan reuse and the PCM-derived allowance cap.

## Listener and legacy-reference separation

The spatial contract evaluates microphone pressure directly from resolved source/radiation geometry at the true world pose of each omnidirectional microphone. Moving geometry uses \(R=\lVert x_s(\tau)-x_r(t)\rVert\), \(\tau=t-R/c_0\): source emission and current receiver evaluation are distinct, negative emission times clamp only the source, and the fallback bracket bounds source speed only. Within each channel, Python serially materializes fixed gains for static microphones and per-sample gain tracks for moving microphones, including every `ContextVar` and component-cache dependency, before submitting native listener jobs. Approved automatic pairwise rendering may run up to two channels concurrently with isolated contexts and caches. The generic `sdt_pbr_run_jobs` ABI carries these prepared values; TBB tasks do not evaluate Python listeners. The one-metre reference remains independent source-domain budget/regression metadata and is never converted into listener audio. Automatic pairwise rendering does not invoke that reference path.

The [native execution architecture](#native-execution-architecture) owns dispatch and scheduling. The [microphone observation contract](core/microphone.md), [listener evaluation contract](physics/listener.md) and [render contract](render/README.md) own geometry, per-channel serial materialization and output behavior. The [regression baseline](regression.md) owns the current verification entry points.

## Contracts

`core/observation.py` defines the payload crossing from extraction into physics and render. It carries authored `group_objects`, `group_holds` and `group_loads`, measured group and support preloads, event-time `GroupObject` frames, external-support records, the automatic-mode flag, geometry provenance fields, and the minimal `RobotSourceSlot` (`source_id`, `object_id`, `port`, `time_s`, `provenance`). The slot records provenance only and produces no sound this round. Core declares these contracts and does not depend on physics; render validates group identities, intervals and posed contact geometry at the boundary before dispatch.

Every radiating face and wall uses the same full-space \(\rho_0\omega/(4\pi)=\rho_0f/2\) radiation operator. Body and graph radiation damping use the far-field solid-angle mean of cross-component coherent gains, not receiver pressure squared. Loaded receivers use exact acceleration \(a=f-2\gamma v-(\omega^2+\gamma^2)q\). Legacy/statistical public group/assembly/timeline paths keep independent source-domain \(4\pi\) accounting with `credited_work_j = sum(P)/f_s + sum(E)` and `source_reference_energy_j` from one no-listener reference render; each listener channel applies its own geometry-corrected `listener_energy_j`/`listener_credit_work_j` check before the same gain → float32 → finite → clip finalizer, which runs once after the completed linear clip sum. The automatic pairwise path instead reports `modal_energy` per radiating owner and uses microphone pressure only as readout, without listener credit or a budget-only reference render.

A contact's impulse, duration and peak force form an optional all-or-none measurement summary. A summary-free strike is legal and may take energy from `DiscreteStrikeEvent`; the group path still requires both endpoint identities. The contact record remains the single statement of contact kind, ports and direction.

`core/flow.py` carries `StageFinished`. A staged computation raises it instead of returning early, so a coordinator can turn the tail of a computation back into a normal return without threading a sentinel through every stage.

`physics/graph` is the framework's model interface: generic elements and junctions, compiled to a `ModalBank`. `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` are self-describing numeric values paired with a generalized coordinate and SI unit: m/kg for the existing length-referred mechanical coordinates and m³/(kg/m⁴) for a duct's volume-displacement coordinate \(Q\). Scene templates calibrate a generic graph to a specific object and are the only layer that may know a legacy `shape` name. The scene-first interface is complete: every accepted body resolves through `body_scene.RULES`, and an unmatched description raises `SceneUnavailable`.

## Contact-group timeline

`group_impact` composes authored N-object contact sets. Hold boundaries automatically partition time into half-open intervals, and an event on a boundary belongs to the new interval. Every interval group renders a complete, unfinalized clip; old and new group clips are summed linearly so the old decay tail remains audible. Gain, float32 conversion, finite-value rejection and normalized PCM clipping occur only once on the final summed clip. `assembly_impact` is the single-object, no-sustained-contact special case with no direct radiation.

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
    PRESSURE --> BUDGET["legacy/statistical independent 1m budget<br/>radiated ≤ input"]
    LISTENER --> FINAL["one final gain → float32 → finite → clip<br/>legacy per-channel energy/credit"]
    BUDGET --> FINAL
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
    OBS --> LEGACY["legacy/statistical render<br/>unchanged pressure budget"]
    AUTO -. "transient collision" .-> EV["pairwise impact and segment producer"]
    EV --> OBS
    RT --> TEL["ordered telemetry<br/>events · friction · motion · cache"]
    OBS --> SESSION["bounded render session<br/>absolute sample position + modal state"]
    SESSION --> PCM["ordered PCM16 stream<br/>declared clip length"]
```

## Streaming render-session boundary

The streaming session owns the connection between bounded applied windows and ordered PCM output. It requires consecutive absolute sample boundaries, carries modal state across windows, reconstructs only configured pre-roll, and publishes exactly the observation's declared sample count. A final decay tail beyond the clip is discarded. Window metrics and state checksums stream alongside PCM; no consumer needs a full-clip audio, work, radiated-energy or event array.

The [render session contract](render/README.md#streaming-render-session) owns window/state behavior and failure atomicity. The [physics boundary](physics/README.md#modal-group-energy-ownership) owns stable energy identity, while [runtime telemetry](../../../runtime/telemetry/README.md#automatic-contact-audio-connection) owns detailed record history. The v6 physical benchmark retains provenance, device/fallback, cache and 18 s/180 s boundedness gates without changing ordinary renderer signatures.

Automatic mode supports rigid point/area auto mapping only; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Event-time poses are sampled snapshots, not continuous time-varying modes. Exact duplicate manual declarations win with a diagnostic and conflicts are errors. Telemetry holds and preloads are replaced. Each preload window is atomic: all active contacts must share complete consecutive control captures, and a gap or active-set change rejects the whole window. The [automatic contact model](physics/contact_groups.md#automatic-production-contact-model) is authoritative for production evidence. The approved [modal-ledger render boundary](render/README.md#automatic-pairwise-modal-energy-ledger) replaces shared pressure-budget accounting only for automatic pairwise audio; its native SI drive integration and streaming ledger use the [current verification layers](regression.md#verification-layers). [Regression.md](regression.md) records current gates and remaining physical-validation limits.

## Load provenance

Live captures, recordings and manual measurements use the same [core contract](core/README.md#coupled-solve-evidence). Determine each component's origin from the evidence or require an explicit declaration when ambiguous. Work signs cannot establish origin.

| Input | Prescribed component | Acoustic model responsibility |
|---|---|---|
| Point or impact | Force, free couple or measured pulse | Reconstruct impulse-only evidence causally with conserved impulse when supported. Constrain generated Hertz pulses separately. |
| Distributed contact | Supplied pressures or resultant | Justify an inferred distribution and preserve the resultant. Count equivalent representations once. |
| Friction | Measured traction and moments | Limit generated sliding, rolling and spin texture separately. |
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

The implemented production surface exposes one generic synchronous C ABI, `sdt_pbr_run_jobs(const PbrJob*, int, const PbrBatchOptions*, int32_t*)`; the 13 legacy exports are removed from both production `pbr_principled` and `pbr_sdt`. Instrumented and test-only entry points remain separately named and are not production exports. Job kinds cover impact, continuous/forced banks, moving retarded distance, direct listener readout, fluid and friction voices, and modal-energy/summary/checkpoint work. Public Python renderer signatures, returned audio/metadata and listener `ContextVar` semantics do not change.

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

The current string session advances coupled states in Python. The target native C++ implementation advances the complete A05 vibration coupling, including string, bridge, body, cavity and exterior loading. Preserve energy checks, pending radiation and resumable state. Use oneTBB for independent complex native work under the [session isolation policy](../../../architecture.md#target-acoustic-execution). RTX support is limited to the two reserved interfaces in the diagram. Neither requires a live RTX backend.

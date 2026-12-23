# Pressure rendering

Render advances timed acoustic inputs and publishes pressure, state and audit evidence together.

## Passive field microphones

`field_microphone.py` receives uniform committed observations from a task solver. One read at each channel's world position gives pressure and particle velocity at the same instant. Interpolate the path linearly between timed positions and hold the end poses outside the path.

```mermaid
flowchart LR
    A[Committed field] --> Q[Read pressure and velocity]
    M[Channel trajectories] --> Q
    Q --> D[Directional pressure]
    D --> L[Whole-episode low-pass and rate conversion]
    L --> F[Causal device impulse response]
    F --> N[Independent seeded channel noise]
    N --> W[Observation windows]
```

With unit axis $n$ pointing towards the source, omni fraction $a$ and air impedance $Z$, read $a p - (1-a) Z n \cdot u$. This gives omni at unity, cardioid at half and figure eight at zero. Downsampling uses a centered Kaiser-windowed polyphase filter with zero extension at episode edges. Apply the device response on the delivery clock from rest. Add Gaussian pressure noise after filtering. Mask only the final samples outside active windows, preserving all device and solver history. Reject rates above the validated field clock until the drive is solved again at adequate resolution.

## Graph session target

For full-spectrum evolution, consume physical operators and timed drives under a single interval decision. Return provisional work, refinement needs and optional reactions to the task. Online refinement also requires joint acceptance in one-way mode. Replace the coarse candidate with the accepted fine history and continue from its terminal state. Replay follows committed subdivisions without wall-clock decisions. Supply [audio](../../README.md#graph-observation-target) only with committed observation history. Apply [interval checks](intervals.md#full-spectrum-acceptance) even when no microphone is active.

The approved graph path takes a compiled equilibrium and ordered core records. Evaluate [forced and free segments](physics.md#continuous-propagation-target), [contact events](point-patch.md#event-isolation-target) and [shared string forces](strings.md#continuous-string-target) on their physical intervals. Use FP64 for initial comparisons. Numerical proposals require independent refinement before selection.

```mermaid
flowchart TD
    O[Committed checkpoint] --> T[Private coupled trial]
    T --> V{Events, work and motion resolved?}
    V -->|No| D[Discard private state]
    D -->|Refine from opening| T
    D -->|Limit reached| F[Report unresolved interval]
    V -->|Yes| G{Joint decision needed?}
    G -->|Yes| S[Task coordinator decision]
    S -->|Reject| D
    S -->|Joint acceptance| K[Commit once]
    G -->|No| K
    K --> O
    K --> P[Deliver indexed output]
    P -->|Delivery failure only| P
```

A checkpoint binds model and input versions, input position and clocks to mechanical and air states, contact memory, events, random cursors, active sources, filters, pending arrivals, work accounts and staged output. Include [audio history](../../README.md#graph-observation-target) at the same boundary. Discard changes none of these. Return trial loads only to the [task coordinator](../../../../envs/sim2real_bench/README.md). Replay consumes accepted inputs without a force callback.

### Recovery comparison

The task owns durable archives. Render supplies versioned initial state, accepted subdivisions and the history needed to reconstruct new field observations. Compare replay from drives alone, replay from full checkpoints at several intervals and event-bounded continuous solution representations. Never fit across jumps. Include any supporting drives, contact histories and delayed arrivals required for recovery.

Use identical committed inputs and accuracy targets for scraping, plucking, long decay and delayed reflections. In a fresh process test both random queries and continued evolution inside segments, around separation and around echo arrival. Compare against uninterrupted state, waveform, events and energy. Record bitwise agreement, errors and first failure. Distinguish evaluation from recomputation. Report total and compressed bytes including metadata and indexes, bytes per simulated second, increments over drives alone, shared assets separately, bytes read, recomputed duration and latency. Selection awaits these results.

### Known modal loads

`modal_window.py` provides a standalone one-way receiver for a fixed bank and port map. Supply the complete ordered prefix of force changes since the last deadline, including changes during skipped observations. Each change replaces the held load at its physical time. Changes exactly at the new deadline belong to the next call. The producer retains future events and resolves simultaneous inputs into a single load. Unknown contact transitions require a separate event solve before submission.

```mermaid
flowchart LR
    C[Checkpoint and accepted changes] --> S[Split at force changes]
    S --> M[Timed modal response]
    M --> B[Native readout at retarded times]
    A[Waves in flight] --> J[Join in arrival order]
    B --> J
    J --> O[Requested pressure]
    J --> P[Pending pressure]
    M --> D[Motion at deadline and last force change]
    P & D --> K[Publish together on success]
```

Return the bank's reference pressure on a half-open absolute audio window after a fixed nonnegative flight delay. Evaluate fractional flight directly on the shifted emission grid. Across a gap compute only the emissions needed by this window or still in flight. Preserve the last force change as the propagation origin so observation splits never introduce extra mechanical steps or truncate ringing. Restore within the same receiver to replay from its committed input position. Failed calls keep that position and every pending arrival. A successful call consumes the window once. Microphone processing, feedback and archive delivery remain separate.

### Required graph checks

These are migration gates. Existing suites provide baseline cases only.

| Contract | Evidence required |
|---|---|
| State and publication | Extend the string session and archive tests under `tests/sensors/pbr_engine/` with delayed arrivals, arbitrary splits, restore and injected rejection. Compare random cursors, events and work. |
| Dynamics | Compare a forced oscillator and long decay to analytic propagation. Refine time, basis and nonlinear solves separately for contact and sympathetic motion. Check the [energy balance](intervals.md#graph-energy-target) independently. |
| Feedback | Run the [free-pick checks](../../../../sim/physics.md#acoustic-reaction-target) after a known analytic load. |
| Offline delivery | Extend `tests/envs/test_benchmark_audio_archive.py` and `tests/envs/test_benchmark_audio_retry.py` to reject old inputs and compare fresh cross-process replay against live PCM samples and Mel frames. Report the first mismatch on the same build and platform. |

## Assembly session

Render submits prepared jobs to the [shared core binding](../core/README.md#shared-native-binding). Existing renderer imports expose the same descriptors and numerical submission interface.

Under the [native migration contract](../README.md#native-migration-contract), Python accepts consecutive physical endpoints with absolute timing, coordinate convention, stable element identities and reproducible initial scene and calibration. Reject gaps, overlaps and invalid bindings. Only a raw observation capture can bypass the native library. The [string recorder](strings.md#coupled-block-execution) prepares strategy A at construction and retains each accepted drive block for replay. Online rendering consumes only data through the observation deadline. Offline rendering reads the same sequence without advancing the robot clock.

```mermaid
flowchart LR
    D[Timed endpoints] -->|Opt in| A[Drive archive]
    A -->|Offline| T[Native interpolation and sample clock]
    D -->|Online| T
    M[Compiled component and instance] --> T
    T --> P[Physics trial]
    P --> F[Receiver and audit staging]
    F -->|Whole call succeeds| C[Commit]
    C --> O[Online observation]
    C -->|Optional| R[Result archive]
```

Both modes use the same compiled model and [sample policy](strings.md#production-sample-policy). A successful call delivers the requested sample count synchronously. Publish only after every internal batch and device operation completes. On failure report the category, absolute sample and affected element where applicable. Restore the call entry state including mechanics, air, contact, receiver history, delay lines, clock, cumulative accounts, recorder position and pending output. Snapshots at any committed endpoint preserve continuation independently of external block size.

Native window jobs filter modal banks and mix receiver pressure. For robot motion, render supplies the ordered drive and pending receiver arrivals. The [physics model](../physics/README.md#propagation) advances the shared body and air state. Render carries delayed pressure into the next window and publishes per-interval evidence.

## Connected assembly execution

The string session receives [compiled assembly data](../physics/README.md#time-domain-assemblies) and measured boundary trajectories. The session owns [block advancement and replay](strings.md#coupled-block-execution). Advance all strings on the shared body in one coupled step. The recorder preserves their identities for replay. The [numerical trials](string_trials.md) run separately from production. Return completed pressure blocks, work and replay evidence to the [Bench recorder](../../../../envs/sim2real_bench/README.md#a05-ukulele-tuning).

```mermaid
flowchart LR
    G[Compiled port maps] --> S[Session]
    D[Boundary trajectories] --> S
    S --> J[Coupled native job] --> S
    S --> B[Completed blocks and archive]
```

## Interval execution

The [interval design](intervals.md) specifies how render advances [measured intervals](../core/README.md#interval-evidence) using [compiled models](../physics/README.md#interval-models) and returns pressure and reports to the [engine](../README.md#interval-synthesis). Separate trial paths below have their own admission checks.

Python in `point_interval.py` assembles ordered records on a fixed modal basis. It projects reconstructed wrenches and groups banks using the load-dependent normal links from `pressure_link.py`. Motion and receiver geometry may change at each substep. C++ advances the resulting systems in one synchronous [native batch](#native-execution-boundary), keeping the samples of each connected system in physical order. Python applies receiver geometry and carries delayed arrivals. Receiver count leaves the trajectory and emitted energy unchanged.

| Native job kind | Python preparation | C++ responsibility |
|---|---|---|
| 16 | `native_interval.py` | Advance isolated banks through ordered loads and silence. |
| 17 | `native_reconstruction.py` | Evaluate independent causal wrench envelopes before projection. |
| 18 | `native_linear.py` | Solve linked banks together under held external loads and internal reactions. |
| 19 | `native_nonlinear.py` | Advance explicit six-axis ports on their common modal system with local refinement. |

The [nonlinear patch path](point-patch.md) selects the last job explicitly. The automatic point path uses the linear and isolated jobs. For eligible distinct banks, tangent stiffness varies with compressive load. `transmission.py` tracks extension and force on each link, evaluates viscous loss from displacement increments and computes the change in spring energy at fixed extension when stiffness changes or a link disappears. Signed reaction work enters each bank's balance and cancels against the link's work in the [system report](../../README.md#session-balance-and-debug-comparison). Only external work and parameter work enter the system from outside.

Bank and link solvers reject nonfinite or inconsistent internal results before publishing a trajectory. These checks are separate from the optional comparison against independent mechanical evidence after commit.

`point_reconstruction.py` prepares the automatic renderer's default drive. The native reconstruction job evaluates independent completed point intervals together before projection. Each uses only its own opening and closing motion, recorded surface geometry, material priors and causal onset history. A caller-supplied reconstruction replaces this stage. Predictions and legacy holds pass through unchanged.

For a new compressive contact with decelerating approach, the renderer approximates Hertz indentation with a half sine over the elastic contact duration. A measured positive opening gap delays the pulse by its closing time. Otherwise the first loaded substep supplies the onset. Only overlap with this completed step contributes. A later confirmation never replays the strike.

Tangential motion sweeps each opposing anchor over a seeded spatial field fixed to its own surface. The renderer integrates the linearly varying relative velocity in the opening frames. Each material's roughness and friction determine the height and spacing of the field. The loaded aperture filters short wavelengths. Height fluctuations perturb elastic indentation before unilateral Hertz loading. No slip means no roughness fluctuation.

Both mechanisms share one nonnegative envelope with unit mean over the substep. Applying it to the entire participating wrench preserves its impulse and free couple at the captured point. This constraint uses the measured load alone and precedes any work calculation. Without an applicable elastic material pair or stated curvature, retain the measured hold.

```mermaid
flowchart LR
    A[Bound observations] --> B[Recover and reconstruct point wrenches]
    B --> C[Project all sources by bank]
    C --> D[Ordered native batch]
    D --> E[Motion and closing states]
    E --> F[Readout and retained arrivals]
    D -.-> G[Diagnostic work and loss]
    E -.-> G
```

```mermaid
flowchart LR
    C[Projected interval loads] --> S[Ordered C++ solve]
    P[Mechanical graph and contact laws] --> S
    S --> M[Python receiver readout]
    S -.->|Motion and force traces| D[System balance]
    P -.->|Storage and loss models| D
    D -.-> R[Diagnostics]
```

## Encoded audio

The ordered writer can supply each encoded window to [replay reporting](../../../../learning/visualization/README.md#streaming-finalization-contract) during the temporary write.

```mermaid
flowchart LR
    E[Encoded PCM16] --> W[Temporary WAV]
    E --> M[Optional level measurements]
    W --> C[Commit after validation]
    M -->|failure| D[Discard temporary WAV]
```

## Joint CPU publication

`publication.py` advances a fixed set of independent physical owners on one 48 kHz clock. `publication_sources.py` translates model results to signed receiver pressure and keeps the original per-owner energy evidence. The producer must use stable physical names across models for every emitting body and work supply, including contacts represented by different measurement systems. Receivers must describe the same poses in the declared order across all calibrations. Identity and calibration provenance cannot be inferred from waveforms.

```mermaid
flowchart LR
    Input[Complete consecutive records] --> Copy[Private model states]
    Copy --> Point[Measured point solve and bank readout]
    Copy --> Bridge[String or robot exterior field]
    Copy --> Patch[Joint soft and vent admission]
    Copy --> Particles[Particle events at one metre]
    Particles --> Room[Room paths including direct sound]
    Patch --> Flight[Fixed radial flight]
    Point & Bridge & Flight --> Delay[Match room filter latency]
    Delay & Room --> Mix[Sum Pa and apply receiver gains]
    Mix --> Check{Finite and exclusive ownership?}
    Check -->|Yes| Commit[Publish evidence and pressure with next states]
    Check -->|No| Reject[Keep previous checkpoint]
```

The caller assigns each physical supply and radiator to one solve for the entire session. Overlapping banks and shape pairs are also checked where the models expose them. A shared interaction needs a single joint solve. Separate routes cannot pool a deficit or add another direct path. Only particles use the room model here. Point, string and robot fields already include propagation. A patch uses one sample per measured interval with each signed channel treated as an isotropic energy wave. Its optional colocated opening uses mouth pressure and flight from the mouth radius. Channel interference at a microphone never changes the admitted work.

Advance every owner through quiet intervals to release stored motion and pending arrivals. The common processing delay is 64 samples in addition to physical flight. Replay starts from a private checkpoint. This detached reference copies state and retains ownership history for the session. It assumes fixed geometry and independent systems with no mechanical feedback between owners.

[String sessions](strings.md) couple flexible picks, strings and a vibrating body to the acoustic field. The render module owns block preparation and publication for the native response job.

The standalone [robot vibration solve](../physics/robot.md) supplies signed surface velocities for exterior field evaluation. The observation slot remains silent and has no automatic dispatch.

## Particle sources

The optional [particle source renderer](physics.md#particle-sources) consumes SI contact intervals from a single physical system and independent acoustic reference observations. `particle_sources.py` partitions available work, `particle_calibration.py` estimates emission statistics and `particle_stream.py` returns causal one-metre pressure and event evidence. It schedules signed finite ringing pulses, carries tails and integrates their realized sum at the source. The sum of nominal event yields can differ from emitted energy because pulses interfere. The caller owns contact extraction, calibration provenance, physical system matching and listener projection. Use a single stream per system and exclude these contacts from other voices.

Optional previews estimate [tin radiation](tin_shell.md) and [pouring sound](pour.md) from physical drives and explicit empirical assumptions. Their output requires independent calibration before quantitative use.

## Local soft response

The producer assigns a vibration share of each point's dissipative sliding work. Other banks and friction-driven vents can use the remainder subject to the joint check. The uniform patch mode receives the signed projection across points, while opposing motion dissipates the unresolved share.

`soft_response.py` admits a fixed patch's [mechanical response](../physics/README.md#local-soft-response) alongside existing banks and optional openings. Each interval supplies closing compression energy, signed local slip at each participating point, strain change and its measured vibration work. Slip draws only from dissipative sliding work. Positive sliding work remains a debit in the common check. Release draws at most the measured drop in compression storage. A fracture increment requires new crack area and independently measured released work. A fold alone never creates a tear.

```mermaid
flowchart LR
    Step[Bound interval and patch measurements] --> Proposal[Soft bank and compression trial]
    Proposal --> Check[Joint prefix admission]
    Gap[Optional measured gap volumes] --> Check
    Other[Other structural banks] --> Check
    Check -->|accepted| Output[Independent source amplitudes and air pulses]
    Check -->|accepted| Next[Carry patch, bank and air state]
    Next --> Proposal
    Check -->|infeasible| Reject[Discard entire proposal]
```

Online and replay consume the same chronological records. Separation requires prior unloading and allows free vibration and vent discharge. Without an opening, compression supplies no direct air sound. Source amplitudes represent signed square roots of interval joules, before listener projection. This interface assumes a fixed material, patch and resonance over the stream and independent evidence for incremental work, including any fracture release available after irreversible loss.

The optional [vented gap](air_pumping.md) consumes [air pumping](../physics/air_pumping.md) increments alongside the fixed structural trial.

Render produces signed listener pressure at 48 kHz and reports source energy separately from receiver observations.

## Detached trial continuity

For a [continuous point interval](../../README.md#point-ownership-adapter), advance every bank through loaded and quiet substeps using the [interval drive](#interval-execution). Carry bank state and [delayed arrivals](../physics/listener.md#stationary-point-arrivals) across captures. Verify the solver's [acoustic balance](../physics/README.md#joint-event-feasibility) before publication. Independent comparisons against rigid motion never alter the drive or the result.

The detached trial locates both endpoints on the absolute sample grid within the capture clock's absolute tolerance. Each measured duration must independently span that whole number of samples.

`point_trial.py` owns trial motion by world, group and member set. The [physics transfer](../physics/README.md#recompiled-modal-coordinates) must account for every bank, including undriven banks. A failed transfer leaves the last verified interval available for retry. An assembly change requiring a physical transition model remains unsupported.

```mermaid
flowchart LR
    P[Verified motion] --> M[Match physical owners]
    S[Current scene] --> M
    M --> T[Transfer every bank]
    T -->|Verified| J[Shared modal work]
    J --> B[Check against previous stored energy]
    B -->|Balanced| N[Next candidate]
```

`point_readout.py` verifies [microphone pressure](physics.md#fixed-point-histories) against the accepted joint motion. `point_motion.py` retains accepted emissions for [moving point arrivals](../physics/listener.md#moving-point-arrivals). It interpolates measured microphone orientation in the acoustic frame and returns raw pressure alongside the directional sum. Missing orientation prevents directional readout.

```mermaid
flowchart LR
    H[Retained emissions] --> Q[Current interval]
    N[Accepted native trajectory or verified replay] --> P[New emissions]
    P --> Q
    Q --> W[Visit each receiver and its emissions in order]
    W -->|Same fixed omnidirectional receiver| C[Read prepared arrival samples]
    C --> S
    W -->|Other geometry or unresolved packet| A[One reusable packet buffer per receiver]
    A --> L[Share receiver transforms within each accelerated surface]
    L --> S[Sum in emission order per receiver]
    S --> F[Validate all channels before publication]
    W --> T[Retain packets with pending waves]
```

For short emissions from large surfaces, a fixed omnidirectional receiver can reuse a bounded pressure timeline computed from the full source track. Its trailing boundary includes silent nodes. Each interval checks the receiver again before reading the timeline. The original emission remains available for changes in geometry and retries. A frozen aperture can share its projection across emissions with identical modal coordinates.

`point_wrench.py` uses the opening component placement for a tracked trial. The closing placement contributes to propagation and continuity.

`plate_pickup.py` evaluates [automatic point loads](../physics/contact_groups.md#coordinate-frames) in the plate frame. Only the physical rectangular point map’s bending contribution changes. The force retains its measured lever arm and a free couple acts on rigid rotations. The same projection maps force into the bank and motion back to the point for work. Authored patch trials and calibrated flat or weighted pickups keep their declared maps.

The renderer keeps a bounded cache of immutable modal inertia records and plate mode orders. A change to the element or its named boundary ports requires a matching entry. The current assembly supplies the mode shapes even on a cache hit.

```mermaid
flowchart LR
    P[Opening component placement] --> G[Place port and rotate modal maps]
    E[Element and named boundary ports] --> I[Reusable modal inertia]
    I --> C[Angular pickup]
    A[Local mechanical assembly] --> C
    C --> G
    A --> G
    G --> B[Evaluate bending at each measured position]
    B --> L[Project frozen point wrench]
    G --> L
    L --> V[Verify modal work]
    V --> R[Receive accepted emissions]
    T[Component and listener tracks] --> R
```

## Detached normal patch

[Explicit contact mechanisms](point-patch.md) couple calibrated nonlinear ports to the modal trajectory. `modal_patch.py` prepares a stationary normal site for the detached point stream and carries the measured gap with the returned bank motion.

## Shared modal work

The CPU adapter in `shared_work.py` evaluates a candidate interval independently of live playback. Each interaction supplies separate normal and friction forces in the bank's modal basis. Silent banks advance through the entire interval. A rejected batch or invalid balance yields no candidate, including when the loaded library lacks shared work support.

```mermaid
flowchart LR
    A[All bank states] --> F[Validate modal dimensions]
    D[Interaction drives] --> F
    F -->|Retained modes| J[One job per bank]
    F -->|Empty basis| Z[Empty motion and zero work per interaction]
    Z --> V
    J --> N[Native batch]
    N -->|Input rejected| C[Check a known valid silent bank in isolation]
    C -->|Accepted| E[Keep original input error]
    C -->|Also rejected| R[Identify loaded library and suggest rebuild]
    N -->|Energy and signed work prefixes| V[Check balance]
    N -->|Terminal motion| V
    V -->|Bank claims| P[Physics prefix check]
    V --> Q[Candidate next motion]
```

## Contact resolution

Live and replay renderers pass every participating mode to the solve. A loaded joint uses one LuGre contact for the entire bank. Ranking by radiated amplitude would discard motion that changes the slip at the contact. The native batch accounts for resonator storage per mode during preflight.

```mermaid
flowchart LR
    S[Measured scene and pose frames] --> G[Group assembly]
    G --> B[Modal solve]
    B --> P[Listener pressure]
    B --> A[Energy audit]
    J[Joint slip and preload] --> C[One LuGre contact]
    C -->|Common force| M[All joint modes]
    M -->|Contact velocity and energy| C
    M --> R[Mount radiation]
    R --> P
```

## Contact drive

Measured rolling power gates excitation at emission time. Listener pressure can arrive after a short powered interval has ended because propagation and modal decay take time.

Render measured friction alongside accepted impacts. Advance existing vibration through unpowered intervals without fresh friction drive. A retained force sample can support auditing but cannot fund excitation. Preserve state across windows and apply each impact once. Microphones share the same source energy budget.

When the compiled pairwise paths use the same world, group, members, modal basis and radiation model, `modal_energy_combined.py` places each strike on the traction bank's sample clock. Each load does signed work against the common motion, including motion already present at the start of the window. A generated strike still draws on its own collision allowance. The posed bank reads the summed drive once per receiver. Direct transients remain separate.

The owner ledger reports the shared bank's storage, radiation and material loss once. Only input work has a separate physical measurement for each drive. Mechanism-specific output totals cover independently driven banks alone. Diagnostics identify shared owners and mark a joint comparison incomplete where overlapping members lack a common compiled basis or compatible radiation model. Those independent tracks retain their existing playback and separate balances. No transfer between them is inferred.

```mermaid
flowchart LR
    W[Measured dissipation] --> F[Powered friction]
    F --> B[Modal state]
    E[Compatible impact] --> B
    E & F --> W2[Signed work against shared displacement]
    B --> W2
    B --> R[Owner storage and losses]
    I[Separate impact basis] --> A[Independent response]
    A --> P
    B -->|decay| B
    B --> P[Listener pressure]
```

## Spatial rendering

`render_spatial_48k` returns `(n_mics, n_samples)` in stable microphone order. That public signature, float32 output and metadata remain unchanged by the approved oneTBB refactor and uniform-push optimization. Each channel serially materializes fixed gains for static microphones and per-sample gain tracks for moving microphones, including listener `ContextVar`, registered-source and `ComponentRadiationCache` dependencies, before native submission. The renderer binds its `NativeBatch` through `native_batch_scope` so moving retarded geometry also uses the production C++/oneTBB path. Prepared observations continue to reuse read-only source plans. Automatic pairwise rendering keeps its modal energy ledger and native forced SI drive rather than the legacy pressure budget. The production native boundary is the generic synchronous `sdt_pbr_run_jobs` ABI described below; the 13 legacy production exports are removed.

```mermaid
flowchart TD
    OBS["CausalSceneObservation<br/>microphone specs · poses · frame"] --> DISP["render boundary<br/>identity · interval · source validation"]
    DISP --> PATH{"pairwise friction or eligible<br/>measured impact-only?"}
    PATH -->|"yes"| OWNER["stable modal owner<br/>signed bilateral port work"]
    OWNER --> LEDGER["object-level modal energy<br/>vibration + radiated + loss"]
    OWNER --> AUTO_PRESSURE["pose-aware modal pressure<br/>native forced SI drive"]
    AUTO_PRESSURE --> AUTO_MIC["microphone pressure<br/>pure readout · no credit"]
    LEDGER --> META["modal_energy per object"]
    PATH -->|"no · legacy/statistical<br/>or sustained group"| PLAN{"supported prepared plan?"}
    PLAN -->|"yes"| PREP["read-only source plans"]
    PLAN -->|"no"| OLD["legacy mechanism dispatch"]
    PREP -->|"prepared friction"| CACHE["component radiation cache<br/>fixed projections · moving retarget"]
    PREP -->|"other prepared sources"| CHAN["fresh listener gain + audio"]
    CACHE --> CHAN
    OLD --> REF
    OLD --> CHAN
    REF -->|primary slide plan and modal response| REUSE["Observation-local slide reuse"]
    REUSE -->|matching inputs only| CHAN
    PREP --> REF["one independent no-listener<br/>1m reference render"]
    REF -.-> BUDGET["Source reference diagnostics"]
    CHAN --> OLD_MIC["legacy listener pressure"]
    OLD_MIC --> LIMIT["Finite float32 pressure"]
    OLD_MIC -.-> CREDIT["Listener diagnostics"]
    AUTO_MIC --> AUTO_FINAL["Finite float32 pressure"]
    click DISP href="#native-execution-boundary"
    click OWNER href="../physics/README.md#modal-group-energy-ownership"
    click CACHE href="../physics/README.md#component-radiation-caching"
    click PLAN href="#continuous-friction-rendering"
```

For powered rigid slides, `slide/reuse.py` retains at most one primary slide plan and one unprojected modal response during a spatial render. Each pass gets a private plan for matching material, geometry and contact inputs. Each pass still runs the slide and grain hooks and generates its own excitation. Only identical excitation and modal filter inputs can reuse the response. Projection, mixing and pressure accounting remain independent for the reference and each listener. Returning or raising ends the reuse scope.

## Native execution boundary

`sdt_pbr_run_jobs(const PbrJob*, int, const PbrBatchOptions*, int32_t*)` is the sole production native entry point for audio, energy, summary and checkpoint jobs. Python retains validation, plan ownership, listener/source context setup and final public representation. Context-sensitive work is serial within each channel. The uniform-push path permits a bounded two-worker channel dispatcher and a compile-only preparation pool; neither submits Python callbacks into oneTBB. Instrumented and test-only native entry points are documented separately from the production ABI.

```mermaid
flowchart LR
    subgraph PY["Python channel worker"]
        OBS["observation + prepared plans"] --> CTX["listener ContextVars<br/>registered sources · component cache"]
        CTX --> GAINS["serial gain/source materialization<br/>friction: bounded bank chunks"]
        GAINS --> JOBS["ordered PbrJob descriptors<br/>per friction chunk"]
    end
    JOBS --> ABI["sdt_pbr_run_jobs<br/>synchronous C ABI"]
    subgraph NATIVE["C++ dispatcher + oneTBB"]
        ABI --> CHECK["whole-batch validation"]
        CHECK --> SDT{"SDT composition"}
        CHECK -->|"moving distance"| MOVING["FP64 distances · int32 flags<br/>node-sample tasks"]
        SDT -->|"mixed"| REJECT["reject batch"]
        SDT -->|"pure SDT"| SESSION["one SdtSession<br/>serial"]
        SDT -->|"non-SDT"| WAVE["fixed P = 8<br/>K = 8 mode blocks"]
        WAVE --> ADMIT["B = min(8, remaining blocks,<br/>scratch admission)"]
        ADMIT --> TASK["native tasks only<br/>no Python calls"]
        TASK --> PARTIAL["double partials"]
        PARTIAL --> MERGE["ascending block-order merge"]
    end
    SESSION --> RESULT["private result buffers"]
    MOVING --> RESULT
    MERGE --> RESULT
    RESULT --> COMMIT{"whole native batch succeeds?"}
    COMMIT -->|"no"| NONE["publish nothing<br/>lowest failing index"]
    COMMIT -->|"yes"| OUT["stable audio + metadata<br/>energy · summaries · checkpoints"]
    click PY href="#native-execution-boundary"
    click ABI href="../README.md#native-execution-architecture"
    click NATIVE href="../README.md#native-execution-architecture"
```

C++ owns scheduling. The compiled native configuration fixes \(P=8\); Python exposes no worker-count control. In block-parallel modal kernels, modes are partitioned into fixed \(K=8\) blocks, with a short final block when needed. A wave admits \(B=\min(8,\text{remaining blocks},\text{scratch admission})\) blocks, so at most eight block tasks execute concurrently. Block partials use double precision and merge in ascending block order. The default 256 MiB scratch cap deterministically falls back to serial admission when needed. A synchronous call returns only after all results are committed; any failure leaves all caller-visible outputs unchanged and reports the lowest failing descriptor index.

Moving retarded geometry uses the same ABI as `PBR_JOB_MOVING_DISTANCE = 12`. Its native transaction supports separate FP64 distance and int32 flag outputs, rejects incompatible shared-output aliasing, and accumulates multiple additive jobs correctly. The [physics moving-geometry contract](../physics/README.md#native-moving-retarded-geometry) owns per-surface preparation, current pose-local distance evaluation and host budgets. Invalid or unsupported native cells and absent native execution hard fail; only an explicit `backend="numpy"` reference call uses the CPU solver.

Pure-SDT batches execute serially under one `SdtSession`. Mixed SDT/non-SDT batches are rejected before execution and must be split by the caller. This policy covers SDT fluid and friction audio as well as non-SDT listener, modal-energy, streaming-summary and checkpoint jobs.

The numerical policy is double mathematical equivalence: serial, parallel and scratch-fallback paths must agree within analytic/reference tolerances and satisfy the same physical invariants, not bitwise. Ordinary canaries use the current pinned golden as a separate exact regression gate, and public renderer signatures/output/metadata remain stable. The [engine architecture](../README.md#native-execution-architecture) owns the batch contract and the [regression baseline](../regression.md#verification-layers) owns current gates.

## Uniform-push preparation and channel execution

The uniform-push optimization changes reuse and execution boundaries, not acoustic inputs or accounting. Each prepared friction render owns one per-render `ComponentBuildCache` in addition to its radiation cache. A component entry is keyed by the actual immutable `ElementSpec` and exact set of named ports, so display names and object ids cannot substitute for actual element state. Concurrent requests for one key share a single build. The retained canonical component is a detached read-only snapshot, and every caller receives its own mutable snapshot; mutation cannot affect another source, channel or later render. Whole compiled assemblies remain freshly assembled from those components, preserving contact-load and group-pose effects. Sources are neither coalesced nor quantized, and loads, gains, events and source realizations retain their existing values.

```mermaid
flowchart LR
    SOURCES["ordered friction sources<br/>exact loads · gains · events"] --> PREP["per-render preparation<br/>ComponentBuildCache"]
    PREP --> SHARED["shared compiled plan<br/>read-only banks · drives · poses"]
    SHARED --> REF["one reference metadata pass"]
    SHARED --> CLONE["per-channel clones<br/>private radiation caches"]
    CLONE --> WORK["bounded channel workers<br/>at most two"]
    WORK --> ORDER["microphone-indexed results"]
    ORDER --> COMMIT["one ordered public result"]
    WORK -->|"failure"| NONE["drain · close · publish nothing"]
    click PREP href="../physics/README.md#component-model-reuse"
    click CLONE href="#automatic-channel-parallelism"
```

Compilation concurrency is confined to the preparation boundary. Its worker count is internal and injectable for tests, defaults to one, and returns source-index-ordered results or raises without publishing a partial plan. The shared prepared plan is frozen before rendering; channel clones share its compiled banks, drives, pose tracks and impact data while isolating mutable radiation caches and constant-gain state. Closing a clone releases only that channel's wrapper, not shared source state.

### Automatic channel parallelism

Automatic pairwise friction rendering uses the channel dispatcher when more than one microphone is declared and the request is eligible. The default `channel_dispatch="auto"` requires CUDA and hard fails when CUDA is unavailable; it never silently changes to serial execution. A renderer may explicitly set `channel_dispatch="serial"` to request serial channels without a CUDA gate. Legacy/statistical rendering and unsupported plans remain serial. This is a Python channel-level exception to the native scheduling boundary, not a change to the fixed native \(P=8\) configuration within each channel.

Each worker receives a copied `ContextVar` environment, sets its own listener context and an empty registered-source set, and restores both in `finally`. The prepared plan and its mutable caches are channel-local. Every worker starts from a deep copy of the parent's modal displacement/velocity state and returns its terminal state with the ordered channel result. Listener readout cannot change mechanical state: all successful channel states must have identical keys and values before one parent-state commit. Results are placed by microphone index rather than completion order, so stable channel order and per-channel metadata do not depend on scheduling. Any preparation, rendering or validation failure cancels pending work, drains submitted work, closes channel clones and publishes no partial audio, metadata or modal state; the outer boundary then closes the shared plan. Native batch transactions retain their own whole-batch failure atomicity.

Streaming sessions checksum committed terminal motion. `friction_owners.py` resolves the world from point evidence where supplied. Unbound single-world scenes use world zero. Each group and member set carries motion only while its modal operators and component basis remain identical. A replacement basis starts at rest. Within the posed friction plan, different simultaneous bases for the same owner or conflicting shared pose samples make playback ambiguous and reject the candidate. [Contact drive](#contact-drive) describes the separate treatment of independently compiled impact models.

```mermaid
flowchart LR
    F[Prepared signed drives] --> G[Group by world and physical bank]
    G --> M[Align drives and component poses on the sample clock]
    M --> C[Chunk distinct banks]
    S[Opening motion] --> P[Native playback per microphone]
    C --> P
    P --> A[One pressure contribution per bank and microphone]
    P --> T[Commit one terminal motion per bank on success]
```

The stream core advances each supplied bank through silent samples as well as active forcing. Independent legacy pair assemblies with overlapping membership remain separate approximations. They cannot establish a joint energy balance. The detached joint trial requires a unique bank for each member. Stateful playback uses native CPU jobs because forced-device playback lacks terminal motion.

## Source ownership

| File group | Owns |
|---|---|
| `renderer.py` | `PBRPhysicalRenderer`: construction, public API, validation, scalar/spatial dispatch and listener-frame output. Native binding uses the generic `sdt_pbr_run_jobs` entry. |
| `coordinates.py` | Acoustic-frame identity detection and world-to-group microphone point and quaternion transforms. |
| `listener.py` | Listener validation, native gain retargeting and sample-aligned listener contexts. |
| `listener_geometry.py` | Full-clip or absolute-time-span retarded geometry for \(R=\lVert x_s(\tau)-x_r(t)\rVert\), retaining the complete source track for exact endpoint interpolation and the receiver at the current absolute time. |
| `windows.py`, `window_bounds.py` | Active forcing, RT60 decay and conservative propagation spans; local listener and component-pose windows retain absolute sample time, with bounded read-only sample-axis and pose-metadata caches. Contained pose windows reuse trusted read-only track views; endpoint-clamped windows retain their explicit sampling semantics. |
| `modal_energy*.py` | Object-owned scalar modal ledgers, native summary/checkpoint binding, coherent bank aggregation, signed-work funding and collision/direct-impact checkpoints. Microphone pressure never enters these audits. |
| `spatial.py`, `channel_dispatch.py`, `channel_dispatch_policy.py` | Ordered microphone dispatch, including the CUDA-gated two-channel automatic pairwise path, copied context isolation, stable result order and failure atomicity; the one-time world-event observation view, per-observation source-plan lifetime, direct group-space source propagation and legacy geometry-corrected listener credit remain here. The policy helper owns the default CUDA hard-fail gate and explicit serial opt-in. Automatic pairwise channels remain pure readout. |
| `prepared.py`, `group_prepared.py` | Supported-mechanism selection, read-only source-plan lifetime, prepared authored group/timeline rendering and legacy fallback. |
| `plan_cache.py` | Process-local reuse of compiled rigid impact banks through bounded `ByteLRU` retention. Per-event contact laws, excitation and mutable pickup gains remain freshly prepared. |
| `../preparation/` | Compile-only bounded source preparation with ordered all-or-nothing results; this engine-level domain has no engine-domain imports and is consumed by render. |
| `friction_prepared.py`, `friction_source_plan.py` | The prepared bilateral-friction source plan shared by reference and listener work, including per-render component-build and radiation reuse, shared compiled state with channel-local cache clones, and active-span readout; automatic pairwise energy follows the separate ledger boundary. |
| `friction_batch.py`, `forced_device.py` | Ordered native friction submission, transactional native terminal-state staging, stable mechanical bank keys, production moving-distance jobs through the shared native batch, and the existing opt-in CUDA forced-audio accelerator. The public renderer signatures are unchanged. The device boundary supports one active listener, one posed leaf-surface component per bank and zero initial modal state; independent bank streams merge in source order and commit only after finite/shape validation. Missing CUDA, dependency/initialization failures and budget refusal hard fail with backend/device/budget/reason diagnostics. Unsupported device geometry may select the transactional native path with fallback diagnostics. Stateful streaming dispatches use that native path because the device boundary does not return terminal oscillator state. |
| `session.py`, `pcm.py`, `metrics.py` | Bounded render-session lifecycle, consecutive absolute windows, fixed modal-state continuity/checksum, ordered atomic PCM16 publication, and incremental audio/activity/energy metrics. Output is trimmed to the apply manifest's declared sample count. |
| `statistical_friction_*.py` | Pair ledgers, measured activity, bounded material plans, texture generation, source radiation, pending arrivals and listener diagnostics. |
| Listener evaluation | Per-channel worker preparation of fixed gains for static microphones and per-sample gain tracks for moving microphones, including component-cache reuse; the generic native ABI receives materialized read-only inputs. |
| `rigid/`, `slide/`, `joint/`, `fluid/` | One mechanism per subpackage: mixin, stages and family helpers. Rigid contact inputs, slide fields, finalization, pulse preparation, reusable plans, local listener readout, prepared native bank output and listener-independent direct fragments remain separate responsibilities within the domain. |
| `soft.py`, `soft_fixture.py`, `soft_fragment.py` | Deformation, fracture, direct fragment emission and shared fixture motion. |
| `soft_energy.py`, `soft_modal.py` | Independent observation and energy integration of soft sources. |
| `granular.py` | Granular-bed mechanisms. |
| `assembly.py` | The authored `assembly_impact` entry: the single-group case of the group renderer, one object with no sustained contact. |
| `group.py` | The `group_impact` entry point for authored N-object timelines: validates group identities, required measured preload coverage for sustained contacts and posed contacts at the render boundary, prepares shared contact pulses once, submits ordered bank jobs for each interval group, routes boundary events to the new interval, sums old and new unfinalized group clips, evaluates direct radiation once for the clip and invokes the shared finalizer once after the linear sum. |
| `kernels/` | Modal, patch, friction, fluid, grain and deformation radiation kernels. |
| `geometry.py`, `geometry_parts.py` | Contact geometry for the authored group path comes from endpoint ports and event data; existing telemetry mechanisms retain their declared geometry handling. |
| `container_contact.py` | The rigid contact a body makes with its container, rendered for the liquid and grain voices that cannot own it. |
| `pressure_budget.py`, `group_timeline.py` | Signed group superposition, finite float32 pressure and diagnostic reference and listener energy. |
| `native_buffer.py` | Read-only native input and private result buffer addresses used by job descriptors. |
| `constants.py` | Microphone gain and captive relaxation constants. |

## Contracts

- `render_spatial_48k` returns float32 listener pressure with shape `(n_mics, n_samples)` plus metadata. Microphone order is the resolved entry order. Public rendering enters through bounded `render_stream_window` or `RenderSession`; the whole-episode mono entry is retired.
- Microphone pressure is calculated directly. Resolved modal surfaces recompute complex Rayleigh gains at each microphone pose, including per-sample retargeting for motion. Direct and compact sources use source strength, retarded source-to-microphone \(1/R\) amplitude and \(R/c_0\) delay. Moving geometry distinguishes source emission time \(\tau=t-R/c_0\) from the receiver's current time \(t\); negative \(\tau\) clamps only source sampling, and the source-only subsonic bound owns fallback rejection. Production moving distances use the native C++/oneTBB job with current pose-local SciPy `cdist` preparation and cached bracket bounds, not host world-current \(N\times T\times3\) arrays. No one-metre or reference waveform is scaled, delayed or converted into listener audio.
- The render entry applies the observation's rigid world-to-group frame once. It creates an observation view whose world event positions are group points, while the listener boundary independently transforms microphone positions as points and composes orientations as `q_group = q_frame * q_world`. Group objects, ports, apertures and the source/anchor APIs remain in group coordinates, so spatial propagation and credit do not transform them again. Point translation never applies to vectors. An absent or identity frame preserves the existing arithmetic, and the no-listener reference keeps its independent source-domain coordinates.
- Python materializes listener gains serially within each channel worker. Static microphones supply one fixed retargeted gain per mode; moving microphones supply per-sample gain tracks. The existing fixed-stride-`0` and sample-count-stride meanings remain internal data-layout contracts. `ContextVar` values, registered sources and component-cache-sensitive gains are resolved before `sdt_pbr_run_jobs`; oneTBB tasks receive no Python context. The [listener contract](../physics/listener.md) owns geometry and serial materialization.
- A supported legacy/statistical spatial observation prepares one source-domain plan for its independent reference and every microphone. Rigid primary, rail and landing plans keep separate pulse tables; each authored timeline interval likewise keeps its own table. Modal banks, pulse/derivative tables and direct source fragments are read-only and live only for that `render_spatial_48k` call. A prepared friction render's component-build and radiation caches have that same per-plan lifetime. Listener gains, output audio, source-anchor registries, channel-clone radiation caches and pressure budgets are per channel. Reference and listener outputs retain separate finalizers.
- Prepared rendering currently covers rigid impact observations without positive slide power or sustained rail friction, plus authored assembly, group and group-timeline observations. For automatic observations without friction sources, any sustained group evidence — holds, loads, preloads, supports or support preloads — keeps legacy mono/spatial group rendering. Only all-measured impact-only automatic observations use the forced object-ledger plan. An unmatched automatic event retains valid holds and becomes event-only only when no valid active holds remain; neither case removes the original observation's sustained evidence or upgrades it to the forced impact-only route. Within that impact-only route, a mixture of measured and authored events is rejected explicitly instead of falling back to legacy accounting; nonmeasured or empty event sets also keep legacy dispatch. Other mechanisms and unsupported rigid continuations keep their existing Python rendering path, then submit supported native jobs; a library without the required generic native ABI is rejected at construction after cutover.
- Phase-free statistical sources retain the power-versus-coherence scheduler and require physical anchors. Independent random-event processes add expected power; branches linked by one stable shared-event identity stay coherent, while equal timestamps or roles do not imply sharing. A missing anchor is rejected.
- On legacy/statistical paths, source-domain radiated power and pressure-budget metadata remain independent of listener audio. A spatial render performs one additional no-listener render at the conventional one-metre reference; its top-level metadata reports source-domain credited work and reference energy. Each microphone channel instead reports its own full-space-equivalent listener energy and geometry-corrected listener credit. The two domains are never compared as though they were the same quantity, and the one-metre waveform is never converted into listener audio. Automatic pairwise rendering performs no such budget-only reference render.
- Microphones are omnidirectional. The spatial path adds no room reverb, occlusion or absorption, no online Log-Mel change and no sounding `RobotSourceSlot`.
- Render validates authored `group_objects`, `group_holds`, `group_loads` and optional `group_preloads` before dispatch: escaped identities, unique non-self-referential `contact_ports`, endpoint identities, preload payload types, half-open intervals, posed contact geometry and immutable cached `port_rows`. Physics validates measured support-port coverage. Local port coordinates continue to drive modal sampling; derived group-frame coordinates drive contact geometry, load placement and face radiation. The telemetry adapter explicitly retains abstract port pairing because it states no relative placement; authored timelines do not receive that exception. Core declares these inputs and does not import physics. `RobotSourceSlot` is provenance only and produces no sound this round.
- Render forwards measured preload evidence unchanged to physics. It does not infer missing loads or turn force/moment residuals into corrected preloads. Sustained-contact groups require complete measured evidence; analytic statics and load redistribution are removed. Group metadata exposes sliding groups, unevaluated-statics groups and the evaluated force/moment residual summaries; an unevaluated zero residual is not a balance claim.
- `ModalBank.radiation_gain` is a native complex value. The render kernels read `Re(g)` on the velocity channel and `Im(g)` on the acceleration/omega channel; a real gain is the legacy velocity-only readout. `_render_modal_impacts` and the native kernel use the same formula.
- The single-bank impulse renderer derives a generated strike's compression impulse from incident kinetic energy and the reciprocal inertia at the contact. Even modes silent at the receiver contribute to point motion. A prescribed load retains its measured impulse. Both modal excitation and direct transmission use the resulting impulse. Receiver pressure, microphone clipping and optional WorldSonus presentation processing play no part in this solve.
- The pluck sums its two radiation paths before reading them: the bank's gain plus the mount's aperture phase, read as `Re(g)` on the sine channel and `Im(g)` on the cosine channel. A stochastic slide or joint texture weights its modes by `|g|`, because a random process has no phase to carry and only its power spectrum matters. The source scheduler combines expected powers only for independent random-event processes; shared-event tracks stay coherent, and per-sample RSS is not an independence rule.
- `mechanism_kind` selects exactly one entry point; unsupported mechanisms raise.
- `assembly_impact` requires an authored single-object assembly and endpoint contact identities. It is the no-sustained-contact special case of the group plan with direct terms off. `group_impact` supports authored N-object groups and is the entry for multi-object contact.
- A group plan shares compact pulse and derivative tables across ordered bank jobs. An event at a hold boundary belongs to the new interval. Sum complete group clips including old decay tails and convert the completed sum to finite float32 pressure once.
- A strike between two members of one group drives their pair row. A strike whose ends are in different groups drives each side in its own group, and the two pressures still sum coherently because they come from the same event. Each event's collision law is derived from its endpoint materials, dimensions, `GroupObject` mass, curvature and static flag; unsupported capabilities raise instead of guessing a shape.
- Direct radiation (volume, dipole, patch) runs once for all clip events rather than once per group, because it is a property of the contact. A silent group bank suppresses only that group's modal contribution and never suppresses its direct radiation.
- A group is a connected component, so a member belongs to one group in an interval. Shared members such as a bench occur once in that assembly and render once; no shared-member fold is needed.
- A group with no positive oscillatory modes has an empty modal sum. Its events still appear in diagnostics and contribute direct radiation. A bank containing only ultrasonic modes still contributes to mechanics.
- A summary-free strike is legal when both endpoint identities are present; event energy may come from `DiscreteStrikeEvent` when the contact has no all-or-none measurement summary.
- Group switches preserve old tails without transferring modal state to the new group.
- Group, assembly and timeline renderers report continuous work and discrete event credit once for the completed sum. The [reference formula](physics.md#physical-direct-impact-radiation) converts a compact one-metre pressure track to equivalent full-space joules. Listener diagnostics use receiver geometry and count event credit only for arrivals inside the clip. Neither credit changes sample amplitudes.
- The graph is the model interface for new scenes; scene templates calibrate generic graphs to objects. Group rendering never selects a shape by family name.
- The native execution library is mandatory. The renderer requires `sdt_pbr_run_jobs` and rejects a library without that generic ABI at construction.
- Automatic backend selection never converts unavailable CUDA or insufficient host/device/scratch budget into CPU execution. Eligible Warp work hard fails with the requested backend, device and reason; budget failures also state the rejected byte estimate. Native moving geometry and native forced dynamics remain explicit production authorities, not CUDA fallbacks. The legacy `numpy` selector requests CPU execution, including native FP64 host contraction. Small contractions may also run on the host. Empty inputs, zero-energy windows and constant-input reuse remain equivalent skips.
- Render depends on physics for plans, evidence for contact-pair data, material for priors and core for the observation.
- Statistical friction consumes the core bounded chunk and pair-aggregation contract. Render does not import the audio automatic-contact producer.

## Component radiation cache

The component cache belongs to one `PreparedFrictionRender`; it is not global and is never reused by another render. Its entries use immutable authored component identity when available, falling back to aperture object identity, together with exact frequencies and exact local receiver coordinates. Entries retain strong references and expose read-only full coordinate Rayleigh projections so assembled mode blocks preserve coherent coordinate sums. Retention is bounded to 256 exact-key entries and 64 MiB of retained arrays/containers by shared LRU accounting. Listener derived tracks, component builds and automatic support-port placements use the same entry/byte-bounded policy; render cache metrics include their actual retained bytes. A moving component whose pose rows are all distinct bypasses full-projection retention for its unique runs; repeated poses keep the cache. The [physics contract](../physics/README.md#component-radiation-caching) owns this identity and projection contract.

The render boundary applies the world-to-group rigid transform to complete friction vector and position tracks as array matrix operations. It does not traverse samples through scalar point/vector callbacks; component-local transforms are likewise shared by each component's sub-surfaces.

A static listener with fixed components computes each distinct projection once and reuses the fixed readout only over the source's active span. Samples outside that span keep zero gains, so reuse cannot turn an inactive source into a full-clip excitation. This broadcast is prepared on the Python side; native stride `0` remains a whole-buffer fixed gain and no native stride contract changes. In a mixed group, static components use the cache while moving components retain retarded `gain_track` evaluation. A moving microphone keeps per-sample evaluation at its changing local receiver coordinates.

The cache is radiation-only: forces, modal state, pressure and events remain owned by their existing plans and render channels. Silent apertures contribute correctly shaped zero static and track projections rather than dropping coordinates or changing assembly shapes.

The active friction span is the union of positive sampled power and nonzero sampled traction, so a zero-power force excursion remains visible to the funding audit. Legacy/statistical friction energy credit solves propagation geometry only over that active span; zero-power, zero-traction samples keep zero credit, and absolute-time interpolation preserves the original retarded solution. Continuous native rendering starts at the first active drive sample because the oscillator state and all earlier drive samples are zero. Reference, moving-listener and automatic pairwise renders retain the RT60 decay tail; a fixed static-listener gain is reused over that local output window. The sliced per-sample gain stride equals the sliced sample count; fixed gains retain stride `0`.

## Automatic pairwise modal energy ledger

The automatic pairwise render boundary keeps one energy ledger per independent radiating `ModalBank` or compiled group. Multiple contacts on the same group share that owner, and a shared bench has one ledger rather than one per contacting body. Each bilateral port records signed work for its own owner; equal-and-opposite contact forces transfer work between owners instead of creating a shared pressure allowance. Structural branches draw from their owner's vibration energy and must not create another source of work.

For each object/modal owner, the ledger distinguishes modal vibration energy, cumulative radiated energy and cumulative physical loss. `ModalBank.radiation_resistance` and structural loss supply the physical split; no term is derived from microphone pressure. Top-level render metadata reports `modal_energy` per object, keyed by its stable modal owner.

The native forced-bank path advances displacement and velocity with the exact zero-order-hold state transition. Signed port work is measured independently as force times displacement change, while radiated and nonradiative energy use the analytic speed integral. Production audits stream one fixed scalar summary per coherent bank; collision boundaries use cumulative-work checkpoints from the same native pass. They retain the nonzero forcing span and a decay tail bounded by two RT60 periods of the slowest mode rather than materializing full-clip vibration, work, radiated or loss arrays. Propagation geometry alone uses a conservative \(D_{\max}/c_0\) history margin; that margin never truncates modal decay.

Forced impacts use the absence of a seating track as the unit-seating sentinel, avoiding a clip-length all-ones allocation. An explicitly supplied seating track must also be unit; a nonunit track is rejected by the impact energy audit. Output windows retain active forcing plus the RT60 decay tail, while local listener and component-pose windows add only the conservative propagation history needed for retarded evaluation. Pose bounds, fixed-pose flags and sample axes are cached with bounded retention; local windows keep absolute sample time and use the parent microphone context for pre-window receiver history.

Prescribed impact loads keep their measured drive. Their direct transients follow the projected-body impedance and contact force without a prior modal reservation. Direct energy is measured at the source per event. Generated strikes with a common collision identity share a work allowance. Within each pool the check sums positive modal work by owner and direct self-energy, combining overlapping direct pulses coherently within each owner. Unrelated collisions keep separate checks. All emitted pressure retains its sign at the microphone.

The [direct impact report](physics.md#physical-direct-impact-radiation) distinguishes modal and direct radiation. The [benchmark](#sonic-collide-setup-and-full-render-benchmark) evaluates scalar evidence after rendering.

Friction chunk transport preserves producer ownership: each bounded chunk covers one canonical pair's half-open current applied interval, while stable source/segment identity and cumulative state continue across windows. Splitting a window never creates a second contact, repeats work or resets impact/friction lifecycle state.

Checkpoint requests contain only the owner/bank's own physical-event boundaries and its local zero boundary. Unrelated banks and events therefore do not enlarge another bank's checkpoint output. Shared banks still retain all local segment boundaries needed for coherent cumulative-work reduction.

The optional `friction_direct` branch has no calibrated pressure-per-force coefficient or audited owner/work allocation. The automatic pairwise path therefore rejects that opt-in explicitly; default structural friction remains supported. The generated impact check covers only its own collision.

```mermaid
flowchart LR
    WORK["signed port work per owner"] --> VIB["modal vibration energy<br/>native exact ZOH dynamics"]
    VIB -->|"radiation_resistance"| RAD["cumulative radiated energy"]
    VIB -->|"structural + damping loss"| LOSS["cumulative physical loss"]
    VIB --> PRESSURE["pose-aware modal pressure"]
    PRESSURE --> MIC["microphone samples<br/>pure readout · no credit"]
    PHYS["compiled projected-body source<br/>contact force"] --> DIRECT["overlapping direct events"]
    DIRECT --> SELF["Direct source radiation"]
    SELF --> EMISSION["Direct emission per stable member"]
    EVENT["Generated collision work"] --> CHECK["Generated source check"]
    SELF & WORK -.->|Generated events only| CHECK
    DIRECT --> MIC
    OLD["old owner at group switch<br/>continues decay"] --> VIB
    NEW["new owner at group switch<br/>zero initial modal state"] --> VIB
    RAD --> META["modal_energy per stable member"]
    LOSS --> META
    VIB --> META
    click WORK href="../physics/README.md#modal-group-energy-ownership"
    click VIB href="physics.md#object-level-modal-energy-ledger"
    click MIC href="#automatic-pairwise-modal-energy-ledger"
```

Group switches and recontacts preserve cumulative radiated and loss energy under stable physical member identity. The old bank continues its decay while the new bank starts at zero modal state; neither switch resets the member's cumulative physical output. Stable ledger identity is separate from the current render owner: grouping and work budgets use each compiled group's current connected-member snapshot, while other-interval connections cannot enlarge that group or its budget. Metadata retains stable ledger identity under the [physics contract](../physics/README.md#modal-group-energy-ownership), not from a transient interval or compiled graph name.

The automatic pairwise path reads pressure directly at each receiver. Legacy source and listener credits are diagnostics. All paths preserve finite physical pressure above digital full scale until delivery.

Native forced SI drive and the streaming object ledger are implemented. The [rendering physics](physics.md#object-level-modal-energy-ledger) records the accounting relations, the [complex radiation contract](../physics/radiation.md#radiation-resistance-and-modal-ownership) owns radiation resistance, and the [current verification layers](../regression.md#verification-layers) record automated checks separately from the pending physical measurement.

## Continuous friction rendering

The approved automatic pairwise path compiles each friction source as a frozen bilateral graph and applies signed port work to its modal owners. Structural branches drive both acoustic graphs from the same traction realization with equal-and-opposite generalized forces. Measured traction and the frozen graph's modal traction maps are consumed in the same assembly/group frame; member pose tracks update radiation geometry only. Pose-aware radiation evaluates each moving member at the listener's true pose. Same-owner branches retain phase, while independent owners sum pressure according to their source coherence. The uncalibrated `friction_direct` opt-in is rejected on this path; generated impact radiation has a separate collision work check.

`angular_budget.py` adds generated textures to the prescribed drive once and evaluates each component's signed work on the resulting shared motion. The report distinguishes measured traction from generated sliding, rolling and spin. Each generated component must fit its own cumulative work supply at each prefix. An infeasible component raises an error. Prescribed traction remains signed, including when it removes energy.

### Statistical friction energy and activity

The slide plan for each measured run supplies reference pressure calibration and branch shares. Measured power, load and motion control runtime activity. The [source calculation](physics.md#material-pair-pressure-calibration-and-allowance) gives distinct totals for captured work, expected radiation and realized one-metre emission. Only the finite work supply constrains the source. The expectation predicts an ensemble average.

```mermaid
flowchart LR
    PAIR["Material pair and reference load"] --> COMPILE["Compile slide plan"]
    COMPILE --> CAL["plan-derived pressure calibration<br/>click + structural branch shares"]
    TRACKS["window-varying measured<br/>power · load · traction"] --> GATE["Powered motion"]
    CAL --> TEXTURE["statistical texture excitation"]
    GATE --> TEXTURE
    TEXTURE --> PRESSURE["Signed pressure at one metre"]
    PRESSURE --> PCM["Microphone projection"]
    TEXTURE -.-> INPUT["Acoustic input from radial velocity and impedance"]
    PRESSURE -.-> ENERGY["Measure source radiation"]
    INPUT & ENERGY -.-> CHECK["Check each outgoing wave sample"]
    WORK["Measured power"] --> GATE
    CAL & WORK -.-> EXPECT["Expected radiation"]
    CHECK & EXPECT -.-> REPORT["Pair diagnostics"]
    PCM -.-> LISTENER["Listener measurements"]
    click COMPILE href="physics.md#material-pair-pressure-calibration-and-allowance"
    click PCM href="physics.md#statistical-friction-ledger-and-activity"
```

The [realization audit](intervals.md#independent-energy-audit) covers the outgoing wave at the one-metre reference sphere. The calibrated radial velocity follows from the signed texture, measured power and air impedance before pressure generation. Integrate impedance times squared velocity over area and time for the modeled acoustic input. Independently integrate squared source pressure divided by impedance for radiation. This memoryless transfer stores and dissipates no energy. Compare each sample within 64 double-precision epsilons relative to the larger energy and retain failures across fragments so opposite errors cannot cancel. This diagnostic never changes pressure or state.

The scalar pair report separates active captured work, full measured work, modeled acoustic input, emitted energy and expected radiation. This checks consistency of the calibrated wave model. It cannot establish how much friction work went to heat or storage. Mechanical loss and residual remain unavailable for statistical friction. Accumulated mechanical metrics cover modal motion alone. Listener energy is a diagnostic and cannot alter the source or set pressure gain.

Measured activity follows the powered mechanism. Rolling and spin can contribute with zero slip. Keep nonzero force at zero power visible to the audit. Release and contiguous-run accounting remain the responsibility of the incremental render-session metrics. Active-friction acceptance requires at least two active windows, one contiguous active run and an active-window digital-silence fraction no greater than 0.25. Active RMS and peak are reported for diagnosis without loudness bands; these are engineering evidence gates, not absolute-pressure calibration.

### Non-periodic statistical texture

Each stable pair, port, source and segment selects a signed random field indexed by absolute sample. Receivers observe the same realization. A finite impulse response filter removes DC and sets the theoretical output variance to one. The compiled pressure calibration and square root of measured power set the level. Window boundaries leave the seed unchanged.

```mermaid
flowchart LR
    A[Absolute sample and source identity] --> T[Signed filtered texture]
    P[Active run power and material calibration] --> F[Source pressure]
    T --> F
    F --> H[Owned pressure and emission position]
    H --> R[Retarded receiver projection]
    H -->|Still in flight| NEXT[Next receiver window]
    NEXT --> R
    MIC[Microphone position at reception] --> R
    F -.-> E[Measure owned samples once]
    R --> M[Sum signed arrivals inside the output interval]
```

Filter context shapes the random field. Only active source samples emit pressure, each with its own power, cutoff and measured position. A microphone receives these samples with distance delay and inverse-distance spreading. Linear interpolation against silence outside each emission can put the first contribution in the sample containing the fractional arrival. Contributions that meet at a receiver add with their signs.

For a complete buffer, arrivals can extend past the source chunk up to the clip end. Streaming writes each receiver core once and keeps pressure still in flight for subsequent cores, including those without contact evidence. Delays beyond the bounded history are rejected. A tail requires no additional source work or synthetic release.

## Sheet deformation and avalanche radiation

Adhesive peel and other non-paper sheet avalanches derive their radiation scale from authored sheet geometry and SI material priors. The two largest finite positive specimen or `deforming_surface` dimensions define the sheet area, and the resolved gauge supplies its thickness. Their bending and airborne-transit times set the radiation corner; the resulting piston radiation resistance competes with intrinsic plate loss. Missing sheet area or gauge produces zero radiation efficiency rather than a dimensionless default area. The [rendering formulas](physics.md#soft-deformation-and-fracture) own these relations.

```mermaid
flowchart LR
    SHEET["authored sheet dimensions + gauge<br/>SI material prior"] --> SCALE["sheet area + corner frequency<br/>piston radiation / intrinsic loss"]
    POWER["measured continuous power"] --> SNAP["micro-snap response<br/>90% of continuous work"]
    POWER --> BED["independent bed response<br/>0.316² of continuous work"]
    EVENTS["measured fracture events"] --> JOULE["coincident event energies<br/>accumulated in joules"]
    JOULE --> MACRO["macro release response"]
    SCALE --> GAIN["physical pressure scale"]
    SNAP --> WAVE["Shared pending wave"]
    BED --> WAVE
    MACRO --> WAVE
    WAVE --> GAIN
    GAIN --> PCM["Signed pressure"]
```

Each snap releases a portion of work already stored at its onset. Coincident fracture records supply one packet. The bed, snaps and fractures update the same [pending wave](physics.md#causal-packets-and-shared-motion) before its next sample leaves the surface. Measure realized radiation on that signed output.

## Real-scene modal/statistical composition

One fixed real-scene observation can contain measured impacts and statistical friction. They remain separate physical and accounting paths until their pressure is summed in ordered PCM; neither path borrows the other's budget.

```mermaid
flowchart LR
    ARTIFACTS["fixed contact + observation artifacts"] --> APPLY["bounded streaming apply"]
    APPLY --> WINDOW["ordered observation window"]
    WINDOW --> IMPACT["measured impact evidence"]
    WINDOW --> FRICTION["statistical friction sources"]
    IMPACT --> OWNER["stable modal owners<br/>signed port work"]
    OWNER --> MODAL["forced modal pressure<br/>direct impact radiation"]
    OWNER --> IMPACT_LEDGER["Modal and direct emission"]
    FRICTION --> TEXTURE["Signed non-periodic texture"]
    TEXTURE --> PAIR_PCM["statistical texture PCM"]
    TEXTURE -.-> PAIR_LEDGER["Captured work and source radiation"]
    MODAL --> SUM["ordered PCM sum"]
    PAIR_PCM --> SUM
    SUM --> OUTPUT["finite float32 / PCM16<br/>state continuity + hashes"]
    OUTPUT --> PUBLISH["accepted atomic publication"]
    IMPACT_LEDGER --> METRICS["scalar energy metrics"]
    PAIR_LEDGER --> METRICS
```

Each voice retains its own source evidence across transitions. Friction work cannot fund a generated impact. The [full-render benchmark](../regression.md#verification-layers) checks the resulting metrics.

Isolated measured impacts compile only the contact components reachable from their endpoint members. For an automatic interval with an unmatched event, [physics event attribution](../physics/contact_groups.md#automatic-event-attribution-and-isolation) retains the event's own contact and excitation while keeping valid active holds; only an interval with no valid holds compiles as event-only. Authored friction fallback likewise compiles only the connected component or components containing the source pair, retaining every authored member and contact in those components. Unrelated scene objects and their loads, preloads and supports are excluded from this compile-only scope, so they cannot change its validation, group/mode metadata, bank count or native audio jobs.

Energy accounting follows the modal ledger rather than a shared source pressure budget. Native forced SI drive, scalar summaries and cumulative-work checkpoints use the generic job ABI. Legacy slides without pair sources keep their previous pressure-budget accounting.

Offline automatic-contact application accepts one bounded window and caches authored support-port placements per exact member pose within that apply. Repeated snapshots with unchanged pose reuse those placements; changed poses rebuild them. Production reads sequential windows lazily. Replay audio observation artifact format v4 moves events, droplets, group-object frames and microphone frames into ordered `streams.jsonl` records and exposes a forward-only cursor with fixed overlap retention. Writers require explicit stream and audio-block iterators and exclude streaming history from the fixed manifest. Readers reject fixed microphone-frame manifests and older formats explicitly; the benchmark does not silently materialize legacy stream rows into memory. These producer and replay details do not change the renderer's observation boundary.

### Bounded native friction submission

Native friction groups prepared drives before materializing local windows in stable bank order. The internal bank budget bounds the number of windows, listener gains, combined drives and private native outputs held together. Empty windows consume no native descriptor.

```mermaid
flowchart LR
    PLANS["distinct physical banks"] --> CHUNK["bounded bank chunks<br/>internal budget"]
    CHUNK --> PREP["local window<br/>listener gains · drive"]
    PREP --> RUN["synchronous native run<br/>private chunk outputs"]
    RUN --> ADD["bank-order addition<br/>private full-audio staging"]
    ADD --> NEXT{"more banks?"}
    NEXT -->|"yes"| CHUNK
    NEXT -->|"no"| COMMIT["one caller-audio commit"]
    RUN -->|"failure"| DISCARD["discard staging<br/>caller audio unchanged"]
```

The staging starts as a private copy of caller audio. Each successful chunk adds its windows in the original order, preserving existing-channel addition order and sample alignment. Only after every chunk succeeds is staging copied back once. Preparation, native dispatch or validation failure therefore leaves caller audio byte-for-byte unchanged, while extending the native whole-batch failure contract across chunks. Native diagnostics retain batch-local descriptor indices, and a failed chunk prevents later chunks from running. This bounds transient source-bank preparation memory by one chunk plus the required full-audio staging; it does not bound the prepared source plans themselves or the final audio allocation.

### Production moving-geometry benchmark

`tests/sensors/pbr_engine/benchmark_moving_geometry_warp.py` benchmarks the CPU retarded-distance reference against native C++/oneTBB moving distance, not Warp. The default native library is `build/native/Release/pbr_principled.dll`; set `PBR_NATIVE_LIB` for another build.

```powershell
python tests/sensors/pbr_engine/benchmark_moving_geometry_warp.py --representative
```

The benchmark requires every native distance to match the CPU reference at `rtol=3e-13`, `atol=3e-14` and fails on CPU fallback. Its defaults are F=4, S=64 and N=16; `--representative` selects F=24, S=1024 and N=729. The [physics benchmark contract](../physics/README.md#native-moving-geometry-benchmark) owns warmup, automatic size reduction and smoke details.

### Per-step rendering boundary

The online caller decides whether to accept a rendered interval. A trial shares the native backend and deterministic compilation caches while isolating modal displacement and velocity, energy totals, session metrics and the sample clock. Cache occupancy may change on a failed trial. Only accepted intervals contribute to the acoustic state used by the next render.

```mermaid
flowchart LR
    Session[Committed session] --> Trial[Trial render]
    Cache[Shared compiled data] --> Trial
    Trial -->|pressure| Caller[Online feature extraction]
    Caller -->|accept| Session
    Caller -->|failure| Drop[Discard trial]
```

Current-core rendering uses only the available control interval. The caller preserves the absolute sample cursor and modal state. Offline collection and replay share the same causal source clock across streaming windows.

```mermaid
flowchart LR
    STEP["control step"] --> FEATURES["causal online audio features<br/>eval default"]
    STEP --> OPT{"per-step PBR requested?"}
    OPT -->|"no"| POLICY["policy / control continues"]
    OPT -->|"yes"| OBS["bounded current-core observation"]
    OBS --> CORE["RenderSession.render_core<br/>no tail wait · caller advances cursor"]
    CORE --> PLAN["compiled rigid bank reuse<br/>ByteLRU · amplitude-independent identity"]
    PLAN --> RENDER["pressure render<br/>synchronous call or async submission"]
    RENDER --> CONSUME["render consumer"]
    POLICY --> CONTROL["next control step"]
    click CORE href="#per-step-rendering-boundary"
    click PLAN href="#compiled-impact-plan-reuse"
```

### Compiled impact plan reuse

Compiled rigid impact banks are reusable only when material, geometry and contact topology are unchanged. If either body is a box, the incident energy and speed must also match because the strike footprint determines panel pickup gains. Energy-dependent held-rail banks bypass reuse. The `ByteLRU` retains read-only bank templates under independent 64-entry and 64 MiB limits. Event amplitude, contact laws and per-event excitation are rebuilt on every use, and mutable pickup gains remain private to the returned plan. The cache retains no observation history, modal state, pressure or contact evidence, so a hit changes preparation cost rather than acoustic inputs or accounting.

The asynchronous option is an execution policy for the caller, not a hidden thread pool inside native rendering. Per-step timing depends on the compiled source, event count and sample count; the benchmark entry points characterize those costs rather than defining a universal frame-time guarantee.

### Streaming render session

`run_streaming_render` consumes bounded applied windows and writes ordered PCM16 output through an atomic writer. Windows must be consecutive at absolute sample boundaries. The session carries fixed modal state across windows, uses configured pre-roll for retarded receiver history, and retains only the current window plus scalar metrics. Its output length is exactly the apply manifest's declared sample count; a final decay tail beyond the clip is trimmed and discarded.

```mermaid
flowchart LR
    APPLY["ApplyManifest<br/>clock · channels · sample count · window policy"] --> SESSION["RenderSession<br/>absolute position + modal state"]
    WINDOW["bounded applied window"] --> SESSION
    SESSION --> CORE["trim pre-roll<br/>render core only"]
    CORE --> WRITER["ordered PCM16 writer"]
    CORE --> METRICS["incremental metrics<br/>PCM hash · activity · energy · state"]
    WRITER -->|"all windows valid"| COMMIT["atomic PCM commit"]
    WRITER -->|"failure"| DISCARD["discard temporary output"]
    METRICS --> MANIFEST["RenderManifest<br/>apply hash + state ABI"]
    click SESSION href="#streaming-render-session"
    click METRICS href="physics.md#object-level-modal-energy-ledger"
```

The render manifest binds the apply manifest by path/hash and reports sample/channel counts, window count, state checksum, per-channel PCM identity, active-friction continuity, device/fallback counts, energy scalars and processing working-set evidence. A failed window, nonfinite sample, shape mismatch or sample discontinuity publishes no partial PCM. The benchmark adds another temporary-output boundary so an existing user-visible WAV survives any failure.

### Sonic Collide setup and full-render benchmark

`scripts/benchmark_sonic_collide.py` opens lazy versioned contact and observation artifacts, streams automatic-contact application into ordered telemetry, and either reports setup metrics, performs an apply-only long-duration run, or performs the bounded full render. It does not call whole-clip contact loaders, event/friction array oracles, or `render_spatial_48k`. A worker process enforces a configurable `--cap-seconds` limit, **300 s by default**, while the parent samples CPU and GPU use; the report records the configured limit. Timed work ends when the parent receives the worker's result queue payload, not when process teardown. After receipt, cleanup allows 5 seconds for normal exit, then terminates and finally kills a lingering worker; that cleanup grace is outside measured elapsed time. A worker that exits without a payload fails, and a payload received exactly at the cap is accepted.

Full-render reports use schema `sensetwin.sonic_collide_benchmark.v6`. Metrics are measured from encoded PCM16 WAV blocks with fixed-size per-channel scalar accumulators updated incrementally over 25 ms blocks. `per_channel_sha256` identifies each channel's PCM bytes in the primary render; `repeat_run_sha256` carries the same per-channel identities from the independent repeat render. The legacy `wav.sha256` and `repeat_pcm_sha256` names remain aliases. The final remainder is shorter than 25 ms; no per-window diagnostics or duration-sized arrays are retained. The explicit path validates independent stereo peaks, motion-first impact evidence, sustained-push `push_onset` counts, positive source energy, active-friction continuity/silence, finite energy balance, explicit funding, artifact provenance, sample continuity, repeat-render determinism and the window/state ABI. Loudness, full RMS, gated RMS and active-friction levels are diagnostics without acceptance bands.

Event evidence is kind-specific. Impacts require motion evidence and the effective impact contact thresholds; `push_onset` records require valid kind, clip time and observation port identities but do not carry impact thresholds or motion-first evidence. Every event endpoint must be an acoustic port declared by the fixed observation scene. PCM causality starts at the first measured impact when one exists, otherwise at the first friction row with positive measured power. A push-only onset without positive friction power has no radiating causal origin and does not require a PCM response. The earliest event or friction time remains available separately as `first_event_s` for diagnosis.

The report keeps captured friction work, renderer allowance, signed modal input work, radiated energy, physical loss, remaining vibration and balance residual separate. A floored utilization diagnostic is never proof of funding. Each general cache budget is limited to 64 MiB; pair plans are limited to 16 entries and facet plans to 64 entries. Render manifests sum retained bytes and entry limits across the pair/facet and derived-listener caches and report the number of independent budgets, so a per-cache ceiling is not misrepresented as a combined ceiling. Cache telemetry or equivalent render-manifest counts, bytes and limits must be present; missing evidence fails closed. Device use and CPU fallback counts must be reported. Resource evidence records requested sample interval, actual sample count and elapsed sampling interval, process CPU percent and capacity-normalized CPU percent, process peak RSS, and GPU availability/device/memory when observable.

Hard gates cover finite output, strictly non-clipping stereo peaks, positive source energy, explicit funding, event evidence, physical direct impact radiation, active-friction continuity and silence, sample/state continuity, channel independence and artifact provenance. Loudness, full RMS and gated RMS are reported as diagnostics rather than acceptance bands; active-friction RMS and peak are likewise informational. The two canonical channel hashes must differ and their absolute correlation must be below `0.999`, rejecting duplicate, inverted, scaled and near-duplicate channels without requiring a particular stereo width.

Benchmark acceptance evaluates recorded impact scalars separately from synthesis. Current measured transients reserve zero modal energy. At least one owner needs direct energy above the numerical noise floor relative to its event energy. The benchmark checks recorded reservation plus direct energy against each owner's event energy. Missing evidence fails when impacts exist. A scene with zero impacts cannot demonstrate radiation acceptance.

The renderer counts valid prescribed impacts across windows. A run with impacts can report zero generated collision clusters only when that count accounts for every impact and the generated work summary is empty. Mixed runs still require generated collision evidence.

The boundedness gate compares warmed 18 s and 180 s **apply-boundary** evidence with an explicit **64 MiB allocator-noise tolerance**. `apply_peak_rss_bytes` is the process peak observed when apply ends, and `apply_working_set_bytes` is its current RSS at that boundary; long/short peak, working-set variation and each working-set-versus-its-own-peak comparisons allow that tolerance. Render-boundary RSS and the process peak through rendering are reported separately as `render_working_set_bytes` and `render_peak_rss_bytes`, outside the boundedness comparison. Cache bytes must remain within the reported sum of independent per-cache limits. Missing warmup or same-stage evidence fails closed. An older WAV-free apply-only report may supply its report-level peak and working set through an explicit compatibility path; an older full-render report without apply-boundary metrics cannot supply the long side. Successful reports also expose current working-set bytes and warmup-complete evidence at the report resource level.

When no `--long-report` is supplied, `--verify-determinism` performs a repeat render over the same fixed artifacts. The repeat runs in a fresh spawned process with independent CUDA/native state, temporary directory, telemetry root and PCM path; all are removed after hash collection. Every supplied primary, repeat and long-reference channel-hash list must agree, so a mismatch in any one fails acceptance. When a prior complete `--long-report` is supplied, its channel hashes are the determinism reference, so an additional repeat is unnecessary. Cache telemetry supplies live evidence; a validated render-manifest cache summary is the accepted fallback when telemetry cache records are unavailable.

`--bounded-apply-seconds 180` obtains long-duration resource evidence by repeating the real contact and observation artifacts on one continuous absolute clock. It is apply-only and cannot be combined with `--render`; each cycle reopens the observation artifact and advances contact sample, capture and time coordinates, while the final window ends at the requested sample count. This exercises sustained streaming work without claiming a newly captured 180 s scene or synthesizing a longer artifact. Apply-only acceptance requires the exact declared clock/sample count, complete event/friction record counts, warmup and complete repetition. The resulting WAV-free report can provide the long side of a later render's resource comparison, but it does not satisfy the full-render publication gate: publication still requires an accepted render with a valid bounded comparison and PCM determinism evidence.

`--bounded-render-seconds N` is the formal duration-bounded full-render mode and requires `--render`. It repeats both readers on the same absolute clock, then applies the full render acceptance and publication gates. It is mutually exclusive with `--bounded-apply-seconds`. A cycle retains its `t=T` endpoint batch so the final `[T-dt,T)` core is complete, while no new core starting at or after `T` is emitted; later cycles do not repeat source batch zero. Observation windows, applied cores and decay tails are clipped to the declared observation duration.

Artifact binding covers observation, contacts, policy, code, input, apply/render manifest and PCM identities. The contact manifest declares the source-observation hash and shared policy/code identities; the apply input hash is the contacts archive SHA-256. The apply manifest has no self hash: the render manifest hashes the apply manifest file bytes and copies the apply input, policy and code identities. Temporary render and telemetry directories are isolated per invocation. Only an accepted render is atomically moved to `--wav-out`; the JSON report is likewise written to a temporary file and atomically replaced. A successful diagnostic render with `acceptance.passed=false` remains temporary and is discarded with its run root. Failure preserves any previous WAV and never publishes partial output. On Windows the worker requires the current `build/native/Release/pbr_principled.dll` ABI and sets `PBR_NATIVE_LIB` accordingly, preventing a stale build directory from being mistaken for current native execution.

```powershell
# Setup and friction-plan compilation only
python scripts/benchmark_sonic_collide.py

# Full 18 s render, then a real 180 s apply-only repetition (no WAV)
python scripts/benchmark_sonic_collide.py --render --verify-determinism --out short.json --wav-out short.wav
python scripts/benchmark_sonic_collide.py --bounded-apply-seconds 180 --cap-seconds 1800 --artifacts <fixed-artifacts> --out apply-180s.json

# Full render using apply-only long evidence; render acceptance still gates publication
python scripts/benchmark_sonic_collide.py --render --artifacts <fixed-artifacts> --long-report apply-180s.json --verify-determinism --out long.json --wav-out long.wav

# Formal duration-bounded full render through the same apply/render boundary
python scripts/benchmark_sonic_collide.py --render --bounded-render-seconds 18 --verify-determinism --out bounded-render.json --wav-out bounded-render.wav
```

The full-render command also accepts genuinely captured 180 s artifacts in place of repeated artifacts. Current v6 acceptance requires fresh fixed artifacts, the long/short comparison and repeat hash evidence above. Apply-only evidence supplies the long-side resource comparison; render acceptance separately requires PCM determinism and atomic publication.

## Opt-in forced-device friction audio

The explicit `device=True` forced-device path predates the native moving-geometry production path and remains available as an opt-in diagnostic. Production moving retarded geometry defaults to C++/oneTBB through `sdt_pbr_run_jobs`; the CUDA path below has not been removed.

`friction_batch.render_banks` and `render_prepared` accept `device=True`. The public renderer APIs gain no device parameter: `PBRPhysicalRenderer` construction and the mono/spatial entry signatures remain unchanged. With an active listener, the friction boundary first tries `forced_device.render_banks_device`; unsupported sources may select the transactional native path with fallback diagnostics. Unavailable CUDA, dependency/initialization failures and budget refusal hard fail with backend/device/budget/reason diagnostics. Device-side assertions, asynchronous launch failures and nonfinite or malformed results raise `FrictionRenderError` and do not fall back after execution has started.

The device path supports a `PosedRadiationSource` with one component, one leaf radiation surface, no wrapper or compact fallback, and zero initial displacement and velocity. CPU and device share the host-window rule: active forcing plus the RT60 decay tail is the output span, and the conservative propagation-history margin is separate and trimmed only before readout. Absolute sample time and listener context therefore stay identical across backends.

Each supported bank/local window runs on its own Torch stream. A window performs moving retarded geometry, coherent component gain, representative delay, forced velocity/acceleration and delayed modal readout without intermediate host transfers. Current distances and source speed ratios are derived on CUDA from packed pose, surface-point, receiver and time inputs; the device path does not materialize host current/offset `N×T×3` arrays. Component gain fuses the frequency-block contraction with 64-node private partials and reduces them directly to mode-by-sample (`M×T`) output, rather than allocating a frequency-by-sample-by-coordinate projection. The caller waits for each worker once, merges their outputs additively in source order, synchronizes the caller stream once, and performs one merged D2H. Validation and commit happen on the host, so any failure leaves caller audio unchanged.

```mermaid
flowchart TD
    PLANS["prepared friction banks"] --> WINDOW["shared host active/decay window<br/>+ propagation history"]
    WINDOW --> CHECK{"active listener and<br/>supported leaf component?"}
    CHECK -->|"no"| CPU["existing native CPU path"]
    CHECK -->|"yes"| CUDA{"CUDA runtime and<br/>budget available?"}
    CUDA -->|"no"| CUDA_FAIL["hard fail<br/>backend · device · budget · reason"]
    CUDA -->|"yes"| WORKERS["independent bank streams<br/>moving geometry · fused M×T gain · forced readout"]
    WORKERS --> MERGE["source-order additive merge<br/>on caller stream"]
    MERGE --> SYNC["one caller-stream synchronization"]
    SYNC --> COPY["one merged D2H"]
    COPY --> VALIDATE{"finite and expected shape?"}
    VALIDATE -->|"no"| FAIL["FrictionRenderError<br/>caller audio unchanged"]
    VALIDATE -->|"yes"| COMMIT["ordered commit<br/>caller audio"]
    CPU --> COMMIT
    click WINDOW href="physics.md#automatic-contact-observations"
    click WORKERS href="../physics/README.md#device-representative-delay-readout"
    click CPU href="#native-execution-boundary"
```

The Warp static-source listener projection has a related but host-compatible boundary: it batches node/surface/component work with private partials, one packed H2D, one synchronization and one packed D2H, then adds task outputs in ascending order. The [physics projection contract](../physics/README.md#warp-static-source-projection) owns that path. Both paths preflight estimated allocations: 512 MiB for host geometry or packed payload, 8 GiB for one estimated allocation group, 8 GiB for aggregate asynchronous allocations, and at most 256 device-audio workers. Exceeding a cap fails before allocation or upload; it does not select an unbounded CPU fallback.

The delay is the existing component primitive's absolute-weight representative distance in sample units, not per-node exact retarded-state reconstruction. Fractional delays use linear interpolation and retain that primitive's at-most-one-sample pre-ringing behavior. Native forced audio reads current-sample gain with current modal state and remains the production authority. Nonzero-delay device output is an approximation, not native parity; the device path does not change modal energy accounting, native ABI, renderer dispatch or public output representation.

The fused component-gain contraction bounds partial memory rather than promising a universal speedup. Allocation estimates use the fused payload shape rather than a full frequency-by-sample-by-coordinate projection.

## Forced-device end-to-end benchmark

`tests/sensors/pbr_engine/benchmark_forced_device.py` compares `friction_batch.render_prepared` with `device=False` and `device=True` on the same prepared source. It reuses the real compiled fixed and moving banks from the friction render tests, including `prepare_friction_source`, `_cross_plan` and the local bilateral source, with an active listener. The benchmark verifies that the device entry was called, so a silent CPU fallback cannot appear as a GPU result.

Run from the repository root with bytecode disabled and an isolated Warp cache:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:WARP_CACHE_PATH = "C:\temp\SenseTwin\forced-mvp-benchmark\"
.\.venv\Scripts\python.exe tests/sensors/pbr_engine/benchmark_forced_device.py
```

The default is one warmup and five measured repeats per backend. After each warmup, the script estimates the measured phase from observed wall time plus repeat count and fails before large work if one call or the remaining phase would exceed 60 seconds. `--representative` explicitly raises only the repeat count to 25 and remains subject to the same guard; it does not enlarge the compiled source. The outer command must still enforce a 600-second hard timeout.

The JSON report records the Python, NumPy, Torch, CUDA, Warp, GPU and native-library environment; per-repeat wall times; CPU/GPU p50 and nearest-rank p95; the p50-based GPU speedup over CPU; and CPU/GPU maximum absolute magnitude, nonzero sample counts and finite checks. `max_abs_diff` is the largest absolute CPU/GPU sample difference observed across measured repeats. GPU accuracy is a representative-delay approximation, not a native-bitwise equivalence gate; nonzero and finite output are useful smoke signals, while `max_abs_diff` characterizes the approximation rather than enforcing native parity.

The benchmark records its environment and observations on each run. Results characterize the selected source and machine; they are not portable performance gates. GPU warmup can include kernel compilation, and representative-delay phase differences are expected rather than native-parity evidence.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` renderer constructors and WorldSonus scripts. Outgoing: core, material, evidence, physics, native.

## Documents

- [Engine architecture](../README.md)
- [Rendering physics](physics.md)
- [Contact groups](../physics/contact_groups.md)
- [Regression baseline](../regression.md)

## Point-constrained bilateral friction

For an isolated point-bound friction segment from rest, bind each physical pair to its measured traction on sample-aligned steps. Advance both bodies with the fixed drive. Keep [generated texture constraints](../physics/README.md#discrete-friction-work) separate.

```mermaid
flowchart LR
    F[Prescribed bilateral drive] --> A[Shared modal motion]
    A --> C{Acoustic balance holds?}
    C -->|Yes| R[Read accepted trajectory]
    C -->|No| X[Keep prior state]
```

### Measured sphere points

```mermaid
flowchart LR
  W[Measured point and opening pose] --> L[Local sphere surface location]
  L --> D[Change from port strain pickup]
  F[Measured force] --> D
  F --> M[Moment about sphere centre]
  C[Measured contact couple] --> R[Rigid angular pickup]
  M --> R
```

The [sphere point basis](../physics/assembly_graph.md#sphere-point-traction) uses the measured surface position for elastic work. The reference port lever arm plus the measured offset gives the centre moment once. Only a separately measured contact couple adds angular work. No spin resistance, patch pressure distribution or slip power is inferred from motion.

## Prescribed moving point loads

```mermaid
flowchart LR
    C[Compiled vector traces] --> G[Generalized load per point]
    L[Measured bilateral loads] --> G
    G --> R[Distance gain and fractional flight]
    G --> A[Source sample grid without flight or gain]
    A --> B[Joint motion of all prescribed loads]
    B --> E[Work, storage and damping by block]
    R --> Q[Pending arrivals per stem]
    Q --> W[Modal observation window]
    W --> P[Receiver pressure]
    W --> S[Receiver checkpoint]
```

For a fixed linear bank and stationary microphone, propagation of each point contribution commutes with the modal response. Apply distance gain and delay once to that point's generalized drive before summation. Linear interpolation on the sample grid can move the first nonzero sample earlier by less than one sample. The resulting oscillator state belongs to the receiver and cannot supply source mechanical work. Keep each stem's checkpoint and unconsumed arrivals together. A trial can share immutable history and commit only after publication. The model assumes compact radiation at each excitation location during its decay.

The optional source audit uses the same fractional interpolation at emission and carries pending force across blocks. Sum the stems before computing work to retain their interaction. Integrate each held force against modal displacement change and independently integrate viscous loss from squared velocity. The residual equals opening kinetic and elastic storage plus input work less closing storage and loss. The bank describes aggregate damping without a separate measurement of radiated energy.

A mode can complete many cycles within a held sample. Resolve both oscillation and decay on a short interval for each mode, then compose the integrated loss over adjacent intervals using the propagated motion. This preserves the full bank and the original sample endpoints.

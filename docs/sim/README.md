# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

## Cooperative refinement

The reversible boundary covers one eager, single-state MJWarp solve with external Newton contacts. Bench must enter it after staging controls and forces and before advancing the solver, publishing observations or clearing forces. The caller exclusively owns the solver for the interval. Controller history, manager clocks, actuator callbacks and observers stay outside the retry loop. CUDA graph replay, persistent contact matching and other solvers require separate integration.

```mermaid
stateDiagram-v2
    [*] --> Opening
    Opening --> Private: Bench supplies control and trial partition
    Private --> Opening: discard and restore for retry
    Private --> Adopted: joint acceptance
    Private --> Failed: restore on unresolved error or timeout
    Adopted --> [*]
    Failed --> [*]
```

Before accepting a [Bench request](../envs/sim2real_bench/README.md#interval-ownership), verify reversible staging of the model, solver history, body state, controls, accumulated forces, contact caches, clocks and pending outputs. Reject unsupported backends before trial. Recompute each candidate from the last committed state with unchanged control sampling. Apply an optional [reaction](physics.md#contact-impulse-evidence) only to the private solve.

Return candidate motion, timed contact events and impulses to [Bench](../envs/sim2real_bench/README.md#interval-ownership). On acceptance adopt the final fine state once, including its histories. Even one-way refinement can alter the next opening. Verify continuity and identical state against direct execution of the accepted substeps in both coupling modes. Force a late native return and a failed retry to check restoration and absence of duplicate controls, impulses and observations.

Each candidate starts with the supplied contact manifold. Interior splits refresh it against private motion using the collision pipeline's reusable scratch space. Geometry and solver configuration stay fixed. Reaction providers supply world wrenches about body centres of mass with duplicate contact resolution already excluded. Publication participates in rollback until joint acceptance.

Bench creates one optional monotonic budget per control frame. The first ordinary solve of each interval is free. Extra solves require explicit enablement and share elapsed time across retries and intervals, including candidate evaluation through acceptance. A late native return invalidates the attempt. Earlier committed intervals remain committed.

## Acoustic step coordination target

The existing [capture path](#interval-capture) remains read-only. Bench selects the mode and injects the [render trial boundary](../sensors/audio/pbr_engine/render/README.md#graph-session-target). The first bidirectional test is confined to a separate CPU Newton `SolverSemiImplicit` scene with a free dynamic pick, one string and fixed tuning. Exclude that pair from Newton collisions before stepping. Keep task solvers, CUDA capture and [diagnostic telemetry](audio/README.md) outside this experiment.

```mermaid
sequenceDiagram
    participant S as Simulation coordinator
    participant N as Isolated Newton state
    participant A as Acoustic trial
    loop Until joint acceptance or failure
        S->>A: trial with candidate boundary motion
        A-->>S: Reaction and work
        S->>N: Apply candidate load and advance privately
        N-->>S: Actual motion
        alt Unresolved event, motion or work
            S->>A: discard
            S->>N: Discard candidate and restore opening
        else Joint acceptance
            S->>N: Adopt accepted state once
            S->>A: commit once at the same boundary
        end
    end
```

Only the simulation backend may apply the [reaction](physics.md#acoustic-reaction-target). Stage both successors before irreversible joint commit. Never reapply a load to an adopted state. Verify isolation of body state, solver history, controls, force accumulators, contact buffers and clocks before enabling trials. Reject the mode if isolation or joint adoption cannot be guaranteed. On exhausted refinement report the unresolved interval and leave both openings intact. Retry failed delivery from committed data alone.

The single-owner CPU experiment in `backends/newton_pick.py` keeps the body, clock and immutable acoustic checkpoint together. Each attempt uses fresh Newton states, control and solver on a private model with zero gravity, isotropic inertia, zero angular damping and no collision shapes. The string exists only in the injected acoustic calculation. `backends/pick_feedback.py` iterates from unloaded motion. The callback must be pure and leave all externally visible work to the caller after acceptance. Discard drops the staged pair. A single reference exchange publishes both successors.

## Interval capture

Interval capture keeps Newton's 6 kHz solve unchanged. Warp batches raw solved observations, contact geometry in stable body coordinates on each side, validity flags and lifecycle evidence for [audio](../sensors/audio/README.md#approved-interval-boundary). Preserve the physical order of substeps even when a batch includes empty steps.

```mermaid
flowchart LR
    N[Newton step] --> W[Warp capture]
    F[Matching surface frames] --> W
    W --> V{Observation}
    V -->|Usable| P[Point rows and latest view]
    V -->|Local fault| Q[Separate fault rows]
    V -->|Proven inactive| T[Substep clock]
    P & Q & T --> B[Timed raw batch]
    B --> A[Audio]
    N --> S[Next mechanical state]
```

With fault isolation enabled, the bounded point table also holds rejected rows. The interval adapter keeps their original measurements separate from usable contacts and pair summaries. Both sets retain solver order within each substep. A solver row identifies an observation within a solve. Surface tracking across solves uses the canonical shape pair, both local points and the matching input frames. A static side uses world coordinates. Signed distance and the activation margin are separate observations from a verified live MJWarp export. Missing proof leaves the comparison unavailable.

The default recorder retains strict snapshot validation. Fault isolation requires substep capture. Shared clock corruption, unusable common poses and capacity loss still invalidate evidence. Newton's input and output buffers remain read-only throughout capture.

## Solved contact work

For FP32 MJWarp position updates using final velocity, Newton can attest the solver timestep, centered dynamic free roots and potential fixed or kinematic root supports. It supplies both endpoint twists and the actual solver output frame to [automatic audio](../sensors/audio/README.md#member-pose-evidence).

With point capture enabled, Newton retains the same preserved solver-input transforms used for contact geometry in a bounded device buffer. Each step owns one frame even in silence. The control drain also samples the final event frame. Both travel with the [automatic audio evidence](../sensors/audio/README.md#member-pose-evidence).

```mermaid
flowchart LR
    P[Preserved solver input] --> G[Contact geometry]
    P --> T[Device body frames]
    S[Solver output and integration evidence] --> T
    G --> D[Control drain]
    T --> D
    E[Control end state] --> D
    D --> A[Audio]
```

Newton/MJWarp mixes object-level collision materials automatically. Six-dimensional contacts resolve normal force, tangential force, rolling torque and spin torque. Rotational resistance has units of length. Preserve solver defaults for unrelated shapes.

Before mixing, a task can override the tangential friction slope independently of the sliding coefficient on matching shapes. Shapes without a slope override retain their builder values.

```mermaid
flowchart LR
    M[Collider profiles] --> S[Solver mixing] --> W[Pointwise substep work]
    W --> P[Pair summaries] --> A[Audio]
    W --> E[Ordered substep evidence] --> A
    S --> R[Canonical point wrenches and pre- and post-step motion] --> W
    R --> C[Point rows and substep clock] --> A
```

With substep capture enabled, `newton_contact_accumulator_points.py` preserves solved world-frame forces and independent contact couples acting on the first canonical shape together with first-minus-second motion at the same world midpoint. Both samples use world-frame center-of-mass twists with the same lever arms frozen from the pre-step centers to the contact midpoint. The second sample comes directly from the solver output and includes gravity, applied loads and all constraints. The change in motion cannot be attributed to this contact alone. Point capture requires the output state even for an in-place solve, whose input is preserved separately. Rows retain solver order within each substep, including assisting loads and measured zeros. The clock records actual durations and point counts even on empty captures. Skipped indices have no measured duration and cannot serve as continuous evidence.

The accumulator initializes the device capture clock and resets per-step scratch in `newton_contact_accumulator_begin.py` before the row kernels run. The snapshot recorder also sends [solve provenance](../sensors/audio/README.md#solve-provenance) for contacts verified against one Newton MJWarp export. The device checks the live world, contact frame, solved elliptic constraint ownership and solver progress while the original buffers are available. A missing or unsupported witness leaves the point independently constrained.

```mermaid
flowchart LR
    S[One MJWarp solve] --> E[Newton export]
    S --> C[Live constraint rows]
    E --> R[Clear per-contact counts in snapshot]
    R --> T[Count claims by contact in its world at capture start]
    C --> T
    T --> V[Check exact count and ordered elliptic rows during accumulation]
    C --> V
    V --> P[Ordered point table]
    P --> A[Audio capture]
```

The point table uses the configured substep row capacity independently of the pair table. Overflow invalidates the substep evidence for the entire drain. Point records transfer separately from the summary at the control boundary. [Audio](../sensors/audio/README.md) receives the point rows and relative clock for binding to the control interval.

## Simulation setup

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Those files are built from `paths` and their own metadata; they learn which task, robot and sensors to host from the configuration they are handed, and answer with resolved backends and facts.

`sim.preflight` is the non-launching validation seam used by every environment entry. It validates a deep copy of the task config against IsaacLab's launch rules, reports whether any component requires Kit, checks that a requested PPISP runtime is installed, and verifies that preflight did not import `omni`, `carb`, or `isaacsim`. The caller keeps its original config; only the environment's real launch resolves and mutates launcher placeholders.

Installation metadata has its own low-level seam: `sim.upstream` resolves third-party symbols, and `sim.install.models` owns model conversion. The install and backend packages meet at these modules.

The simulation stack targets IsaacLab 3.0.0. `sim.upstream` registers `sensetwin` as a Warp-native implementation source before the upstream manager environment adapts a task configuration. This is an origin declaration, not a second implementation: SenseTwin MDP terms already write Warp arrays and must not be mistaken for Torch terms looking for an IsaacLab twin.

The OVRTX adapter owns lifecycle guards, bounded synchronous steps, renderer lookup and joint preview scheduling. IsaacLab retains camera registration, pose publication and sensor readback.

```mermaid
flowchart LR
    B["Bench preview"] -->|Observer request| A["Simulation adapter"]
    B -->|Normal sensor read| C["Vision and IsaacLab"]
    C -->|Camera batch| A
    A -->|Scheduled products| N["OVRTX"]
    N -->|Results by path| A
    A -->|Sensor products| C
    A -->|Copied observer frames| B
```

PPISP remains an optional backend capability rather than a Kit dependency. The newton-warp and OVRTX paths both consume IsaacLab's `CameraCfg.isp_cfg`; camera calibration and the sensor-only dataset boundary belong to the sensors and recording modules.

A run that integrates soft bodies is built on `isaaclab_contrib.coupling`. The backend adapter is `sensetwin.sensors.tactile.backends.newton_coupler`: it sizes the soft entry, carries the contact-sensor slot, and exposes the per-substep seam a gel's carry and a specimen's clip loads use. `newton_pad_solver` and `newton_audio_coupler` state the two routes; cloth's legacy loop stays in `newton_audio_legacy`.

Rigid-contact observability has two products. `PairNormalForce` remains the aggregate normal-load reading used by task gates. The raw contact-force collector preserves each solver-substep contact's identity, wrench, normal and contact geometry in an immutable snapshot for offline acoustic compilation and diagnostics. It is an observation seam: it does not change the contact solver, infer a task, or replace the aggregate reading.

The automatic recorder owns a device-resident latest view and replaces it at each solved-substep boundary using that substep's pre-step body poses. One capture kernel publishes the latest view and advances its sequence counter from lane zero, including zero-contact captures, so one substep always costs one kernel launch. Contact capacity remains positive and bounded by the solver allocation; the control-end drain and the immutable batch schema are unchanged. Capture uses device buffers without host synchronization, while the CPU drain remains outside CUDA Graph.

On CUDA, the drain packs the count, sequence, both body-pose sets and all contact fields into one contiguous device staging buffer. A Torch-owned pinned host buffer receives one asynchronous device-to-host transfer, followed by one synchronization of that transfer's stream; typed views then construct the same immutable CPU tuples. The staging allocation remains alive through synchronization. Each drain stream must outlive its pinned host buffer, so copy observers must release buffer references before recorder teardown. Reset retains it for reuse; close and rebind synchronize before releasing it. Bind caches immutable CPU identity maps so draining does not copy them again. CPU and other non-CUDA devices retain the direct per-buffer drain. Packing, transfer and synchronization are rejected during Graph capture; the capture kernel remains the only recorded operation.

## Acoustic pair-summary acquisition

At each solved substep the accumulator omits an exactly zero normal only when the matching MJWarp row proves the contact inactive and unconstrained with a zero frame and zero exported wrench. The omitted row contributes neither occupancy nor load. The substep clock still advances. [Invalid Newton contact normals](newton_contact_normals.md) defines the required evidence and rejection behavior. [Known upstream bugs](known_upstream_bugs.md) records the Newton near-contact investigation and how to evaluate a fix.

The acoustic pair accumulator is split by responsibility. `newton_contact_accumulator.py` owns allocation, capture launches, destructive draining and reset. `newton_contact_accumulator_kernels.py` owns the Warp launch bodies and re-exports their fixed table schemas. Geometry and pre-step velocity helpers live in `newton_contact_accumulator_geometry.py`, exact occupancy in `newton_contact_accumulator_occupancy.py`, and positive-run scratch transitions in `newton_contact_accumulator_runs.py`. `newton_contact_accumulator_schema.py` owns table layouts; `newton_contact_accumulator_records.py` constructs immutable CPU records; `newton_contact_accumulator_validation.py` owns host validation; and `newton_contact_accumulator_staging.py` retains contiguous CUDA drain packing and pinned transfer. The accumulator module remains the public import boundary for the accumulator and its records.

The Newton backend evaluates relative motion and solved impulses at the same physical point and substep. Project relative angular motion and angular impulse into rolling in the tangent plane and spin about the normal. For each mechanism, count only opposing impulse paired with its conjugate motion. Sliding already includes rotation in contact-point velocity, so only the independent resisting couple contributes angular work. Sum dissipated joules across points and substeps before aggregation. Weight speed magnitudes by normal impulse. Products of averaged forces and speeds cannot recover work.

Publish measured work and speed for every mechanism, including measured zeros. Canonical world and shape pairs retain occupancy, absence, contact geometry and first-contact motion independently of work. Count each occupied pair once per substep, including empty substeps in the denominator. Publish summaries, impact runs and substep evidence to [audio](../sensors/audio/README.md#contact-audio).

A second variable-row table records positive pair-impact runs. A run is a maximal interval of consecutive occupied pair-substeps whose completed atomic aggregate has positive normal impulse. Each run retains its first positive substep's impulse, closing speed, world midpoint and canonical normal, plus the largest pair-substep impulse in that run and its deterministic lowest substep index on ties. That peak impulse is divided by the captured substep duration to produce measured peak normal force, making force qualification independent of simulation resolution. The accumulator also maintains the run's cumulative positive normal impulse. Whenever a strictly larger peak is found, it stores that cumulative impulse through the new peak as the measured rise impulse; equal peaks keep the earlier snapshot. The rise is therefore measured from the same run, finite, at least the first-positive impulse and no greater than the run total. Rise duration is the inclusive number of substeps from first positive through peak. Representative geometry comes from the deterministic lowest contact row in that first positive substep. Zero-impulse occupied substeps still count toward occupancy and friction summaries but do not start an impact run or join an existing one. Run construction uses per-pair scratch and begins after all contact rows have accumulated; drain finalizes a trailing open run without inventing absent substeps or advancing the capture clock. Simulation owns substep evidence only: the control-frame `sample_index` is absent from accumulator records and staging because the accumulator does not receive that identity. The automatic-contact runtime binds each run to its enclosing capture batch when constructing audio evidence records.

Pair slots are claimed atomically and published only after their identity is complete. Pair-table and run-table overflow are counted explicitly; the runtime refuses to publish an incomplete drain. Public pair and run capacities are independent positive bounds. On CUDA, both tables share the existing one-pinned-copy, one-stream-synchronization drain, outside CUDA Graph.

```mermaid
flowchart LR
    SUB["solved substep contacts<br/>pre-step poses + both velocity samples"] --> ACC["accumulator orchestration<br/>geometry · occupancy · run kernels"]
    ACC -->|"one control-step drain"| CPU["immutable CPU pair summaries<br/>positive pair-impact runs"]
    CPU --> RT["automatic-contact runtime<br/>control-sample identity binding"]
    RT --> ART["versioned contact evidence"]
    LATEST["latest contact snapshot"] --> CPU
```

The summary table, fixed-capacity slots and staging buffers are allocated at construction or bind, not on every control step. Reset zeroes their contents while retaining those allocations and the identity bindings for reuse; close and rebind release and reconstruct them. Captured substeps perform device-only work; the single pinned transfer and its synchronization occur outside CUDA Graph. Summary draining has its own destructive interval contract and does not change the repeatable latest-snapshot read. Capacity overflow and invalid clocks fail explicitly. The [audio contract](../sensors/audio/README.md#contact-audio) defines the accepted evidence formats. Missing capture intervals remain explicit artifact diagnostics and are handled offline: the producer rejects affected event/preload windows rather than interpolating across a gap. Environment ownership drains once at the completed control boundary, independently of whether an audio observation was requested, and composes with existing specialized solver managers.

The pair accumulator owns a separate device-resident substep counter. Its captured begin kernel selects the next index from that counter, so CUDA Graph replay advances 200 substeps per 30 Hz control step at 6000 Hz without host-provided indices or Python launch work. The control-frame sample identity is bound only when the runtime constructs the audio batch outside the graph. The [acoustic regression baseline](../sensors/audio/pbr_engine/regression.md#verification-layers) owns current verification entry points.

## Optional acoustic source stage

`sensetwin.sim.audio` owns optional vibration/audio source simulation. It turns solved force and speed, an explicit control-step duration and current world pose into a device-resident source frame containing sanitized force/speed, impulse, activity, accumulated source energy, the material-weighted linear spectrum and pose. Its state is per environment; repeated delivery of one step id is idempotent, and reset clears only the selected environments and advances a generation.

The source stage runs on demand before the sensor stage when a caller needs its telemetry. It performs no ring buffering, Log-Mel conversion, observation packing, contact-driver recording or offline pressure rendering. `AudioSensor` remains the owner of sampling, ring state and the online Log-Mel observation. The [audio source contract](audio/README.md) owns the frame lifecycle and reset semantics.

The explicit `AudioStepRuntime` composes one source and one named sensor for environments that opt in. It owns the `(physics step id, reset generation)` cache, prepares once before physics, and exposes the resulting Torch view without host reads. A separate host-view helper is the recording D2H boundary. Default environment audio behavior is unchanged.

```mermaid
flowchart LR
    PRE["on-demand pre-step<br/>force · speed · dt · pose · step id"] --> SRC["optional sim.audio source<br/>impulse · activity · energy · linear spectrum"]
    SRC -->|"latest AudioSourceFrame"| SENSOR["AudioSensor<br/>sampling · ring · Log-Mel"]
    SRC -->|"source telemetry"| CALLER["explicit caller"]
    SENSOR --> OBS["policy observation + recording"]
```

## Warp 1.17 APIC/Torch State Bridge

`sensetwin.sim.backends.apic_torch` is the optional state boundary for Warp 1.17 API Capture (APIC) graphs. It accepts only the validated 1.17.0 runtime and defaults to FP64 without converting data. Torch views retain their shape, strides, and storage offset; their Warp wrappers use allocation-wide bounds so independently wrapped views of one Torch storage share an APIC region. `wrap` initializes Warp before using the Torch adapter, so it also works as the first bridge call in a fresh process.

`LoadedGraph` requires an explicit `layouts` mapping with one `TensorLayout` per bound template and graph parameter. Each layout records the capture-side Warp dtype, Warp-adapter shape and byte strides, Torch storage offset in bytes, and whole-storage byte size. Warp 1.17 loaded-graph metadata retains only region byte size, so these caller-supplied capture facts cannot be recovered from the graph. The bridge rejects missing, extra, or mismatched names and validates dtype, shape, strides, storage offset, allocation size, and graph-region size exactly before binding. Equal byte size alone never establishes compatibility, including between `vec3d`, `float64`, `int64`, and `uint64`.

```mermaid
flowchart LR
    T["Torch-owned state<br/>strided views · storage offsets"] --> W["allocation-wide Warp views"]
    W --> L["live APIC CUDA graph<br/>Warp-owned capture stream"]
    L --> T
    T -->|"Torch D2D push"| G["loaded APIC graph regions"]
    G -->|"Torch D2D pull"| T
    G --> R["CUDA Graph replay<br/>same graph stream"]
```

A live graph records a Warp-only target on a Warp-owned stream, with Torch routed to that stream for replay and state mutation. The caller preloads kernel modules and keeps source tensors alive; the bridge retains every captured region base, including capture-time scratch, until close. Native Warp 1.17 live APIC replay keeps that scratch allocation and persists its contents across replays unless a recorded operation overwrites them. A loaded graph instead serializes graph-scoped scratch by size and relies on the recorded operations to reconstruct the scratch needed for replay; it does not inherit the live capture's scratch history. Scratch-dependent loaded results therefore follow the recorded-operation baseline rather than prior live replays. The bridge does not insert device-to-host copies or resets to hide this difference. A loaded graph owns its parameter regions and exposes their stable `get_param_ptr` addresses as Torch views. Push, pull, and replay enter the exposed `torch_stream` themselves, and callers route other Torch state mutations through it. These operations use no host copies or steady-state synchronization. Outstanding Torch aliases retain their loaded graph, and close synchronizes only during teardown.

Warp 1.17's native `set_param` and `get_param` are not part of this boundary: they issue host/device copies even for device pointers, and `get_param` synchronizes. APIC save remains an explicit boundary outside steady state and snapshots device regions to host. Capture targets must not contain Torch operations because APIC serialization records Warp operations only. The bridge depends on private Warp 1.17 internals: `wp._src.types.type_size_in_bytes`, array `_ref`/`_owner` retention, and `graph._apic_capture._regions` for live-region lifetime inspection. The exact-version guard limits this exposure but does not make those internals a public contract. Other Warp versions are rejected until their bridge behavior is validated.

## Incoming Connections

Higher layers ask simulation to preflight a task config, install or verify a runtime, resolve an upstream backend symbol, declare their Warp-native source, apply process-wide physics settings, construct a Stage, provide a Newton/Warp/OVRTX behavior, collect raw solver-substep contact forces, or update the optional acoustic source stage with solved contact inputs. Installation requests are validated by the installer and capability checker. Physics requests identify a preset and required sampling margin.

Before a preview sensor read, [Bench](../envs/sim2real_bench/README.md) supplies the observer layer, view bindings and sampling request. Simulation combines those products with the next synchronous camera submission on the same renderer, completes any additional observer work separately and makes one set of copied frames available for that capture. A failed or abandoned capture must leave no request or frames for a subsequent read.

### World-specific welds

[Bench](../envs/sim2real_bench/README.md#episode-scoring) supplies attachment declarations before Newton builds the scene. A weld can only join bodies in the same world. Simulation groups equality constraints by world and keeps each attachment mapped to its own row as the ordering changes.

```mermaid
flowchart LR
    B[Bench declarations and scene width] --> I[Initialize welds in every world]
    I --> M[Newton equality constraints]
    E[Attachment event] -->|Selected worlds and optional relative pose| U[Update selected rows]
    R[Episode reset] -->|Default enabled states for selected worlds| U
    U --> M
    M --> S[Solver]
```

Reset restores the declared enabled states and leaves stored relative poses intact. A task that attaches bodies at an episode-specific pose must provide that pose when it binds them again. An update without a world selection applies to every world.

### Solved rigid contact forces

`newton_pair_force.py` owns individual normal-force reads and access to solved Newton contacts. `newton_pair_batch.py` owns batch eligibility and reduces all queries in one pass over the contacts.

Automatic batching requires a nonempty set of native monitors with unmodified reads, a shared Newton manager, one CUDA device and a common shape and environment layout. Selectors remain fixed for the lifetime of a batch.

```mermaid
flowchart LR
  Buffer[Solved rigid contacts] --> Match[Match shape groups in either order]
  Queries[Pair selectors] --> Match
  Match -->|Once per matching query| World[Assign environment from first group]
  World --> Sum[Sum absolute normal loads per query and environment]
  Sum --> Sample[Current device sample in newtons]
```

If both shapes belong to the first group, the first shape in contact order determines the environment. Contacts without an assigned environment contribute nothing. Overlapping queries each receive the full contribution. A query with no matching contacts in a world yields zero.

Missing solved forces raise an error even on an empty sample. Batch reads skip the kernel at zero capacity and check device and storage size only for contact buffers the kernel accesses. Negative shape indices contribute nothing. A shape or environment index beyond the layout invalidates the sample. Direct reads raise an error. Deferred reads carry the failure on the device for [Bench](../envs/sim2real_bench/README.md) to check at publication.

Batch results follow query order within each environment and remain valid until the next read. Callers that retain them across samples must copy them. Individual reads still return independent snapshots.

## Outgoing Connections

Simulation returns preflight facts, a booted capability/session record, resolved backend symbols, process-level configuration values, backend objects or callbacks, requested raw contact-force snapshots, the latest optional acoustic source frame, and optional Warp 1.17 APIC/Torch state bridges. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions.

Read [rendering.md](rendering.md) for the OVRTX lifecycle, scheduling and limits of rendering equivalence.

Read [audio/README.md](audio/README.md) for the optional source-stage boundary.

## Wipe contact diagnostics

`newton_wipe.py` inspects detached CPU samples from one world at a fixed, horizontal, world-owned support. Preserve the particle positions before stepping, collision candidates from that same input and positions after the solve before the next collision refresh. Supply the rest mesh and the exact contiguous substep range, including quiet steps. This offline diagnostic does not install a live recorder.

```mermaid
flowchart LR
    C[Collision candidates] --> V[Check clock and capacity]
    P[Particle endpoints and rest mesh] --> V
    V --> D[Local displacement and incident edge strain changes]
    D --> R[Refuse strict patch input]
    L[Clip momentum meter] --> T[Task engagement only]
```

The candidate ordinal belongs to one collision refresh. Track particles by identity across steps. The signed horizontal components measure endpoint displacement in world axes. The vertical offset measures particle clearance above the raw surface after subtracting particle radius. Neither a negative clearance nor a margin candidate witnesses a solved compressive load. A row also cannot establish a sealed air volume, leakage or pressure work. A missing row provides no motion observation.

On Newton `df4760d4`, coupled VBD inherits the unimplemented contact force update. Allocating optional force storage supplies no solver witness. Proxy feedback aggregates loads and the task meter accumulates the magnitude of clip impulse. Even equal and opposite tangential forces can cancel in a resultant while dissipating energy at two oppositely moving particles. Within one control interval a forward and reverse stroke can have the same endpoints as sticking.

The [soft response](../sensors/audio/pbr_engine/render/README.md#local-soft-response) needs ordered solved normal and tangential work, signed local slip along a defined mode, measured vibration work, compression storage and unloading. Edge extension alone cannot supply the patch strain projection or its work. Fracture additionally needs new area and released energy. Keep strict admission closed until those measurements share the solver clock and contact identities.

For the optional air path, the same observed contact ring can surround a blind recess or a through-hole. Even for a known seal, changing the unobserved recess depth changes compliance at fixed opening area and stroke. Require independent cavity topology, reference volume, gas properties, opening pressure and volume, and closing volume at each substep. A vent also needs its geometry, resistance and flow state. Omitting this path leaves the patch work requirements intact.

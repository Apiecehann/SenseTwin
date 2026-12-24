# Physics compilation

Physics compiles physical descriptions into response models and accounts for coupled motion and energy.

## Unified graph design

This target extends the existing assembly and instrument paths described below. It defines acceptance conditions for migration. The current compilers still have distinct representations.

```mermaid
flowchart LR
    S[Physical geometry and materials] --> G[Identified elements and connections]
    G --> V[Validate and reduce constraints]
    V --> E[Preloaded equilibrium]
    E --> P[Coupled subgraphs and port maps]
    T[Timed evidence] -->|Known action or open boundary| H[Trial evolution]
    P --> H
    H --> A{Events and work resolved}
    A -->|Retry recoverable interval| H
    A -->|Yes| R[Candidate state and accounts to render]
    A -->|Unresolved at limit| X[Report interval]
```

Physics receives bound physical inputs and [timed evidence](../core/README.md#physical-evidence-for-the-unified-graph). The [graph compiler](assembly_graph.md#unified-physical-identity) owns topology, equilibrium and state ownership. An execution plan may fuse elements or partition by connectivity and stiffness without changing physical identity. Task names select scenes outside the solver. [Coupled evolution](coupled_evolution.md) defines the port exchange, event and work checks for the [render session](../render/README.md#assembly-session). A failed trial leaves the last accepted state intact.

## Continuum scope

The approved compiler takes geometry, constitutive evidence, support conditions and physical drives. It supplies [render](../render/README.md#graph-session-target) with preloaded structural and air operators, power-conjugate port maps and their validity limits.

```mermaid
flowchart LR
    B[Beams, plates, shells and solids] <-->|Distributed joints| S[String and bridge]
    B <-->|Boundary motion and pressure| I[Interior air]
    I <-->|Aperture flow and pressure| E[Exterior air]
    B <--> E
    E <--> W[Room and other moving surfaces]
    E --> M[Receiver queries]
```

Use governing equations and boundary conditions for each distributed element. Prefer analytic solutions where available. Otherwise refine the [spatial representation](assembly_graph.md#continuum-elements), [local exchange](coupled_evolution.md#distributed-contact) and [wave propagation](radiation.md#shared-wave-domain) against error estimates. A receiver cannot change those operators. The following implementation descriptions apply to their respective models.

## Propagation

Python supplies sampled motion and evaluates geometry callbacks at requested times. Native jobs compute motion bounds, distance, retarded-time updates and bisection steps. Python controls convergence and bracket checks. The native exterior model fits the load and advances its stored energy and radiation alongside robot motion.

## Connected element contract

The C++ compiler receives declared topology, geometry, material properties and initial conditions. Each connected component uses its own coupled solve. String count never selects an algorithm. The body owns all three bridge coordinates. Map motion to each saddle and return forces through the transpose so each transfer and each store enters the balance once.

```mermaid
flowchart LR
    M[Compiled component] --> F[Free trial and port response]
    F --> L[Normal, friction and air reactions]
    L --> C[Correct internal state]
    C -->|Frozen loads inconsistent| F
    C -->|Accepted| A[Independent physical balance]
    M -->|Response unavailable| H[Full coupled solve]
    H --> A
    A --> R[Render transaction]
```

For each interval requested by [render](../render/README.md#assembly-session), return candidate motion and physical accounts under the [response contract](assembly_graph.md#equilibrium-and-response). The audit reads original physical quantities and cannot change the motion, work or integration decisions.

## Time-domain assemblies

The [instrument compiler](assembly_graph.md#connected-time-domain-elements) in `graph/instrument.py` belongs to the existing graph compiler and string mechanics. It receives named elements, material properties, port geometry and junctions from an instrument description. Resolve identities and frames once, reject ambiguous or incompatible connections and emit linear modes, contiguous coordinate maps and coupling data for [connected assembly execution](../render/README.md#connected-assembly-execution).

```mermaid
flowchart LR
    G[Assembly graph] --> L[Linear subassemblies] --> M[Modal compiler]
    G --> T[Time-domain elements]
    M & T --> P[Resolve saddle maps on one body]
    P --> R[Render]
```

## Interval models

The strict point session uses [core measurements](../core/README.md#interval-evidence) to compile a load-dependent mechanical graph for [interval execution](../render/README.md#interval-execution). Select the linear model for ordinary contacts. Only a specified physical mechanism with a nonlinear constitutive law requires the incremental nonlinear solve. A change in load alone can change the linear graph.

```mermaid
flowchart LR
    I[Timed wrench and geometry] --> L[Load-dependent linear graph]
    I --> S[Deterministic surface roughness]
    N[Explicit nonlinear mechanism] --> C[Contact law and stored energy]
    L & S --> R[Render]
    C --> R
```

Anchor roughness to each material surface so revisiting a location samples the same profile across observation boundaries. Represent each physical excitation once. Supply the energy dependence on changing graph parameters alongside the response so [parameter work](../render/intervals.md#independent-energy-audit) remains observable.

## Robot vibration

`robot.py` solves [coupled robot vibration](robot.md) at a fixed posture. `robot_drive.py` identifies and evaluates internal forces from drive evidence. `mechanical_audit.py` evaluates the signed work balance for robot motion and [string tuning](../render/strings.md#work-during-tuning) from each model's independently supplied storage, contact and actuator work, dissipation and radiation. The models own the physical meaning of each term.

## Local soft response

`soft_response.py` evolves one compliant patch per interaction. Its strain, unloading, slip and fracture drives are independent statistical bending responses. Separating friction from crumpling follows the distinction in [An, James and Marschner](https://research.cs.cornell.edu/Sound/cloth/). The following reduced model is a project approximation.

```mermaid
flowchart LR
    Measurements[Completed local work and motion] --> Drives[Signed energy amplitudes]
    Drives --> Modes[Rotate flexural state and exchange energy]
    Modes --> Modes
    Modes --> Loss[Intrinsic loss]
    Modes --> Radiation[Radiated energy and signed amplitude]
    Modes --> Ledger[Shared bank work]
```

Each branch carries two quadratures whose squared norm is stored energy. An orthogonal rotation advances the measured resonance. A second rotation couples the incoming square root of work through the intrinsic loss port, with the outgoing component dissipated. Piston resistance attenuates the remaining velocity component and the removed energy radiates. This preserves the energy sum even when a stroke opposes existing vibration. The interval must resolve the mode. The model assumes independent radiation channels and reports source amplitudes for [render admission](../render/README.md#local-soft-response).

The [vented gap](air_pumping.md) supplies independent air storage, opening flow and pressure to the [render work check](../render/air_pumping.md).

One-sentence responsibility: compile body geometry, material pairs, scene definitions and authored assemblies into modal banks, contact laws, per-event impact and slide plans, contact groups, the held-receiver response and directly retargetable listener gains.

## Tracked point arrivals

`point_flight.py` receives accepted modal motion at the measured microphone positions. Subsonic source motion orders the emitted wavefronts at each receiver position. Subsonic receiver motion lets a wavefront cross the microphone at most once. Keep uncertain boundary samples in the solve and use the same sample snapping for arrival and continuation.

```mermaid
flowchart LR
    A[Node at emission] --> D[Direction toward node]
    R[Receiver at arrival] --> D
    D --> L[Local first-order gain]
    R --> L
    P[Signed node pressure] --> S[Raw Pa sum]
    P --> W[Weighted Pa sum]
    L --> W
```

Directional channels use the general propagation solver because the accelerated accumulator exposes only summed pressure. Both sums share the same arrival times and emission history.

```mermaid
flowchart LR
    A[Accepted aperture motion] --> B[Opening and closing wavefronts]
    M[Receiver path] --> B
    B -->|Still approaching| H[Retain emission]
    B -->|Already passed| D[No contribution]
    B -->|Possible overlap| S[Retarded time at candidate samples]
    S -->|Unresolved| F[Full block solver]
    S & F --> P[Ordered pressure sum and closing boundary check]
    P -->|Trailing wave| H
```

## Mesh support candidates

`graph/support_topology.py` reads the extreme face of an indexed triangle asset in element coordinates, with the chosen outward axis along local positive or negative Z. A detached object retains the same candidates. Only solved compression establishes bearing.

```mermaid
flowchart LR
    Mesh[Asset topology] --> Plane[Extreme vertices and edges]
    Region[Optional asset edge subset] --> Plane
    Plane -->|Isolated tip| Point[Point candidate]
    Plane -->|Connected straight runs| Line[Finite line candidates]
    Plane -->|Circular boundary| Rim[Ring candidate]
    Plane -->|Filled face| Area[Require authored surface or explicit edges]
    Point & Line & Rim --> Match[Match solved positions to actual mesh]
    Match -->|Unique| Ports[Local point ports at measured positions]
    Match -->|Missing or ambiguous| Stop[Reject preparation]
```

Circular loops with at least six corners after removing straight subdivisions are treated as rim candidates. Coarser polygons retain their individual lines so a rectangular frame remains four rails. The ring radius describes the rim, never contact curvature. Mesh chords bound its actual reach. Subdivision along a straight edge preserves the candidate. Ports carry geometry only, so force and moment stay with the original solved observations. A sparse arc never loads the rest of the circle.

## Modal opening trial

`modal_patch.py` supplies the calibrated foundation and retained contact history to the [explicit contact renderer](../render/point-patch.md). The native solve uses the divided difference of unilateral elastic energy across an increment, including crossings. With an operating load, subtract the potential and its tangent at the reference compression to describe perturbation energy. Friction uses a tangential elastic displacement with radial return to the Coulomb limit. Shrinking the permitted displacement releases excess stored energy as heat. Work on slip and released energy are counted separately from modal damping.

```mermaid
flowchart LR
    P[Operating point and stiffness] --> S[Storage at fixed deformation]
    S --> D[Discrete gradient]
    X[Reciprocal contact increment] --> D
    D --> N[Compressive force]
    N --> F[Bounded friction]
    F --> E[Carried deformation and slip loss]
```

## Local opening trial

`micro_opening.py` tests a completed substep of one isolated bearing patch before any renderer integration. Supply a measured area at a point, line segment or rim arc, a calibrated elastic foundation law and two independent normal oscillators. Equivalent area and stiffness belong to the measured patch alone. Applying the model to overlapping patches or a bank already containing that contact would count compliance twice.

```mermaid
flowchart LR
    M[Measured gap motion and impulse] --> G[Linear gap within measurement error]
    S[Previous port motion and gap] --> T[Sample trial]
    G --> T
    T --> C[Compression only foundation]
    C -->|Opposite forces| V[Midpoint port velocities]
    V -->|Local separation| C
    V --> N[Next sample or terminal state]
    N -->|Next sample| T
    N --> I{Impulse matches}
    I -->|Retry from previous state| G
    I -->|No bracket| X[Reject entire trial]
    I -->|Yes| P{Pressure within limit}
    P -->|No| X
    P -->|Yes| R[Replacement force history and terminal state]
```

Positive gap denotes separation. The body vibrations add to this gap. Across a crossing the interval force equals the slope between the two elastic energy values as a function of compression. The work of closing the prescribed gap equals the increase in port and contact energy plus port damping loss. A fully separated interval carries zero force and the ports decay freely. Zero measured impulse forbids even transient compression.

Exact gap measurements fix the motion. Only reported endpoint measurement error permits a search for a compatible linear path. The search needs a sign bracket and can reject an unresolved nonmonotone response. It uses no later substeps. The local result replaces the measured impulse distribution and never acts back on the rigid solver. This isolated test does not certify shared bank energy, radiated pressure or runtime performance.

## Recompiled modal coordinates

`modal_transfer.py` expresses retained motion in the coordinates of another compilation of the same immutable assembly. The ordered component shapes span the physical motion, including directions invisible at contact ports. Projection uses the complete mass metric including junction inertia. A rotation inside a repeated eigenspace must preserve the damping and radiation operators as well as the elastic and kinetic energies.

```mermaid
flowchart LR
    A[Previous and current assembly] --> B{Same specification and rank}
    B -->|Yes| C[Compare component shapes]
    C -->|Identical| D[Identity map]
    C -->|Changed| E[Mass projection]
    D --> F[Verify operators and ports]
    E --> F
    F -->|Equivalent| G[Transfer displacement and velocity]
    B -->|No| X[Reject]
    F -->|Mismatch| X
```

## Radiation batch concurrency

Each window submits geometry, accumulation and reduction to its calling Torch stream. Concurrent channels share immutable cache entries and keep window inputs private. The Warp device's current stream remains unchanged so other consumers can still capture graphs after parallel rendering.

## Friction excitation

Project measured traction directly. Only generated texture draws on mechanism dissipation. Match sliding, rolling and spin to their own motion and share each allowance across both bodies. Supply plans to [render](../render/README.md#contact-drive).

```mermaid
flowchart LR
    W[Mechanism work] --> B[Shared energy budget]
    M[Material and motion] --> T[Texture]
    B --> T
    F[Measured traction] --> G[Bilateral modes]
    T --> R[Render]
    G --> R
```

## Physics ownership

```mermaid
flowchart TD
    BODIES[bodies] --> BODY[body/ mode stage]
    BODY --> GRAPH[graph/ assembly compiler]
    SCENE[scene templates] --> SPEC[AssemblySpec]
    SPEC --> GRAPH
    MODAL[modal/ plate · shell] --> GRAPH
    RAD[radiation.py] --> GRAPH
    RAD --> BODY
    GRAPH --> BANK[ModalBank]
    RAD -->|"far-field radiation_resistance"| BANK
    BANK --> IMPACT[impact/ plan]
    BANK --> SLIDE[slide/ plan]
    BANK --> GROUP[group/ authored N-object timeline]
    SPEC --> GROUP
    IMPACT --> GROUP
    PRE[core measured preloads] --> GROUP
    LAW[contact law] --> IMPACT
    LAW --> SLIDE
    LOADED[loaded/ receiver] --> RENDER[render]
    STRIKE[strike] --> RENDER
    GROUP --> RENDER
    ASM[single-object assembly] --> RENDER
    OBS["core microphone specs · poses · frame"] --> RENDER
    BANK --> LISTENER["direct listener retarget<br/>complex Rayleigh gain per sample"]
    OBS --> LISTENER
    LISTENER --> RENDER
    BANK -->|"friction component apertures"| CACHE["per-prepared-render cache<br/>read-only full coordinate projection"]
    OBS -->|"component + listener motion"| CACHE
    CACHE -->|"static reuse · retarded moving tracks"| RENDER
    ANCHORS["phase-free statistical source anchors"] --> RENDER
```

## Source ownership

| File group | Owns |
|---|---|
| `bodies.py` | `BodyGeometrySpec` and material binding for a body. |
| `bank.py` | `ModalBank`, its far-field `radiation_resistance` and its damping-load update. A bank also states whether its radiating surface bounds a sealed air volume, so the impact plan budgets an enclosure from the compiled body rather than from its name, and whether its event drives are mass-normalized mode amplitudes at the contact point, in which case the bank is that point's receptance. |
| `radiation.py` | The shared retarded Rayleigh apertures with the free-field prefactor \(\rho_0\omega/(4\pi)=\rho_0f/2\): rectangular plate (with an optional off-axis receiver and one plane per face side), circular plate, cylinder wall, spherical cap, solid sphere, tube mouths and wall Ritz gain. |
| `radiation_grids.py` | Where a curved or tubular aperture's nodes sit and the area each one carries: the cylinder wall, spherical cap, sphere and tube-mouth quadratures. |
| `radiation_diagonal.py` | The body listener's frequency-aligned diagonal projection: bounded node-block accumulation with source-lifetime read-only surface preparation, recursive boundary/coordinate/grouped composition, and complete-projection fallback for mixed frame and posed coordinates. |
| `graph/component_cache.py` | Per-preparation reuse of component models keyed by the actual `ElementSpec` and exact named-port set, with one build per key, a retained read-only canonical snapshot and detached mutable snapshots for every caller. |
| `radiation_warp.py`, `radiation_warp_kernels.py`, `radiation_warp_batch.py`, `radiation_batch_layout.py`, `radiation_warp_context.py` | The required CUDA accelerator for eligible absolute-phase node propagation and full/effective/diagonal contraction. Small or empty work may use the native FP64 host contraction. Callers select this CPU route explicitly with `backend="numpy"`. Missing CUDA, dependency/initialization failures and budget refusal are hard errors. Packed layout description and serialized lazy Warp context initialization are separate helpers. |
| `radiation_geometry_warp.py`, `radiation_geometry_warp_kernels.py` | The FP64 CUDA accelerator for static-source/current-receiver distances. Small/empty work and invalid geometry may request the explicit CPU reference, which rejects invalid geometry; unavailable CUDA and GPU execution failures never select CPU numerics. |
| `radiation_moving_geometry_warp.py`, `radiation_moving_distance_plan.py` | Production native moving-source and posed retarded geometry. Inside a renderer's native batch scope it submits FP64 distance jobs through the sole `sdt_pbr_run_jobs` ABI; per-surface preparation reuses receiver tracks, cached motion bounds and current pose-local receiver coordinates across bounded node blocks. The plan object owns block reuse and explicit reference access. Missing native execution, rejected native cells and unsupported geometry hard fail; only explicit `backend="numpy"` reference calls use the CPU solver. |
| `radiation_geometry_device.py`, `radiation_device.py`, `radiation_component_device.py`, `radiation_budget.py`, `radiation_moving_geometry_device_kernels.py`, `radiation_component_device_kernels.py` | The CUDA-only chain used by opt-in friction audio: moving retarded geometry and absolute-phase component gain stay device-resident, with packed essential-input uploads, representative delay, asynchronous validity assertions and explicit preflight byte budgets. The fused 64-node block contraction produces assembled mode-by-sample gain directly rather than materializing a frequency-by-sample-by-coordinate projection. |
| `radiation_fp32_experiment.py`, `radiation_fp32_geometry_kernels.py`, `radiation_fp32_signal_kernels.py` | An isolated experimental FP32 CUDA moving-geometry, node-projection, component-gain, representative-delay and modal-readout chain. It has no renderer or production dispatch connection; FP64 and CPU remain authoritative. |
| `radiation_cache.py`, `radiation_surfaces.py` | Component-level reuse of read-only full coordinate Rayleigh projections, with prepared surface geometry kept separate from the per-prepared-render cache lifetime and identity contract. Shared LRU accounting retains at most 256 exact-key entries and 64 MiB; unique moving-pose runs bypass full-projection retention. |
| `radiation_track.py`, `radiation_track_blocks.py`, `radiation_track_effective.py`, `radiation_track_device.py`, `posed_static_track.py` | Exact coordinate or effective-mode radiation tracks, composed-wrapper column slicing with full-contraction fallback, budget-bounded CUDA effective-mode projection, and fixed-receiver static-run/seam partitioning shared by compact projection and the native bridged-seam path. CUDA absence and budget refusal hard fail rather than selecting legacy CPU geometry. |
| `listener.py`, `assembly_radiation_source.py` | Retargetable radiation-source contracts and coherent component-to-mode assembly; the compatibility listener import path re-exports the assembly source. |
| `radiation_utils.py` | Shared radiation scale and compact-distance validation for body and assembled sources. |
| `posed_track.py`, `posed_pose_warp.py`, `posed_pose_warp_kernels.py`, `posed_geometry.py` | Endpoint-clamped component position and shortest-arc quaternion sampling, its FP64 Warp counterpart, and explicit \(G_i(\tau,t)=Q(\tau)^T[x_r(t)-p(\tau)]-x_i\) geometry. Eligible Warp sampling requires CUDA; small/empty/constant tracks and explicit CPU calls retain the CPU reference. Native moving geometry evaluates current distances in the current pose-local frame and solves each node-sample there; CPU reference evaluation retains equivalent local-frame semantics. Immutable geometry caches continuous-path bracket metadata, while physical preflight uses hold-corrected translation and rotation bounds. A conservative continuous bracket at or above sonic speed is not a physical-motion rejection. |
| `retarded_time.py` | The shared endpoint-clamped solver for \(R=\lVert x_s(\tau)-x_r(t)\rVert\), \(\tau=t-R/c_0\), with current-time receiver sampling, convergence diagnostics and the source-only bracketed fallback. Physical ZOH speed checks use per-transition hold lengths, so continuous motion elsewhere cannot erase an isolated held segment; the solver's conservative bracket separately bounds the continuous sampled path, including quaternion arc travel. When that conservative ratio is at least one, the solver uses the total-travel bracket rather than treating the held motion as supersonic. |
| `aperture_pose.py` | The single local-to-group rigid transform for live component apertures and compact fallback anchors, with the fixed group-frame reference receiver and compile-time rejection of non-projectable posed surfaces. |
| `sided_kernel.py` | A thin face's second side: its thickness and the environment behind it (`free`, `blocked`, `cavity`), the side weights the aperture sums, and the direction sets the radiated power averages over. |
| `apertures.py` | The one aperture builder per face kind; it turns a face and its modal rows into the surface the gain stage integrates. |
| `face_value.py` | The face shape at a contact, including the finite-contact patch average; the pickup and the aperture read the same shape. |
| `faces.py` | The radiating-face vocabulary: a face's kind, geometry, place and normal, receiver, mode index and optional second side, and the one surface both compilers describe. |
| `assumption_audit.py` | The one radiation assumption (A1), its allowed inputs, the removed second assumptions and the phase-free statistical-source registry. |
| `contact.py` | The pair-level contact law: Hertz coefficient, Hunt–Crossley coefficient and elastic contact time for two materials and bodies. |
| `modal/` | Kirchhoff plate and shell eigenmodes, the mode-shape vocabulary in `shapes.py` that both compilers radiate (panel, beam, disk, one-dimensional cosine, shell lobe), exact or deterministic shape mean-square helpers for modal inertia, the Ritz wall model, and the weighted quadrature helper. The compatibility `grain_axis` defaults to longest L, middle R and shortest T for blocks and graph solids; plates keep their first in-plane dimension as L. Wood principal moduli are ordered L, R, T and shear moduli are named by plane L-R, R-T, L-T; every mode consumer selects the plane containing its propagation and transverse-motion axes. The rail family's three objects are graph scenes. |
| `body/` | Body resonator compilation: geometry stages, mode families, structural loss and the one per-mode gain. Every compiled mode carries the face it radiates from. `body/bench_modes.py` compiles the table object behind a resting body and expresses its assembled modes as rows of that body. `body/graph_source.py` is the one body-side reader of a family's scene: it builds the scene layer's context from a body state and reads the facts the scene states about the body beyond its modes (an enclosed air volume, a plate point contact). Every shape bucket has an authoritative scene; the body stage keeps only drive, loss and pickup calibration. |
| `body/mode_row.py` | `ModeRow`: one mode's label, frequency, pickup, physical modal mass, loss and radiating face. |
| `body/gains.py` | The one complex modal gain and the one radiated power, grouped by the face surface they share. |
| `body/environment.py` | The scene statement of which environment a body's faces radiate into: the cavity behind a closed panel, and the open air on both sides of the tabletop. |
| `body/families.py` | The emitted-label to physical-face contract: every label resolves to the face kind it radiates from. |
| `graph/` | The framework vocabulary and compiler (element models, junction assembly, constraint reduction, assembled damping/radiation) plus scene templates that calibrate a generic graph to a legacy object. Each row-calibrated element states the face and physical modal inertia of every coordinate; `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` carry a self-describing numeric value, generalized coordinate and SI unit. A duct coordinate is volume displacement \(Q\) in m³ with inertia in kg/m⁴. `graph/assembly_radiation.py` sums the elements' complex modal gains. `graph/port_signal.py` turns a contact record into a port row and its drive sign. `graph/body_scene.py` is the ordered table from a body description to the template that owns it, including the family facts the body used to read off a shape name (`bench_coupled`, `whole_bank`, `shell_section`, `wall_base_foot`) and the two facts that stay geometric (a body's default strike point and whether its section carries a transverse transit band), so no body stage reads the shape of the body it compiles. `graph/body_builders.py` is the template call each bucket makes. A plate states a Craig-Bampton static constraint coordinate for a boundary `line` port a junction names, so a rim can move; a rectangular boundary `point` with a local footprint receives its own coordinate when bound by `contact`, `spring`, `glue` or `support`, or listed as a contact port; a footprintless rim support is rejected rather than compiled inert, while interior and area foundations keep their existing behavior. `graph/contact_patch.py` owns edge-point classification, the compact C² along-edge bump and footprint-resolving composite quadrature; `graph/constraint_modes.py` derives both mode kinds from the plate's own bending energy and `graph/boundary_coordinates.py` appends them. Unnamed and interior points keep the original component. Plate and contact calibration profiles are scene data; the compiler never reads an object name. `graph/scene_table.py` is the table object: one plate that may carry its three rigid-body coordinates, four leg supports, and the top's stated environment and receiver. `graph/scene_rail.py` is the rail family's three scenes: the free slab with its interior line ports, the steel baseplate with a top line and a foot line per rail, and the bench's rail lines. |
| `graph/frame3d_*.py`, `graph/element_frame3d.py` | The rectangular cage's geometry, consistent axial/Euler–Bernoulli/torsion member matrices, six-rigid-DOF or 48-coordinate elastic frame, and coherent rail-surface aperture. Rigid fields evaluate the complete point array with the same scaled translations and rotations. Each aperture prepares its frequency-independent rail shape rows once and shares those read-only rows across receiver redirections; neither change alters any downstream modal, radiation or damping value. |
| `graph/frame_boundary_*.py`, `graph/plate_frame_line.py`, `graph/validate_frame_line.py` | The elastic plate-side full-edge interface: three kinematic trace channels, six statically condensed boundary coordinates per named edge, and glue-only validation. |
| `group/` | The authored N-object timeline above the assembly compiler: escaped group identity, object mass and pose, connected components of each half-open hold interval, declared boundary loads, required measured static pre-resolution and force/moment residual diagnostics, with no analytic fallback, unique ports and immutable port rows, relative pair drives and event routing. Local port coordinates remain the modal compiler's only geometry; derived group-frame coordinates serve contact checks, load placement and radiating-face pose. `group/timeline.py` owns automatic interval partitioning; `group/contact_law.py` derives each strike's law from its two endpoint elements and supplied group banks. `group/rail.py` composes the rail family's slab, baseplate and bench from their three scenes. It never reads a `shape` name and never imports render. |
| `impact/`, `slide/` | Per-event contact law resolution, volume radiator terms, mode banks, assembled plans and their stage modules. `impact/contact_plan.py` compiles contact laws against caller-supplied banks; `contact_models.py` is the shared neutral contact vocabulary for authored elements and legacy bodies. `impact/panel_fronts.py` owns the early outgoing panel-wave bands. A rail-supported panel renders one L-propagating front with the L-T shear-plane speed. |
| `loaded/` | Held-receiver state stepping, exact acceleration \(a=f-2\gamma v-(\omega^2+\gamma^2)q\), and disk-delay residual radiation. |
| `strike.py` | Complete missing event speeds and contact times from the observation. |

## Contracts

Compression modes of loaded and unloaded fibrous pads use a compact piston resistance weighted by each mode's moving area. Material, drainage and support losses are separate from this radiation. The bounds on decay time and quality factor can add internal damping. A mode's radiation stays independent of the damping ratios of neighboring modes. Invalid negative radiation resistance fails projection. Wall modes use the solid-angle mean of their live aperture for radiation loss. Body banks retain the resistance in the same coordinates as their modal inertia.

- The engine has one radiation assumption: every resolved surface radiates through the same retarded Rayleigh operator, with one coordinate/SI-unit modal-inertia convention, one physical source convention and `GLOBAL_MIC_GAIN` as the only free scale. Listener evaluation recomputes that operator directly at each true microphone pose. The one-metre receiver remains an independent source-domain power-budget and regression reference, not a waveform stage on the microphone path. A thin face can carry a second side and one environment per side (`free`, `blocked`, `cavity`), which is a boundary condition of the same integral rather than a second gain: a blocked back images the front, a free back cancels towards a dipole, and a cavity leaves the outer side only. A compiled face states an environment only where the object's role fixes it; `body/environment.py` is where that statement is made. The table states `free`, because both faces of its top see air and its legs, not a baffle, carry the load; a body's own contact face states none, because a contact patch covers only part of it. Phase-free processes (pore jets, fluid shear/bubble streams, granular beds, fracture cascades) are registered statistical sources with physical anchors, not a second radiation model. `assumption_audit.py` registers the inputs and the statistical class; `test_single_assumption.py` fails on a new unregistered radiation assumption.
- Resolved modal surfaces retain complex gains that can be retargeted per audio sample to a moving microphone. Assembly and posed tracks contract each component block into its prepared surface modes before the node kernel contraction, avoiding the full frequency-by-sample-by-coordinate projection for direct surfaces; composed coordinate wrappers retain their complete projection before the same coherent block contraction. Coordinate order remains independent of frequency order, and phase, side weights, prefactor and coherent complex summation are unchanged. Fixed listener and component geometry can reuse a read-only full coordinate projection instead of recomputing it. An assembly track whose receiver samples are all exactly equal, and whose sampler reproduces those samples, evaluates one static gain and broadcasts it. A posed fixed receiver with an exactly constant component pose additionally reuses one assembled gain per component for that exact receiver position, owned by the posed source; moving receivers and varying poses never use that entry. The real and imaginary parts continue to drive the velocity and acceleration/omega channels. Radiation damping remains the far-field solid-angle mean of coherently summed component gains and is not recomputed from one microphone's pressure. The [listener contract](listener.md) owns static, moving and cached evaluation.
- Graph radiation projection batches supported live apertures across frequencies and far-field directions while preserving the scalar operator's absolute phase, one-metre phase convention, side weights, free-field prefactor, component/direction accumulation order and coherent complex sums. Cancellation-sensitive receiving gains are refined with the scalar reference; presets, missing apertures and unsupported wrappers retain exact scalar or complete-coordinate fallback. The optimization introduces no frequency bands, load quantization or source recombination.
- Automatic radiation backend selection is `auto` or explicit `warp`: eligible work requires CUDA and executes through Warp, while ragged windows may route only conservative-bracket-unsupported tasks to the production native travel-bracket executor. Missing CUDA, import/driver/initialization failures, native-executor absence and host/device/scratch budget refusal are hard failures. The compatibility label `backend="numpy"` selects the CPU path. Small, empty or constant inputs can also skip device work. Host geometry and contraction can require native jobs even under this label. Errors identify the requested backend, device, budget when applicable, and original reason.
- Direct and compact sources are evaluated from source strength and source-to-microphone geometry with \(1/r\) amplitude and \(r/c_0\) delay. Phase-free statistical sources retain the power-versus-coherence scheduler and require anchors; no source is positioned at an implicit receiver.
- Plans are immutable records consumed by render; physics does not read evidence or extraction.
- Compiled modes state their modal inertia, generalized coordinate and SI unit; gains and pickups are scaled once to that coordinate. The existing length-referred mechanical coordinates use m and kg, and a duct uses m³ and kg/m⁴.
- `compile_assembly` reduces an authored element/junction graph to one `ModalBank`. Kinematic junctions become constraint rows and spring, fluid (compliance and optional air inertia), support and contact junctions become energy blocks at compile time; the runtime bank has no edge dimension. Specs are validated before compilation, numerical-zero eigenvalues are rejected at the spectrum scale, and the spec-keyed cache returns shared read-only numeric arrays.
- `box_scene(frame3d_section_m=(width,height), elastic_frame=False|True)` opts all six panels into a rectangular cage. The rigid cage has six DOFs; the elastic cage has twelve consistent axial/Euler–Bernoulli/torsion rails sharing eight corners and 48 DOFs. This reduced frame model and its plate boundary fields are not a full three-dimensional shell. The default box, the separate planar frame option and the golden baselines are unchanged.
- An empty assembled bank means no positive oscillatory mode remains after constraints. The structural reference retains free motion. A graph must contain at least one element with coordinates. Receiver bandwidth does not determine mechanical mode count.
- `graph/port_signal.py` resolves a contact record to one contact-port row and its drive sign. The port's normal belongs to its face and the record's direction to the force, so the sign follows from the pair; a contact that is not normal to the declared face is rejected rather than silently projected.
- `ModalBank.radiation_gain` is one complex value per mode: its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel. Every aperture lives in `physics/radiation.py` and its builder in `physics/apertures.py`; every body family and graph element takes its gain from it, and no family keeps a second magnitude. A surface is rendered once because it is compiled once: in a group each connected component owns one assembly and each shared member occurs once.
- A bank states each mode's surface wavenumber when every mode names one, and `ModalBank.bending_modes` is the mask of modes whose pair is non-zero in both directions. A rigid body motion states the pair zero, and a bank with no stated surface reports no bending mode. Consumers ask this mask instead of reading a mode label, so a plate and a table top with prefixed labels are both recognized as bending surfaces.
- The element vocabulary now includes a circular plate planform, a spherical-cap shell for bowls, solid bulk bases for blocks and spheres, thin rods and rectangular beams, thick plates for treads, a porous pad, a compliant layer and a clamped-free wall, a planar rigid frame, a rigid or elastic three-dimensional rectangular cage, plus open-cylinder shells, air volumes, open air columns and ducts. The elastic cage's `frame_line` is a three-channel displacement/slope/twist glue; it is not a membrane or general shell interface. Line ports carry rail and edge bearings: `line_support` grounds one line against a rigid far end, and a group binds two lines with a two-ended `line_contact` whose stiffness is the series of the two faces'. Each is a reduced modal model, not a mesh. A cavity cross-section is an equivalent area and height, not an element kind.
- The graph is the model interface for new scenes. A scene template chooses generic elements and calibration values; the framework compiler never reads a `shape` name and never imports a scene template.
- A scene also states its support ports: the places where another object may meet it. The set coincides with the contact ports only where a thin object's face points are both where it is struck and where it rests; a vessel states its floor rim and its lip, a bowl its lip, and a block that rests on its indenting face states four corner feet among the ports its own supports bind. A bowl states its resting foot as a boundary of the cap rather than as a port, because the foot is a condition of the shell, not a face another object meets. A spec that names an undeclared port, a repeated port or a cavity coordinate is rejected, so a group cannot bind a place its scene never opened.
- A group member is an id, its scene and the pose that places it. A group's assembly is those specs with every element and junction id under the member's name and every port reference grown one level — `object.element.port` — so the compiler resolves a reference by one rule and two members never collide. The split is at the last separator, which is the port's own.
- A contact record declares its kind — a strike, a hold or a measurement — and the constructor checks the kind against the payload instead of deriving it from a force or a duration. A strike may carry an optional all-or-none impulse summary, a hold a force history over a span, and a measurement a load with no port identity. A summary-free strike may take energy from `DiscreteStrikeEvent`. Group strikes and holds require both endpoint identities; measurements cannot make junctions.
- `group_impact` accepts an authored N-object timeline. Hold boundaries split time into half-open intervals; an event on a boundary belongs to the new interval. Each interval's sustained contacts form connected components, each composed into one assembly and compiled once per distinct member/pose/contact/pre-load state. A chain is one group, and two blocks on one table are one group with the table as a single member. An internal strike drives the difference of its two port rows; a strike across groups drives each side in its own group. Old groups keep ringing while new groups take new excitation, and their complete-clip renders are summed. [Contact groups](contact_groups.md) is the authoritative timeline and identity contract.
- Sustained-contact group compilation requires complete `MeasuredContactPreload` support-port coverage and uses those loads directly for contact linearization. External-support reactions alone enter force/moment residual diagnostics against member weights and declared loads; internal member-member loads set junction stiffness only. Analytic statics is removed, and a missing measurement rejects sustained-contact compilation rather than synthesizing preloads. No pre-resolution path reads a strike impulse. The formal desktop 562 Hz load-removal measurement remains pending.
- `group_impact` supports authored N-object groups. `assembly_impact` remains the single-object, no-sustained-contact special case with no direct radiation. Each event's collision law comes from both endpoint ports' element materials and dimensions, `GroupObject` mass, curvature and static flag; unsupported capabilities raise explicitly and no contact shape is guessed.
- Group identity is an escaped object-id pair, so separators inside an id cannot alias another pair. Poses transform port positions, port normals and record directions into one group frame. A point or area hold requires coincident endpoint positions and a record normal collinear with both face normals; it does not require the authored face normals to use opposite signs. Repeated `contact_ports` and self-referential contacts are rejected. Compiled `port_rows` and their backing numeric arrays are immutable.
- When a guided blade and receiver share a slide bank, the edge work fraction uses both bodies' original far-field resistances and the total loaded damping of each mode. The spectral mix weights set relative pressure levels. Applying those weights to stored work would count transmission twice and suppress edge radiation as the mode count grows.
- Every aperture and wall gain uses the same full-space \(\rho_0\omega/(4\pi)\) prefactor. Body and graph radiation damping use the far-field solid-angle mean of the coherently summed component gains, never receiver pressure squared. `ModalBank.radiation_resistance` carries that physical resistance independently of microphone geometry. After all legacy/statistical group contributions are summed over the clip, the render finalizer reports equivalent full-space energy and checks finite float32 pressure. Automatic pairwise audio accumulates its per-owner modal energy ledger. A silent bank suppresses only its own modal contribution, never direct radiation.
- A scene becomes a family's template when its bank reproduces the family's fingerprint, or when an intentional physical change is recorded with old/new measurements and a reason. Golden movement is measured and reviewed before re-recording the current pinned baseline; retained older assets are test fixtures. The box canaries remain baseline values: its legacy frame rows were a force partition rather than a joint, and the default box scene deliberately does not adopt a frame element; the planar and three-dimensional frames are explicit opt-ins.
- Every family takes its mode set from its scene template — which frequencies exist, the surface each mode moves and the wavenumber it carries — and keeps its drive, loss and pickup calibration in the body stage. A family whose resonator is one whole bank rather than a row list sets `whole_bank` and takes the compiled scene bank as its bank. The body asks `body/graph_source.py` for the compiled scene; no body stage names a template or reads another body's shape.
- The scene-first interface is complete: every accepted body resolves through `body_scene.RULES`, and a description with no rule raises `SceneUnavailable`.
- A scene that puts the contact on a plate point port also states the body's own series compliance: a plate reports each point drive as a mass-normalized mode amplitude, so the assembled bank answers a force at the point with the sum of its modes at the pulse bandwidth. The impact layer adds that sum as the series compliance instead of recognizing a panel model, and a family whose contact the scene does not resolve this way keeps its local compliance.
- The single-tap measurement boundary normalizes signed PCM by its integer full scale, maps unsigned 8-bit PCM from its silent midpoint, and leaves floating-point amplitudes unchanged. The measurement schema therefore compares like with like across WAV dtypes, including SciPy's left-justified 24-bit PCM representation.
- `ModalBank.with_damping_load` is the single RT60/loss re-derivation for a parallel damping load.

## Component model reuse

One preparation/render scope owns a `ComponentBuildCache`; it is not global and never survives that scope. Its key is the complete actual `ElementSpec` together with the exact set of named ports activated for that component. Shared retained-byte accounting caps it at 256 entries and 64 MiB, and byte statistics are available to render diagnostics. Contact loads, group-frame pose metadata and other assembly-level state still compile fresh assemblies rather than aliasing a component entry. A display name or generated object id is not a substitute for the actual element state.

```mermaid
flowchart LR
    ELEMENT["actual ElementSpec<br/>+ exact named ports"] --> KEY["component key"]
    KEY --> CLAIM{"build in progress<br/>or already retained?"}
    CLAIM -->|"miss"| BUILD["one component build"]
    BUILD --> CANON["read-only canonical snapshot"]
    CLAIM -->|"hit"| CANON
    CANON --> COPY["detached mutable snapshot<br/>per caller"]
    COPY --> ASSEMBLE["fresh assembly compile<br/>loads · contacts · group pose"]
```

The cache coalesces only concurrent construction of the same component. A failed build is removed rather than retained. Retained arrays and aperture state are read-only, and every caller receives a deep detached snapshot, so mutable downstream consumers cannot alter another source, channel or later request. This cache is distinct from the listener radiation-projection cache and does not cache whole compiled banks, forces, source tracks or events.

## Modal-group energy ownership

Automatic pairwise compilation assigns energy to independent radiating `ModalBank` or compiled-group owners. Multiple contacts on one group share one owner ledger, and a shared bench has one ledger rather than one per contacting body. Bilateral contact ports record signed work for their respective owners, so work can enter or leave an owner without creating a second allowance for the pair.

The ownership key is the stable physical member identity, not a transient graph or interval id. A group switch leaves the old bank ringing and starts the new bank with zero modal state; cumulative radiated and physical loss energy remains attached to the member and is never reset by a switch or recontact. The automatic pairwise path rejects `friction_direct` because its pressure coefficient and owner/work allocation are not calibrated or audited; default structural friction remains supported, while generated impact direct radiation enters the collision work check. Physics supplies each bank's `radiation_resistance` and structural loss so render can separate vibration, radiated energy and loss without deriving any of them from microphone pressure. The [complex radiation contract](radiation.md#radiation-resistance-and-modal-ownership) owns the resistance formula, and the [render contract](../render/README.md#automatic-pairwise-modal-energy-ledger) owns accumulation and metadata. The native forced ledger is implemented; the [current verification layers](../regression.md#verification-layers) record its checks.

Streaming sessions preserve this ownership while carrying only fixed modal state and cumulative scalars across consecutive windows. Pre-roll reconstructs receiver history; it does not reset modal state or create a new physical owner. The session checksum binds the ordered state trajectory to the render manifest, and output stops at the declared clip length even when a decay tail remains.

### Statistical friction cache limits

The statistical pair-plan cache retains at most 16 canonical pair plans and 64 facet plans, with a combined 64 MiB conservative deep-size budget. Pair and facet entries share that byte accounting; eviction changes compilation cost only. These limits are independent of the older per-prepared-render component radiation cache and do not retain forces, modal state, pressure or event history. The [render benchmark contract](../render/README.md#sonic-collide-setup-and-full-render-benchmark) audits the same limits from streamed cache telemetry.

## Execution authority and approximation boundaries

Native forced-ZOH dynamics and native current-state readout are the production authority for automatic pairwise forced audio. CPU coefficient generation is an accelerator/reference path; the opt-in FP64 device chain is an accelerator with representative-delay readout, and the isolated FP32 experiment has no production dispatch. These paths share physical inputs and energy ownership, but their numerical acceptance boundaries differ.

```mermaid
flowchart LR
    NATIVE["native forced bank<br/>current gain × current state"] -->|"production authority"| OUT["automatic pairwise audio"]
    CPU["CPU coefficient reference"] -->|"accelerates"| DEVICE["FP64 device chain<br/>representative-delay approximation"]
    DEVICE -->|"explicit device opt-in"| OUT
    FP32["isolated FP32 experiment"] -. "no production dispatch" .-> OUT
    click NATIVE href="../render/README.md#automatic-pairwise-modal-energy-ledger"
    click DEVICE href="#device-representative-delay-readout"
    click FP32 href="#experimental-fp32-opt-in"
```

Zero-delay device cases retain native parity; nonzero-delay cases are characterized as approximations. The [render boundary](../render/README.md#opt-in-forced-device-friction-audio) owns stream scheduling, ordered commit and the shared host-window contract. The [forced-bank physics](../render/physics.md#object-level-modal-energy-ledger) owns dynamics and coefficients without duplicating their formulas here.

## Component radiation caching

An `AssemblyRadiationSource` may carry component identity aligned with its apertures. The graph radiation model populates that identity from the original immutable `ElementSpec`, so a display or assembled name is not the cache identity. When no component identity is available, the cache uses the aperture object itself. Cache entries retain strong references to their identity and aperture objects for the prepared render's lifetime.

The component cache key combines that identity with the exact frequency array, including value order, and exact local receiver coordinates. Frequencies and coordinates are not rounded, tolerated or reduced to bands. A hit returns the read-only full frequency-by-coordinate Rayleigh projection; assembled modes then combine those coordinates coherently. This is distinct from the body listener's frequency-aligned diagonal, because an assembled mode can mix coordinates within one component. Prepared surface data may be shared as read-only geometry, but cached projections, cache ownership and cache lifetime remain local to one prepared friction render. There is no global or cross-render cache.

For moving tracks, effective-mode projection has the same node/frequency blocking bound as full projection but retains only the component's assembled mode columns. Static full-coordinate cache entries remain available to the existing prepared-render projection cache; the posed source's one-entry-per-component assembled-gain shortcut is separate, exact-position keyed, and never shared across source instances or renders.

The body listener's diagonal preparation cache is owned by one `BodyRadiationSource`. Constructor-declared group frequency banks are normalized to float64 tuples and retained as fixed keys. It is an LRU of at most 64 plans and 64 MiB of surface arrays; eviction changes preparation cost only. Frequencies that are not a declared fixed bank are evaluated from a temporary plan and never persisted. Cache clearing is explicit and idempotent; scaling a source creates a separate cache lifetime.

```mermaid
flowchart LR
    FIXED[declared group frequency bank] --> KEY[normalized fixed key]
    KEY --> LRU[source-owned plan LRU<br/>64 entries / 64 MiB]
    LRU -->|hit| EVAL[diagonal evaluation]
    LRU -->|miss or eviction| PREP[read-only preparation]
    PREP --> LRU
    DYNAMIC[other frequencies] --> TEMP[temporary plan]
    TEMP --> EVAL
    CLEAR[explicit clear] -->|release plans| LRU
```

The cache stores radiation projections only. Forces, modal state, pressure and events stay in their existing owners. A silent in-plane component still has a projection contract: `_SilentAperture` returns zeros shaped for the requested frequencies and coordinates in both static and sample-tracked evaluation, so silent coordinates neither disappear from assembly shapes nor become unsupported by the cache.

## Native moving retarded geometry

Production moving-source and posed distance geometry uses C++/oneTBB through the sole `sdt_pbr_run_jobs` ABI (`PBR_JOB_MOVING_DISTANCE = 12`, fixed \(P=8\)). The renderer binds its `NativeBatch` through `native_batch_scope`; the distance solve has no Warp or CUDA dispatch. Compact fixed-receiver projection below is a separate CUDA boundary. The compatibility module name `radiation_moving_geometry_warp.py` owns native distance preparation; CPU solving is an explicit reference path only.

For each moving surface, `PreparedMovingDistance` computes the receiver once in the base-local frame and once in the current pose-local frame. It reuses both receivers, the pose track, the cached continuous-path bracket bounds and physical subsonic preflight across node blocks of at most 256 nodes. A native FP64 job computes current distances in pose-local coordinates; the host materializes no world-current \(N\times T\times3\) or offset arrays. The continuous-path bracket remains separate from the physical preflight, whose translation and rotation bounds use per-step hold lengths so an isolated held segment cannot hide motion elsewhere. Warp gain batches whose conservative continuous bracket cannot prove a subsonic root interval route those tasks to the native C++ total-travel bracket; they preserve the requested device route for other tasks. Neither path relaxes the physical subsonic preflight.

```mermaid
flowchart LR
    SCOPE["renderer native_batch_scope"] --> PREP["per-surface PreparedMovingDistance<br/>base-local + current pose-local receivers"]
    TRACK["posed component track"] --> PREP
    PREP --> PLAN["plan-resident host budget<br/>receiver tracks · cached bracket bounds"]
    PLAN --> BLOCK["node blocks ≤ 256"]
    BLOCK --> CURRENT["SciPy cdist<br/>current pose-local distances"]
    CURRENT --> JOB["PBR_JOB_MOVING_DISTANCE<br/>FP64 distances · int32 flags"]
    JOB --> ABI["sdt_pbr_run_jobs<br/>C++ / oneTBB · fixed P = 8"]
    ABI --> OUT["FP64 retarded distances"]
    ABI -->|"per-cell flags or unsupported input"| FAIL["hard fail<br/>backend · device · reason"]
    EXPLICIT["explicit backend=numpy<br/>reference call"] --> CPU["shared CPU retarded solver"]
    CPU --> OUT
```

The native job solves each node-sample from pose, surface point, current pose-local receiver, current distance and cached bracket data. Whole-batch validation rejects malformed inputs and incompatible shared-output aliasing. FP64 distance and int32 flag outputs remain separate; multiple additive jobs accumulate correctly. Any flagged or invalid cell, unsupported geometry or absent native scope is a hard failure rather than a CPU fallback. A caller that explicitly selects `backend="numpy"` may use the shared CPU reference. Real supersonic source or microphone motion remains a physical hard failure; a ZOH hold-corrected subsonic motion may still require the native total-travel bracket.

Host preflight accounts for plan-resident receiver, time and pose arrays plus the current per-block arrays. It rejects work above the existing 512 MiB host-geometry cap before allocation; it does not trigger an unbounded CPU materialization fallback. Surface wrappers, absolute-phase propagation, the free-field prefactor and final frequency scaling retain their existing contracts.

## Compact unsafe-seam projection

For a fixed receiver and a varying component pose, the posed source partitions the track into constant-pose runs and propagation-margin seam samples. Reusable static runs retain one exact projection per run. The remaining unsafe samples include the legacy seam margins and may be noncontiguous; compact CUDA projection evaluates those samples together against the complete pose track rather than treating them as a shortened continuous track.

```mermaid
flowchart LR
    TRACK["fixed receiver<br/>+ piecewise-constant component pose"] --> PLAN["shared run / seam plan"]
    PLAN --> STATIC["reusable static runs<br/>one projection per run"]
    PLAN --> UNSAFE["unsafe seam samples<br/>noncontiguous · full pose track"]
    UNSAFE --> DEVICE["compact CUDA projection<br/>effective modes · one D2H per leaf"]
    DEVICE --> MERGE["exact indexed merge<br/>static runs unchanged"]
    DEVICE -->|"unsupported wrapper"| LEGACY["native bridged-seam batches<br/>same coverage and static-run reuse"]
    DEVICE -->|"missing CUDA · capability · budget"| FAIL["hard fail<br/>backend · device · budget · reason"]
    LEGACY --> MERGE
```

Compact projection slices composed apertures to supported surface leaves and contracts their effective mode rows directly. Unsupported wrappers may select the native bridged-seam path, which preserves the same unsafe coverage, static-run reuse and numerical contract. Missing CUDA, capability failures and budget refusal hard fail. The native path may bridge cheap gaps only within its moving-track sample and duration bounds.

Each CUDA node chunk is conservatively capped at an estimated 3 GiB. Shared preflight also enforces 512 MiB host geometry per operation, 8 GiB device allocation per operation and 8 GiB aggregate asynchronous device allocations. Sizing reduces node blocks before allocation; if no block fits, the request hard fails with budget diagnostics rather than selecting CPU materialization. Absolute sample indices, current-time receiver semantics, full pose interpolation, phase and coherent reduction remain unchanged.

## Warp static-source projection

The Warp stages cover static-source geometry followed by absolute-phase propagation and full, effective-mode or frequency-aligned diagonal contraction. For a static source the exact retarded equation reduces to \(R=\lVert x_s-x_r(t)\rVert\), so the geometry stage evaluates the current receiver once on the host and computes FP64 distances directly on CUDA without a root solve. This static-source accelerator is separate from production native moving geometry.

```mermaid
flowchart LR
    STATIC["static source + moving receiver"] --> SAMPLE["host receiver_at at current times"]
    SAMPLE -->|"CUDA · Warp · at least 65,536 node-samples"| GK["FP64 direct distances N × T"]
    SAMPLE -->|"small/empty work · invalid geometry reference"| CPU["CPU distance path<br/>invalid geometry rejects"]
    SAMPLE -->|"no CUDA · missing package · GPU failure"| FAIL["hard fail<br/>backend · device · reason"]
    GK --> DIST["distances T × N"]
    CPU --> DIST
    DIST --> HOST["host real / imaginary SoA"]
    HOST -->|"CUDA · Warp · large enough"| K1["kernel 1<br/>fixed 64-node blocks"]
    K1 --> PARTIAL["real / imaginary partials"]
    PARTIAL --> K2["kernel 2<br/>ascending block reduction"]
    K2 --> DOWNLOAD["real / imaginary download"]
    DOWNLOAD --> OUT["existing NumPy complex out"]
    HOST -->|"small/empty work · explicit backend=numpy"| NUMPY["Native FP64 host contraction"]
    HOST -->|"no CUDA · missing package · GPU failure"| FAIL2["hard fail<br/>backend · device · reason"]
    NUMPY --> OUT
```

The optional propagation kernel evaluates the same operator as `radiation_kernel.py`: with \(k=2\pi f/c_0\) and absolute-phase offset zero, \(K(f,R)=\exp(-ikR)/R\). Real and imaginary components are carried separately in float64 SoA arrays, avoiding Warp complex values and complex DLPack interchange. Each `(frequency, sample, output row, node block)` lane serially sums one fixed block; a second kernel reduces blocks in ascending order. There are no unordered atomics, so repeated runs follow a fixed reduction order while retaining coherent complex cancellation.

Torch and Warp are imported lazily only after non-empty work reaches the 65,536-element dispatch threshold. The static geometry stage downloads FP64 distances and returns them to the host projection; zero or non-finite geometry and malformed sampler output request the CPU reference, which rejects invalid geometry rather than approximating. GPU exceptions, missing packages, unavailable CUDA and initialization failures hard fail with backend/device/reason diagnostics. Estimated allocations above the internal device/host budget fail explicitly before upload or allocation; they never trigger an unbounded CPU materialization fallback. Empty or smaller work retains the equivalent CPU path, and explicit `backend="numpy"` selects it directly. Listener projection batches node-block work at the outer projection boundary: host geometry is prepared in the existing deterministic order, all node/surface/component tasks keep private partials, one packed H2D feeds the kernels, one synchronization and one packed D2H return their outputs, and the host adds task outputs in ascending order. CPU accumulation remains sequential and explicit. Internal preflight caps estimated host geometry or packed payload at 512 MiB, one estimated allocation group at 8 GiB, and aggregate asynchronous allocations at 8 GiB. Exceeding a cap raises before allocation or upload and never selects an unbounded CPU materialization fallback. Public APIs, output shapes, complex128 dtype, phase semantics and outer prefactor/frequency scaling are preserved.

### Device representative-delay readout

Native forced audio reads current-sample gain with current modal state and therefore has no additional propagation delay. The opt-in device chain uses an absolute-weight mean-distance representative delay, falling back to minimum distance when weights sum to near zero. This is a distinct approximation for moving banks, not native parity. Zero-delay cases retain native parity; nonzero-delay characterization records the difference rather than claiming equivalence. Native current-state readout remains authoritative.

```mermaid
flowchart LR
    NATIVE[native forced readout] --> CURRENT[current gain x current q/v]
    DEVICE[device moving readout] --> REP[absolute-weight mean-distance delay]
    REP --> DELAY[interpolated modal state]
    CURRENT --> AUDIO[audio]
    DELAY --> AUDIO
    TEST[nonzero-delay characterization] -. measures, does not equate .-> AUDIO
```

### Experimental FP32 opt-in

`radiation_fp32_experiment` is a standalone accelerator for explicit experimental callers. It accepts the same prepared moving-source geometry and radiation surface as the FP64 device chain, but keeps geometry, projection, complex component gain, representative delay and modal readout in FP32 on the current Torch stream. It does not synchronize or transfer results implicitly. No production renderer, default, CPU fallback or FP64 numerical contract selects it.

```mermaid
flowchart LR
    CALLER["explicit experimental caller"] --> FP32["isolated FP32 radiation module"]
    FP32 --> GEO["FP32 retarded distances"]
    GEO --> GAIN["FP32 projection + component gain"]
    GAIN --> READ["FP32 representative-delay readout"]
    READ --> CALLER
    FP64["existing FP64 device / CPU reference"] -. "authoritative comparison" .-> CALLER
```

Zero or underflowed FP32 delay is rejected asynchronously; callers must retain the FP64 path for that case so a positive delay cannot become zero and change impulse support. FP32 phase error grows with frequency times distance: the bounded audit measured a wrapped error of 0.25 rad at 10 km and 20 kHz. The experiment is therefore limited to explicitly accepted near-field/normal-band cases and is not a general replacement for absolute-phase FP64 propagation.

The interleaved benchmark uses F=24, S=1024, N=729 and M=8, three warmups per backend, fifteen timed calls per backend in each of two reversed orders, and a CUDA end-event synchronization boundary. Its concise report gives representative CUDA-event timings in magnitude-appropriate units as median [IQR] and min–max, while retaining raw samples and the numerical audit in JSON. These are kernel-chain measurements with host preparation included, not end-to-end simulation timings; they do not establish an 18-second simulation result.

```powershell
python tests/sensors/pbr_engine/benchmark_radiation_fp32.py --representative
```

### Native moving-geometry benchmark

`tests/sensors/pbr_engine/benchmark_moving_geometry_warp.py` compares the CPU reference `radiation_geometry_warp.cpu_tracked_distance` with native C++/oneTBB `radiation_moving_geometry_warp.moving_distance` under an explicit `native_batch_scope`. It does not benchmark Warp or CUDA. Safe defaults are F=4, S=64 and N=16; `--representative` selects F=24, S=1024 and N=729. The script performs small CPU/native warmups, one CPU timed call and three native timed calls, automatically reducing S/N if the warmup extrapolation exceeds 60 seconds. Every native result must match the CPU result at `rtol=3e-13`, `atol=3e-14`; a CPU fallback fails the benchmark. The default small `PosedRadiationSource.gain_track` smoke uses F=4, S=16 and N=16 and also requires native execution.

```powershell
python tests/sensors/pbr_engine/benchmark_moving_geometry_warp.py --representative
```

The script loads `build/native/Release/pbr_principled.dll` by default; set `PBR_NATIVE_LIB` to select another build. No current CPU/native timing result is recorded here. The earlier Warp moving-distance timings described a retired benchmark path and are not production evidence.

## Optional Warp LuGre voice

`lugre_warp.py` provides a standalone CUDA FP64 contact/state recurrence for deterministic (`noisiness=0`) SDT LuGre friction. It accepts device-resident slip velocity, normal force and physical modal rows, plus an optional checkpoint, and returns radiated audio and the complete continuation state. One thread owns one voice; guide/body resonators, contact energy, bristle state, quasi-static state and the 185 Hz radiation highpass stay device-resident across chunks. Coefficient and resonator row zero is the guide; remaining rows are the M body modes. The host validates metadata and scalar parameters immediately. Tensor validity stays on the device and gates the recurrence. Both active and frictionless calls queue the assertion last because a failed device assertion can surface on any subsequent CUDA call, including stream setup. This lets the caller observe invalid input at synchronization without a host wait during rendering. Outputs retain their asynchronous launch buffers, including when only a state checkpoint is kept.

The [joint contact](../render/README.md#contact-resolution) and Warp recurrence both evaluate one bristle state and one force bisection over the guide and all participating body modes. Checkpoints preserve the entire ordered bank across time windows. Independent solves on subsets would duplicate the guide work and change the feedback velocity.

The device uses the [joint time grid and receiver](../render/physics.md#lugre-friction). Checkpoints include the receiver integrators so an arbitrary chunk boundary preserves the phase and tail. Device validation rejects unrepresentable rates and nonfinite evolution. The recurrence retains native material parameter clamps and separation behavior. Nonzero noisiness is rejected rather than approximated. Native SDT frictionless voices have no checkpoint semantics; this GPU primitive explicitly preserves a supplied checkpoint unchanged on its frictionless path and otherwise returns zero state. This primitive has no renderer or native-batch integration and introduces no production C++ ABI.

Parity tests compile a test-only oracle from the explicit SDT upstream snapshot `0509de418e7bebc8b37866b3b4458e0acc8cf1f4` (`SDT_ver 83.0.0`). The repository at this revision has no Open Audio Benchmark submodule lock, so this verifies the named upstream SDT recurrence only; it does not claim identity with an unavailable production object.

## Bilateral continuous traction

Continuous friction sources compile into segmented contact plans rather than center-anchored statistical slides. A segment freezes the sustained-contact modal graph and its measured preload; measured traction and the graph's modal traction maps are consumed in that frozen assembly/group frame, while explicit member pose tracks update radiation geometry only. A port or group-state change starts another segment. A vector contact port maps physical three-axis force to generalized force through the same reciprocal `B f` / `B.T q` relation used by graph junctions. Two ends in one group receive the difference of their port projections; ends in different groups receive opposite signed drives.

These compiled graphs provide the modal-owner boundary for the approved energy ledger. The renderer's native forced SI drive advances these modal owners directly; the compile-time bilateral contract above defines the signed port-work input to that ledger.

Opt-in `vector_traction` elements retain normal, two in-plane and rotational coordinates as required by their face geometry. `VectorPortMap` stores three physical force channels, and `CompiledAssembly.port_vectors` / `port_vector_frames` expose the assembled mass-normalized projection \(\Phi^TB\). Tangential contact stiffness and damping are paired, finite, dissipative linearizations of measured slipping contact; they do not assert no-slip. Tangential traction reaches bending and edge motion only through coordinates and boundary couplings present in the compiled graph. A graph without the required tangential capability is rejected; a normal pickup is never reused as a fictitious tangential channel. The resulting modes already encode propagation along the graph's edges, so the runtime bank needs no explicit edge dimension. This is a reduced rigid-shear and lever-arm model, not a general membrane or shell model.

## Incoming and outgoing connections

Incoming: render compiles plans from an observation, including measured preload evidence required for sustained-contact groups and declared by core; render's assembly entry compiles an authored spec, and extraction completes event kinematics through `strike.py`. Outgoing: core, material.

## Documents

- [Engine architecture](../README.md)
- [Physical models](physics.md)
- [Listener evaluation](listener.md)
- [Complex radiation](radiation.md) and [coupled exterior load](radiation.md#coupled-exterior-load)
- [Radiation experiment index](radiation.md#radiation-experiments) and [production comparisons](radiation_baselines.md)
- Earlier trials on [screens](radiation_screen_trials.md), [contact history](radiation_contact_trials.md) and [strings and loads](radiation_string_trials.md)
- [One acoustic assumption](radiation_exact.md)
- [Assembly graph](assembly_graph.md)
- [Continuous soundbox and shared air](soundbox.md)
- [Contact groups](contact_groups.md)
- [Scene definitions](scene_definitions.md)
- [Render](../render/README.md)

## Discrete friction work

Under frozen mass, geometry and contact Jacobians, pairing every impulse with the same endpoint mean velocity partitions the kinetic energy change among simultaneous loads. External loads also receive a share. The contact share alone need not equal the full change. With changing frames or unobserved intermediate trajectories this formula gives no exact kinetic energy guarantee.

Use signed rigid work for [optional reports](../../README.md#rigid-work-diagnostics). A model that synthesizes excitation from friction still requires its own dissipation evidence. Enforce that allowance on the generated component alone.

## Joint event feasibility

```mermaid
flowchart LR
    P[Prescribed loads] -->|Unit gain| T[Shared vibration trajectory]
    I[Generated excitation and coupling] <--> T
    I --> M[Check mechanism constraints]
    T --> W[Signed work per load]
    T --> B[Storage, radiation and dissipation]
    W & B & M --> V{All checks pass?}
    V -->|Yes| A[Commit together]
    V -->|No| X[Retain opening state]
```

Apply valid external forces and couples unchanged. Rigid work of any sign leaves their projection and solve unchanged. A force at an offset contributes its moment once. For each load sum generalized force times displacement increment, including conjugate torques and angular increments, on the same trajectory as every simultaneous load. One load can withdraw energy while another supplies it.

At every time prefix, initial storage plus cumulative signed external excitation work equals current storage plus cumulative dissipation and outward radiation within numerical tolerance. Internal exchanges cancel across the system boundary. Include contact, structural and air storage where modeled. Count radiated energy once. Storage stays nonnegative, losses accumulate monotonically and an unforced system cannot gain total stored energy.

Check internal contact laws, generated excitation allowances, string and bridge coupling, material losses and direct radiation independently. An external load cannot hide an internal violation. If no feasible internal state exists, reject the interval atomically. Microphone gain cannot repair the balance. The guarantee covers acoustic response to the supplied excitation and makes no claim about conservation in the upstream simulation.

## Detached room propagation

`room_geometry.py` owns finite panels and segment visibility. `room_paths.py` supplies reference pressure paths. `room_batch.py` isolates [batch path solving](listener.md#detached-room-evaluation) from emission and reception in `room_stream.py`.

```mermaid
flowchart LR
    S[Room stream] --> B[Emission geometry batch]
    B --> C[CPU path solver]
    C --> Q[Replaceable segment query]
    B --> A[Alternative path solver]
    Q --> C
    C & A --> G[Checked paths by source and receiver]
    G --> S
```

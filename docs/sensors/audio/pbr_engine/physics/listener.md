# Listener evaluation

## Read-only observation

Query the [shared field](radiation.md#shared-wave-domain) at stationary or moving receiver poses. Preserve spatial or directional information for directional devices. A scalar pressure trace at one point cannot reconstruct arbitrary directivity.

```mermaid
flowchart LR
    C[Committed field history] --> Q[Pose and directional query]
    Q --> F[Device response and anti-alias filtering]
    F --> S[Channel sampling and seeded device noise]
    S --> O[Window on the original clock]
```

Record each channel's trajectory, orientation, directivity, frequency response, sample clock, noise settings and independent seed. Test adding, removing and moving microphones with unchanged channels and physics held fixed. Compare overlapping pressure after observation resumes against uninterrupted output. If a higher requested rate needs more field accuracy, solve again from the same drive and revalidate. Changing room geometry, blockage or materials changes the physical scene.

### Rigid impact receiver

Both the prepared pulse bank and the two-body impact job retain every positive mechanical frequency. The receiver integrates continuous damped motion between consecutive pulse kicks, holding the complex listener gain at the opening of each interval. Seating and drive change the next opening state. Each interval contributes to future pressure samples only.

```mermaid
flowchart LR
    P[Pulse and seating] --> M[Full modal state]
    M --> I[Continuous pressure over one interval]
    G[Listener gain at interval opening] --> I
    I --> F[Causal Blackman low-pass integral]
    F --> O[Sampled pressure]
    D[Sampled direct radiation] --> L[Matched delay]
    L --> O
```

The receiver uses a Blackman-windowed periodic sinc spanning 96 sample periods. The 85 Fourier terms of the sinc center the transition at 85/96 of Nyquist. The linear-phase delay is 48 samples, or 1 ms at 48 kHz. Sampled direct and held-receiver contributions mixed with a modal bank retain their existing bandwidth and receive the same delay. Direct-only renders keep their original timing.

Pressure starts from zero history. To resume an observation, replay its driving events and discard the prefix. Filtering leaves mechanical state, force and pulse timing unchanged. The gain hold assumes listener motion is resolved on the output clock.

Forced banks advance every positive mechanical frequency under held loads. When a bank reaches or exceeds output Nyquist, the same receiver integrates the whole bank so its modes share one delay. During each hold the velocity and acceleration follow the homogeneous oscillator about the loaded equilibrium, including the transient at a force change. Work, state and port feedback remain on the mechanical clock. Banks wholly below Nyquist retain their interval-end pressure convention.

Direct group radiation follows the delay of the group's forced receiver. The CUDA friction path samples interval endpoints. Friction batches requiring continuous integration use the native CPU receiver.

## Existing gain evaluation

One-sentence responsibility: evaluate resolved acoustic sources at true world poses and serially materialize listener/context/cache-dependent native inputs within each channel while preserving public listener behavior.

Listener and bank work use the implemented `sdt_pbr_run_jobs` ABI. Python retains the listener `ContextVar` contract used by collaborating render kernels, but resolves all `ContextVar`, registered-source and `ComponentRadiationCache` dependencies before native submission. Static microphones supply one fixed complex gain per mode with internal stride `0`; moving microphones supply per-sample gain tracks with internal stride equal to the sample count. Prepared bilateral-friction banks may reuse component projections during this per-channel preparation. The synchronous native call returns listener pressure at the 48 kHz audio rate; oneTBB tasks consume prepared native data and never call Python. The render boundary may run up to two approved automatic pairwise channels concurrently, each with copied context and channel-local caches.

```mermaid
flowchart TD
    OBS["CausalSceneObservation<br/>specs · poses · frame"] --> CHECK["listener validation<br/>identity · time · world geometry"]
    CHECK --> MOTION{"any moving microphone?"}
    MOTION -->|"no"| STATIC["static retarget<br/>one complex gain per mode · stride 0"]
    MOTION -->|"yes"| MOVING["moving retarget<br/>per-sample gain tracks · stride n"]
    STATIC --> PREP{"prepared friction?"}
    PREP -->|"no"| FIXED_JOB["fixed-listener job input"]
    PREP -->|"yes"| COMPONENTS{"all components fixed?"}
    COMPONENTS -->|"yes"| FIXED["component cache<br/>fixed projection once"]
    COMPONENTS -->|"no"| MIXED["cache static components<br/>retarded moving geometry per sample"]
    FIXED --> SPAN["active-span fixed readout<br/>zero gains outside"]
    MOVING --> MOVING_PREP{"prepared friction?"}
    MOVING_PREP -->|"no"| TRACK_JOB["moving-listener job input"]
    MOVING_PREP -->|"yes"| TRACK["per-sample component evaluation"]
    SPAN --> BANK_JOB["prepared bank job input"]
    MIXED --> BANK_JOB
    TRACK --> BANK_JOB
    FIXED_JOB --> SERIAL["serial per-channel materialization complete<br/>before native submission"]
    TRACK_JOB --> SERIAL
    BANK_JOB --> SERIAL
    SERIAL --> ABI["sdt_pbr_run_jobs<br/>synchronous generic native ABI"]
    ABI --> FRAME["ordered microphone frame"]
    BANKS["resolved modal surfaces"] --> STATIC
    BANKS --> MOVING
    EVENTS["direct and compact sources"] --> STATIC
    EVENTS --> MOVING
    ANCHORS["phase-free source anchors"] --> MOVING
    ANCHORS --> STATIC
```

The [render native execution boundary](../render/README.md#native-execution-boundary) owns batching, fixed \(P=8\) scheduling, bounded channel dispatch, scratch fallback and all-or-nothing commit. This page owns geometry and per-channel serial preparation.

## Coordinate boundary

`build_listener_track` receives the observation's optional world-to-group frame. It transforms each world microphone position as a point and left-composes its orientation as `q_group = q_frame * q_world`; interpolation and subsonic validation then operate in group coordinates. Before channel dispatch, the render entry creates an observation view whose world event positions are group points. Compact-source and registered-anchor APIs remain group-space and are not transformed again. Group apertures and ports are already group-space. Omni direction leaves audio unchanged, but the orientation contract remains consistent. Absent or identity frames preserve the existing geometry arithmetic.

## Component radiation cache

Each `PreparedFrictionRender` owns one `ComponentRadiationCache` for its lifetime. Component identity comes from the original immutable `ElementSpec` when the assembled radiation source provides it; otherwise aperture object identity is the fallback. Together with the exact frequency array and exact local receiver coordinates, that identity selects a read-only full coordinate Rayleigh projection. Strong references keep identity and aperture objects alive while entries can still be used. The cache is neither global nor shared between renders, and it stores no forces, modal state, pressure or events. The [physics cache contract](README.md#component-radiation-caching) owns the identity and projection boundary.

| Listener and component geometry | Projection evaluation | Listener readout |
|---|---|---|
| Static listener, all components fixed | Compute each distinct component projection once and reuse it. | Reuse the fixed gain across the retained active-plus-RT60 output window. |
| Static listener, mixed fixed and moving components | Cache fixed components; evaluate moving components through retarded `gain_track`. | Per-sample assembly of cached and retarded component gains across the retained local window. |
| Moving microphone | Keep per-sample evaluation at the changing local receiver coordinates. | Local gain track covering the output tail and at most \(D_{\max}/c_0\) earlier retarded history, with absolute-time receiver callbacks. |

The static-listener fixed and mixed-component cases apply the retained-window gate on the Python side. Native stride `0` keeps its existing whole-buffer meaning; no native stride or global gain-layout change is introduced. A silent in-plane aperture returns correctly shaped zero static and track projections, preserving its coordinates in the assembled sum.

## Static listener evaluation

Static evaluation retargets each resolved surface once to the microphone's fixed true pose and prepares one complex gain per mode with internal stride `0`. The projection uses absolute propagation phase \(e^{-jkR}/R\), not the one-metre reference factor \(e^{-jk(R-1)}/R\). The generic native job produces one pressure channel from that fixed geometry. Radiation damping remains the far-field solid-angle quantity derived from the resolved surfaces.

## Stationary point arrivals

For detached point trials, `point_arrivals.py` resolves fixed assembly surfaces into delay and modal velocity weights for [verified replay](../render/physics.md#fixed-point-histories).

```mermaid
flowchart LR
    A[Assembly coordinates and fixed poses] --> N[Signed surface nodes]
    N --> D[Absolute travel times and spreading]
    M[Fixed group receiver] --> D
    D --> T[Retarded time within a held force interval]
    B[Modal frequency and decay] --> T
    T --> W[Combine velocity and acceleration weights by arrival sample]
    W --> R[Point replay]
```

Each node retains the real Rayleigh prefactor, modal frequency, shape, area and inverse distance. Travel time replaces propagation phase. At receiver sample n and travel time d in samples, the emission occurred in interval n − ceil(d), a fraction ceil(d) − d after its opening. Rest supplies zero prehistory. An integer delay reads opening velocity directly.

Under constant force the velocity obeys the homogeneous damped oscillator equation within each interval. Advance opening velocity and acceleration analytically over the fractional interval. The acceleration includes the current held force. At an integer crossing the previous interval's closing velocity equals the next opening velocity, even when acceleration jumps. This preserves the physical decay and phase of free motion without extrapolating sampled pressure.

This path supports real plate, circular and sampled surfaces with fixed poses, boundary, grouped, rigid and silent coordinates. Unsupported projections and nonzero unresolved fallback sources reject the microphone trial. Ordinary native listener evaluation retains its existing phase convention.

## Moving listener path

The generic native listener job accepts prepared per-sample complex gain tracks with internal stride equal to the sample count. For each audio sample, each resolved modal surface is retargeted to that sample's microphone pose with absolute propagation phase within the channel worker, producing a complex gain whose real and imaginary parts drive the velocity and acceleration/omega channels. A moving surface is evaluated at the candidate emission time, while the microphone is evaluated at the current receive time. Local render windows retain absolute sample time and route current receiver callbacks through the parent microphone context, so samples before the window still use true microphone history. The geometry prefix is bounded by the conservative \(D_{\max}/c_0\) source/receiver margin; unknown geometry falls back to the full clip. No one-metre pressure waveform is formed or converted on this path.

A body source requests only the frequency-aligned diagonal of each aperture projection, because each body mode uses the gain at its own modal frequency. The diagonal evaluator sums each mode directly over bounded node blocks and retains only the resulting frequency-by-sample output, rather than materializing every frequency/coordinate cross term. Prepared surface nodes, weights and mode values are read-only and belong to that body source's lifetime. Boundary and coordinate wrappers compose their diagonals, while grouped apertures scatter them into their declared coordinates. Mixed-coordinate frame transforms and posed apertures retain the complete projection and take its diagonal in the first implementation. Assembly sources keep their complete coordinate projection because assembled modes coherently mix component coordinates; prepared friction renders may reuse that full projection for fixed local receiver geometry without reducing it to a diagonal.

Direct and compact sources are calculated directly from source strength and source-to-microphone geometry, using the retarded distance \(R\) for the \(1/R\) amplitude and \(R/c_0\) for propagation delay. On legacy/statistical paths, the one-metre reference is a separate source-domain power-budget and regression quantity, not an intermediate listener signal. Automatic pairwise audio uses the object-level modal energy ledger instead.

Both resolved modal surfaces and compact sources solve the standard moving-receiver equation

\[
R=\lVert x_s(\tau)-x_r(t)\rVert,\qquad \tau=t-R/c_0
\]

through the shared physics-owned retarded-time helper. The helper exposes the distinction explicitly: source callbacks receive candidate emission times, while the receiver callback receives only the current output times. An optional `geometry_at(emission_times, receive_times)` evaluates local-frame distances without hiding source motion in the receiver sampler. For a posed component, \(G_i(\tau,t)=Q(\tau)^T[x_r(t)-p(\tau)]-x_i\); world source-node positions supply the speed bound and current-distance metadata. Source and receiver tracks use endpoint-clamped interpolation for both position and orientation: a negative emission time samples the initial source pose only, and a time after the final sample holds the final position and quaternion, while the receiver remains at its current absolute time; compact source strength outside the recorded interval is zero. The optional FP64 Warp pose primitive preserves this same endpoint-clamped CPU contract. A positive distance root is therefore valid even when \(R>c_0t\). Ordinary motion keeps the fixed-point arithmetic initialized with \(D_{\rm now}=\lVert x_s(t)-x_r(t)\rVert\); if it does not converge, the source-only trajectory-speed bracket \(D_{\rm now}/(1\pm V_s/c_0)\), \(V_s=\max\lVert x_s'\rVert\), and bisection fallback must still satisfy the residual tolerance. For a piecewise-held track, the speed bound uses the shortest constant-pose run rather than the audio sample interval, so control-rate zero-order-hold geometry is not mistaken for audio-rate motion; continuously varying tracks retain the per-sample bound. Only subsonic source motion is required; receiver speed does not enter this bracket or rejection condition. Invalid or non-converging geometry raises `RetardedTimeError` instead of silently returning an approximation. Static evaluation retains its direct-distance path. The helper preserves each caller's existing zero-distance policy.

The legacy/statistical spatial architecture carries listener audio alongside independent source-domain radiated-power and budget metadata. Activating microphones adds one no-listener reference render for that budget; each channel reports its own listener energy and geometry-corrected credit. The one-metre path remains available to legacy callers and regression, but it does not produce a coefficient or waveform from which microphone audio is derived.

Automatic pairwise microphones are pure readout. They receive no listener credit and do not cause a budget-only reference render or a shared pressure-budget check. The [modal-ledger render contract](../render/README.md#automatic-pairwise-modal-energy-ledger) owns the implemented energy accumulation; this page owns only direct listener evaluation.

### Aperture-free source limitation

An `AssemblyRadiationSource` or `PosedRadiationSource` fallback without a resolved aperture supports static or otherwise constant receiver geometry through its \(1/r\) amplitude only. The shared fixed-receiver validator applies to both wrappers. A zero-amplitude fallback remains legal for a moving receiver because it contributes no signal and requires no propagation delay; a nonzero fallback with a moving receiver rejects explicitly because its `gain_track` cannot supply the delay required by per-sample listener evaluation.

## Statistical sources and anchors

Phase-free statistical sources retain the existing power-versus-coherence scheduler. Each such source must declare a physical anchor so its listener projection has a defined origin. Independent random-event processes add expected power; tracks sharing an event retain coherence. A missing anchor is an error, not permission to place a statistical source at an arbitrary receiver.

## Scope

The task listener path models free-field propagation to omnidirectional microphones. It adds no room reverb, occlusion or absorption. It does not alter the online Log-Mel algorithm or give `RobotSourceSlot` a sounding path. The real desktop 562 Hz load-removal measurement remains pending by user decision. Listener behavior uses the generic native ABI and oneTBB dispatch. The [regression baseline](../regression.md#verification-layers) owns current verification; ordinary canaries use the **current pinned golden** selected by [tests/sensors/pbr_engine/golden.py](../../../../../tests/sensors/pbr_engine/golden.py).

## Moving point arrivals

`point_flight.py` evaluates the same signed surface weights and held-force velocity as stationary replay. Each completed emission interval supplies its own aperture geometry and motion. A rigid track replaces the outer compiled placement once. Translation interpolates linearly and orientation follows the shortest quaternion arc. The path rejects motion whose node speed bound reaches sound speed.

```mermaid
flowchart LR
    S[Retained source poses for one emission] --> B[Bounded surface batches]
    B --> L[Transform receivers once per surface at reception and endpoints]
    L --> F[FP64 CPU point solver]
    F -->|Converged| G[Retarded geometry]
    F -->|Unresolved| D[Bracketed dense solve]
    S -->|Sound travel over the emission interval| D
    D --> G
    R[Receiver at reception] --> G
    G -->|Emission in retained interval| V[Sum contributing modes in order]
    G -->|Zero modal history| Z[Validate distance and retain pending waves]
    H[Verified held force history] --> V
    G -->|Inverse distance| P[Signed pressure sum for this emission]
    V --> P
```

The emission interval includes its opening and excludes its close. Endpoint clamping only brackets the solver. Roots outside the interval contribute nothing. The changing travel time supplies the frequency shift, so pressure uses neither an additional phase nor a second delay.

Large underdamped surfaces use Warp on the CPU to solve candidate arrivals and sum modal velocity per node. Small surfaces and banks requiring the general damping law use the array solver. Each batch retains node order and tests the closing receiver position for pending waves before the next interval.

The CPU kernel shares local receiver positions across nodes for the initial distance and endpoint clamps. A constant pose keeps the same local receiver position throughout each root solve. An exactly zero modal history needs no oscillator evaluation. A zero surface weight can skip a mode when its velocity is bounded and finite. Geometry, residual and continuation checks still apply.

Near sonic speed, fixed-point iteration can exhaust its budget. The dense solver then brackets distance between zero and the current distance plus the distance sound travels during the full emission interval. This bounds every validated subsonic node's displacement even when reception begins after motion has ended. An invalid bracket or unresolved residual prevents publication of that interval.

## Detached room evaluation

The CPU room stream accepts signed compact source strength before travel and spreading. It replaces free-field readout for that source. The existing task renderer still uses free field.

```mermaid
flowchart LR
    E[Exterior loading and near scattering] -->|Outgoing compact approximation| S[Emission block]
    S --> D[One Green function per visible path]
    S --> W[Retarded panel quadrature]
    P[Current finite panels] --> W
    P --> B[Batched segment hits]
    B --> D
    B --> W
    W --> L[Low band]
    D --> H[Complementary geometric band]
    D --> R[Repeated image echoes]
    L --> Q[Delayed directional pressures]
    H --> Q
    R --> Q
    Q --> M[Reception at current orientation]
```

The [exterior solver](radiation.md#coupled-exterior-load) alone owns nearby feedback, including its rigid images. Declare those surface identities separately to exclude duplicate room surfaces. Supply an independently resolved outgoing monopole equivalent in Pa m. Receiver transfers already contain flight and direct sound and cannot serve as that strength. The room does no load fitting or feedback.

The low band uses the time-domain [Rayleigh–Sommerfeld integral](https://qiweb.tudelft.nl/aoi/scalardiffractiontheory/scalardiffractiontheory/) with prescribed incident pressure on each rectangular patch. The normal derivative gives a delayed pressure term plus a backward time difference. Subtract intercepted waves from the incident field across a screen and add reflected waves on the source side. This single-scattering approximation resolves finite-edge diffraction and interference. Refine the panel spacing until results converge, particularly near a boundary. Multiple screens in series, grazing incidence and near-surface sources require a fuller boundary solve.

The high band uses the [image method](https://doi.org/10.1121/1.382599) with finite specular footprints and opaque visibility. Higher orders use delayed images across both bands. Reverberation ends at the selected reflection order. Each bounce scales pressure by the supplied real coefficient. Repeated paths decay through reflection, spreading and optional frequency-dependent air loss. Air uses a causal smoothing kernel fitted to supplied Nyquist loss per metre. This simplified spectrum needs calibration for the intended atmosphere.

The complementary filters sum to a pure delay, reported separately from acoustic flight. Each emission block freezes source and obstacle geometry. Already scheduled waves retain their original geometry. The receiver position stays fixed and its [polar response](../core/microphone.md#directional-reception) follows orientation at reception. Split blocks at changes and feed silence to drain pending waves. This model omits in-flight scene interaction, diffuse scattering and continuous Doppler. Axis-aligned disjoint panels, bounded quadrature and finite path enumeration constrain this CPU reference. A batch backend must return the same nearest panel index for open segments, using scene order for ties and a miss for parallel rays.

### Replaceable room solvers

```mermaid
flowchart LR
    B[Sources and receivers with emission scene] --> C{Solver}
    C --> R[Reference paths with selectable visibility]
    C --> D[Whole batch with private device state]
    D & R --> P[One group per ordered source and receiver pair]
    P --> V[Validate while reading paths]
    V --> F[Air absorption and flight]
    F --> M[Directional reception]
    V -->|Invalid| X[Discard block and retain prior stream state]
```

A visibility replacement implements the open-segment convention above. A whole-batch replacement owns traversal and reduction, including any device acceleration structures and cache invalidation when emission geometry changes. Only final path groups cross that boundary. A stream requests a single pair through the same interface. Consume each group completely before committing a block.

Each arrival supplies travelled metres, a world unit direction from the receiver toward the last interaction or source, and a signed pressure kernel per metre including spreading, surface response and crossover latency. Empty space contributes exactly one direct arrival. In shadow the low-frequency incident term remains for cancellation by signed diffraction contributions. The stream alone adds air loss and travel delay rounded up to a sample, then applies the microphone response at reception.

### On-demand room observation

A fresh room stream can supply an independent observation timeline. Use continuous processing for downstream filters or feedback that must advance on every sample. For intermittent readout, advance the timeline for every emission block, including silence, and request a half-open sample interval only when an observer is due.

```mermaid
flowchart LR
    A[Advance] --> H[Bounded emission scenes and reception poses]
    O[Observer requests retained interval] --> C{Already rendered?}
    C -->|Yes| P[Cached pressure]
    C -->|No| T[Trial continuous stream through requested block]
    H --> T
    T -->|Success| P
    T -->|Success| S[Pending waves and directional filter tail]
    S -->|Next trial| T
    T -->|Failure| X[Keep previous state and history]
    P --> W[Copy requested interval]
```

The readable window trails the latest emission. Keep earlier unrendered blocks for the maximum accepted two-second flight plus the combined tails of path, air and microphone filters. Discard a whole prefix only when its last possible contribution precedes the window. Restart from rest after such a gap. Within a block, preserve the original sample partition and reception orientation. Reject expired or future intervals.

The observation timeline assumes fixed calibration and a deterministic solver with a declared upper bound on path kernel length. The default covers the reference crossover and its backward difference. A longer replacement must set its bound before recording. Geometry traversal and validation of returned paths occur at read time. A failed trial publishes no partial pressure or pending waves. Solver-internal side effects remain the solver's responsibility.

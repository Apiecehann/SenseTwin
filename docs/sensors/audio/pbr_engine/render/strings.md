# String sessions

## Candidate sample policy

Only the replacement candidate follows this policy. The sections below describe the baseline, including its Python fallback and legacy replay. Hold the integration choice fixed by committed state, absolute sample time and available input. Both paths cover one audio interval.

```mermaid
flowchart TD
    S[Save sample start] --> A{Already in contact?}
    A -->|Yes| C[Two force-gradient substeps]
    A -->|No| F[One symmetric impulse step]
    F & C --> L{Large tension perturbation?}
    L -->|Yes| M[Planned full solve with refined mechanics] --> V{Valid?}
    V -->|Yes| T[Check valid trajectory]
    V -->|No| X[Abort whole call]
    L -->|No| Q{Port trial outcome}
    Q -->|Elimination failed| H[Restore sample and solve fully once]
    H -->|Converged| T[Check valid trajectory]
    Q -->|Converged| T
    H -->|Failed| X[Abort whole call]
    Q -->|Invalid physics or input| X
    T -->|Strategy B first entry on free trial| R[Discard trial and restore sample]
    R --> C
    T -->|Accepted| P[Stage receiver and accounts once]
```

Select A or B explicitly at sample zero for comparative trials. The opt-in response helper uses B when the argument is omitted. This leaves ordinary sessions unchanged pending [qualification](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates).

Before port elimination, estimate relative tension change from the larger of nut displacement per span and peak geometric strain from transverse slopes, scaled by axial rigidity over tension. Above 0.0001 on any string, plan a full solve with mechanical subdivisions based on the fastest mode. This scale corresponds to about 0.087 cent under square-root pitch scaling. It controls integration accuracy independently of the task score. Count these solves separately from convergence recovery.

Strategy A keeps the ordinary first-entry step. Strategy B tests the valid free trajectory even after a full retry. Detect and report traversals with both endpoints outside contact. Engaged samples including release start with two substeps. Tension refinement applies within either strategy. Use the same time integration for full recomputation. An exhausted iteration never qualifies as convergence. External block size, timing and audit outcomes have no role in selecting a step.

After qualification the selected algorithm is the only production solver. The result archive identifies the drive, model, algorithm, numerical policy, precision, backend and receivers. Verify these on replay. Explicit model substitution for a new render requires renewed binding checks. Reject incomplete results, inner v1 through v3 and old checkpoints without importing or modifying them. Check outer recording compatibility independently of the native ABI and inner format.

The archive preserves transverse strain rate loss, pick flexure law and normal dissipation alongside the mechanical model. Missing legacy contributions default to zero additional resistance and linear flexure.

## Work during tuning

The [energy audit](intervals.md#independent-energy-audit) uses the force on the string times the unloaded tip displacement and the axial actuator effort times nut travel. Either motion can return energy. The mesh evolves tension from strain with fixed material properties and preload. Nut motion already accounts for this change, so adding a stiffness correction would charge tuning twice. A change of settled preload requires a new model.

```mermaid
flowchart LR
    Tip[Tip work] --> Joint[Pick, strings and bridge]
    Nut[Nut work] --> Joint
    Joint <--> Air[Cavities and exterior storage]
    Joint --> Heat[Structural and contact heat]
    Air --> Out[Outgoing radiation]
    Tip & Nut & Joint & Air & Heat & Out -.-> Report[Read-only block balance]
```

Storage is relative to the settled mechanical preload. It can decrease below that reference when unwinding. The opening balance includes initial cavity motion and all carried state. Internal transfers, including sympathetic vibration of unpicked strings, cancel within the combined system. Each block reports the increase in cumulative radiation once across all listeners. A quiet retune can do work without a pluck or any audible output.

## String and bridge sessions

`string_session.py` advances the [string and bridge model](../physics/assembly_graph.md#time-domain-string-and-bridge-model) and observes its [exterior load](../physics/radiation.md#coupled-exterior-load) through the fixed receiver filters in `exterior_field.py`.

```mermaid
flowchart LR
  Live[Live positions] --> Trial[Private block trial]
  Initial[Initial physical inputs] --> Capture[Episode recorder]
  Trial -->|Accepted endpoints only| Capture
  Capture -->|Complete episode| Archive[Numeric NPZ and detached SHA-256]
  Archive --> Verify[Verify integrity and interval coverage]
  Verify -->|Rebuild from sample zero| Record
  Record[Recorded positions] --> Trial
  Checkpoint[Detached checkpoint] --> Trial
  Trial --> Backend{Supported model and native job available?}
  Backend -->|Yes| Job[One transactional job per trajectory]
  Backend -->|No| Ref[Python reference]
  Job --> Bridge[Bridge and pick]
  Ref --> Bridge
  Bridge <--> Cavity[Optional cavity loads]
  Bridge <--> Load[Exterior reaction]
  Data[Fixed exterior calibration] --> Load
  Data --> Field[Delayed receiver filters]
  Bridge -->|Same outward speeds| Field
  Field --> Publish[Commit complete block]
  Bridge -->|Interval work and storage| Publish
  Publish --> Checkpoint
  Publish --> Output[Sample indexed listener pressure and diagnostics]
```

Supply absolute nut and unloaded pick positions at the end of each consecutive 48 kHz interval, including sustained motion after release. The starting sample counts completed intervals. Replay branches from a detached in-memory checkpoint and follows the same operations as live blocks. The checkpoint preserves mechanical coordinates, acoustic states, cumulative radiation, pending arrivals and the clock. A rejected block leaves the previous state intact. Continue with held positions for the desired decay and flight tail.

Use a dry body and traceable separated losses. Match outward velocity rows, impedance and pressure columns in physical port order. Supply the shortest air path for each receiver and port in the same fixed geometry. The transfer already includes propagation phase. A real finite impulse response with zero static gain starts at the first whole sample on or after flight. Fit the remaining phase and amplitude against the supplied samples. Reject excessive complex residual at any calibration frequency. Accuracy is assessed only on that grid. Validate the bandwidth and sampling against the intended motion and geometry. Broadband transients outside the fit band remain uncalibrated.

Each pressure column is one receiver in pascals. The field is a readout of energy already debited at the load. Applying another direct flight path or charging a second radiation loss would double count the exterior. The session operates on supplied SI trajectories independently of task extraction and archive persistence.

## Connected solve and precision trials

All attached strings exchange work through one body in the same trial step. A trajectory advances in sample order. The [precision and integration trials](string_trials.md) use a separate test library. Production retains the strict FP64 discrete-gradient midpoint solve.

## Coupled block execution

The native path in `native_string.py` handles one or more strings, one standard pick, one cavity and one exterior port feeding a single receiver. It condenses the cavity coupling into body coordinates and factors the constant midpoint system once per block. The native solver advances all coupled coordinates in double precision in time order. The batch scheduler can run independent trajectories concurrently. Receiver filtering uses the accepted outward speeds and preserves pending arrivals across blocks.

For new sessions, choose a fixed decimal scale for each mechanical coordinate from the square root of its midpoint diagonal, rounded to the nearest power of ten in log space. This diagonal represents the local relation between generalized velocity and effort. The resulting diagonal matrix $D$ puts the diagonal of $D^{-1} A D^{-1}$ between 0.1 and 10. For the empirical A05 nylon model at 48 kHz the four mass-normalized body coordinates use $10^2$ and the 36 interior string coordinates use $10^0$.

```mermaid
flowchart LR
    SI[Midpoint matrix in SI] --> Choice{Native factorization}
    Choice -->|New sessions, v2 and v3| Scale[Divide rows and columns by D]
    Scale --> Factor[Cholesky factor]
    Factor --> Fold[Multiply factor rows by D]
    Choice -->|v1 replay| Original[Original Cholesky factor]
    Fold & Original --> Solve[Triangular solves in SI]
```

If the scaled matrix factors as $L L^T$, the native job receives $D L$, a factor of the original matrix. Only factorization uses scaled coordinates. The Python reference retains its direct solve. Both paths keep displacement relative to the settled configuration, signed work from consecutive endpoints, and energy sums in FP64. Decimal scaling can improve conditioning but cannot add significant bits to normal FP32 values or recover small increments lost before subtraction. In particular, subtract shaft angles in FP64 before rounding any local travel for a precision experiment.

The session checks the configured native library for string support before submitting a trajectory. An explicit library selection must load successfully. A missing default library, an unavailable [job kind](../README.md#native-execution-architecture), rejected batch preflight or a different topology selects the Python reference. A failed native solve aborts the block. The reference also handles models beyond the fixed workspace of 96 dynamic mechanical coordinates, 256 cavity modes, 512 exterior poles or one second of propagation delay. A failed solve publishes no partial state. Both paths retain the same time step, iteration limit and convergence threshold. Matrix factorization and reduction order can change floating-point rounding between backends. Keep the same backend for exact replay.

## Episode evidence

The string evidence version is independent of the microphone format and the empirical provider revision. Recorders with a named graph write v3. Recorders supplied only compiled strings write v2. Replay uses the archived instrument even if the scene has changed.

| Evidence | Single string when native support is available | Multiple strings |
| --- | --- | --- |
| v1 compiled | Original factorization | Python reference |
| v2 compiled | Scaled factorization | Python reference during capture and replay |
| v3 named graph | Scaled factorization | Scaled native solve when supported, otherwise Python |

For v3, preserve string declaration order, named pick, bridge traces, saddle frames, solver identity and precision. Capture checks the resolved graph against the supplied model. Restore rejects unknown solver or precision labels and recompiles the archived connections. Older readers need an upgrade for v3. Live sessions without a recorder can use the native multi-string path directly.

```mermaid
flowchart LR
    Shaft[Optional shaft calibration and angle history] --> Wind[Wind the picked string]
    Model[Settled string properties] --> Wind
    Wind --> Interpolate[Interpolate between shaft observations]
    Interpolate --> Compare[Require identical take-up]
    Archive[Recorded nut endpoints] --> Compare
    Compare --> Replay[Replay at any block size]
```

For a shaft-driven session the archive includes the calibration reference, tension sensitivity, settled angle and each subsequent angle at the fixed drive cadence. Restore uses the picked string's axial compliance to reproduce every nut endpoint, including zero motion of passive strings. Generic sessions can still supply endpoint trajectories directly. A caller requiring shaft provenance must supply the expected calibration on restore.

`string_archive.py` wraps the session to capture raw endpoints and the initial model. Sample zero means mechanical rest at the supplied preload, the initial unloaded tip, supplied cavity coordinates and an empty exterior field. Evidence retains the string properties, pick, dry body, signed coupling, cavity modes, exterior calibration, loss references and path lengths in their original order. Replaying a prefix reconstructs pending arrivals and stored energy at a later boundary.

Keep the digest and expected interval count with the enclosing episode. Restore checks both before replay and rejects incomplete, unsupported or ambiguous records. The digest detects changes only when the caller retains a trusted copy. The archive stores inputs at solver precision and does not depend on saved output pressure or the original block boundaries.

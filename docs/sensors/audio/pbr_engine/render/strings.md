# String sessions

## Continuous string target

Let $z$ contain axial and two transverse displacement and velocity fields in material coordinates. After lifting nonhomogeneous boundary conditions, freeze a reference operator $A_0$ over the trial interval. Include pretension, axial elasticity, bending and linear losses.

$$
S_0(s)=e^{sA_0},\qquad
z(t+h)=S_0(h)z(t)+\int_0^h S_0(h-s)
[R_0(z(t+s))+Bf(t+s)]\,ds.
$$

Subtract the internal evolution already in $A_0$ from the full law to obtain $R_0$. Retain local stretch and tension variation after release. The term $Bf$ carries port and boundary drives. Solve their histories jointly with distributed internal corrections. Pair imposed motion with unknown reactions and include bending moments and shear consistent with endpoint conditions.

```mermaid
flowchart LR
    P[Distributed pick] <-->|Traction and motion| S[Continuous string]
    N[Nut] <-->|Axial work| S
    B[Shared bridge] <-->|Endpoint loads and motion| S
    S -->|Strain and displacement| R[Distributed residual]
    R -->|Internal and boundary corrections| S
    S --> V[Interval acceptance]
```

For the simply supported uniform lossless transverse limit, $k_n=n\pi/L$ and $\mu\omega_n^2=T_0 k_n^2+EI k_n^4$ with mass per length $\mu$, tension $T_0$ and flexural rigidity $EI$. Check the ideal wave limit at zero bending. Infinite-order propagation still requires [independent quadrature and reference trials](string_trials.md#continuous-operator-comparison). The discrete candidate below remains comparison evidence.

## Conservative graph candidate

Use one preloaded body and a single bridge state shared by all saddles. In mass-normalized coordinates split the smooth conservative Hamiltonian into linear oscillators and a shared residual potential $W$. For each oscillator the exact action follows by integrating $\frac12\,d(q\dot q)/dt$ along its free trajectory from $q$ to $Q$.

$$
S_0(q,Q;h)=\frac{\omega[(q^2+Q^2)\cos(\omega h)-2qQ]}{2\sin(\omega h)}.
$$

Use $(Q-q)^2/(2h)$ for a zero mode and direct phase-space rotation at singular endpoint times. Summing actions and subtracting $h[W(q)+W(Q)]/2$ gives a discrete action $L_d$. The endpoint momenta $p=-D_1 L_d$ and $P=D_2 L_d$ give half impulses of $F=-\nabla W$ around exact rotation.

For the symmetric Simpson weights, an initial $hF/6$ impulse followed by half rotation moves the midpoint by $h^2F/12$ relative to free motion to leading order. The exact shift is $h^2F/8$, leaving $h^2F/24$. Linearizing the force at this midpoint gives the following candidate for constant positive mass matrix $M$ in physical coordinates.

$$
F_*=F+\frac{h^2}{24}J_F M^{-1}F,\qquad
W_*=W-\frac{h^2}{48}F^\top M^{-1}F.
$$

Since $J_F$ is symmetric, $F_*=-\nabla W_*$. Differentiate the combined potential so the shared bridge retains all cross terms. Each kick $K_a[G]$ adds $aG$ to momentum at the current configuration. With exact linear evolution $R$, apply in order

$$
K_{h/6}[F]\ \to R_{h/2}\ \to K_{2h/3}[F_*]\ \to R_{h/2}\ \to K_{h/6}[F].
$$

Test fourth-order convergence and symplectic structure only on smooth conservative segments. Coarse steps can still destabilize coupled modes. Compare with a refined joint implicit solution, including motion of a second undriven string. Account separately for tuning, damping, changing constraints and pick transitions. Graph replay requires new evidence.

## Production sample policy

Strategy A selects the FP64 integration from committed contact at the start of each sample. Each branch covers one audio interval. First entry retains the free step even if contact begins inside that interval. Release from contact uses two substeps. Use the same force-gradient correction for free steps and contact substeps. A moving bridge still couples the strings after the blade separates, including when the geometric strain is too small to trigger further subdivision.

```mermaid
flowchart TD
    S[Save sample start] --> A{Already in contact?}
    A -->|Yes| C[Two force-gradient substeps]
    A -->|No| F[One force-gradient step]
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
    T -->|Invalid| X
    T -->|Accepted| P[Stage receiver and accounts once]
```

The [comparison](string_trials.md#paired-results) reserves first-entry retries and forced full propagation for independent tests. Neither is a production setting.

Before port elimination, estimate relative tension change from the larger of nut displacement per span and peak geometric strain from transverse slopes, scaled by axial rigidity over tension. Above 0.0001 on any string, plan a full solve with mechanical subdivisions based on the fastest mode. This scale corresponds to about 0.087 cent under square-root pitch scaling. It controls integration accuracy independently of the task score. Count these solves separately from convergence recovery.

Tension refinement preserves the opening contact decision. Recovery restores the sample and uses the same integration rule. Exhausting the iteration budget fails the solve. External block size, elapsed time and audit results never select a step.

For a cavity represented by a single static compliance, include its spring in the combined force gradient. With opening pressure coordinate $p_0$ and coupling row $c$, its potential is $[p_0+c(q-q_0)]^2/2$. Evaluate this pressure at mechanical stages to avoid the resonance phase error of a constant interval reaction. The endpoint port still records the same displacement and stored energy. Retain the implicit port for rotating modes and stiff cavities outside the mechanical step bound.

The v4 drive archive binds the model, receivers, solver identity, CPU backend, FP64 precision, drive endpoints and strategy A. Keep the native library digest with the experiment to identify the build used for replay. Reject incomplete results, inner v1 through v3 and old checkpoints without importing or modifying them. Check outer recording compatibility independently of the native ABI and inner format.

The archive preserves transverse strain rate loss, pick flexure law and normal dissipation alongside the mechanical model.

## Work during tuning

Hold each opening axial force in the exact harmonic flow and apply only its variation in residual kicks. This avoids exciting high modes when a loaded string switches mechanical subdivisions. Recompute the split at every sample from its opening state.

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

The native session advances the [string and bridge model](../physics/assembly_graph.md#time-domain-string-and-bridge-model) and observes its [exterior load](../physics/radiation.md#coupled-exterior-load) through the fixed receiver filters in `exterior_field.py`.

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
  Backend -->|No| Fail[Reject entire call]
  Job --> Bridge[Bridge and pick]
  Bridge <--> Cavity[Optional cavity]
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

The string solver supports one exterior port, one or more fixed receivers and at most one cavity. Each receiver delay must fit within one second at 48 kHz. Use a dry body and traceable separated losses. Match outward velocity rows, impedance and pressure columns in physical port order. Supply the shortest air path for each receiver and port in the same fixed geometry. The transfer already includes propagation phase. A real finite impulse response with zero static gain starts at the first whole sample on or after flight. Fit the remaining phase and amplitude against the supplied samples. Reject excessive complex residual at any calibration frequency. Accuracy is assessed only on that grid. Validate the bandwidth and sampling against the intended motion and geometry. Broadband transients outside the fit band remain uncalibrated.

Each pressure column is one receiver in pascals. The field is a readout of energy already debited at the load. Applying another direct flight path or charging a second radiation loss would double count the exterior. The session operates on supplied SI trajectories independently of task extraction and archive persistence.

## Coupled block execution

A single C++ job advances each connected trajectory in sample order through the [native batch boundary](../README.md#native-execution-architecture). All strings exchange work through the same body. Independent trajectories may run concurrently. Preserve receiver history and pending arrivals across calls. Unsupported topology, incompatible libraries or insufficient workspace reject the call without changing live state.

### Exact rest and exterior evaluation

The native response solver may omit a strategy A solve only when it can prove that the dynamics stay exactly at rest throughout the interval. Use the opening state and current endpoint alone. A small amplitude or two separated pick endpoints cannot establish rest. The pick can cross the string between endpoints.

```mermaid
flowchart TD
    V[Validate interval] --> R{Mechanics, cavity and exterior poles exactly at rest?}
    R -->|Yes| D{No effective drive on any string and entire pick sweep clear?}
    R -->|No or uncertain| A[Run strategy A]
    D -->|No or uncertain| A
    D -->|Proven| I[Retain invariant dynamics]
    I & A --> S[Record drive and pick endpoints, output row, audit and diagnostics]
    S --> P[Advance receiver delays and sample clock]
```

Earlier pressure can still arrive during rest. Preserve validation and failure behavior, the native ABI and state layout. Within a build, replay across block sizes and checkpoint restores must reproduce output, accounts, diagnostic decisions and state bit for bit. Elapsed time is excluded.

The shared air model may precompute invariant factors and vectorize independent exterior pole updates under strict FP64 arithmetic. Sum reaction and radiated power in fixed groups and a fixed merge order, processing leftover poles individually. Changes in rounding must stay within the [AUD05 replacement gates](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates). The [paired results](string_trials.md#paired-results) apply only to the measured build.

## Episode evidence

Keep the v4 string format independent of the enclosing microphone format, empirical provider revision and native ABI. Preserve string order, pick identity, bridge maps, physical losses and receiver calibration. Verify the archived model and drive before preparing the first job. Rebuild from sample zero for replay. Old inner formats require their original checkout for historical analysis.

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

The recorder wraps the session to capture raw endpoints and the initial model. Sample zero means mechanical rest at the supplied preload, the initial unloaded tip, supplied cavity coordinates and an empty exterior field. Evidence retains the string properties, pick, dry body, signed coupling, cavity modes, exterior calibration, loss references and path lengths in their original order. Replaying a prefix reconstructs pending arrivals and stored energy at a later boundary.

Keep the digest and expected interval count with the enclosing episode. Restore checks both before replay and rejects incomplete, unsupported or ambiguous records. The digest detects changes only when the caller retains a trusted copy. The archive stores inputs at solver precision and does not depend on saved output pressure or the original block boundaries.

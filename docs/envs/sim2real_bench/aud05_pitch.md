# A05 empirical pitch

## Continuous calibration

For the approved [continuous instrument](aud05.md#continuous-instrument), recompute equilibrium and the pitch map below with distributed strain and the coupled bridge, body and cavity. Keep the same material coordinates, geometry, preload, footprint and empirical parameters across numerical refinements. Resolve the equilibrium at each resolution without fitting the measured pitch again. Record parameter sources and report specimen calibration separately from numerical error.

```mermaid
flowchart LR
    P[Fixed physical parameters] --> E[Coupled equilibrium]
    E --> F[Pitch versus shaft travel]
    F --> C[Inverse for control]
    F --> S[Forward prediction for scoring]
    E --> R[Rendered pitch check]
```

### Nominal continuous dispersion

For the installed speaking length the continuous candidate uses the simply supported fundamental wave number $k=\pi/L$ with $T=\mu(2\pi f/k)^2-EI k^2$. The installed reference includes the measured opening angle. Sum its preload with the take-up increment from shaft rotation. The nominal inverse is exact for the pinned linearized string. The coupled solve returns a moving saddle and retains nonuniform strain. Qualification of the emitted pitch requires the final decay check below. Never re-fit the pinned estimate on a finer grid. The [failed structural check](aud05_validation.md#short-installed-wet-trial) leaves the existing calibration, controller and scoring unchanged.

## Shared tuning law

The [graph design](aud05.md#geometry-and-task-binding) requires a single empirical string and equilibrium model. In SI units let the nut-to-saddle length be $L$, cross section $S$, material density $\rho$ and linear density $\mu=\rho S$ (kg/m). For target $f_*$ in Hz and signed opening error $c_0$ in cents, use

$$
f_0=f_*2^{c_0/1200},\qquad c(f)=1200\log_2(f/f_*).
$$

Measure shaft travel $\theta=q-q_{settled}$ in radians, positive for tightening. With constant post radius $r$ (m), gear reduction $g=14$ and no slip, take-up is $\ell=r\theta/g$. For uniform small axial strain over compliant length $L_e$, Young's modulus $E$ (Pa) gives the following initial estimate of tension (N) and inverse correction from current pitch $f$ to desired pitch $f_d$.

$$
k_\theta=\frac{ESr}{L_e g},\qquad
T(\theta)\simeq 4\mu L^2 f_0^2+k_\theta\theta,\qquad
\Delta\theta\simeq\frac{4\mu L^2(f_d^2-f^2)}{k_\theta}.
$$

These estimates assume a taut flexible string with fixed ends and $f=\sqrt{T/\mu}/(2L)$. For the coupled model solve the opening equilibrium for $f_0$ and use one calibrated forward map $F(\theta)$ and its inverse on the monotone tuning range. Verify $F(0)=f_0$ and round trips in both directions. Include bending, geometric elongation, bridge compliance and spatial discretization when checking the response. Reject unattainable targets or ambiguous inverses. Do not change density or shaft sensitivity separately in synthesis.

Let $F_\ell$ be the applied force into the string along positive take-up. The corresponding shaft torque (N·m) is $\tau=F_\ell\,d\ell/d\theta$. Compute signed input work $W=\int\tau\,d\theta=\int F_\ell\,d\ell$ (J) using the same boundary increments and work-conjugate loads on both sides. The reaction has the opposite sign. This prescribed work excludes motor and grip losses.

## Final pitch gate

This controlled check applies only to the A05 instrument model. For each target 388, 424, 440 and 460 Hz, tune from each of −23, −15, +15 and +23 cents. Use raw microphone pressure from 30 to 230 ms after the last actual pick separation plus propagation delay. Require steady shaft position, undisturbed free decay and a clear fundamental. Report the cause of any missing or ambiguous estimate and withhold a pass. Require $|c(f_{mic})|<1$ cent only for this final window. Intermediate strokes are diagnostic.

For robot task scoring, require predicted pitch errors below one cent at the last scored pluck and after letting go. Keep the task checks for at least three strokes, absolute first-to-last shaft travel above 0.15 rad, retraction and framing. A scored geometric crossing need not coincide with acoustic release.

Run `python -m pytest -s tests/envs/test_a05_calibration.py -k encoder_and_final_decay`. At `87dc244f` all 16 prescribed corrections passed with the shaft stationary during the pluck and decay. The worst microphone error was +0.269 cent. The [robot episodes](aud05_validation.md#seed-42-graph-results) have measurable shaft motion during decay.

## Installed string calibration

Use nylon of radius 0.33 mm, density 1140 kg/m³ and modulus 2.6 GPa. The post radius to the string centre is 3.33 mm including one string radius. Approximate the compliant length by the tapered speaking segment. A circular cross section gives bending rigidity $EI=ESR^2/4$ for string radius $R$.

```mermaid
flowchart LR
    Opening[Target and opening error] --> Map[Discrete dispersion]
    Shaft[Encoder travel] --> Map
    Map --> Score[Task pitch and inverse correction]
    Map --> Preload[Opening tension]
    Map --> Probe[Independent reference plucks]
    Graph[Loaded instrument] --> Probe
    Probe -->|Mean inferred tension| Preload
    Preload --> Solver[Coupled instrument]
    Shaft --> Solver
    Solver --> Mic[Independent decay estimate]
```

For $N$ equal spans use $k=2N\sin(\pi/(2N))/L$ and $P(f)=\mu(2\pi f/k)^2-EIk^2$. The shaft map is $F(\theta)=P^{-1}(P(f_0)+k_\theta\theta)$. Use its positive branch for taut strings. Evaluate the settled encoder relative to the commanded opening before starting the acoustic drive. The controller and score can use this map without a receiver or native library.

For acoustic initialization, start each reference pluck from the same settled graph at $P(f_0)$. Sweep the same 4.8 mm path in 20, 25 and 30 ms. Variation in contact duration changes how strongly the pluck excites each transverse polarization. To reduce sensitivity to any one release, measure each receiver peak $f_p$ over the free decay window above and average the inferred tensions $P(f_p)$. Subtract that mean from $2P(f_0)$ and rebuild equilibrium at the resulting preload. This single inverse correction includes bending, geometric elongation and bridge motion. It consumes no episode trajectory. Only the prescribed shaft increments drive tuning after initialization. The encoder prediction neglects changes in this correction during the stroke. Test that approximation separately against receiver decay. All materials are estimates.

The [16-case test](../../../tests/envs/test_a05_calibration.py) prescribes the inverse shaft travel and uses the archived final blade gesture. It checks the encoder and rendered pitch separately. The [22-second diagnostic](../../../tests/envs/benchmark_graph_a05.py) applies the archived angles, tip coordinates and preload to the current instrument. It checks the original fixture and the new take-up independently, then compares two solves of the current instrument. Neither test establishes robot success or replay equivalence across models.

## Listening check

Run `python -m tests.envs.pitch_a05 listening.wav 2.59 4.02` with the actual receiver release times in seconds. Use the last exit from each contact plus propagation delay. The estimate refines the strongest Hann-windowed spectral peak between 370 and 480 Hz over 30–230 ms after each release. The window must contain free decay at a steady shaft position. Reject a peak below 1% of the full spectrum maximum or a competing local peak at least 90% as high in the search band. Unresolved close modes, body resonances or overlapping strokes can still bias the result. Report cents relative to A440 separately from nominal score.

## Prescribed semitone comparison

Run `python -m tests.envs.a05_interval` from the repository root with the [seed 42 motion fixture](../../../tests/envs/fixtures/seed42.npz). The `outputs/pbr_acoustic_preview/empirical/a05_interval` directory receives a full receiver WAV, a short comparison (original first) and metrics. This acoustic experiment makes no claim about robot reach, grip, speed or tuning success.

```mermaid
flowchart LR
    Archive[Seed 42] -->|Pick motion and acoustic model| Solve[Coupled solve from rest]
    Archive -->|Relative shaft timing| Turns[Prescribed tightening]
    Target[Target and opening interval] --> Turns
    Target -->|Compensated opening preload| Solve
    Turns -->|Original gearing| Solve
    Solve -->|Receiver pressure| Compare[Matched gain comparison]
    Archive -->|Original pressure| Compare
```

Opening one semitone flat keeps the full excursion within the diagnostic range. A sharp opening of the same size would exceed 460 Hz. Scaling and reversing the relative shaft excursion between the first and last plucks preserves the timing of all three turns. This assumes an actuator capable of the larger travel. Only the short comparison edits the gaps between plucks.

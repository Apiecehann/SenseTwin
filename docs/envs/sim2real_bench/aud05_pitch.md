# A05 empirical pitch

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

For each target 388, 424, 440 and 460 Hz, tune from each of −23, −15, +15 and +23 cents. Use raw microphone pressure from 30 to 230 ms after the last actual pick separation plus propagation delay. Require steady shaft position, undisturbed free decay and a clear fundamental. Report the cause of any missing or ambiguous estimate and withhold a pass. Require $|c(f_{mic})|<1$ cent only for this final window. Intermediate strokes are diagnostic.

Independently require predicted pitch errors below one cent at the last scored pluck and after letting go. Keep the task checks for at least three strokes, absolute first-to-last shaft travel above 0.15 rad, retraction and framing. A scored geometric crossing need not coincide with acoustic release.

## Pre-migration calibration

The [empirical preview](aud05.md#empirical-preview) uses native calibration to estimate opening prestress once per episode. [Seed 42 calibration](../../../tests/envs/test_a05_calibration.py) checks the opening model independently of the [mechanical refinement criterion](../../sensors/audio/pbr_engine/render/strings.md#production-sample-policy). The task evaluates shaft motion independently.

```mermaid
flowchart LR
    Opening[Settled nominal pitch] --> Inverse[Discrete string dispersion]
    Loads[Top, cavity and radiation] --> Compliance[Bridge compliance]
    Inverse --> Preload[Opening preload]
    Compliance --> Preload
    Preload --> Model[Progressive pick and coupled string]
    Motion[Blade and relative shaft motion] --> Model
    Model --> Pressure[Receiver WAV] --> Estimate[Free decay pitch]
    Motion --> Score[Nominal motion score]
```

For new instruments, harmonic propagation preserves the linear modal frequencies. The fixed-end calculation therefore uses the target angular frequency directly and accounts for spatial discretization and bending. The seed 42 replay fixture supplies its frozen opening preload directly. A compliant bridge changes effective speaking length by approximately tension times transverse compliance. The dominant bridge polarization contributes most to receiver pressure. Its in-phase compliance adjusts prestress to first order. The approximation uses continuous cavity modes and neglects string loading of the top during this estimate. The subsequent time-domain solve includes the full coupling.

The original shaft sensitivity applies throughout the episode. Changes in compliance during tuning, simultaneous polarizations and ongoing shaft motion can leave a residual pitch error. This estimate targets the benchmark's 388–460 Hz range. It supplies no calibration for a physical instrument. Archived runs retain their own model and preload.

## Listening check

Run `python -m tests.envs.pitch_a05 listening.wav 2.59 4.02` with the actual receiver release times in seconds. Use the last exit from each contact plus propagation delay. The estimate refines the strongest Hann-windowed spectral peak between 370 and 480 Hz over 30–230 ms after each release. The window must contain free decay at a steady shaft position. A weak signal, body resonance or overlapping stroke can bias the result. Report cents relative to A440 separately from nominal score.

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

Opening one semitone flat keeps the full excursion within the preload estimate's range. A sharp opening of the same size would exceed 460 Hz. Scaling and reversing the relative shaft excursion between the first and last plucks preserves the timing of all three turns. This assumes an actuator capable of the larger travel. Only the short comparison edits the gaps between plucks.

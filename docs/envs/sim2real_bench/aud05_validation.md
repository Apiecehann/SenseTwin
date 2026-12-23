# A05 integrated validation

## Continuous reference

Apply the gates below to the approved continuous model after separate tests of the lossless travelling wave, bending dispersion and independent Green function, nonlinear patch release, and two strings exchanging work through a known passive impedance. Use an independently refined discrete string at fixed material locations. Check the reference's own convergence before comparing integrated A05 with continuous body and air feedback.

```mermaid
flowchart LR
    D[Same physical inputs] --> F[Fixed reference state]
    D --> U[Update only at committed boundaries]
    D --> R[Independent refined solution]
    F --> V[Compare state, events, phase and work]
    U --> V
    R --> V
```

Force a reference change during free decay and check displacement, velocity and physical energy continuity. Repeat under strong plucking and large tuning motion with bridge feedback. Refine space, time, history quadrature and nonlinear iteration separately. Record missed errors, event order and unresolved cases for both choices. Preserve conflicting results for review. Reject both if neither qualifies. Runtime is descriptive. Recapture A04 and A05 and repeat [archive checks](../../learning/visualization/README.md#archive-comparison) independently of task success.

### Short installed wet trial

**Both policies rejected the first microsecond.** The continuous instrument remains an opt-in trial. Existing recording, control, scoring and replay retain their original calibration. A rejected trial cannot publish observations. The next attempt starts from the unchanged opening. At exhausted budget the solver reports the time range, grids and failed normalized errors. A single failed grid pair does not establish failure at finer resolutions.

```mermaid
flowchart LR
    O[Installed opening with imposed displacement] --> F[Fine string, soundbox and air]
    O --> C[Same settings with coarser structure]
    F & C --> B[Check each work balance]
    B --> G[Compare fields, ports, events and pressure]
    G -->|Limits exceeded| R[Reject and retain opening]
```

Run `python -B -m tests.envs.a05_wet_comparison` and repeat with `--dynamic` from the repository root. Set OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1. Both processes ran concurrently on Windows on a Core Ultra 7 265K. The one-attempt experiment took 98.65 s per process, excluding imports. This cost includes only the candidate and the first independent probe. It is insufficient to predict episode cost.

Initialize both spans at 34 N reference tension with the passive span 3% denser. Start with zero sine coefficients and speeds, resting box and air, and 0.8 mm extra axial take-up on the active string. This is an imposed initial perturbation. The added tension is initially unbalanced at the saddle. Prescribe take-up $0.0008+50t^2$ m with time in seconds. Start the blade marker 0.65 mm above the active string at material distance 233 mm and translate at $(-0.12,0.01,0.04)$ m/s in world coordinates. Integrate [distributed contact](aud05.md#continuous-instrument) on the moving strip. The 360 N/m normal stiffness is spread over a nominal 2.66 mm by 0.66 mm footprint. Shear stiffness is half the normal stiffness, with friction ratio 0.14 along both tangent axes.

The fixed reference uses 34 N throughout. The refreshed reference uses the opening mean strain, adding about 2.112 N on the active string at the first boundary. Both freeze their operators for the entire microsecond with no further refresh. The nonlinear correction subtracts the chosen linear stress. Their results agree to the precision shown. This trial cannot assess repeated updates or accumulated phase.

The fine grid used six modes per field per string, two equal steps, three history nodes, displacement tolerance $10^{-15}$ m and two initial tiles per contact axis. Keep the installed geometry, 12.5 mm nominal air spacing, 26 mm exterior margin and drive fixed. Compare structural resolution 3 with 6. Observe at world position (0.418, 0.176, 0.065) m at the endpoint. Neither policy reached the independent air, modal, patch, history, substep or nonlinear tolerance probes.

| Quantity for both policies | Coarse structure | Fine structure |
| --- | ---: | ---: |
| Pick input (nJ) | −4.395830 | −4.395830 |
| Nut input (nJ) | 1.805678 | 1.805688 |
| Work delivered at string end (nJ) | 10.85881 | 12.19211 |
| Passive span energy gain (nJ) | 0.137396 | 0.173052 |
| Pressure (nPa) | 22.49888 | 42.07688 |
| Absolute accumulated bridge work mismatch (J) | 4.6491 × 10⁻¹⁴ | 5.8554 × 10⁻¹⁴ |

For the instrument trial sum absolute discrepancies over mechanical steps for string energy, saddle exchange, pick projection, imposed motion, contact storage and wet structure balance. Require their sum to be at most the smaller of $10^{-10}$ J and $10^{-13}$ J plus $10^{-10}$ times the sum of absolute pick, nut, drag, saddle, contact heat, structural loss and span energy changes in joules. Both balances passed.

For each common sample, zero-pad the coarse sine coefficients. Bound material deviation by the Euclidean norm of coefficient differences divided by $\sqrt{2}$ plus the saddle difference norm times $\sqrt{N/3}$ for $N$ spans. Compare the largest component error of the time-averaged pick and saddle forces. Check each work and span energy change per sample and cumulatively. Pressure uses the Euclidean norm over samples and probes. The table lists the largest normalized error across the two policies. Reject any ratio above one.

| Comparison | Absolute allowance plus any relative term against fine result | Error / allowance |
| --- | --- | ---: |
| Displacement | 1 µm | 0.001060 |
| Velocity | 1 mm/s | 1.57127 |
| Force | 1 mN | 8.20186 |
| Signed work and energy | 0.1 pJ + 0.001% | 6756.58 |
| Peak strain | 0.00001 | 0.0004683 |
| Pressure | 1 nPa + 0.1% | 18.78748 |

Require agreement of loaded intervals, contact transition counts and sample bins at the strip ends and midpoint, with timing error at most 1 ns. This loaded interval contained no monitored transitions. Require phase error at most 0.001 rad at the strongest non-DC pressure bin when its magnitude exceeds the sample count times 1 nPa. A single sample provides no phase evidence. These short checks leave long-time qualification and independent reference tests outstanding.

## Replacement gates

These requirements apply to the [graph migration](README.md#a04-and-a05-graph-migration). Historical [paired trials](../../sensors/audio/pbr_engine/render/string_trials.md#paired-results) establish no result for the new model. Assess the engine on a fixed drive using numerical convergence, pressure, event timing, work, energy balance and replay. Missing required inputs, unresolved convergence or a failed numerical or replay check prevent qualification. Report task success, grip, penetration and robot tuning results separately as diagnostics. They do not determine engine quality.

```mermaid
flowchart LR
    D[Recaptured drive and initial state] --> R[Refine time, basis and iteration independently]
    R --> C{Reference converged?}
    C -->|No| U[Report unresolved]
    C -->|Yes| E[Compare pressure, events, phase and work]
    D --> O[Online graph and independent replay] --> E
    O --> A[Independent energy audit]
    O -.-> P[Episode diagnostics]
    F[Controlled A05 fixture] --> M[Instrument pitch check]
```

Fix the graph, physical initial conditions, drive and random realization. Compare successive solutions on common physical coordinates and sample times. For each refinement axis report two successive differences, targeting less than one tenth of the applicable error budget. A 768 kHz solve is a candidate reference only. Use old-model sound for difference analysis alone.

For pressure $p$ in Pa and converged reference $p_r$, report $\Vert p-p_r\Vert_2/\Vert p_r\Vert_2$. For each stroke compare signed input work using $|W-W_r|/|W_r|$. Near zero reference energy or signal, report absolute error and flag undefined relative checks. Compare wrapped phase differences only for the same physical quantity with meaningful amplitude.

Run `python -m tests.envs.graph_time_accuracy` for the shared seed 42 fixture. Dilate time and mass-normalized coordinates by the refinement factor, preserving physical displacement, force and energy. Interpolate each drive interval linearly and sum the slowed exterior speeds over that interval to recover its physical mean. Apply the original 48 kHz receiver once at the same sample indices. This isolates time resolution of the integrated model on the frozen drive.

The diagnostic recomputes both input works from forces and imposed displacements. A second run on the unscaled model checks identical pressure and cumulative balance at each observation frame.

| Measurement | Required result |
| --- | --- |
| 22 seconds at 48 kHz | All 220 independent 4,800-sample balances pass unchanged tolerances |
| Pressure against the converged same-model reference | Relative L2 error at most 0.1% |
| Four releases | Identical sample indices and maximum phase difference at most 0.001 rad |
| Per-pluck input work | Relative error at most 0.001% |

The [16 controlled pitch cases](aud05_pitch.md#final-pitch-gate) check the A05 instrument model separately. With the shaft stationary, each rendered fundamental must differ from its target by less than one cent. The [passive string test](../../../tests/envs/test_graph_a05.py) plucks A with both nuts fixed. After 800 samples, B must gain energy relative to settled preload through the shared saddle and remain at zero energy with an isolated saddle. Include saddle strain in B and count body storage, contact, cavity, exterior storage and outward radiation once in the full balance.

For applicable double-precision audits, independently integrate external work positive into the graph, including pick and shaft work. Cancel ideal internal port work, retain connection storage and losses and count radiated energy outward. With all terms in joules require

$$
R_b=W_{ext,b}-\Delta E_b-Q_b-E_{rad,b},\qquad
|R_b|\le 10^{-13}\,\mathrm{J}+10^{-10}\sum_i|a_{i,b}|.
$$

Here $a_{i,b}$ are the individual balance terms of block $b$. Use actual endpoint storage including preload, nonnegative heat and nondecreasing cumulative radiation without clipping. Require absolute cumulative residual below $10^{-10}$ J at every frame boundary. Audit the 220 blocks separately from the 30 Hz observation frames. Report gaps in external evidence independently.

Performance has no acceptance threshold in this migration. For optional measurements on the same hardware and inputs with diagnostics off, report cold build, first valid pressure, warm-up, sustained frame median, high percentiles and maximum, native and end-to-end totals and full replay cost. Report cross-model timings separately. The 30 Hz cadence defines observation deadlines in simulated time.

Report absolute tail error, passive-string storage and first-contact impulses separately. Compare online and offline pressure, final state, sample decisions and full recovery locations on the same backend with fixed 4,800, alternating 200 and 1,600, irregular and single-sample contact blocks. Restore random checkpoints and checkpoints at contact boundaries. Also test independent recording and result switches, record-only without a library and online operation without drive files.

## Isolated Newton pick

The [CPU binding](../../../sensetwin/envs/sim2real_bench/pick_trial.py) tests the [reaction contract](../../sim/physics.md#acoustic-reaction-target) on one nonlinear string with fixed tuning, modal bridge and exterior load. The rounded tip is centred on the free body's mass centre in string coordinates. This experiment excludes grip torque and leaves task control unchanged.

```mermaid
flowchart LR
    N[Newton trial displacement] --> T[Linear tip trajectory]
    T --> S[Private native string session]
    S -->|Mean force and total work| F[Feedback check]
    F -->|Retry from both checkpoints| N
    F -->|Accept| C[Joint state and observation block]
```

Equal acoustic intervals give the same tip increment, so the mean force dotted with total displacement equals summed port work. Compare this with work from the closing Newton velocity, allowing for pose rounding. The semi-implicit rigid update loses half the mass times the squared velocity increment per step in addition to physical losses. Track that numerical loss separately. The [refinement test](../../../tests/envs/test_pick_trial.py) halves the feedback interval at fixed acoustic rate and compares with single-sample feedback. This checks coupling convergence only.

## Existing integrated diagnostic

Run `python -m tests.envs.audit_a05 OUTPUT 42` with the native GPU Bench dependencies and a fresh output directory. This headless diagnostic uses the normal controller, score and inter-arm gate. The empirical receiver provides a reproducible tuning comparison without certifying installed acoustics.

```mermaid
flowchart LR
    Scene[Settled Bench scene] --> Expert[Normal A05 episode]
    Expert --> Gate[Score and inter-arm audit]
    Expert -->|Physics steps| Trace[Link poses, joints, shaft and tip]
    Expert -->|Solver gaps and pad loads| Grip[Overlap and contact persistence]
    Expert --> Receiver[Strict empirical receiver]
    Receiver -->|One rendered block per control frame| Balance[Work and energy balance]
    Balance --> Report
    Receiver --> Replay[In-memory pressure, ADC and feature checks]
    Receiver --> Copy[Single gain listening copy] --> Pitch[Decay pitch per stroke]
    Gate --> Report[Validation report]
    Grip --> Report
    Replay --> Report
    Pitch --> Report
```

The pose archive starts at the settled boundary and uses world positions in metres with XYZW quaternions. Interval evidence refers to the ending boundary. Pad persistence uses direct simultaneous monitor readings above 0.01 N on both pads at each physics step, independently of the control interval peaks. Evaluate the tuner during clutch engagement and the mounted pick throughout the episode. For each engagement report the signed shaft change, both-pad unloading time before the next engagement or episode end and peak reverse travel from the disengagement angle over that same interval. Report non-pad overlap separately for each tool. Solver overlap describes collision proxies and excludes unreported contact pairs. Inspect the deepest pair names to distinguish the tuner from surrounding geometry.

Each control frame covers eight physics steps. The audit records clutch and parking state before braking and measures poses, pad loads and solver gaps after braking at every step. It checks shaft and tip boundaries against the archived trajectory. Energy rows cover complete control frames. The [string balance](../../sensors/audio/pbr_engine/render/strings.md#work-during-tuning) includes the actual opening storage and prior radiation at each frame. Report discrepancies separately from pitch and audibility. Shaft work measures the modeled nut drive, without estimating motor efficiency or equating it to rigid contact work.

Check continuity between consecutive frames and the [balance tolerance](../../sensors/audio/pbr_engine/physics/robot.md) of each frame. Apply the cumulative check above separately.

The audit estimates pitch from a floating-point listening copy of the pressure before digitization. It reduces the fixed gain if needed to prevent clipping and adds 77 samples to each geometric node exit. The [final pitch gate](aud05_pitch.md#final-pitch-gate) uses raw pressure and measured separation. A failed episode can produce a separate diagnostic replay for investigation.

## Seed 42 graph results

At `87dc244f` with the default Release library (SHA-256 prefix `f8e9d27c30aa`), run the [integrated diagnostic](#existing-integrated-diagnostic) and a separate `python -m sensetwin.envs.sim2real_bench.run_one aud_05_bimanual_ukulele_tuning --headless --tactile-type none --seed 42 --strict-audio sensetwin.envs.sim2real_bench.empirical_a05:instrument --record-drive --verify-strict-audio --out-dir RUN`. Both single-string episodes passed the task score. Each matched its own replay exactly over 660 frames. The target was 443.724835 Hz.

| Final error in cents | Run | Audit |
| --- | ---: | ---: |
| Pressure, geometric exit plus 77 samples | −0.0184 | −0.0169 |
| ADC, same timing | +0.2207 | +0.2317 |
| Pressure, actual separation plus propagation | −0.0182 | −0.0167 |
| ADC, same timing | +0.2209 | +0.2317 |

For the last two rows, start at the boundary after the last nonzero pick force in each strict recording and add the receiver distance divided by 343 m/s. Apply the [pitch estimator](../../../tests/envs/pitch_a05.py) to the following 30–230 ms window. Over those samples the linearly interpolated shaft angle dropped by 0.00292 and 0.00287 rad respectively, equivalent to 0.0452 and 0.0445 cent under the [encoder map](aud05_pitch.md#installed-string-calibration). These estimates are diagnostic because the shaft was moving.

The tuner lost simultaneous pad loading for 25 ms during the third engagement. After disengagement the shaft drifted −2.384° by episode end. Neither mounted pick pad registered load in any of 5,280 steps. The score therefore leaves continuous grip unverified.

### Independent numerical fixture

The [time](#replacement-gates) and [space](aud05.md#spatial-and-bandwidth-checks) tests use a separate 22 s two-string drive. All four release indices matched in both comparisons. Phase and work are the largest absolute differences across plucks.

| Refinement | Relative pressure L2 | Phase (rad) | Relative pick work |
| --- | ---: | ---: | ---: |
| 48 to equivalent 768 kHz | 0.045653% | 0.00034934 | 0.00017305% |
| 48 native to 192 sparse cells at 1.8 kHz | 0.014604% | 0.00022279 | 0.000225% |

At 48 kHz all 220 independently checked blocks balanced with a peak absolute residual of 3.822 × 10⁻¹⁴ J. The maximum absolute cumulative residual at the 660 frame boundaries was 1.737 × 10⁻¹² J. Increasing the cutoff from 1.8 to 2.3 and then 2.8 kHz changed pressure by 1.955% and 2.513% respectively. Modal truncation remains unresolved.

### Paired Windows timings

The default library took longer in both median comparisons. The older Release library failed 93 of 220 balance checks in every round, starting at sample 225,600 with a peak absolute residual across blocks of 6.269 × 10⁻¹¹ J. The default library passed all 220 each time. Evaluate these balance results independently of elapsed time.

| Elapsed time (s) | Older (`bd122690`) | Default (`87dc244f`) | Default / older |
| --- | ---: | ---: | ---: |
| Native warm-up | 10.672 | 11.387 | |
| Session warm-up | 10.802 | 11.515 | |
| Native median ± median absolute deviation | 10.785 ± 0.022 | 11.400 ± 0.049 | 105.70% |
| Session median ± median absolute deviation | 10.916 ± 0.034 | 11.525 ± 0.059 | 105.58% |

Both libraries used the same Python code and [22 s two-string drive](../../../tests/envs/benchmark_graph_a05.py) from `87dc244f`. After warm-up, five paired rounds alternated Release DLLs through `PBR_NATIVE_LIB` with diagnostics off, affinity fixed to logical CPU 2 and one thread each for MKL and OpenBLAS. External load was uncontrolled. An in-memory adaptation of the [timing worker](../../../tests/envs/port_timing_worker.py) recorded failed audits and continued. Native time sums 222 DLL calls including lazy setup. Session time also includes slicing the drive into 220 blocks of 4,800 samples, auditing and assembling pressure.

In a separate default-library run retaining 660 frames, cold model and drive preparation took 9.58 s and session setup took 5.94 ms. Rendering and auditing took 11.590 s in total. The first frame took 0.885 ms and the first nonzero pressure occurred at sample 166,679. The remaining frames took 19.52 ms at the median, 22.61 ms at p95, 30.65 ms at p99 and 172.70 ms at maximum. Archiving took 119.5 ms. Restoring and replaying with alternating 200- and 1,600-sample blocks reproduced pressure exactly in 12.027 s.

## Wider interval diagnostic

For a wider interval, pass `tests.envs.wide_a05.wide_task()` to the same audit in place of the default task and use seed 34. The diagnostic starts 28 cents sharp, beyond the normal sampling range. The seed still determines the target and arm noise. Use this case to compare four plucks across three corrections. Check both tuner pad loads during each correction and inspect the release intervals and nearby tuner clearance when diagnosing the robot motion.

```mermaid
flowchart LR
    Sample[Seeded target and arm noise] --> Case[Wider starting error]
    Case --> Motion[Normal grip and encoder feedback]
    Motion --> Score[Standard A05 assessment]
    Motion --> Evidence[Contact and travel trace]
```

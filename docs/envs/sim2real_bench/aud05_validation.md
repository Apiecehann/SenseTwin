# A05 integrated validation

## Replacement gates

These requirements apply to the [graph migration](README.md#a04-and-a05-graph-migration). Historical [paired trials](../../sensors/audio/pbr_engine/render/string_trials.md#paired-results) establish no result for the new model. Missing inputs, unresolved convergence or a failed gate prevent acceptance.

```mermaid
flowchart LR
    D[Recaptured drive and initial state] --> R[Refine time, basis and iteration independently]
    R --> C{Reference converged?}
    C -->|No| U[Report unresolved]
    C -->|Yes| E[Compare pressure, events, phase and work]
    D --> O[Online graph and independent replay] --> E
    O --> A[Independent energy audit]
    O --> P[Final microphone pitch and separate task scores]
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
| Native and end-to-end elapsed times with diagnostics off | Each median at most 105% of its paired baseline |

Extend the calibration and audit tests with the [16 final pitch cases](aud05_pitch.md#final-pitch-gate) and rendered fundamentals. A synthetic sinusoid tests the estimator alone. Extend `tests/envs/test_graph_a05.py` with the [passive string and disconnected control](aud05.md#instrument-graph). Verify energy transfer without direct excitation and count shared body storage, cavity and radiation once.

For applicable double-precision audits, independently integrate external work positive into the graph, including pick and shaft work. Cancel ideal internal port work, retain connection storage and losses and count radiated energy outward. With all terms in joules require

$$
R_b=W_{ext,b}-\Delta E_b-Q_b-E_{rad,b},\qquad
|R_b|\le 10^{-13}\,\mathrm{J}+10^{-10}\sum_i|a_{i,b}|.
$$

Here $a_{i,b}$ are the individual balance terms of block $b$. Use actual endpoint storage including preload, nonnegative heat and nondecreasing cumulative radiation without clipping. Require absolute cumulative residual below $10^{-10}$ J at every frame boundary. Audit the 220 blocks separately from the 30 Hz observation frames. Report gaps in external evidence independently.

Keep the paired 105% regression gate on matched workloads. On the same hardware and inputs with diagnostics off, report cold build, first valid pressure, warm-up, sustained frame median, high percentiles and maximum, native and end-to-end totals and full replay cost. Report cross-model timings separately. The 30 Hz cadence defines simulated observation deadlines without a new 33.3 ms wall-clock gate.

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

Listening and pitch analysis use the original receiver pressure before digitization. The WAV uses the v3 listening gain unless that would clip. The [pitch measurement](aud05_pitch.md) starts from each geometric node exit delayed by the receiver propagation time. The encoder score and receiver estimates answer separate questions. A failed episode can produce a separate diagnostic replay for investigation.

## Wider interval diagnostic

For a wider interval, pass `tests.envs.wide_a05.wide_task()` to the same audit in place of the default task and use seed 34. The diagnostic starts 28 cents sharp, beyond the normal sampling range. The seed still determines the target and arm noise. Use this case to compare four plucks across three corrections. Check both tuner pad loads during each correction and inspect the release intervals and nearby tuner clearance before accepting a run.

```mermaid
flowchart LR
    Sample[Seeded target and arm noise] --> Case[Wider starting error]
    Case --> Motion[Normal grip and encoder feedback]
    Motion --> Score[Standard A05 assessment]
    Motion --> Evidence[Contact and travel trace]
```

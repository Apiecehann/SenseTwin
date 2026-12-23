# Contact interval synthesis

## Graph energy target

Use joules and positive work into the graph. Independently integrate the original physical terms over each accepted interval.

$$
r_g=\Delta H+D+E_{\rm out}-W_{\rm ext}.
$$

Include kinetic, elastic, cavity and recoverable contact storage in $H$, internal heat in $D$, exported energy in $E_{\rm out}$ and signed boundary and parameter work in $W_{\rm ext}$. This sign is opposite to the [existing diagnostic](#independent-energy-audit) for matching terms. Sum internal transfers once per side so they cancel. Charge radiation once irrespective of listener count. Compare one-way mechanical evidence and acoustic allocation separately and report unresolved work.

Within the existing assembly domain retain $|r_g|\le 10^{-13}\,\mathrm J+10^{-10}\sum_i |a_i|$ per block for the physical balance terms $a_i$, and cumulative frame residual magnitude below $10^{-10}\,\mathrm J$. Require nonnegative heat and nondecreasing cumulative outward radiation. Never clip values to close a balance. Check [cross-clock work](../../../../sim/physics.md#acoustic-reaction-target) separately. Graph acceptance may reject a private trial before commit. The existing read-only diagnostic cannot change a realized trajectory.

## Full spectrum acceptance

Estimate local field and port errors, signed work, physical energy balance and completeness of the event sequence before accepting each interval. Compare refinements in common material coordinates and physical time. Agreement of neighbors estimates error. It cannot exclude a shared bias, and energy balance alone cannot constrain phase. Use analytic limits and independently converged solutions with a different discretization to check long-time phase, pressure, work, grazing and repeated transitions.

Count in-flight energy in storage and only net escape through outgoing boundaries as exported energy. Reflections can return work to a surface. Keep local contact memory, residual vibration and delayed waves across observation gaps regardless of amplitude, elapsed time or reflection count. Check state, energy and overlapping pressure after restart, retry and alternative partitions.

For the same-model instrument comparison use the [Bench gates](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates). Require relative pressure L2 error at most 0.1%, maximum meaningful phase difference at most 0.001 rad, per-pluck relative input work error at most 0.001%, matching event order and release samples, and independent block balances. Report absolute errors in Pa or J near zero and mark undefined ratios. Declare quantity-specific tolerances and units before other comparisons.

If refinement cannot resolve a check, discard the whole private interval and report its bounds, residuals, unmet criteria and refinement attempts. Withhold pressure and success records. Preserve committed history for retry. Verify replay against uninterrupted evolution without reapplying control or impulses.

### Bench integration evidence

The [Bench coordinator](../../../../envs/sim2real_bench/README.md) enables cooperative intervals explicitly on eager Newton MJWarp. [Rollback tests](../../../../../tests/sim/test_newton_trials.py) and [reaction tests](../../../../../tests/envs/test_interval_reaction.py) exercise parts of that contract. One-way replay cannot establish joint rollback after a late coupled solve or two-way work agreement over a complete task.

**A04.** The [settled opening tests](../../../../../tests/envs/test_aud04_continuous.py) cover traction reconstruction, structural preload and preservation of contact memory across measurements (`8cc89379`). Reconstruction assumes a settled scene with no earlier sound, stationary supports and an estimated shear stiffness. The measured wrench does not uniquely determine the traction history. Moving dishes and unsupported free couples fail explicitly.

The first settled replay interval remains unresolved in the spatial air comparison. The audit (`5d2991b3`) compares fields at common world positions and retains separate peak errors for motion, work and air under temporal and spatial refinement. A balanced individual step with nonzero air energy does not qualify that interval. The trial withholds frame output and keeps its opening for retry.

**A05.** The [installed instrument comparison](../../../../../tests/envs/a05_wet_comparison.py) couples a synthetic pick and tuning drive to the saddle, flexible box and shared air. Both the initial and updated reference tensions failed refinement on the first microsecond at the starting budget (`d45777c2`). Run `python -m tests.envs.a05_wet_comparison` from the repository root and repeat with `--dynamic`. The [replay checks](../../../../../tests/envs/test_a05_continuous.py) include velocity disagreement and unmatched modes in either resolution order (`5bc14b64`). The trial derives opening tension from nominal string dispersion and uses estimated wood properties and bridge masses. A quiet commit only exercises publication. Neither policy qualifies for migration. An independently converged loaded instrument, fixed calibration across refinements and full pluck and tuning records are still needed for the [replacement gates](#full-spectrum-acceptance).

**Offline evidence.** [Drive tests](../../../../../tests/envs/test_physical_drive.py) exercise independent capture and fresh-process replay. [Dataset tests](../../../../../tests/envs/test_physical_dataset.py) drive a tube end with measured speed to check passive microphone variants and alignment. They do not reproduce the scrape or instrument sound. The Bench dataset generator requires an explicit solver. The experimental factories are `sensetwin.envs.sim2real_bench.aud04_continuous:build` and `sensetwin.envs.sim2real_bench.aud05_continuous:build`. Rejected solves leave no completed variant.

The [offline dataset comparison](../../../../learning/visualization/README.md#offline-datasets) remains open. Compare drive replay from the opening, replay from complete snapshots and event-segmented continuous solutions on identical accepted trajectories. Measure storage including required histories, random access and resumed evolution across contact transitions and delayed returns. Check state, work, event order and overlapping pressure against uninterrupted playback, then repeat with new passive receivers. No archive strategy has been selected.

## Assembly audit

For [assembly sessions](README.md#assembly-session), accumulate signed tuning and pick work, original changes in storage, frictional heat, damping and radiation independently of perturbation coordinates. Discard rejected trials in full. Keep the original tolerances and never repair energy after the solve. The 4,800-sample acceptance window only groups measurements.

```mermaid
flowchart LR
    P[Accepted sample] --> W[Physical work and storage]
    P --> L[Heat and radiation]
    W & L --> B[Read-only balance]
    B --> T[Staged evidence]
```

Force elimination failure and compare the recovered trajectory with a direct full solve from the same sample start. Force failure of that full solve in the last internal batch and verify that retrying the entire call reproduces an untouched session.

This document defines the target [render boundary](README.md#interval-execution) for high-frequency vibration driven by Newton observations. The [session balance and debug comparison](../../README.md#session-balance-and-debug-comparison) apply to strict point sessions. The acceptance gates below describe the evidence required for each path.

## Advancing an observation

```mermaid
flowchart TD
    A[Requested observation boundary] --> B[Ordered elapsed substeps]
    B --> C[Causal wrench reconstruction]
    S[Surface motion and roughness] --> D[Load-dependent graph]
    C --> D
    D --> L[Ordinary linear response]
    D -->|Explicit nonlinear mechanism| N[Incremental contact solve]
    N -->|Local accuracy requires refinement| F[Subdivide affected interval]
    F --> N
    L & N --> H[Accepted motion and held modal recurrence]
    H --> P[Pressure and carried state]
    H -.-> Q[Independent audit]
```

Process intervals in physical time in C++ with oneTBB. Parallel work must preserve the time order of each connected system. Coupled contacts share one evolution of the graph. Observation boundaries limit the available evidence. A future measurement cannot change a published sample.

Reconstruct a causal drive for each completed substep. Preserve the measured linear and angular impulse about a common reference, including the free couple exactly once. Preserve available temporal moments within the interval. A reconstructed event replaces the corresponding raw drive. Surface roughness follows the relative path in material coordinates. Load modulates the linear graph even in sustained contact.

Advance linear modes with the exact recurrence over each held interval. For an explicit nonlinear mechanism, eliminate the linear modal response into contact space. Solve for incremental translation and rotation at each six-degree-of-freedom contact with a discrete gradient that accounts for the change in stored energy. Recover modal motion from the same solved increments. Refine locally for integration accuracy or convergence, preserving the parent interval's time, impulse and moments. Never accept a failed iterate or count discarded trials. The audit has no role in refinement.

### Implementation scope

The automatic renderer reconstructs a scalar envelope over each measured substep at the captured point. It conserves the interval wrench impulse including its moment about a common reference. Capture supplies endpoint motion and aggregate load. An independent within-step first moment of force is unavailable. Matching impulse alone cannot establish agreement with a finer force history.

Ordinary contact links couple distinct eligible banks through normal motion. Their storage follows the carried extension and current tangent stiffness. The [explicit patch solver](point-patch.md) accepts nonlinear controls separately. An ordinary measured observation does not automatically select this law. [Native execution](README.md#interval-execution) covers reconstruction and mechanical evolution. Evidence recovery, graph construction, projections, readout and reporting still involve Python.

## Independent energy audit

Evaluate the realized trajectory independently for each physical system and each realization. Recompute the opening and closing storage, signed work, irreversible losses and radiated energy over the same elapsed interval in joules.

```mermaid
flowchart LR
    T[Realized trajectory] --> W[Signed external and parameter work]
    T --> S[Change in stored energy]
    T --> D[Internal dissipation and outgoing radiation]
    W & S & D --> B[Balance residual]
    B --> R[Diagnostic report]
    T -.-> X[Optional cross-system comparison]
    M[Matched macro evidence] -.-> X
    X -.-> R
    E[Statistical expectations] -.-> R
```

With work positive into the high-frequency system, the residual is

$$
r = W_{\mathrm{external}} + W_{\mathrm{parameter}} - \Delta E_{\mathrm{stored}} - D_{\mathrm{internal}} - E_{\mathrm{radiated}}.
$$

Include kinetic and recoverable elastic energy in modes, contacts and any other storage in the model. Carry closing storage into the next interval, including through separation and quiet decay. Evaluate force and torque work against the corresponding displacement and rotation. Internal transfers cancel across a shared boundary. Multiple receivers observe the same emitted energy.

Account explicitly for work when a prescribed parameter changes stored energy. For instance, changing stiffness at fixed displacement changes potential energy even when the contact does no displacement work. Use the solve's actual parameter evolution and exclude any contribution already counted as external port work. Split radiation from material damping when radiation contributes to modal decay. Counting total decay and outgoing radiation as two losses would charge radiation twice.

Check the residual against declared numerical accuracy and verify nonnegative dissipation and radiation independently. Derive each term from physical evidence. Filling a missing term with the residual would make the test circular. Compare statistical expectations across realizations separately. An ensemble mean cannot close an individual trajectory's balance.

The audit may report failures. It cannot rescale a drive, change model parameters, trigger a retry, suppress pressure or alter state. Debug comparisons across systems are off by default. A failure requires comparable evidence for the same interaction, physical interval, work convention, reference frame and energy boundary. Report unmatched, predicted or incomplete evidence as unavailable for that comparison. A one-way observation does not establish equality between rigid work and vibrational input.

## Input continuity

```mermaid
stateDiagram-v2
    [*] --> Measured
    Measured --> Predicted: Invalid input with usable history
    Measured --> Isolated: Invalid input without usable history
    Predicted --> Isolated: Prediction reaches 1 ms
    Predicted --> Measured: Valid evidence resumes
    Isolated --> Measured: Valid evidence resumes
```

Use causal physics prediction from the last valid state for at most 1 ms of elapsed physical time across all batches. Split at the limit if necessary. Then isolate the affected input while other contacts and stored vibration continue to evolve. Preserve lifecycle through a gap. Resume a continuing contact without a new strike or retroactive work. Only evidence of a genuine new contact can start another impact.

## Acceptance gates

| Boundary | Risk | Evidence required before relying on it |
|---|---|---|
| Capture and replay | Moving frames, reordered rows or old archives can change surface identity. | Compare live and replay intervals including silence, motion, invalid data and reset. Reject missing required evidence. Verify unchanged Newton trajectories. |
| Linear response | Reconstruction can shift impulse or duplicate a strike across batches. | Check impulse and moment, roughness on retraced paths, free decay and agreement across observation partitions. |
| Nonlinear mechanisms | A stiff coupled contact may fail to converge or charge the same storage twice. | Compare coupled motion and work under local refinement against an independent finer solution. Exercise failure without partial state updates. |
| Audit | Hidden feedback or compensating errors can mask an invalid transfer. | Detect omitted parameter work and duplicated radiation separately. Verify identical drives, trajectories and pressure with diagnostics enabled and disabled. Test unavailable comparisons. |
| Continuity and delivery | Gaps can retrigger impacts or leave stale forces active. Native costs can exceed the observation interval. | Test gaps shorter than, equal to and longer than 1 ms across drains. Check isolation, recovery and replay. Measure end-to-end latency and memory under representative loads. |

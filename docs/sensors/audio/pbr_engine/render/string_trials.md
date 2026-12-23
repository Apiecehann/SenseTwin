# String integration and precision trials

## Continuous operator comparison

The production choice remains open. Compare a fixed initial reference with relinearization at committed boundaries only. Freeze each trial operator and recompute the [residual](strings.md#continuous-string-target) and boundary terms consistently. Preserve propagation and contact history. Compare material displacement, velocity and original physical energy immediately before and after each change.

| Matched case | Independent checks |
| --- | --- |
| Free linear motion with forced reference updates | Ideal travelling waves, analytic dispersion, independent Green function, long-time phase and zero-work energy jumps |
| Strong pluck and release | Independently refined discrete string and distributed contact, entry and separation times, peak strain and pick work |
| Large tuning change with pluck and bridge feedback | Nut work, internal cancellation, bridge motion and pressure |
| Two strings on a known passive impedance | Reflections, energy transfer and drift |

Fix geometry, material positions, preload, initial state, constitutive properties, port footprints, drives and accuracy targets. Refine space, time, history integration and nonlinear iterations separately. Establish reference convergence first. Report measured errors, missed estimates and failures for both candidates. Retain both results for review if indistinguishable or conflicting. Stop migration if neither passes. Timing is descriptive.

Trials 13 and 14 cover ideal propagation and discrete coupling separately. Recheck the complete instrument against an independently refined solution of the same model after migrating body and air. The 13-span string and 1.8 kHz body record changes only. Apply [full-spectrum acceptance](intervals.md#full-spectrum-acceptance) independently of calibration and task success.

### Pinned string experiment

The isolated physics experiment uses a sine expansion plus affine extensions of nut and bridge travel. Both ends have zero bending moment. Testing the bending energy against admissible motions retains the end shear through the coupled inertia and interior curvature equations. The reaction conjugate to nut travel includes the inertia of its extension. Its limit is the tensile force at the nut. The pick spring acts on a weighted displacement through the transpose of the same footprint. This benchmark tests a single compliant drive with distributed loading.

```mermaid
flowchart LR
    S[Material state] --> A[Freeze reference tension]
    A --> G[Modal Green functions with bridge inertia]
    G --> C[Trial history at quadrature nodes]
    C --> R[Local stress correction and pick load]
    R --> G
    C --> W[Physical storage and independent port work]
    W --> D{Refinement and balance}
    D -->|Reject| S
    D -->|Accept| E[Material state and observations]
```

Compare the original pretension with a uniform tension per string from its last committed mean strain. Each reference change retains material coefficients and velocities, including both boundary motions. Integrate the residual with polynomial history on Gauss nodes and exact damped oscillator responses. Use mass proportional drag for the free loss test and zero loss in the driven comparison. Resolve contact changes within a time step. Refine the entire record from rest so that added modes see the complete drive.

Use the [matched inputs](../../../../../tests/sensors/pbr_engine/string_reference_case.py) and the [interval gates](intervals.md#full-spectrum-acceptance) on the 12 ms record. Use bridge speed as a pressure proxy with gain 1 Pa s/m. Also require relative bridge travel L2 error at most 0.1%, relative peak strain and final second string energy errors at most 1%, and relative nut work error at most 0.001% when driven. Check phase at the reference pressure's strongest Fourier bin. Require matching receiver bins for all transitions. Apply the block energy bound to the whole record and the cumulative bound at every receiver sample. These limits govern this experiment only.

At each observation, bound the RMS error over the material length using sine orthogonality and the triangle inequality for the bridge extension. Require at most 1 µm for displacement, 1 mm/s for velocity and 1 mN for pick force between refinements. Check the maximum coefficient errors and physical energy jump through each change of basis against 0.1 pm, 0.1 nm/s and 0.1 pJ respectively.

### Pinned string results

With BLAS threads set to one, run `python -m tests.sensors.pbr_engine.test_continuous_string_comparison` from the project root to regenerate the [paired observations](../../../../../tests/sensors/pbr_engine/test_continuous_string_results.json). The [reference refinement](../../../../../tests/sensors/pbr_engine/string_reference_observations.json) uses a lumped chain with 1,280 spans and 1,536 steps per receiver sample for the final comparison. The table takes the larger error across the two policies.

| Drive | Relative pressure L2 | Phase (rad) | Relative pick work | Maximum absolute balance (J) |
| --- | ---: | ---: | ---: | ---: |
| Pluck | 1.00 × 10⁻⁵ | 2.69 × 10⁻⁶ | 2.32 × 10⁻⁶ | 5.27 × 10⁻¹⁵ |
| Tune | 8.25 × 10⁻⁶ | 4.07 × 10⁻⁶ | 2.31 × 10⁻⁶ | 6.52 × 10⁻¹⁵ |
| Pair | 1.04 × 10⁻⁵ | 3.02 × 10⁻⁶ | 2.32 × 10⁻⁶ | 5.58 × 10⁻¹⁵ |

Each run passed at 64 modes per field, two substeps per sample, six history nodes and a 10⁻¹⁵ m iteration tolerance. Independent probes halved the basis and substep counts separately, reduced the history to four nodes or relaxed the iteration tolerance to 10⁻¹¹ m. Starting the dynamic tuning trial at 16 modes instead exhausted two attempts on work and field errors. A third attempt at 64 modes passed. Neighbor differences underestimated some errors against the chain. For example, the fixed pair's spatial pressure estimate was 4.35 × 10⁻⁶ relative. No estimate missed a failed reference gate.

All four transitions matched receiver bins on every drive. Relative errors reached 1.28 × 10⁻⁸ in nut work and 1.23 × 10⁻⁵ in transferred energy on the second string. Refreshing every millisecond changed physical storage by at most 2.78 × 10⁻¹⁷ J through the basis round trip. These observations leave the two policies indistinguishable. Retain both for review. The benchmark has one averaged contact constraint, a passive bridge and a velocity proxy. It cannot qualify local stick and slip, an acoustic receiver or the complete A05 instrument.

### Distributed pick experiment

Couple a rectangular material patch on one string to a translating pick with a fixed contact frame. Retain the axial lift at the moving nut and the transverse lift at the shared bridge in the patch trace. Integrate local contact against this same trace. The pick supplies external work. The force paired with the nut lift reduces the required tuning effort. The remaining forces enter the continuous string evolution.

```mermaid
flowchart LR
    S[Opening material state and local friction memory] --> H[Trial displacement history]
    H --> P[Local gaps and shear paths]
    P --> F[Traction moments and interface work]
    F --> D[Duhamel propagation with internal stress correction]
    D -->|Update stages and endpoint| H
    D --> A[Compare refined fields, events, work and energy]
    A -->|Reject| S
    A -->|Accept| C[Retain material state and local memory together]
```

Project the contact load history onto Legendre polynomials at the same order as the volume force interpolation. Interpolate motion through the opening state, interior stages and closing state. Rebuild the local friction history from the unchanged opening state at each nonlinear iteration. Check the work on the interpolated motion against the propagated velocity. Keep the whole material history available for quadrature refinement.

Use independent changes in spatial order, substep length, history order, iteration tolerance and contact quadrature to estimate error. A change of spatial order requires replay from the original initial conditions. Withhold the candidate if a solve or an audit fails. A continuation at unchanged resolution may reuse the accepted closing state with its contact memory.

#### Short release check

Start the two strings with 0.8 mm of nut travel, an affine axial velocity for a further 0.1 m/s of take-up and 4 mm first-mode transverse displacement on the first string. Observe a 1 mm square preloaded pick leaving the midpoint obliquely over 3 µs. This isolates the closing portion of a pluck with friction and passive bridge response. It cannot establish long-time phase or propagation to a distant receiver.

Compare independent chain and modal refinements at 0.5 µs intervals. Use the pinned field, pressure, bridge, strain, second-string energy and signed work limits. Check release times at both patch ends and the middle to 1 ns and require the same observation bins. Require contact storage, dissipation and material work errors below 0.1 pJ. Check the total energy change including initial preload and dissipation against the interval balance limits. Keep the signed difference between integrated contact work and the propagated port work below 0.1 pJ.

#### Short release observations

Run `python -B -m pytest -q -s tests/sensors/pbr_engine/test_string_field.py` with BLAS threads set to one. The [independent reference](../../../../../tests/sensors/pbr_engine/test_string_field_reference.py) used a 5,200-span Verlet chain with 128 steps per observation and 64 local sliders. Halving each count separately passed the same comparison limits. The [coupled trial](../../../../../tests/sensors/pbr_engine/test_string_field.py) passed at 256 modes per field, two substeps, four history stages, a 10⁻¹⁵ m iteration tolerance and a two-by-two initial subdivision of the strip. Independently halve the modes, substeps or initial subdivision count along each direction, reduce history to three stages or relax the tolerance tenfold to reproduce the error estimates.

| Largest discrepancy for either reference tension | Measured error |
| --- | ---: |
| Pressure proxy, relative L2 | 1.33 × 10⁻⁴ |
| Phase, strongest nonzero Fourier bin | 4.71 × 10⁻⁵ rad |
| Bridge travel, relative L2 | 1.62 × 10⁻⁴ |
| Signed pick work, relative | 1.87 × 10⁻⁷ |
| Nut work, relative | 2.13 × 10⁻⁹ |
| Local material work | 1.73 × 10⁻¹⁵ J |
| Contact storage | 9.27 × 10⁻¹⁶ J |
| Frictional heat | 3.82 × 10⁻¹⁶ J |
| Release time at monitored positions | 2.19 ps |

Maximum cumulative balance residual was 3.30 × 10⁻¹⁶ J. Material work and propagated port work agreed within 5.14 × 10⁻²¹ J. Both policies resolved sliding and progressive release in the same observation bin as the chain. The spatial estimate of release time error was only 1.04 ps. These short records leave both policies viable. The loaded restart check with fixed reference reproduced uninterrupted material coordinates, velocities, storage and release times exactly after rejecting a failed iteration.

The chart has a fixed orientation and material footprint. The local solve integrates events at the quadrature points. The independent timing comparison samples only the ends and midpoint. This test uses preloaded displacement and a prescribed withdrawal. It leaves a full attack, transported patches, complete instrument coupling and sustained playback unverified.

## Replacement experiment

Freeze source, binaries, build flags, calibration and input provenance before comparison. Extract seed42 motion there without transferring old solver state or pressure. Verify the initial state and all 1,056,000 samples against the same source with at most 1e-18 m absolute active-string travel error. Recollect only if source motion cannot be verified. Reuse a reference only after checking the model, integration method, clock, alignment and receiver. Recompute missing events from verified starts or generate one shared full reference.

```mermaid
flowchart LR
    I[Verified motion] --> A[Step-start strategy]
    I --> B[Experimental first-entry retry]
    I --> F[Independent full reference]
    A & B & F --> G[Event and trajectory gates]
    G --> H[Compare local errors and whole episodes]
    H --> D[Selected step-start strategy A]
```

Use one FP64 build and identical tolerances. Align events to reference entry. Compare absolute errors in normal and tangential impulses and pick work through the first 48 kHz interval and the following millisecond. Recompute from identical pre-entry states to separate local effects from history. Report grazing, missed crossings, failed trials and both-endpoints-outside traversals. Compare the two strategies against the [replacement gates](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates).

Pin cores and match optimizations. Warm each build and alternate at least five paired rounds without concurrent heavy workloads. Retain raw times, medians and spread for native and total elapsed time. Separate preparation, transfers and steady execution. Measure single and concurrent throughput, peak scratch space and the incremental cost of diagnostics separately.

Session diagnostics default off with no counters, timing or diagnostic allocation. Exclude diagnostics from physical state, snapshots and archives. For successful calls divide distinct samples needing full recovery by distinct samples attempting elimination. Report an empty denominator as unavailable. Separate failed calls, first-entry retries, planned subdivisions and backend changes. Record recovery reason, consecutive run length, contact status, retries per attempt, full-interval trials, actual mechanical substeps, propagations, port iterations, recovery time share, sample time quantiles and peak. Check isolation across sessions and identical results with diagnostics enabled.

The [production session](strings.md#coupled-block-execution) uses only FP64 strategy A. Strategy B and forced full solves belong to isolated experiments. Three tests address different risks. Replay checks reproducibility, energy accounting checks the work budget, and refinement measures changes in the waveform.

## Paired results

Qualify the live A session through its default first render, including lazy initialization in elapsed and native time. Compare diagnostic runs against the uninstrumented signal and final state. Select B explicitly only for experimental comparisons.

The [accuracy observations](../../../../../tests/envs/port_accuracy_observations.json) and [timing rounds](../../../../../tests/envs/port_timing.json) identify the tested DLL by SHA-256. Requalify changed builds. Both policies passed 220 block audits and matched all four release samples. For default A the relative pressure error was 0.07347%, peak absolute phase error was 0.0009011 rad and maximum relative pluck work error was 0.0001737%. Peak absolute tail error was about 1.25 nPa.

| Windows Release, diagnostics off | Native median (s) | Session median (s) |
| --- | ---: | ---: |
| Frozen midpoint | 3.786 | 8.266 |
| Default A | 3.203 | 3.291 |
| Experimental B | 3.199 | 3.284 |

Over five paired rounds, default A used 84.59% of the baseline native time and 39.81% of its session time by median. The measurements compare the two builds as configured. Native time sums synchronous library calls. Session time also includes slicing, block audits and pressure assembly. Default A includes lazy calibration and compilation, while B and both diagnostic runs prepare their models before timing. These results combine solver, setup and runtime differences. The process working set includes earlier runs, and the single-block Python allocation trace excludes native scratch allocations.

Each policy had zero recoveries among 1,051,157 port samples. B repeated four entry samples. From identical opening states at all four entries, B reduced normal impulse and pick work errors in the first interval but slightly increased tangential impulse error. Over the following millisecond, B reduced normal impulse and work errors in three events and tangential impulse error in one. The mixed impulse results support retaining A without first-entry retries. Replay matched pressure, selected interval evidence and terminal state with alternating widths and randomized checkpoints. The irregular replay included single samples near contact edges and compared diagnostic decisions.

### Windows reproduction

Use the project Python environment and Visual Studio 2026 Release builds with strict floating point and /O2. The historical DLL uses TBB off and the production build uses TBB on. Use absolute paths for the placeholders below.

1. Prepare a separate checkout of `2814d28a` at `FREEZE` under `C:/temp/SenseTwin/`. Supply its original recording at `outputs/pbr_acoustic_preview/empirical/a05_tuned/final/seed42/strict_audio.npz`. Configure its native sources with `-DPBR_ENABLE_TBB=OFF` and build `pbr_principled` in `FREEZE/port-2814a/build`. From that checkout run `python -m tests.envs.graph_reference_grid GRID 16` with `FREEZE/fg-check-2814/grid` as `GRID`. Keep this reference read-only during qualification.
2. From the current root run `cmake -S sensetwin/sensors/audio/pbr_engine/native -B build/session -DPBR_ENABLE_TBB=ON -DTBB_DIR=TBB_CMAKE -DFETCHCONTENT_SOURCE_DIR_EIGEN=EIGEN` with the oneTBB CMake package directory and Eigen 3.4.0 source directory. Run `cmake --build build/session --config Release --target pbr_principled`. Set `PBR_NATIVE_LIB` to the absolute `build/session/Release/pbr_principled.dll`.
3. Run `python -m tests.envs.port_accuracy FREEZE tests/envs/port_accuracy_observations.json`. A child process verifies the historical opening states against the fine trajectory. The main process tests default A and experimental B with the same expanded drive.
4. With psutil and logical CPUs 2 and 4 available, run `python -m tests.envs.port_timing FREEZE`. Each worker checks the expanded drive hashes. The record includes warmup and five alternating rounds. Session times cover slicing, audits and pressure assembly. Input expansion and session construction precede timing. Default A includes two initialization calls in addition to the 220 render calls. Diagnostic runs (marked +) and B select their configuration before timing. Concurrent and memory trials run separately. Remove any temporary checkout created for reproduction.

### Exact rest and exterior evaluation

On the recorded seed 42 shared bridge, [both optimizations](strings.md#exact-rest-and-exterior-evaluation) together reduced median native time by 19.33% and session time by 18.88% relative to FP64 strategy A at `2475b6dd`. These serial measurements cover this drive, model and machine only. Other models, drives, concurrent sessions and live GPU episodes need separate measurements.

| Build | Native median (s) | Native MAD (s) | Session median (s) | Session MAD (s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline A | 3.18746 | 0.00300 | 3.28405 | 0.00432 |
| Exact rest only | 2.78618 | 0.00008 | 2.87945 | 0.00073 |
| Exterior only | 2.91360 | 0.00140 | 3.00815 | 0.00123 |
| Combined | 2.57134 | 0.00148 | 2.66412 | 0.00110 |

Adding exact rest preserved pressure, every interval row, terminal state including pending arrivals and all diagnostic decisions excluding timers byte for byte, both with and without the exterior change. A separate instrumented rest build counted 166,565 skipped solves over 1,056,000 samples in 4,800-sample blocks. The exterior change altered rounding in pressure, interval rows and state. Diagnostic decisions matched across all four builds, with zero forced samples and zero recoveries among 1,051,157 port samples.

All builds passed 220 independent balances and the [replacement gates](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates). Against the same 768 kHz full solve, the combined build matched all four release indices. Relative pressure L2 error was 0.07347% (limit 0.1%), maximum absolute phase error was 0.0009011 rad (limit 0.001 rad) and maximum relative pluck work error was 0.0001737% (limit 0.001%). Peak absolute balance residual was 5.16 × 10⁻¹⁴ J. Peak absolute pressure error over the last two seconds was 1.25 nPa despite 21.17% relative L2 error. The combined build passed 244 targeted tests.

#### Reproducing the four builds

Use the [Windows setup](#windows-reproduction) for the historical reference and four separate x64 Release builds with MSVC 19.52.37029.0, `/O2 /fp:strict` and oneTBB 2023.2 enabled. Start each build at `2475b6dd`. Apply only the indicated changes from this revision in the native source directory.

| Build | Source changes | Measured DLL SHA-256 |
| --- | --- | --- |
| Baseline A | None | `7e8bfe2290b1f1e1b40ea8817a07f2859b66f8d6dfe58168760fbbd77ca577bd` |
| Exact rest only | `response_drive.cpp` and `response_rest.hpp` | `1955d713c35e92c652b0400904e89eb305c842bd8c9f8117d38b45b6c5269bf8` |
| Exterior only | `string_air.hpp` | `266e8ca5a33682d115b7eda5994e7af153893323c3e136bbe17adea9d4cd1e4b` |
| Combined | All three files | `4d48ec90c28a6e8eac0856dfeb02f9d079a5c2fb075b0bed1972c7bc1b139d6d` |

1. In separate processes select each DLL with `PBR_NATIVE_LIB`. Use [port_accuracy](../../../../../tests/envs/port_accuracy.py) to compare A against the verified 16× grid and four reference openings. Hash pressure, concatenated interval rows, terminal state and non-timing decisions separately. To reproduce the skip count, mark each skipped interval in a diagnostic timer column in a separate rest build and count marked rows.
2. Replay with alternating 200 and 1,600 samples, then 1,499 and 227 with single samples around contact edges. Supplement randomized checkpoints with checkpoints at each force transition. Both replays matched pressure, selected interval evidence and final state exactly within each build. The second also matched diagnostic decisions. [Archive replay](#episode-reproduction) matched pressure for solo and shared configurations.
3. Use [port_timing](../../../../../tests/envs/port_timing.py) to launch one A worker per build on logical CPU 2 (Intel family 6, model 198, stepping 2) with diagnostics off. Run serially in table order for warmup and the first measured round, then reverse order each round for five paired rounds total. Check every pressure hash against that build’s accuracy run. Include lazy initialization and all 220 renders. Report each median and median absolute deviation (MAD) excluding warmup.

## Episode reproduction

Run from the repository root with the project Python environment. The [seed 42 fixture](../../../../../tests/envs/fixtures/seed42.npz) contains 22 seconds of blade and shaft motion. Set `PBR_NATIVE_LIB` to the current Release build of `pbr_principled`. Run `python -m tests.envs.benchmark_graph_a05` for both [A05 configurations](../../../../envs/sim2real_bench/aud05.md#instrument-graph). The benchmark checks each 4,800-sample block, then requires identical pressure after archive restore with alternating 200- and 1,600-sample blocks.

```mermaid
flowchart LR
    D[Verified motion] --> P[Native FP64 strategy A]
    P --> R[Restore from the current archive]
    R --> B[Replay with alternating block sizes]
    P & B --> E[Compare pressure exactly]
    P & B --> A[Independent work audit per block]
```

## Historical experiments

Use checkout `2814d28a` and the original recording for the remaining grid and diagnostic instructions. The dedicated force-gradient and profiling scripts belong to that revision.

For the shared bridge on Windows, choose a fresh absolute temporary directory `ROOT` under `C:/temp/SenseTwin/`. Run `python -m tests.envs.graph_reference_grid ROOT N` separately for each of 1, 2, 4, 8 and 16 subdivisions. Each process builds its own solver with CMake. Run `python -m tests.envs.graph_reference ROOT` to regenerate the [grid observations](../../../../../tests/envs/graph_reference_observations.json), then remove the temporary directory.

Each grid keeps 13 spans per string and linearly interpolates the same drive. The 768 kHz run is a numerical time reference for this spatial model. At 48 kHz the peak absolute block residual was $3.06\times10^{-17}$ J. All four releases matched the reference to the receiver sample, yet the first half-second after each release showed a phase lag of 0.159 to 0.166 rad and a peak frequency shift of about -0.49 cents. Whole-episode pressure error in relative L2 fell from 9.79% at 48 kHz to 2.43% at 96 kHz. In the quiet final two seconds the 48 kHz error reached 37.9% in relative L2 with only 2.95 nPa peak absolute error. Energy balance alone cannot establish phase accuracy.

## Local rotations and force gradients

Trial 26 splits a smooth conservative system into exact local harmonic rotations and impulses from the residual potential $W$. In mass-normalized coordinates let $F=-\nabla W$. Two half rotations separate three impulses with weights $1/6,2/3,1/6$. The middle impulse uses the modified potential

$$
W_* = W - h^2\lVert F\rVert^2/48,\qquad
F_* = F + h^2 J_F F/24.
$$

Varying the sum of the two harmonic actions with these weighted potential terms gives the same impulses at the endpoints and the shared midpoint. Each conservative impulse is a potential gradient, so the composition is symplectic. Assemble the force from every saddle before taking the directional derivative. Otherwise a string misses the other strings' contribution through the bridge. Fourth-order accuracy assumes smooth conservative forces and exact subflows. Contact switching and the symmetric second-order damping split fall outside that result.

The driven diagnostic brackets each mechanical substep with dissipation. It interpolates nut travel, includes the gradient correction in the tuning effort and iterates pick and air reactions against the full audio interval. The [work audit](strings.md#work-during-tuning) uses the original stored energy, signed external work, actual heat and outgoing radiation. A symplectic conservative step can still leave a physical energy residual.

In the [driven FP64 run](../../../../../tests/sensors/pbr_engine/graph_driven_observations.json), 1, 2, 4 and 8 substeps each failed at least one block. Only 16 passed all 220 blocks, with a peak absolute residual of $7.65\times10^{-13}$ J. That run took 153.109 s for 22 s on a Core Ultra 7 265K including receiver and audit. The method remains diagnostic. The shorter failed runs provide no whole-episode timing comparison.

## Pressure on the same spatial grid

The [seed 42 comparison](../../../../../tests/envs/graph_candidate_observations.json) uses the same 13 spans per string and 48 kHz receiver for all three runs. The 16-step candidate refines mechanics while keeping contact and air at 48 kHz. The 768 kHz reference refines all three. Each run passed all 220 work audits.

| Pressure against the 768 kHz reference | Full 22 s relative L2 | Final 2 s relative L2 | Final 2 s peak error | Phase difference across four releases |
| --- | ---: | ---: | ---: | ---: |
| Historical midpoint | 9.79% | 37.9% | 2.95 nPa | âˆ’0.166 to âˆ’0.159 rad |
| 16-step candidate | 0.0714% | 26.1% | 1.30 nPa | +0.00060 to +0.00078 rad |

The candidate's release peaks shifted by less than 0.002 cents. Its phase agreement on this episode does not establish accuracy for other drives. The quiet tail still shows substantial relative error.

## Diagnostic build and precision

On Windows configure a separate temporary build with `cmake -S sensetwin/sensors/audio/pbr_engine/native -B BUILD -DPBR_BUILD_GRAPH_BENCH=ON -DPBR_ENABLE_TBB=OFF` and run `cmake --build BUILD --config Release --target graph_bench`. Substitute `BUILD/Release/graph_bench.dll` for `DLL` below. Use the test library only with the supplied trusted array builders. Remove the temporary build after use.

- Before removing the grid directory, run `python -m tests.envs.graph_candidate ROOT DLL` with the 1- and 16-subdivision results to regenerate the pressure comparison.
- Run `python -m tests.sensors.pbr_engine.graph_driven_trials DLL 1 2 4 8 16` with the seed 42 input for the driven audit.
- Run `python -m tests.sensors.pbr_engine.graph_bench_trials DLL` for [dry scaling trials](../../../../../tests/sensors/pbr_engine/graph_bench_observations.json) from one to sixteen strings.
- Set `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 and run `python -m tests.sensors.pbr_engine.graph_profile DLL` to regenerate the [dry pair profile](../../../../../tests/sensors/pbr_engine/graph_profile_observations.json). The timing scripts pin specific logical CPUs. Check their availability before comparing runs.

The dry tests omit the pick, air and receiver. Mixed precision keeps the rotating state in FP64 and evaluates residual forces and gradients in FP32. For 15 paired 4,800-sample batches on logical CPU 2 after one warmup, FP32 gave 1.001 times FP64 throughput and mixed precision gave 0.892 times. Batch timing excludes Python packing and unpacking. These observations establish no end-to-end speed gain or driven FP32 accuracy.

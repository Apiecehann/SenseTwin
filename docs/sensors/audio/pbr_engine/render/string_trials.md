# String integration and precision trials

## Replacement experiment

Freeze source, binaries, build flags, calibration and input provenance before comparison. Extract seed42 motion there without transferring old solver state or pressure. Verify the initial state and all 1,056,000 samples against the same source with at most 1e-18 m absolute active-string travel error. Recollect only if source motion cannot be verified. Reuse a reference only after checking the model, integration method, clock, alignment and receiver. Recompute missing events from verified starts or generate one shared full reference.

```mermaid
flowchart LR
    I[Verified motion] --> A[Step-start strategy]
    I --> B[First-entry retry strategy]
    I --> F[Full reference]
    A & B & F --> G[Event and trajectory gates]
    G -->|Neither passes| H[Retain baseline]
    G -->|At least one passes| D[Review and choose]
```

Use one FP64 build and identical tolerances. Align events to reference entry. Compare absolute errors in normal and tangential impulses and pick work through the first 48 kHz interval and the following millisecond. Recompute from identical pre-entry states to separate local effects from history. Report grazing, missed crossings, failed trials and both-endpoints-outside traversals. Recommend the sole passing strategy or, when both pass, B only for repeatable local improvement without whole-run degradation. Present conflicting results for review against the [replacement gates](../../../../envs/sim2real_bench/aud05_validation.md#replacement-gates).

Pin cores and match optimizations. Warm each build and alternate at least five paired rounds without concurrent heavy workloads. Retain raw times, medians and spread for native and total elapsed time. Separate preparation, transfers and steady execution. Measure single and concurrent throughput, peak scratch space and the incremental cost of diagnostics separately.

Session diagnostics default off with no counters, timing or diagnostic allocation. Exclude diagnostics from physical state, snapshots and archives. For successful calls divide distinct samples needing full recovery by distinct samples attempting elimination. Report an empty denominator as unavailable. Separate failed calls, first-entry retries, planned subdivisions and backend changes. Record recovery reason, consecutive run length, contact status, retries per attempt, full-interval trials, actual mechanical substeps, propagations, port iterations, recovery time share, sample time quantiles and peak. Check isolation across sessions and identical results with diagnostics enabled.

The [production session](strings.md#coupled-block-execution) keeps its FP64 midpoint solve. Three tests address different risks. Replay checks reproducibility, energy accounting checks the work budget, and refinement measures changes in the waveform.

## Paired results

The [accuracy observations](../../../../../tests/envs/port_accuracy_observations.json) and [timing rounds](../../../../../tests/envs/port_timing.json) identify the tested DLL by SHA-256. Requalify changed builds. Both policies passed 220 block audits and matched all four release samples. Relative pressure error was about 0.0735%, peak phase error below 0.000901 rad and maximum relative pluck work error below 0.000174%. Peak absolute tail error was about 1.25 nPa.

| Windows Release, diagnostics off | Native median (s) | Session median (s) |
| --- | ---: | ---: |
| Frozen midpoint | 3.740 | 8.103 |
| A | 3.185 | 3.267 |
| B | 3.171 | 3.253 |

Each policy had zero recoveries among 1,051,157 port samples. B repeated four entry samples. From identical opening states at all four entries, B reduced normal impulse and pick work errors in the first interval but slightly increased tangential impulse error. Over the following millisecond, B reduced normal impulse and work errors in three events and tangential impulse error in one. These results give no consistent reason to switch the default. Replay matched pressure, selected interval evidence and terminal state with alternating widths and randomized checkpoints. The irregular replay included single samples near contact edges and compared diagnostic decisions.

### Windows reproduction

1. Prepare an isolated checkout of `2814d28a` at an absolute `FREEZE` under `C:/temp/SenseTwin/`. Supply the original v4 recording at `outputs/pbr_acoustic_preview/empirical/a05_tuned/final/seed42/strict_audio.npz` there. Build Release in `FREEZE/port-2814a/build`. In that checkout run `python -m tests.envs.graph_reference_grid GRID 16` with the absolute `FREEZE/fg-check-2814/grid` as `GRID`.
2. From the current root run `python scripts/build_native.py --build-dir build/session --config Release`. Set `PBR_NATIVE_LIB` to the absolute `build/session/Release/pbr_principled.dll`. Run `python -m tests.envs.port_accuracy FREEZE tests/envs/port_accuracy_observations.json`. A child process verifies the historical opening states against the fine trajectory.
3. With psutil and logical CPUs 2 and 4 available, run `python -m tests.envs.port_timing FREEZE`. This rewrites the timing record after warmup and five alternating rounds. Workers verify expanded drive hashes. Session times include slicing, auditing and pressure assembly but exclude preparation and drive expansion. The plus suffix marks diagnostics enabled. Concurrent and memory trials are separate. Remove the temporary checkout and builds under it after use.

## Episode reproduction

Run from the repository root with the project Python environment. The [seed 42 fixture](../../../../../tests/envs/fixtures/seed42.npz) contains 22 seconds of blade and shaft motion. Set `PBR_NATIVE_LIB` to the current Release build of `pbr_principled`. Run `python -m tests.envs.benchmark_graph_a05` for both [A05 configurations](../../../../envs/sim2real_bench/aud05.md#instrument-graph). The benchmark checks each 4,800-sample block, then requires identical pressure after archive restore with alternating 200- and 1,600-sample blocks.

```mermaid
flowchart LR
    D[Recorded boundaries] --> P[Production midpoint]
    P --> R[Restore and change block sizes]
    P & R --> E[Compare pressure exactly]
    D --> G[Refined midpoint grids]
    G --> M[Mean exterior speed per audio interval]
    M --> F[Common receiver filter]
    F --> C[Compare phase and pressure across grids]
    D --> T[Driven force gradient trial]
    T & P & G --> A[Independent work audit per block]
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
| Production midpoint | 9.79% | 37.9% | 2.95 nPa | âˆ’0.166 to âˆ’0.159 rad |
| 16-step candidate | 0.0714% | 26.1% | 1.30 nPa | +0.00060 to +0.00078 rad |

The candidate's release peaks shifted by less than 0.002 cents. Its phase agreement on this episode does not establish accuracy for other drives. The quiet tail still shows substantial relative error.

## Diagnostic build and precision

On Windows configure a separate temporary build with `cmake -S sensetwin/sensors/audio/pbr_engine/native -B BUILD -DPBR_BUILD_GRAPH_BENCH=ON -DPBR_ENABLE_TBB=OFF` and run `cmake --build BUILD --config Release --target graph_bench`. Substitute `BUILD/Release/graph_bench.dll` for `DLL` below. Use the test library only with the supplied trusted array builders. Remove the temporary build after use.

- Before removing the grid directory, run `python -m tests.envs.graph_candidate ROOT DLL` with the 1- and 16-subdivision results to regenerate the pressure comparison.
- Run `python -m tests.sensors.pbr_engine.graph_driven_trials DLL 1 2 4 8 16` with the seed 42 input for the driven audit.
- Run `python -m tests.sensors.pbr_engine.graph_bench_trials DLL` for [dry scaling trials](../../../../../tests/sensors/pbr_engine/graph_bench_observations.json) from one to sixteen strings.
- Set `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 and run `python -m tests.sensors.pbr_engine.graph_profile DLL` to regenerate the [dry pair profile](../../../../../tests/sensors/pbr_engine/graph_profile_observations.json). The timing scripts pin specific logical CPUs. Check their availability before comparing runs.

The dry tests omit the pick, air and receiver. Mixed precision keeps the rotating state in FP64 and evaluates residual forces and gradients in FP32. For 15 paired 4,800-sample batches on logical CPU 2 after one warmup, FP32 gave 1.001 times FP64 throughput and mixed precision gave 0.892 times. Batch timing excludes Python packing and unpacking. These observations establish no end-to-end speed gain or driven FP32 accuracy.

# Acoustic Engine Regression Baseline

The existing baseline is pinned as reference PCM with a same-process determinism check and exact float32 comparison. The completed oneTBB refactor adds double mathematical equivalence for serial/scheduled agreement: analytic/reference tolerances and physical invariants determine agreement, not bitwise equality. Existing golden buffers remain unchanged. Final-state evidence is dated **2026-12-17**. The uniform-push, v4 distributed-impact and v3 real-render sections are explicitly historical records; the current [v6 physical policy and final v8 audio-special acceptance](#current-v6-physical-policy-final-v8-audio-special-acceptance) are defined separately below.

Ordinary canaries retain their exact `golden_v10` gate and strict peak-headroom checks. The legacy/statistical authored `group_impact` path has a separate final representation contract: after all complete interval clips are summed, one pressure budget enforces `radiated ≤ input`, finite float32 samples and a final normalized PCM bound of `[-1, 1]`. That representation bound does not relax, clip or normalize ordinary canary output. Real external SDT remains unverified; the stub bridge and instrumented mutation coverage pass. The physical 562 Hz measurement remains pending.

Historical v8 → v9 telemetry correction: applying the rail telemetry pose to its radiating faces moved `guide` by `max_abs_diff = 0.147549` in the reviewed v8 → v9 record. The correction removes the unsupported sustained-contact path when measured preloads are missing, so the rail canary uses the two-body path. The former three `guide` failures against `golden_v8` are superseded by the corrected `golden_v9` baseline; they are not current failures or expected failures. The follow-up H3 correction replaces the reviewed v9 buffers in place and moves four canaries, as recorded below. Modal frequencies, mode counts, port maps, pickups and contact-law inputs remain in their local object coordinates; only the group-frame face position and normal move.

## What is pinned

| Item | Location | Content |
|---|---|---|
| Golden buffers | `tests/sensors/pbr_engine/data/golden_v10.npz` | Eleven one-assumption canary renders as float32 PCM plus a JSON metadata block. The reviewed v10 buffers incorporate the shape-aligned modal-inertia corrections recorded below and supersede v9. `golden_v9.npz` stays unchanged as the immediate v9 → v10 movement reference, `golden_v8.npz` as the v8 → v9 telemetry reference, `golden_v7.npz` as the wood shear-axis reference, `golden_v6.npz` as the historical boundary/vessel migration reference, and `golden_v4.npz` as stage 2's reference. |
| Comparator | `tests/sensors/pbr_engine/golden.py` | `GOLDEN_VERSION`, `ATOL = RTOL = 1e-6`, `render_canaries`, `compare`, `assert_matches`. The ordinary-canary gate in `test_golden_regression.py` additionally requires exact float32 sample equality. |
| Canary definitions | `tests/sensors/pbr_engine/fixtures.py` | `canary_observations()` and `golden_observations()` build the observations the buffers come from. |
| Dependency pins | `sensetwin/sensors/audio/pbr_engine/constraints.txt` | Exact `numpy`, `scipy` and `soundfile` versions used to record the baseline. |

Tolerance policy: the shared comparator checks `max |actual - want| <= atol + rtol * max |want|` for each buffer and remains available for diagnostic and historical movement checks. The current pre-refactor ordinary-canary gate in `test_golden_regression.py` requires exact float32 sample equality against `golden_v10`; this records existing source behavior, not the approved refactor's acceptance policy. Refactor acceptance uses double mathematical equivalence under the recorded criteria below, with existing goldens unchanged. Any intentional physics change must still be measured and explained before a future baseline is re-recorded.

WP0 changed documentation only. The automatic-contact implementation phases leave the dependency constraints and golden buffers untouched. The later reviewed physics repairs record their intentional canary movement before upgrading the baseline to v10.

## oneTBB refactor: recorded acceptance

<a id="onetbb-refactor-recorded-acceptance"></a>

Recorded **2026-12-13** on the final production libraries. The acceptance rows below describe implemented contracts and the evidence that passed. Historical results elsewhere in this file describe earlier trees and do not substitute for these final results.

| Area | Status | Recorded evidence |
|---|---|---|
| Native ABI cutover | **Passed** | Production `pbr_principled` and `pbr_sdt` each export exactly `sdt_pbr_run_jobs(const PbrJob*, int, const PbrBatchOptions*, int32_t*)`; all 13 legacy exports are removed. Separate instrumented/test-only entry points are not production exports. |
| Public Python contract | **Passed** | Renderer signatures, ordered float32 output shapes, metadata semantics and listener `ContextVar` set/reset behavior are covered by the full acoustic suite. |
| Python concurrency removal | **Passed** | Render execution has no Python thread pools or worker-count dispatcher; the architecture and full-suite gates pass. |
| Serial materialization | **Passed** | Listener-gain, registered-source and `ComponentRadiationCache`-dependent values are materialized on the caller thread; focused cache, listener and pulse-preparation tests pass. |
| Native-only tasks | **Passed** | oneTBB tasks execute native code only and do not call Python or access Python context. |
| Fixed dispatcher width | **Passed** | Native configuration compiles \(P=8\), with no Python runtime scheduler-width option; focused dispatch/wave tests pass. |
| Mode-block layout | **Passed** | Modes use fixed \(K=8\) blocks with a short final block; layout tests cover partial waves. |
| Wave admission | **Passed** | Each wave admits \(B=\min(8,\mathit{remaining\_blocks},\mathit{scratch\_admission})\) blocks. |
| Scratch and fallback | **Passed** | The default 256 MiB scratch cap deterministically selects serial fallback when admission is insufficient. The forced-fallback benchmark residual is **1.517779e-12**, below the **5e-12** limit (small case **2.049448e-14**). Process RSS is reported separately and is not evidence of this native scratch cap. |
| Ordered merge | **Passed** | Double-precision block partials merge in ascending block order; all final serial/TBB output comparisons are exactly zero. |
| Coverage | **Passed** | Audio, listener, modal-energy, streaming-summary and cumulative-work-checkpoint jobs use the generic dispatcher; all 20 benchmark correctness cases pass. |
| SDT policy | **Passed (stub scope)** | Pure-SDT batches run serially under one `SdtSession`; mixed batches reject before execution. The stub bridge gate passes. A real external SDT build/runtime remains **unverified**. |
| Transactional failure | **Passed** | Failure commits no audio, energy, summary or checkpoint output, leaves caller-visible buffers unchanged and reports the lowest failing descriptor index. |
| Numerical equivalence | **Passed** | Final nine-round serial/TBB benchmark: **20/20** correctness cases passed; every `max_abs` and `max_relative` difference was **0**. |
| Existing goldens | **Passed** | Existing golden files, including `golden_v10` and earlier versions, remain unchanged. |
| Build and release | **Passed** | Default CMake builds require auto-discovered oneTBB; production export checks accept exactly `sdt_pbr_run_jobs`; the release renderer builds through CMake. The optional SDT bridge still uses external SDT inputs. |
| Large-workload performance | **Passed** | Median speedup **3.045286x**; p95 across case speedups **4.516081x**. These are benchmark-case results, not per-kind guarantees. |
| Small-workload performance | **Passed** | Median speedup **1.000020x**; p95 **1.017462x**, within the approved 5% regression limit. |
| Clean-process deployment | **Passed** | Load/render passed in a clean process with `ONEAPI_ROOT` and `TBBROOT` unset and `PATH` empty, using staged `tbb12.dll`. |
| Physical validation | **Pending** | The real external SDT runtime and physical 562 Hz load-removal measurement remain outside automated acceptance. Stub bridge and instrumented mutation coverage pass. |

### Instrumented and test-only native exceptions

These are separate diagnostic surfaces, not additional production exports:

- With `PBR_ENABLE_PARALLEL_INSTRUMENTATION=ON`, native libraries additionally export `sdt_pbr_test_parallel_waves`, `sdt_pbr_test_parallel_fallbacks` and `sdt_pbr_test_parallel_max_active` for wave, fallback and concurrency observations.
- The SDT stub's `pbr_friction_instrumented` test library exports `SDTStub_ResetTrace`, `SDTStub_TraceCount`, `SDTStub_TraceAt`, `SDTStub_LastDspCount`, `SDTStub_LastVelocity` and `SDTStub_LastForce` alongside `sdt_pbr_run_jobs`. It verifies DSP calls and mutation rejection against the stub; it does not establish compatibility with a real external SDT revision.
- Focused native diagnostic executables are test targets, not shared-library production exports.

### Final acoustic suite (2026-12-13)

The full acoustic suite on the final TBB **D7 DLL**, invoked with `-n 0`, reported **2740 passed, 0 failed, 5 skipped, 256 warnings in 797.39 s**. This final result supersedes the historical 2026-12-12 checkpoint retained below. The five skips require externally distributed SDT fluid artifacts.

### Final serial/TBB benchmark (2026-12-13)

The final nine-round benchmark used the final serial and TBB **D7 DLLs**, prebuilt warmed inputs and alternating rounds. All **20/20 correctness cases** passed. Every serial/TBB `max_abs` and `max_relative` output difference was **0**, including audio, energy, summary and checkpoint outputs.

| Workload | Median speedup | p95 across case speedups |
|---|---:|---:|
| Large | **3.045286x** | **4.516081x** |
| Small | **1.000020x** | **1.017462x** |

The worst forced residual ratio was **1.517779e-12** against the **5e-12** limit; the small case was **2.049448e-14**. Process peak RSS was **1,295,241,216 bytes**. This is a whole-process measurement, not a measurement or proof of the 256 MiB native scratch cap. Speedups characterize the benchmark workload and do not promise the same ratio for every job kind.

## Historical uniform-push final acceptance (2026-12-15)

<a id="uniform-push-final-acceptance-2026-12-15"></a>

This section is a historical v3-benchmark record, not current v5 acceptance. The completed uniform-push optimization preserves the public renderer contract, exact graph radiation operator, legacy bridged-seam coverage, static-run reuse, native moving-geometry path and automatic pairwise energy ledger. Reuse is confined to per-render component builds and per-channel radiation-cache clones. There is no source coalescing, load quantization, or gain, event or source change. The architecture contracts are in [render preparation and channel execution](render/README.md#uniform-push-preparation-and-channel-execution), [component model reuse](physics/README.md#component-model-reuse) and [compact unsafe-seam projection](physics/README.md#compact-unsafe-seam-projection).

Three clean independent full benchmark processes used queue-first completion: result receipt ended timed work, followed by a 5-second cleanup grace outside the measured interval. Compile preparation was approximately **12.1–12.2 s**. All three runs passed all **9** Sonic Collide acceptance checks and completed within the **300 s** cap.

| Independent full benchmark | Elapsed (s) | Within 300 s | Nine checks |
|---|---:|---|---|
| 1 | **237.591736** | **Passed** | **All true** |
| 2 | **228.901103** | **Passed** | **All true** |
| 3 | **226.091547** | **Passed** | **All true** |

The fixed replay produced **3 events, 268 friction sources, 95 holds, 109 active and 159 silent sources**. Component compilation recorded **213 cache hits and 5 misses**. Each 48 kHz stereo WAV contained **865,600 samples**, with peak **-3.423119 dBFS**, full RMS **-53.236343 dBFS** and 25 ms non-overlap gated RMS **-33.107773 dBFS**; the three WAVs were byte-identical. The MP4 used H.264 video and AAC 48 kHz stereo audio, starting at **0 s** with duration **18.033333 s**. Final independent A/V verification passed **43/43 checks**. These are local fixed-artifact observations, not portable performance or calibration claims. Real external SDT and the physical 562 Hz measurement remain separate pending validations.

Final regression recorded **3322 passed, 19 skipped and 1 known pre-existing failure** in the PBR engine suite. The sole failure is the FP32 experiment's missing `radiation_moving_geometry_warp._attempt_inputs` helper, reproduced in isolation. The automatic-audio suite passed **384 tests**, PBR collection **13 tests**, and the benchmark lifecycle suite **15 tests**.

## Historical final v4 distributed-impact acceptance (2026-12-15)

<a id="final-v4-distributed-impact-acceptance-2026-12-15"></a>

This section is a historical schema-v4/v3-benchmark record, not current v5 acceptance. Recorded **2026-12-15** on the then-final production sources. The capture, benchmark reports and WAV were temporary evidence and were removed after recording; the default artifact under `outputs/sonic_collide_pbr_official_fixed/audio/` is historical and is not a current v5 fixture. Every metric and PASS/FAIL status below applies only to that removed capture and the historical benchmark gates.

| Area | Status | Recorded evidence |
|---|---|---|
| Artifact contract | **Passed** | Schema **v4 only**: pair summaries are width 23 and positive impact runs are width **17**, with name-keyed semantics. Earlier schemas and width-15/width-16 v4 layouts have no compatibility mapping. |
| Artifact ordering and endpoints | **Passed** | Readers require strictly increasing sample indices, capture sequences and adjacent sample times, and reject first/last endpoint metadata that disagrees with the actual batch sequence. Capture gaps remain explicit diagnostics rather than being interpolated away. |
| Per-run geometry and friction ownership | **Passed** | Each positive run maps through its own first-positive geometry, so a shape pair may migrate between port pairs across runs or captures. Within one capture, the earliest run owns the summary's friction measures once, with canonical port order breaking equal-start ties; same-port runs merge without duplicating friction, while later captures may split friction across migrated ports without resetting the impact latch. |
| Occupancy and capacity failure | **Passed** | Exceeding occupancy-substep capacity makes the drain reject and reset the accumulator; reset or a subsequent drain restarts the interval clock. Pair, contact-row or impact-run overflow marks publication incomplete and the automatic-contact runtime rejects that batch instead of publishing partial evidence. |
| Capture-entry censoring snapshot | **Passed** | Censoring eligibility uses the pair lifecycle state captured at batch entry, before that batch's candidates advance it. A subthreshold candidate in the same capture therefore cannot prove another candidate's peak-force entry; an earlier capture can establish that prior state. |
| Distributed impact measurement | **Passed** | A positive impact run measures cumulative normal impulse from its first positive substep through its first strict peak, excluding later decay; equal peaks retain the earliest substep. Uncensored impacts qualify from closing speed, measured rise impulse or peak normal force; left-censored peak-force-only evidence remains diagnostic. First-positive impulse alone no longer qualifies. |
| Peak force and strict validation | **Passed** | Peak normal force is the completed pair-substep peak impulse divided by the captured substep duration, so qualification is independent of simulation resolution. Offline joining requires finite positive duration and positive, consistent measures, and rejects peak force that disagrees with peak impulse/dt beyond float32-rounding tolerance. |
| CUDA Graph clock | **Passed** | The pair accumulator's device-resident substep counter advances inside the captured begin kernel. Replay accounts for **200 substeps per control step at 1/6000 s** without baked host indices, Python capture calls or Python launch wrappers. Drain/reset restart the interval clock without changing graph replay behavior. |
| Summary-only friction | **Passed** | Occupancy, normal/tangential impulse, dissipated friction work, slip and first-occupied geometry remain summary-derived, including non-positive and zero-impulse occupied substeps. The impact extension does not suppress or retune friction sources, events, materials, gains or acceptance thresholds. |
| Real 18 s capture | **Passed** | Final schema-v4 capture: **541 batches, 1099 pair summaries, 1406 impact runs and 7 events**, with **9 holds and 22 friction segments**, no capture gaps and no dropped evidence. All **7 closing witnesses are 0**. The required steel specimen → hardwood support event starts at **15.100333333333335 s**: rise impulse **0.01795497164130211 Ns**, rise duration **0.0015 s**, raw pair peak **14.947029 N**, applied pulse peak **11.969981 N**, uncensored. The applied peak is rise impulse divided by rise duration; the raw pair peak is the qualification witness. |
| Initial placement and grasp contacts | **Passed** | Specimen → table at **0.033333 s** and support → table at **2.8 s** are retained as qualifying initial-placement transients under the rise-impulse rule, with zero closing speed. Additional finger recontacts during the grasp are valid event-path evidence. No later emitted resting ripples occur after **15.100333 s**; no event suppression or retuning was applied. |
| Capture variability | **Recorded limitation** | Same-seed capture evidence varied between runs: an earlier capture produced **6 events and 1386 runs**, while the final capture produced **7 events and 1406 runs**. Three renders over the final artifacts were byte-identical. Render repeatability over fixed artifacts is not a claim of capture determinism. |

The benchmark entry point is `python scripts/benchmark_sonic_collide.py --render --artifacts <v4-capture-dir> --out <report.json> --wav-out <benchmark.wav>`. It emits `sensetwin.sonic_collide_benchmark.v3`, enforces the **300 s** worker cap and applies nine scene-acceptance checks to the encoded WAV, event evidence and energy audit. The final runs used explicit paths because the default artifact is historical.

| Independent full benchmark | Elapsed (s) | Peak RSS (B) | Within 300 s | Nine checks |
|---|---:|---:|---|---|
| 1 | **75.8471667** | **2,864,349,184** | **Passed** | **All true** |
| 2 | **78.3158979** | **2,864,779,264** | **Passed** | **All true** |
| 3 | **80.1677846** | **2,864,349,184** | **Passed** | **All true** |

Each run produced **7 events, 22 friction segments and 9 automatic holds**, with total energy **0.2539548966107394 J** and energy-balance residual **1.196959198423997e-16 J**. The 48 kHz stereo, 18 s WAV measured peak **-15.398134659 dBFS**, full RMS **-60.855313185 dBFS** and 25 ms non-overlap gated RMS **-41.833747166 dBFS**, inside the historical `[-50, -18]` dBFS gate. The three renders over the final artifacts were byte-identical.

### Final grouped verification

| Layer | Final recorded status |
|---|---|
| Audio | **383 passed** in the full final suite. |
| Focused PBR | **24 passed**. |
| Simulation/environment/runtime | Initial grouped run: **358 passed, 20 skipped, 1 failed**. The failure was the known Windows CUDA invalid-resource-handle error and the same test **passed in isolation**. Final grouped rerun: **359 passed, 20 skipped**, with no failures. |
| Snapshot fusion | Printed **19 passing dots**, then hit the known Windows `close_staging` teardown access violation. This is **not a clean pass**. |
| Graph, boundary and migration focused | Graph-focused suites passed; **273 boundary-focused** and **70 migration-focused** tests passed. The full final audio suite is the **383 passed** result above. |

## V5 streaming benchmark contract

Schema v5 replaces the historical whole-clip benchmark with lazy artifact readers, bounded contact windows, ordered telemetry and a stateful PCM16 render session. This subsection defines current acceptance; it does not inherit the historical v3/v4 PASS rows above.

```mermaid
flowchart LR
    V5["v4/v5 lazy artifacts"] --> APPLY["bounded streaming apply"]
    APPLY --> TEL["ordered telemetry<br/>motion · event · friction · cache"]
    APPLY --> RENDER["stateful window render<br/>exact declared clip length"]
    RENDER --> PCM["encoded PCM16<br/>per-channel hashes"]
    RENDER --> METRICS["scalar energy/activity/state metrics"]
    RENDER --> DET{"prior long-report<br/>PCM reference?"}
    DET -->|"no"| REPEAT["fresh-process repeat render<br/>isolated native/CUDA · temp · telemetry · PCM"]
    REPEAT --> PCM
    PCM --> GATE["v5 acceptance"]
    METRICS --> GATE
    TEL --> GATE
    FIXED["real fixed artifacts"] --> APPLY_ONLY["real 180 s apply-only repetition<br/>continuous clock · no render"]
    APPLY_ONLY --> LONG["warmed 180 s report<br/>working set + warmup"]
    LONG --> BOUND["18 s / 180 s boundedness"]
    GATE --> BOUND
    BOUND --> PUB["accepted full render only<br/>atomic WAV + report publication"]
```

| Contract | Current acceptance boundary |
|---|---|
| Motion evidence | v5 batches carry per-member start/end linear and angular motion; impacts require known closing/motion-change evidence, and sustained pushing emits `push_onset`. v4 remains readable without motion but cannot pass v5 impact detection. |
| Impact actuation semantics | Free-free primary collisions use rise/macro impulse and event-local passive momentum jump; actuated hand-object collisions use passive-object velocity change with rise tolerance. Post-peak tangential velocity need not align with the normal for the free-free primary collision. |
| Impact radiation | The physical direct-source ledger must contain at least one owner with direct radiation above `64 ε impact_cap_j`; every owner's reserved-modal plus direct energy must fit its own cap within numerical tolerance. Efficiency is diagnostic, with no fixed target band. Missing/malformed ledgers fail for positive impacts; zero impacts are not applicable. Reports aggregate scalar modal radiation, reserved modal energy, direct radiation, event energy, cap and actual efficiency without history. |
| Friction activity | Active friction spans at least two windows and one contiguous run, and active digital-silence fraction is at most 0.25. Active RMS and peak are reported as diagnostics, not loudness gates. |
| Energy and funding | Captured work, allowance, signed modal work, radiated/loss/vibration energy and residual remain distinct. Funding is three-state; zero or unavailable allowance fails when friction is required. |
| State and output ABI | Windows are consecutive and half-open; modal state crosses boundaries; output equals the declared sample count; report includes window count, state checksum, PCM identity and apply-manifest hash. |
| Memory | No benchmark-held history or full-array oracle. Warmed 18 s/180 s apply-boundary peak-RSS, working-set variation and working-set-versus-own-peak comparisons allow 64 MiB allocator noise. Render-boundary working set and process peak through rendering are reported separately and never substituted into the apply comparison. Older apply-only reports have an explicit compatibility path; older full-render reports without apply metrics fail closed. Cache bytes stay within the reported independent cache limits. |
| Cache retention | General cache at most 64 entries/64 MiB, pair plans at most 16 entries, facet plans at most 64 entries. Live telemetry or a validated render-manifest cache summary must provide entries, bytes and limits; missing evidence fails closed. |
| Provenance and determinism | Observation/contact/policy/code/input/apply/render/PCM identities must match. `per_channel_sha256` identifies primary-render channel bytes and `repeat_run_sha256` identifies repeat-render channel bytes; every supplied primary, repeat and long-reference list must agree. The repeat uses a fresh process with independent CUDA/native state, temporary files, telemetry and PCM, all removed after hash collection. Channel hashes differ and absolute correlation is below 0.999. |
| Apply-only long evidence | `--bounded-apply-seconds 180` repeats real fixed contact and observation artifacts on a continuous absolute clock, with exact target sample count, complete event/friction records, warmup and repetition. It is incompatible with `--render`, produces no WAV and does not claim a newly captured or synthesized 180 s scene. A WAV-free report may supply long-side resource evidence, but cannot replace the full-render boundedness, determinism and publication gates. |
| Execution evidence | Device count and fallback count are explicit. The worker cap is configurable through `--cap-seconds`, defaults to 300 s and is recorded in the report. The Windows benchmark requires the current Release native ABI rather than a stale build directory. |
| Failure publication | Failed or unaccepted runs publish no partial WAV and preserve an existing destination; accepted WAV and report replacement are atomic. |

Focused benchmark coverage exercises v5 acceptance, three-state funding, physical impact-ledger acceptance (low-efficiency positive direct success, near-zero direct failure, owner-specific caps, double-count/over-cap failure and zero-impact non-applicability), nested motion/event and friction telemetry with bounded diagnostics, canonical PCM hashing and format checks, same-stage boundedness/cache gates and comparison direction, cross-stage fallback rejection, fail-closed cache evidence, configurable caps, real-artifact repetition with absolute clocks and exact final sample bounds, report-level working-set/warmup evidence, WAV-free long-report compatibility, fresh-process repeat isolation, current-native selection, streamed manifest integrity, artifact binding and atomic publication. The final real-scene acceptance below is separate from that focused coverage. The pending physical 562 Hz measurement and real external SDT validation remain separate.

## Current v6 physical policy: final v8 audio-special acceptance

<a id="current-v6-physical-policy-final-v8-audio-special-acceptance"></a>

Recorded **2026-12-17** for the final v8 fixed artifacts under the benchmark's `v6_physical_acceptance_not_calibration` policy. The final integrated regression reported **656 passed in 62.23 s**, with one `torch.jit` `FutureWarning`, using `.venv\Scripts\python.exe -m pytest <paths> -q`. Its scope was `tests/sensors/audio`, the focused PBR files `test_automatic_listener_level.py`, `test_friction_modal_state.py`, `test_bounded_render_finalization.py`, `test_benchmark_sonic_collide_bounded*.py`, `test_benchmark_sonic_collide_events.py`, `test_render_driver_metrics.py`, `test_render_session.py` and `test_forced_device.py`, plus `tests/runtime/test_collect_pbr.py`; this is not an all-repository pass. The formal collection exited **0**, captured **540 frames at 30 fps (18 s)**, and generated `audio/rendered.wav`, `video_pbr.mp4` and `summary.json`. The episode ended at `max_steps_truncated`; successful collection and rendering are not a claim that the episode's task objective succeeded.

| Evidence | Final v8 result |
|---|---|
| Event and friction evidence | **5 `push_onset`, 0 impacts**; sustained positive friction was measured through **14–18 s**. |
| Captured friction work | **0.2777527168 J**, equal to the renderer allowance. Active friction occupied **6 windows in 1 contiguous run**, with active digital-silence fraction **0.1104583**. |
| Collection outputs | 48 kHz stereo WAV, **864,000 samples / 18.0 s**; encoded peak **-52.8078 dBFS**, full RMS **-77.5405 dBFS**. The MP4 measured **-70 LUFS**. These are unmastered outputs on the original physical scale, not loudness-calibrated delivery masters. |
| Automated audio-special boundaries | **Passed**: causal PCM response, event-evidence validity, PCM determinism, streaming boundedness and state ABI. |
| Repeat determinism | Primary and fresh-process repeat canonical per-channel SHA-256 lists match: `97ba8ed3a34d74db24552282076bd8e9b157daf551a74665c6e40bec91848e77`, `e8e14690d40ecaa3b9cabae55df2575bd278ea154f9f01d3b23a2b402e76f171`. |
| Primary bounded render | The render-plus-repeat run completed within the configured **600 s** cap. `streaming_render_validate_s` was **397.0694993 s**, including repeat rendering and audit; total report elapsed time was **487.0958529 s**. A single-pass render duration was not separately recorded, so completion below 300 s is not claimed. |
| 180 s apply-only repetition | **Passed** all five checks: **10 × 18 s**, **8,640,000 samples / 180 windows**, elapsed **836.1375701 s** within the **1800 s** cap. This is repeated fixed-artifact resource evidence, not a newly captured 180 s scene or a 180 s render. |

The MP4 loudness was measured from its first audio stream with `ffmpeg -hide_banner -nostdin -i outputs/sonic_collide_uniform_pbr_v8_final/video_pbr.mp4 -map 0:a:0 -filter_complex ebur128=peak=true -f null -`.

The bounded-render report records `ok = true` but `acceptance.passed = false`: `events_present = false` because this run is push-only, and `geometry_physical_realness = false` because capture geometry uses Capsule/AABB approximations. Therefore the benchmark withholds `rendered_benchmark.wav`; this does not invalidate the collection's `rendered.wav`. The passing audio-special evidence above does **not** constitute complete physical-v6 acceptance, which still requires qualifying impact events and physically real geometry. The historical v3 acceptance below remains a separate fixed-artifact record and does not supply those missing v6 conditions.

### Real 180 s apply-only evidence

The 180 s evidence path is a real apply-only repetition of the fixed contact and observation artifacts, not a fabricated 180 s artifact or render. A successful report must establish the requested duration through its exact sample clock and complete repetition, retain report-level working-set and warmup evidence, and pass apply-only acceptance within the configured worker cap. It may then serve as the long-side resource reference for a full render; the render must still pass its own boundedness and PCM determinism gates before publication.

**Historical v3 result: passed at that checkpoint, not current v6 evidence.** The reader-fixed real 180 s apply-only report in `outputs/sonic_collide_uniform_pbr_upright_v3/audio/benchmark_180s_apply.json` records `ok = true`, `acceptance.passed = true` with all five checks true, and `within_cap = true` (`render = false`, `wav_out = null`). Elapsed time was **1346.5646545 s** within the **1800 s** cap; peak RSS was **1,228,148,736 B** and report-level working set was **1,167,732,736 B**, with warmup complete. The exact sample clock produced **8,640,000 samples across 180 windows** from **10 × 18.0 s cycles** of the **18.0333 s** source. Repetition retained **610 records: 80 events and 530 friction records, including 30 `push_onset` records**. This is apply-only resource and repetition evidence, not render listening evidence or final render/publication acceptance. The historical v3 18 s render below supplies that checkpoint's separate boundedness, PCM determinism and atomic publication evidence; the [current v8 audio-special record](#current-v6-physical-policy-final-v8-audio-special-acceptance) supplies the current fixed-artifact evidence.

### Historical v3 real-render acceptance (2026-12-16)

<a id="current-v3-real-render-acceptance"></a>

The v3 name identifies a historical fixed-artifact/render generation; its benchmark report remains schema v5. Recorded **2026-12-16** after the five audibility corrections below, `outputs/sonic_collide_uniform_pbr_upright_v3/audio/benchmark_final_18s.json` records `ok = true`, `acceptance.passed = true` with every acceptance check true, and `within_cap = true` under the then-current v5 policy. This is not current v6 physical acceptance. The [real-scene composition contract](render/README.md#real-scene-modalstatistical-composition) owns how the impact and friction paths coexist without sharing energy budgets.

| Evidence | Recorded result |
|---|---|
| Event classification | **5 impacts + 3 sustained pushes** |
| Impact energy | **3 `impact_direct` owners**; modal radiation **7.503027528746873e-7 J**, direct radiation **1.321312738174571e-7 J**, total impact radiation **8.824340266921444e-7 J**. Impact input **5.489061704913758e-4 J**, physical loss **5.480237364645761e-4 J**, remaining unradiated impact energy **1.071316704783368e-16 J**. |
| Impact cap and balance | Event energy and aggregate impact cap **0.009502906238369548 J**; every owner's reserved-modal plus direct energy fits its own cap. Actual impact efficiency **9.28593847563361e-5** is diagnostic. Overall energy-balance residual **0 J**. |
| Friction level and energy | Active friction RMS **-37.979312913534 dBFS**; friction radiated energy **1.1077148567199158e-5 J**. Active RMS remains diagnostic rather than a loudness gate. |
| PCM and determinism | **865,600 samples**, 48 kHz stereo; encoded peak **-17.40841740477151 dBFS**, channel correlation **0.5384479856347502**. Fresh-process repeat and primary canonical per-channel SHA-256 lists match. |
| Streaming boundedness | **Passed**; apply working set **1,128,112,128 B short / 1,167,732,736 B long**, apply peak RSS **1,186,250,752 B short / 1,228,148,736 B long**. |
| Resources | Elapsed **428.8917558999965 s** within the **900 s** cap; process peak RSS **1,572,274,176 B**, render-boundary working set **1,428,852,736 B**. Cache use **49,776,896 B / 134,217,728 B**, **13 / 88 entries**, with **5 / 16 pair plans** and **5 / 64 facet plans**. |
| Long-side evidence | The recorded [180 s apply-only report](#real-180-s-apply-only-evidence) remains valid: all five checks true, **1346.5646545 s** within **1800 s**, with the long-side values used above. |
| Accepted WAV | `outputs/sonic_collide_uniform_pbr_upright_v3/audio/rendered.wav` |
| WAV SHA-256 | `649ceb0e74c55b9b2c8051d611c4a09068ba6a5ced4611f4d64b7b37d923a2d8` |

This acceptance covers the model-prephysical/reference-audio path. It is not proof of WorldSonus post-processing listening quality; the existing `physical.wav` model input and final WorldSonus `rendered.wav` post-processing path remain separate. The [run7 record](#historical-v5-real-render-acceptance-run7-2026-12-15) below is retained only as historical evidence from before physical direct-source ledger acceptance.

The accepted transition is an engineering result: membership changes are deterministic, bounded and energy-closed. Earlier listening feedback reported random friction level drops and no perceived metal-to-wood switch. The latest corrections address identified texture and level-stabilization mechanisms, but no new independent listening report confirms subjective metal-to-wood discrimination. Transition strength remains a listening-quality limitation of the current render.

### Audibility corrections in the accepted render

The final render includes five intentional physics/rendering corrections. They change the fixed-artifact result, not the v5 acceptance thresholds or the ordinary `golden_v10` canaries.

| Correction | Root cause | Implemented contract |
|---|---|---|
| `600cf88` non-periodic friction texture | Texture stations and grain were indexed modulo 16,384 samples. At 48 kHz the repeated field imposed a **2.9296875 Hz** low-frequency amplitude modulation. | Texture and grain now evaluate the deterministic source process at absolute sample indices with local context. There is no tile boundary or wrapped grain field, and bounded slices remain independent of window order and seeking. The repeated correlation is removed from the signal rather than hidden by a gain or limiter. |
| `da46bb6` contact-membership transition | Independent friction textures were summed without representing a measured contact-set change. A metal contact becoming metal plus wood could switch texture membership abruptly, and the committed PCM energy then disagreed with the per-pair radiation ledger. | Active membership comes from measured power, load and slip together. Entering and incumbent contact states crossfade over measured onset/duration; the mixed signal is projected to actual PCM and rebalanced against each pair's allowance. Producer records and contact lifecycle remain unchanged. The later `d8c2971` correction replaces the initial energy/peak cap with the cumulative committed-core allowance contract below. |
| `f7de591` rigid solid radiation | Opt-in solid vector-traction translations and yaw had nonzero mechanical pickup maps but silent apertures and zero radiation resistance. In particular, a `block_ty` side impact could do modal work without a physical radiation path. | The two in-plane translations now radiate through their physical piston-pair faces and yaw through its torsion face, with matching generalized inertia. Driven rigid coordinates share the same coherent aperture and radiation-resistance contract as the existing heave and tilts; the default non-vector solid bank is unchanged. |
| `ec5381b` unipolar amplitude texture | Squaring signed asperity detail with `sign(x) * abs(x) ** 2` created deep near-zero valleys, making the random friction texture intermittent and contributing to reported level dropouts. | Signed filtered asperity detail is preserved inside a positive amplitude envelope around unity, bounded by the measured grain depth. The absolute-index process, source seed and slice independence are unchanged; no gain or limiter hides the former squared zero valleys. |
| `d8c2971` running friction level stabilization | Per-window RMS normalization and unweighted membership could lower a source when a lower-level window or contact set changed, while repeated nearby entries restarted the same cohort transition. | Active membership uses measured power, load and slip. Nearby arrivals share a measured-span cohort; membership weights use compressed measured-power shares. Per-source centered RMS accumulates squared sum and sample count across windows, with bounded causal high-pass state at the measured contact timescale. Actual committed-core PCM energy is debited against cumulative per-source, per-pair and total allowance, including release-held samples. |

The architecture, texture and transition invariants are owned by [real-scene composition](render/README.md#real-scene-modalstatistical-composition), [non-periodic statistical texture](render/README.md#non-periodic-statistical-texture), [running RMS normalization](render/README.md#running-rms-normalization) and [contact-membership transitions](render/README.md#contact-membership-transitions). The solid coordinate-to-face mapping is owned by the [assembly graph](physics/assembly_graph.md#rigid-solids-can-carry-vector-traction) and [complex radiation contract](physics/radiation.md#rigid-solid-vector-traction).

## Historical v5 real-render acceptance (run7, 2026-12-15)

Run7 is a historical real-scene record from before physical direct-source ledger acceptance; its numbers and PASS status do not establish current impact-radiation acceptance. The capture contains **3 impacts and 1 sustained push**; the measured metal-wood impact occurs at **15.2411667 s**, not the earlier estimate of 13.4 s. Captured source work, captured work and renderer allowance are each **0.148243 J**, the energy-balance residual is **0 J**, and channel correlation is **0.3385**, below the `0.999` near-duplicate limit. Warmup and final runs have identical canonical per-channel PCM hashes; the final WAV SHA-256 is `83563140255236baaf75d833ba4896c2a07c23f810558b48bcf92c4d6bc1e4fa`. Render time is approximately **243 s**, with peak RSS approximately **1609 MiB**.

| Evidence | Recorded result |
|---|---|
| Event classification | **3 impact + 1 push** |
| Measured metal-wood impact time | **15.2411667 s** |
| Source / captured / allowance work | **0.148243 J** each |
| Energy-balance residual | **0 J** |
| Channel correlation | **0.3385** |
| Determinism | Warmup and final canonical channel PCM hashes match |
| WAV SHA-256 | `83563140255236baaf75d833ba4896c2a07c23f810558b48bcf92c4d6bc1e4fa` |
| Render resources | Approximately **243 s**, **1609 MiB** peak RSS |

The authoritative report is `outputs/sonic_collide_uniform_pbr_upright_v2/audio/benchmark-final.json`. The original run7 process exited with code **2** because of the old finalization bug; the complete spool was then finalized offline to produce this accepted report and WAV. The exit code records the original finalization failure, not a partial-artifact acceptance. These are fixed-artifact, local-machine measurements rather than portable performance or calibration claims. This acceptance covers the model-prephysical/reference-audio path. WorldSonus model post-processing is unchanged: its `physical.wav` control residual still enters the model, which produces the final WorldSonus `rendered.wav`.

## Per-step rendering measurement

The `impl-eval-render` 100-step wood microbenchmark exercised `RenderSession.render_core` with one event and 1600 samples per step, warm compiled-bank cache and one initial compile. It recorded **4.27 ms p50**, **6.11 ms p95**, **6.90 ms p99** and **14.15 ms maximum**, with **821.96 MiB** RSS. The temporary report was removed after recording. This microbenchmark supports the optional current-core boundary; current evaluation consumes online audio features and does not invoke per-step PBR.

## Verification status

This subsection is the canonical listener verification status. Focused coverage, a recorded complete acoustic-engine regression and physical measurement are separate acceptance layers; none substitutes for another.

| Layer | Recorded status |
|---|---|
| Focused listener coverage | `tests/sensors/pbr_engine/test_native_listener.py` and `test_spatial_render.py` exercise the implemented static and moving listener paths. This is focused coverage, not by itself evidence that every suite passes. |
| Complete acoustic-engine regression | The final 2026-12-13 run on the TBB D7 DLL with `-n 0` reported **2740 passed, 0 failed, 5 skipped, 256 warnings** in **797.39 s**; see [Final acoustic suite (2026-12-13)](#final-acoustic-suite-2026-12-13). The 2026-12-12 **2255 passed, 5 skipped** checkpoint remains [historical](#final-acoustic-engine-regression-2026-12-12), as does the earlier **2094 passed, 4 skipped** checkpoint. |
| Physical measurement | The real desktop 562 Hz load-removal measurement remains pending by user decision. Passing tests and GPU acquisition validation do not replace it. |
| Automatic pairwise modal ledger | Native exact-ZOH forced drive, signed port work, streaming energy summaries, cumulative-work checkpoints and object-owned ledgers are implemented. The final 2026-12-13 full suite and 20-case serial/TBB benchmark pass, including forced residual and output-equivalence checks. Real external SDT and the physical 562 Hz measurement remain separate pending validations. |

## Approved spatial-listener architecture

This subsection records the spatial-listener geometry, public output and acceptance boundaries. Static and moving listener behavior is implemented through the generic native ABI. The diagram and native-compatibility row below describe the implemented final state. [Verification status](#verification-status) distinguishes historical focused coverage, the recorded acoustic-engine regression and pending physical measurement. The later physics repairs intentionally upgrade the baseline from v9 to v10 with the movement recorded below.

```mermaid
flowchart LR
    CFG["existing kind: audio<br/>bind · pos · rot · multiple instances"] --> SPEC["MicrophoneSpec"]
    SIM["true runtime world poses"] --> POSE["MicrophonePose"]
    SPEC --> OBS["CausalSceneObservation<br/>+ MicrophoneFrame"]
    POSE --> OBS
    OBS --> MOTION{"any moving microphone?"}
    MOTION -->|"no"| FIXED["fixed retargeted gains<br/>stride 0"]
    MOTION -->|"yes"| TRACKS["per-sample gain tracks<br/>stride n"]
    FIXED --> PREP["caller-thread materialization<br/>listener/context/cache dependencies"]
    TRACKS --> PREP
    PREP --> ABI["sdt_pbr_run_jobs<br/>synchronous generic ABI"]
    ABI --> OUT["render_spatial_48k<br/>n_mics × n_samples"]
    OUT --> LIMIT["legacy/statistical per-channel energy/credit<br/>same limiter"]
    REF["legacy/statistical independent 1m source-domain<br/>power budget + regression"] --> META["legacy budget metadata"]
    AUTO["automatic pairwise modal energy"] --> AUTO_OUT["microphone pressure<br/>pure readout"]
    AUTO --> AUTO_META["modal_energy per object<br/>final automated acceptance passed"]
```

| Contract | Acceptance boundary |
|---|---|
| Existing kind and online behavior | `kind: audio` accepts placement and multiple instances without a new kind; online Log-Mel algorithm and observation shape stay unchanged. |
| World-pose provenance | Recorded poses come from actual bound-frame transforms and remain distinct from entry placement and reference receiver geometry. |
| Observation payload | `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame` preserve stable order and time alignment. |
| Direct modal evaluation | Resolved surfaces recompute complex Rayleigh gains at each microphone, per audio sample when moving. |
| Direct/compact propagation | Source strength and source-to-microphone geometry directly determine \(1/r\) amplitude and \(r/c_0\) delay. |
| Statistical sources | Power-versus-coherence scheduling is unchanged and every phase-free source has a required physical anchor. |
| Native compatibility | Python serially materializes fixed gains with internal stride `0` for static microphones and per-sample gain tracks with internal sample-count stride for moving microphones. `sdt_pbr_run_jobs` is the sole production export; oneTBB tasks never call Python. |
| Output and limiting | `render_spatial_48k` returns `(n_mics, n_samples)`; legacy/statistical channels are limited from their own energy and input credit with the same limiter. Automatic pairwise microphones are pure readout with no listener credit or shared pressure-budget gate. |
| Reference isolation | On legacy/statistical paths, the one-metre reference supplies independent source-domain budget/regression metadata and is never converted into listener audio. Automatic pairwise audio performs no budget-only reference render. |
| Model scope | Omnidirectional free-field listeners only; no room reverb, occlusion or absorption; `RobotSourceSlot` stays silent. |
| Baseline | The spatial-listener work itself did not re-record the baseline; the subsequent reviewed physics corrections upgrade it to `golden_v10` with v9 preserved. |


## Automatic-contact implementation and acceptance

The [automatic contact model](physics/contact_groups.md#automatic-production-contact-model) production-evidence path is implemented across WP1–WP5. The runtime path records control-step solved contacts and separate end-state poses, saves a versioned pickle-free artifact, selects one world offline, maps and classifies contacts, applies authored/telemetry precedence, and renders through the existing legacy group timeline. The automatic pairwise object-level modal energy ledger and its native forced SI drive are implemented as a separate renderer contract. Focused ledger tests cover object ownership, signed work, analytic radiation/loss, direct-impact overlap debits, collision checkpoints, bounded windows and caches, pulse-only preparation, microphone independence and the legacy limiter. The final 2026-12-13 full-suite and serial/TBB benchmark acceptance passed. Real external SDT remains unverified, and the physical 562 Hz measurement remains pending. The authored sustained-contact path requires complete measured preloads: analytic statics and load redistribution are removed, and missing evidence rejects compilation or routes telemetry without sustained-contact evidence through the two-body path. The legacy solver-substep Newton trace remains available.

```mermaid
flowchart LR
    CAP["WP1<br/>control-step recorder"] --> RT["WP2/WP4a<br/>runtime + environment wiring"]
    RT --> IO["WP4b<br/>versioned artifact save/load"]
    IO --> AUTO["WP2/WP3<br/>mapping · lifecycle · atomic windows"]
    AUTO --> APPLY["WP4b<br/>observation application"]
    APPLY --> RENDER["WP3/WP5<br/>legacy automatic group render"]
    RENDER --> E2E["historical CPU end-to-end record<br/>finite PCM + legacy pressure budget"]
    RENDER --> GPU["historical GPU runtime record<br/>real capture · artifact · measured support · PCM"]
    APPLY --> LEDGER["automatic pairwise modal ledger<br/>implemented · final automated acceptance passed"]
    LEDGER --> OBJECT["modal_energy per object<br/>microphone pure readout"]
```

| Contract | Recorded evidence and status |
|---|---|
| Control-step acquisition | `newton_contact_snapshot.py` and its tests cover the device-resident latest-snapshot recorder, pre-step pose association, raw contact points, midpoint torque and control-end drain outside CUDA Graph. Samples remain instantaneous wrenches rather than control-duration impulses. |
| Mapping and aggregation | `test_automatic_contact_mapping.py` covers member, external and ignored roles, canonical endpoint order, manifold aggregation and ambiguous mappings. |
| Lifecycle | `test_automatic_contact_lifecycle.py` covers candidate/sustained/released hysteresis, gaps, censoring, empty captures and multi-world isolation. |
| Emitted contacts | Lifecycle and application tests cover object-object holds, external supports, ignored ground and transient exclusion from preload. |
| Manual precedence | `test_automatic_contact_apply.py` covers exact authored duplicates, conflicts, telemetry replacement and local support duplicates. |
| Preload integrity | Lifecycle tests cover complete consecutive control captures, atomic active-set windows, sequence jumps, world filtering and rejection of incomplete evidence. Automatic group tests forbid analytic fallback and load redistribution. |
| Event-time poses | Application and group-auto tests require one complete sampled frame per event and keep it separate from pre-step contact poses. |
| Diagnostics | Mapping, lifecycle, application, IO and group-auto tests expose rejected events, capture gaps, unsupported inputs, precedence decisions and equilibrium residuals. |
| Unsupported scope | Automatic mapping accepts rigid point/area contacts only; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts fail explicitly. |
| Artifact schema | `test_automatic_contact_io.py`, `test_automatic_contact_io_validation.py` and `test_automatic_contact_v4_io.py` cover bounded schema-v4 test fixtures, exact occupancy and impact-run rows, required evidence arrays and row counts, manifest semantics, numeric widths, pickle-free lazy loading, finite values, quaternion norms, identity/world maps, sample ordering, and rejection of schema versions 1–3 without compatibility maps. |
| Legacy end-to-end render | The recorded `test_automatic_contact_end_to_end.py` coverage sends WP1-shaped `ControlContactBatch` values through `AutomaticContactRuntime`, save/load, `apply_automatic_contacts` and the legacy group renderer. It includes an empty capture, `capture_sequence` jumps of 200 per control step, telemetry-hold replacement, populated event-time frames/preloads, an external-support side-load case, finite output and the legacy pressure budget. It is not modal-ledger acceptance. |
| Automatic pairwise modal ledger | Implemented: per-object vibration, radiated and nonradiative loss energy; signed bilateral port work; exact native ZOH dynamics; scalar summaries and cumulative-work checkpoints; stable ownership across group switches/recontacts; `modal_energy` metadata; per-owner direct self-energy with collision-cluster debits; microphone independence; explicit rejection of uncalibrated `friction_direct`; and all-measured impact-only automatic routing with explicit mixed-event rejection. Sustained group evidence keeps legacy mono/spatial group rendering. Focused coverage and the final 2026-12-13 full-suite/serial-TBB benchmark acceptance are recorded above; real external SDT remains unverified. |
| Historical GPU runtime acceptance | On RTX 5070, `SenseTwin-CubePlate-v0` ran five control steps with automatic contacts enabled, CUDA Graph capture active and `ovrtx`. Device capture sequences advanced `200, 400, 600, 800, 1000` despite zero Python hook calls during replay. Save/load and offline application produced one measured external support and one preload window; the group render emitted finite float32 PCM with no clipping and radiated energy below credited work. |
| Regression isolation | Existing authored canaries and strict golden equality remain unchanged. No golden buffer, material prior, dependency pin or physics formula changes in WP1–WP5. |

## Historical encoded replay and v3 benchmark acceptance

This subsection records the historical v3 benchmark contract; the current contract is [v5 streaming benchmark acceptance](#v5-streaming-benchmark-contract). Ordinary PBR collection and replay report encoded-WAV diagnostics and remain legal for finite digital silence. Historical metrics were measured after 16-bit PCM quantization and included per-channel/full peak and dBFS, full RMS, 25 ms non-overlap gated RMS with a -60 dBFS gate, gated duration/fraction, and event timing. Energy reporting kept captured friction work, the 48 kHz-resampled allowance, actual signed modal input work, radiated energy, loss, vibration and residual distinct. A floored `max_work_ratio` was diagnostic only and did not establish funding.

The historical `scripts/benchmark_sonic_collide.py --render` emitted `sensetwin.sonic_collide_benchmark.v3` and applied explicit scene gates of peak `[-36, -1]` dBFS and gated RMS `[-50, -18]` dBFS to the encoded WAV. Those gates did not calibrate absolute pressure and were not applied by ordinary collection or replay. The report included event and energy acceptance plus expanded CPU/GPU/RSS sampling evidence. Its real-scene results are the historical records above, not evidence for the current v5 motion-first/active-friction gates.

Historical WP5 full-suite result, before the reviewed v8 → v9 correction: `2347 passed, 7 failed, 6 skipped`. The first run exposed one WP4a sidecar bug: a minimal Bench environment without `cfg` raised instead of behaving as disabled. Collection and preview now use defensive configuration lookup, with direct regression tests. At that checkpoint the seven remaining failures were three known `guide` golden-drift failures against `golden_v8` with `max_abs_diff ≈ 0.00915186`, three policy-runner tests passing an unsupported `state_dim` argument, and one Kit-preflight test expecting a forbidden-module error that the current launcher did not raise. The four non-golden failures reproduced on pre-feature commit `9fae814`, and the guide failures reproduced on clean pre-WP5 commit `21d5efc`. Four skips required the external SDT fluid binary; two required `SENSETWIN_CAPTURE_AUDIT=1` for a real scene build. At that checkpoint `golden_v8`, `DEBT` and expected-failure markers were intentionally unchanged. The v8 → v9 review superseded the guide failures, and the later H3 review recorded `golden_v9` as the current baseline; the formal desktop 562 Hz load-removal measurement remains pending, and the CPU end-to-end test does not claim GPU runtime validation.

The golden metadata records `numpy`, `scipy` and `golden_version`, so a mismatch reports which environment produced the file. `tests/sensors/pbr_engine/test_dependency_pins.py` checks that the declared pins, the golden metadata and the tolerance constants agree; it does not compare the running interpreter's `numpy`/`scipy` versions, because a patch release may still render within tolerance. `golden_v2` was recorded under `numpy 2.5.5`, so the pin moved to that patch release. The previous baseline was recorded under `2.5.3` and rendered bit-identically under both, so the pin tracks the recorder rather than a compatibility floor.

`golden_v3` is the baseline of the completed complex-radiation migration. Its first recording was made before any of that migration's remaining physics changed, and it is bit-identical to `golden_v2` under the same pins: the ten buffers were compared by the SHA-256 of their float32 bytes and every one matched. The version bump therefore records the recorder, not a physics change; the later commits of the migration re-record it, and each move is explained where it happens below.

The migration's first re-record is `slide_hit`. A body that rests on the bench carries the bench's modes in its own bank, so when both colliding bodies are seated the surface is driven twice. Its two pressures are now summed as one phasor and rendered once (see [complex radiation](physics/radiation.md)); the previous code split their hypotenuse between the banks. The canary moves by `1.76e-2` on a `7.6e-2` peak, which is the bench's share added coherently instead of in power. The other canaries either have one seated body or no bench at all, so they are unchanged. The same re-record widened the sphere-collision ratio guard in `test_physical_plan_gates.py` from `7.8` to `8.4` dB: the impact now carries the coherent bench sum, and the band still guards the dipole cancellation.

## Single-assumption migration

The canary paths now radiate through the one aperture. `golden_v10.npz` is the current baseline: every canary is pinned to its one-assumption render under the corrected wood shear-axis convention with the rail slab's free-edge coordinates activated, after the reviewed v8 → v9 physics corrections, the in-place H3 far-field-damping replacement and the v9 → v10 modal-inertia corrections recorded below. `golden_v9.npz` stays unchanged in the tree as the immediate v9 → v10 movement reference, `golden_v8.npz` as the v8 → v9 telemetry reference, `golden_v7.npz` as the wood shear-axis reference, `golden_v6.npz` as the historical boundary/vessel migration reference, and `golden_v4.npz` as stage 2's reference.

The conversion did not change `GLOBAL_MIC_GAIN`: it stays at `0.186` digital full scale per pascal. The operator changed instead. The aperture kernel is the free-field \(4\pi\) one, so every face pressure is half the baffled \(2\pi\) value and \(R_{\mathrm{rad}}=4\pi\lvert g\rvert^2/Z_0\) is the power of the same \(g\). Ordinary canary paths have no final limiter. The reviewed v8 → v9 table below records the subsequent intentional level and spectrum changes; the earlier conversion's unaffected-path comparison with `golden_v3` is historical.

The canaries each stage moved are in the table below. The stage-movement ledger that recorded them (`golden_ledger.MOVED_BY`) was retired once `golden_v4` became the baseline; the table stays as the history of how v4 was reached, and `golden_v3.npz` keeps the residual comparison.

| Canary | Stage | Peak dB | RMS dB | Centroid Hz | Note |
|---|---|---|---|---|---|
| `cup` | S1 | -1.7 | -4.4 | 2910 | exact 4 pi wall aperture + true rim/floor lobe pickups |
| `box_center` | S1/S2 | -6.0 | -5.2 | 652 | lid and frame on the 4 pi aperture |
| `box_edge` | S1/S2 | -3.6 | -3.7 | 651 | lid and frame on the 4 pi aperture |
| `wood_light` | S1 | -1.8 | -1.3 | 2094 | block bulk families get physical faces; the table object's frame carries the low band |
| `wood_strong` | S1 | +1.7 | +1.5 | 3010 | block bulk families get physical faces; the table object's frame carries the low band |
| `nest` | S1 | -4.6 | -4.5 | 4374 | nested shells through the one aperture, resting on the table object |
| `slide_hit` | S1 | -1.6 | -0.5 | 934 | the sliding block's own bank is coherent, resting on the table object |
| `mat` | S1/S2 | -5.3 | -5.4 | 206 | pad compression piston over the loaded footprint |

The table object moved the two struck-block canaries into the low band. The body resting on the table now carries the table's frame as well as its top: the canary bench heaves at 562 Hz and rocks at 863 and 884 Hz on four 27 mm aluminium posts, and the blocked 400–1400 Hz share rises from 0.10 to 0.38 (`wood_light`) and from 0.04 to 0.13 (`wood_strong`) while the share above 2 kHz stays above 0.53 and 0.81. Two bands were re-centred on that measurement rather than on the legless bench: the struck-block listening band's lower edge moved from 600 to 400 Hz, because the frame's own heave is the thud and the old edge excluded it, and the sphere-collision strike-over-coast ratio widened from 2.6 to 4.5 dB because the frame adds a coherent low transient to the strike. `wood_light` and `nest` left the exception list, since their centroid ratios returned inside the reality envelope.

`golden_v5` inherits the unified surface paths `golden_v4` was recorded from. Fluid shear/bubble, pore jets, granular beds and fracture cascades are registered phase-free statistical sources in `physics/assumption_audit.py`; they are not part of the ten canaries, and the audit has no pending second assumption.

## Historical migration record: boundary interfaces and vessel migration

This section records an earlier migration work package; it is not the three-stage outline's stage 3 acceptance. Rectangular boundary coordinates radiate their full static-condensed plate field, circular floors carry independent rim harmonics, rectangular edge points can carry local contact footprints, and a rigid frame element states shared corner motion. An explicit footprint also activates a support-only boundary point; a footprintless exact-rim support is rejected because its nodal map would exchange no work. Interior and area foundations retain their existing behavior. The open vessel moved whole: five floor rim harmonics meet the wall's five ring families, a distributed `ring_contact` carries its support, and scene-owned parallel damping keeps body and group paths consistent. The `MIGRATED` gate and retired bank route were removed.

The movement was measured against aligned `golden_v5` inputs and recorded in `tests/sensors/pbr_engine/stage3_movement.py` before re-recording. `--check-known` accepted exactly the two vessel canaries and nine unchanged renders. No global gain, contact input or peak gate was changed to hide the movement.

| Canary | Old peak | New peak | Peak dB | Old RMS | New RMS | RMS dB | Old centroid Hz | New centroid Hz | Reason |
|---|---|---|---|---|---|---|---|---|---|
| `cup` | 0.172792 | 0.338112 | +5.83 | 0.00358029 | 0.00444615 | +1.88 | 2910.1 | 3838.7 | the floor rim carries the wall ring family and distributed support replaces a pinned floor edge |
| `nest` | 0.173039 | 0.481123 | +8.88 | 0.00489245 | 0.0395554 | +18.15 | 4373.8 | 6707.4 | the nested vessel binds at its lip and the moving floor rim restores wall/floor coupling |

The other nine canaries are unchanged. The default box keeps its recorded baseline values: the rigid-frame element is available, and `box_scene(frame_section_area_m2=...)` can opt the top panel into a planar rigid rim, but the default scene deliberately does not adopt it. The approved stage-end re-record writes `golden_v6.npz`; `golden_v5.npz` remains in the tree and the movement test checks both files against the record. High-energy intentional stress tests on non-authored-group paths use finite PCM and radiated energy below incoming energy rather than an arbitrary peak ceiling; ordinary canaries retain both exact golden equality and their peak headroom gate. The authored `group_impact` representation bound stated above applies only to that group path.

## Wood shear-axis revision

`_wood_axes` now names its shear ratios as `(G_LR, G_RT, G_LT)`. Kirchhoff twisting and L-directed transverse shear use `G_LT`, T-directed transverse shear uses `G_LR`, wall transverse shear follows its displacement gradient, and block torsion uses the plane normal to its propagation axis. The rail-supported impact front travels along L towards its bearings and uses `G_LT` alone; it does not average unrelated shear planes or render the same pulse once per direction. The independent rail reference uses the same three values, and the 75% attack-energy gate is unchanged.

The movement was measured against `golden_v6` before recording `golden_v7`. Exactly four canaries move; the other seven are unchanged. The comparator tolerance remains `1e-6`, and no global gain or contact input changed.

| Canary | Old peak | New peak | Peak dB | Old RMS | New RMS | RMS dB | Old centroid Hz | New centroid Hz | Reason |
|---|---|---|---|---|---|---|---|---|---|
| `guide` | 0.147853 | 0.185747 | +1.98 | 0.01217513 | 0.01412774 | +1.29 | 955.7 | 937.9 | the rail slab's L-T shear correction and L-directed front use the named shear plane |
| `slide_hit` | 0.072762 | 0.084969 | +1.35 | 0.00191760 | 0.00205690 | +0.61 | 933.7 | 1087.1 | the struck wood block's bending and torsional families use their physical shear planes |
| `wood_light` | 0.062047 | 0.062231 | +0.03 | 0.00156338 | 0.00156661 | +0.02 | 1422.1 | 1425.9 | the same block-family correction |
| `wood_strong` | 0.525933 | 0.528719 | +0.05 | 0.01152136 | 0.01156489 | +0.03 | 1834.3 | 1839.6 | the same block-family correction |

The five moved bank fingerprints are recorded in `scene_records.py`: `closed_hollow_box`, `fixed_wall`, `flat_plate`, `orthotropic_plate` and `solid_block`. The two rail-spacing attack checks retain their independent frequency and energy thresholds.

## Rail slab free-edge activation

`rail_scene` now declares four sampled rim lines and names each through a self-glue junction. The junction equates a line with itself: it activates the plate's static-condensed boundary coordinate without adding stiffness, damping or a kinematic constraint. The slab therefore carries its own free-edge bending band in addition to its nodal Kirchhoff modes and three rigid coordinates. No framework compiler, material, contact input or global gain changed.

The movement was measured against `golden_v7` before recording `golden_v8`. Exactly one canary moves; the other ten are unchanged. The comparator tolerance remains `1e-6`. The independent rail reference now includes the same four-edge static condensation and a generalized eigenproblem, preserving the 2% first-bending-mode and rail-spacing acceptance checks. Its baseplate has no rigid coordinates and its bench keeps the legacy isotropic calibrated basis used by `table_scene`.

| Canary | Old peak | New peak | Peak dB | Old RMS | New RMS | RMS dB | Old centroid Hz | New centroid Hz | Reason |
|---|---|---|---|---|---|---|---|---|---|
| `guide` | 0.185747 | 0.196483 | +0.49 | 0.01412774 | 0.01209407 | -1.35 | 937.9 | 853.2 | the slab's named free edges add its missing low bending band; the maximum sample movement is 0.174512 |

The first free-edge mode is not necessarily the dominant mode of a centre strike. Structural acceptance therefore checks its assembled frequency directly, while PCM acceptance uses the reference's strike excitation and coherent area-mean radiation to follow the dominant tap response. The two questions stay separate: a mode can be present and correctly frequency-shifted without carrying the largest rendered peak.

The corrected line-stiffness density moves the complete 170 mm assembly's first mode to 316.01 Hz; the first slab elastic mode is 1323.75 Hz at 170 mm and 699.17 Hz at 200 mm. The independent tap reference integrates the authored Hunt–Crossley pulse and steps each independently assembled mode through its own damped pole and coherent Rayleigh readout. It predicts 1323.75 Hz for the 170 mm attack/body with a 544.94 Hz late tail, and 1121.81 Hz for all three 200 mm windows; production measures 1324/544.94 Hz and 1122 Hz without changing the 2% frequency tolerance. `rail_aperture_reference.py` supplies the coherent Rayleigh gain and `rail_damping_reference.py` supplies the material, boundary and leg-dashpot losses. The corrected response is multiphase: the 170 mm attack/body/tail retain 63.1%/64.6%/75.2% within ±240 Hz, and the 200 mm windows retain 76.5%/83.9%/57.2%. The retention gate therefore uses a 50% lower bound rather than the historical single-mode 85% floor. The -30 dB settling-time, tail-level and synthetic mutation gates remain in force.

## Assembly graph and scene path

The constrained-node-graph compiler is validated by analytic equivalence and property tests in `tests/sensors/pbr_engine/test_graph_*.py`, not by a new golden set. The sealed lid is compared with `_sealed_lid_modes`, the double panel with its two-degree-of-freedom formula, the guitar preset's lowest mode with the Helmholtz A0 limit, and the modal bank must satisfy port reciprocity and the radiation/damping bound. The eleven canaries are the audible baseline, and every family now renders through its scene.

## Independent acceptance references

The backed-pad and rail-tap bands specify physical behavior rather than the current render's measured value. Their test references import no production graph or group compiler, and the rendered PCM is the cross-check. Exact PCM regression remains the responsibility of `golden_v10`.

```mermaid
flowchart LR
    INPUT["material · geometry · work · spacing"] --> REF["independent reduced reference"]
    REF --> RAIL["rail mode · decay · retention"]
    REF --> PAD["pad shear · pressure · landing"]
    RAIL --> CHECK["PCM cross-check"]
    PAD --> CHECK
    CHECK --> GOLDEN["golden_v10 exact PCM"]
    MUT["synthetic mutation gates"] --> CHECK
```

`tests/sensors/pbr_engine/rail_reference.py` assembles the documented Kirchhoff/shear plate basis, rigid coordinates, both Hertz line faces and the bench-leg springs independently. `rail_boundary_reference.py` adds the slab's four static-condensed free-edge coordinates without importing the production graph compiler. The first coupled slab bending or free-edge mode is the structural bank reference at both 170 mm and 200 mm rail spacing, with a 2% reduced-model tolerance. The uncoupled 755 Hz plate mode is not an acceptable substitute for the coupled mode. `rail_tap_reference.py` combines center-strike pickup, the independent coherent aperture and damped-oscillator energy to predict the dominant attack, body and tail frequencies and their retention. Its settling reference sums the coherent multimodal free decay with independent structural and radiation losses rather than assigning the whole tap one slab-mode decay rate. Single-tap PCM follows those window-specific predictions rather than assuming that the first elastic mode dominates every window; the -30 dB settling-time agreement within 25 ms and the excessive-decay floor remain enforced. The rail basis follows the recorded L–T plate convention documented in [physical models](physics/physics.md); the radial modulus remains the Hertz edge-contact quantity.

`tests/sensors/pbr_engine/pad_reference.py` derives the pad shear frequency, modal inertia, Hertz patch and perimeter pressure from material and geometry. Its absolute landing anchor is the independently recorded pre-migration -38.1 dBFS hardwood calibration, corrected by predicted work, striker modulus and the bench's incoherent power share. The landing tolerance is 2 dB for both strikers; port frequency and pressure have 5% tolerance, and the low-frequency centroid has 15% tolerance to admit the bench's added low modes. These are explicit modeling allowances, not intervals centered on the current render's measured value; the reviewed v9 calibration updates are recorded below.

`scripts/measure_single_tap.py` now defines `drop20_db` as the envelope difference from -10 ms to +20 ms about the peak and returns `None` when either sample is silent. `drop20_from_peak_db` preserves the former 0 ms to +20 ms calculation for analysis callers. Rail decay uses the centered metric when pre-onset energy exists and the compatibility metric otherwise. Synthetic tests cover window alignment, power normalization, settling time and silence; mutation tests reject a 20% mode move, excessive decay, a silent tail and pad-level drift beyond tolerance.

## Scene debt against the recorded baseline

A family's move is a change of source, not of sound, so it is not allowed to re-baseline the canaries. Two records enforce that:

| Record | Location | What it holds |
|---|---|---|
| Bank fingerprint | `tests/sensors/pbr_engine/scene_records.py` | Per shape, the mode count, label counts, first and last frequency, first modal mass, longest RT60, pickup and gain maxima, as measured before the move and as decided after it. A move that changes a fingerprint must name its physical reason and the stage that settles it, by repaying it or by carrying it into that stage's baseline. |
| Canary debt | `tests/sensors/pbr_engine/golden_ledger.py` | Per canary that moved while a family is knowingly incomplete, the measured peak, RMS and centroid movement, the physical reason and the remedy. An entry is debt against the recorded baseline, never a new standard. |

The debt is against the current `golden_v10` baseline and must be empty at acceptance. A canary in the ledger is an unresolved regression: `test_golden_regression.py` fails it directly, never as an expected failure. `test_golden_debt.py` requires both zero movement from the recorded baseline and an empty ledger, so it rejects an unlisted move or a stale entry. `--update` is not used while a family is knowingly incomplete; `--check-known` remains a historical movement-inspection tool and does not turn a debt entry into a passing test.

## Stage 2: a movement table first, then one re-record

Stage 2 changed the physics on purpose: a sustained contact sets the group's modes, so a canary that holds a body on the bench has to move, and a per-commit re-record would have erased which change moved it. The stage therefore kept the no-re-record rule per commit and relaxed it once, at its end.

- Every move was recorded with the work package that caused it, the old and new peak, RMS and centroid, and the reason. The checks accepted `golden_ledger.DEBT` plus that table and nothing else, so an unrecorded move still failed.
- During that historical stage, a canary with a recorded move reported as an expected movement rather than a pass. Current debt entries do not receive that treatment: they fail the regression suite.
- The stage's end re-record wrote `golden_v5.npz` and set `GOLDEN_VERSION` to `5`. The table was retired with it: its entries are the history below, and the code that read it is gone.
- `golden_v4.npz` stays in the tree as the reference every movement was measured against. It is not deleted when a baseline supersedes it.

`golden_v5` holds eleven canaries: the ten of `golden_v4` plus the rail's, which had no buffer before because its family had not migrated.

The movements the stage recorded, and what moved each:

| Source | Canaries | Why the sound moves |
|---|---|---|
| A held body's modes | whichever canary holds a member on the bench | the contact carries the body's weight, so the bench's stiffness is that of the loaded contact rather than of an unloaded one |
| The box's six-panel bank | `box_center`, `box_edge` | six panels share one cavity instead of one struck panel with a sealed-lid pair, and the legacy frame rows were a force partition at the tap that the plate element cannot restate as a joint |
| The vessel's table contact | `cup`, `nest` | the floor edge moves instead of being pinned, so the ring family returns |
| The rail's three objects | `guide` | the slab, baseplate and bench are one assembly rather than a free plate on two line supports |

The recorded values, in the order the stage produced them:

| Canary | Peak dB | RMS dB | Centroid Hz | Reason |
|---|---|---|---|---|
| `box_center` | +6.2 | +5.1 | 562 | six panels share one cavity: all six radiate, the enclosed air is no longer a source of its own, and the contact reads its series compliance from the panels instead of a one-lid Ritz pair |
| `box_edge` | −12.8 | −12.7 | 605 | the legacy frame rows were a force partition at the tap; a rim joint cannot be stated because the plate basis makes the rim a node |
| `wood_light` | −2.4 | −4.0 | 1422 | the receiver and the bench are one contact group: the strike's work reaches the table through the contact junction, the bench radiates as a member, and the striker's reaction drives its own group with the opposite sign |
| `wood_strong` | −4.6 | −5.8 | 1834 | the same binding; the block's high band gives level to the bench's low band |
| `mat` | +0.04 | +0.08 | 207 | the pad's scene drive differs from the body calibration by 0.2%, and its bench is a coupled member rather than rows |
| `guide` | +5.6 | +10.8 | 956 | the slab, its steel baseplate and the bench are three members of one group rather than a condensed Ritz pair; the group's line contacts carry the fixture's load, and the plate basis's nodal rim puts the slab's bending band where the simply supported family puts it |

`guide` is the rail family's canary. It had no buffer in `golden_v4`, so its old render is the legacy resonator's measured values (peak 0.0780, RMS 0.00351, 723 Hz centroid) and its new render is what `golden_v5` stores; from v5 on it is an ordinary canary. The rail tap's envelope and attack bands in `test_metadata_projection.py` were re-centred on that movement for the same reason: the three members now carry the tap, the slab's first assembled bending mode is the attack band, and the tail is the group's own decay.

The box moved from `golden_v4`'s peak 0.0373, RMS 0.00175 and 652 Hz centroid (`box_center`) and 0.0657, 0.00288 and 651 Hz (`box_edge`) to the values in the table. `box_center` is louder and lower because every panel radiates and the enclosed air moves with them instead of acting as a source of its own. `box_edge` is quieter because the legacy family split the strike force between the struck panel and two frame rows (`1 - centre`), and the stage-2 scene had no frame member to take that share. The historical migration added local edge-point coordinates and a rigid frame element. The default box scene deliberately adopts neither; `box_scene(frame_section_area_m2=...)` provides an explicit opt-in planar lid rim with a stated section area, so both default canaries remain baseline values. `test_box_frame_limit.py` pins the unbound-rim behavior of this scene.

The six expected failures of the stage-1 baseline are settled: block rocking, bowl foot and wall foot are stated by their own scenes, the vessel ring is restored by the historical migration's floor rim harmonics, and the two golden debts were carried into stage 2's baseline as explained movements. Those historical movement records remain as regression guards; current debt entries are hard failures rather than expected-failure tests.

`golden_ledger.REALITY` keeps its 16 dB reach, which the box's unbound rim set as the widest move a scene could state and still describe the same object. It bounds any future debt entry; with the ledger empty nothing reads it today.

A deviation is allowed only for a missing binding between objects. The historical migration completed the open vessel's floor, wall and support bindings, and every family now has a scene. The box is the deliberate limit case: its current scene binds no frame, and adopting the new rigid-frame element would be a separate sound change rather than migration debt.

The first two migrated scenes are `flat_plate_scene` and `flat_table_scene`. Their tests keep the mass-normalized graph bank's frequencies and port normalization equal to the legacy bank, but the gain, RT60 and rendered-pressure comparisons against the legacy real bank are retired: a plate element now carries a coherent Rayleigh gain (see [complex radiation](physics/radiation.md)), which is a different radiation model from the legacy `sqrt(Z0 R/4π)` amplitude. The new gain is checked against the aperture itself, opposite-sign cancellation, the even-mode low-frequency limit and the complex readout. Both scene families cover steel and wood and all four legacy support boundaries. A scene profile no longer normalizes pressure at all: it sets boundary loss and port coupling, `test_graph_plate_scene.py` pins the bank's loss factor to that structural part plus the aperture's radiated share, and the legacy `pressure_norm` branch is gone.

The table object is `table_scene`, tested by `test_graph_table_object.py` and used by the bench family through `test_bench_modes.py`: its three rigid-body coordinates appear only with legs, each mode keeps the face of the motion it carries, the tilt faces radiate off their normal, and a bench with no audio-band mode contributes no rows. The rows a resting body receives are the object's assembled modes, so the test compares them against the table's own bank rather than against the removed plate family.

The legacy `shape` path has since moved its rectangular panel bodies onto the same aperture, which is why the baseline moved to `golden_v2`. The change is deliberate and confined to panel radiation:

- a `flat_plate`, `flat_table`, `isotropic_plate` or `orthotropic_plate` body now carries the retarded Rayleigh integral per mode instead of the area-efficiency sum \(\sigma(ka)\) over an effective radiating area;
- the per-mode gain no longer includes the excitation partition weights, so a panel's radiation no longer depends on how many of its modes a strike excites;
- the global pressure normalization was removed, so a panel is no longer scaled down by the summed radiated share; passivity now follows per mode because radiation only adds to the loss factor;
- an antisymmetric panel mode now carries exactly zero gain on the panel axis, so it is absent from the rendered pressure instead of contributing a lobe-sized estimate.

Three canaries changed (`slide_hit`, `slide_miss`, `tape`), all through the bench body those plans compile. The other canaries either have no panel body or do not render one. The migration also moved the peak pressure of panel-driven contacts, so four property bands in `test_physical_plan_gates.py` and `test_contact_audit.py` were re-centred on the new physics rather than on the old normalization. The peak of the pawl click moved from `0.36` to `0.63`, still inside its `0.30`–`0.65` band.

The support and contact junctions are tested by property and limit cases in `test_graph_table_scene.py`: a stiff support converges to a `ground` constraint, a contact with explicit values is identical to a spring with those values, and a contact profile becomes stiffer with static load. Those tests check the junction algebra without adding a golden buffer.

The closed-box scene in `test_graph_box_scene.py` is the box's template and the family's bank: it checks six-panel topology, cavity/spectrum coupling, the fluid inertance against a two-panel formula, the cavity splitting the opposed panel pair, passivity, finite rendered pressure, edge-loss decay, and that its physical area ports and radiation are not rescaled by the legacy single-plate pressure calibration. The panels state where they sit, so their retarded phases differ across the box instead of cancelling as coincident faces. `test_body_scene.py` pins the family's rule to this template and `test_scene_migration.py` to its bank. The family moved whole: the six panels are the mode set and the body has no rows of its own. The current default scene binds no frame, which is why both box canaries remain recorded baseline values. `test_box_frame_limit.py` states the unbound-rim behavior of this default; `test_frame_element.py` covers the opt-in planar rim.

The open-vessel scene in `test_graph_vessel_scene.py` checks wall/floor/air topology, the circular floor mode against the simply supported circular-plate eigenvalue, the air-glue constraint removing one cavity coordinate, the open air-column frequency, the wall-junction quarter wave, passivity, finite rendered pressure and port reciprocity. The historical migration added five independent non-axisymmetric floor rim coordinates and 16-sample ring joins, settling the former `floor.ring = 0` limitation and its expected failure. Its wall and the `cap` of `test_graph_bowl_scene.py` radiate through curved-surface apertures. The air column radiates from its mouth as a piston at the quarter-wave velocity maximum. `test_ring_contact.py` checks the distributed interface's scalar-load broadcast and sampling-independent total stiffness and damping.

The rail scenes in `test_graph_rail_scene.py` check the slab's two interior line ports, the baseplate's stiff top lines and compliant foot lines, the bench's rail lines, and the three-object group: its `line_contact` junctions, its four line pre-loads, a bank whose first assembled mode is above the unbound members', passivity and finite rendered pressure. The group's bank is the family's bank; the slab scene alone is the free plate the body stage keeps when no fixture is measured. The family's line contact and its pre-load are also pinned by the group tests above.

The backed-rubber and loaded-porous scenes are full parity gates: `test_graph_backed_rubber_scene.py` and `test_graph_loaded_porous_scene.py` compare the mass-normalized bank (frequencies, RT60, scaled gains and pickups, loss factors) and the rendered modal pressure against the legacy branches.

## Three-stage outline stage 3: arbitrary actions and interface reservation

The three-stage outline's stage 3 is end-to-end arbitrary-action acceptance, distinct from both the approved spatial-listener architecture above and the historical migration. The automated infrastructure and physical fixture are implemented; the formal desktop measurement remains pending.

Implemented and automatically verified:

- The full sequence “place A on B → offset it and strike its side → side-grip B and lift with A still on top → put down”, with two eccentric A-on-B contacts, two side grips, independent load/moment closure, per-grip friction reserve, B-modal movement checks and per-segment passivity bounds. Every actual segment is also checked against the independent free-free hardwood torsion frequencies calculated from the authored dimensions and wood moduli: A in all four segments and B in the three table-supported segments. Each requires a prominent Hann-FFT peak within 5% of the analytic frequency. Native-kernel parity separately uses independent Hunt–Crossley integration, damped complex-pole modal response and direct radiation.
- Authored N-object `group_impact`; `assembly_impact` remains the single-object, no-direct-radiation special case.
- Legacy/statistical half-open hold intervals with boundary events routed to the new interval, complete-clip rendering for every interval group, samplewise old/new summing, and one final pressure budget.
- Per-event collision laws from both endpoint ports' materials, dimensions, `GroupObject` mass, curvature and static flag, with explicit unsupported-capability errors and no guessed shape.
- Escaped group-id joins; pose-transformed port positions, normals and directions; coincident authored point/area contact positions with the record normal collinear with both face normals; immutable cached `port_rows`; rejection of duplicate `contact_ports` and self-references. Telemetry keeps its historical abstract port pairing through an explicit compatibility switch because it states no relative placement.
- Optional all-or-none contact summaries, summary-free strikes energized by `DiscreteStrikeEvent`, and two endpoint identities on every group strike.
- For legacy/statistical authored `group_impact` output, source-reference `radiated ≤ input`, finite float32 pressure and a final normalized PCM representation bound of `[-1, 1]` after all interval clips are summed; silent banks suppress modal pressure only, never direct radiation. The automatic pairwise ledger has separate object-energy acceptance; the final 2026-12-13 full suite and serial/TBB correctness benchmark pass, while physical measurement remains pending. Ordinary canaries remain exactly pinned to their approved golden version and keep their existing strict headroom gates.
- A provenance-only `RobotSourceSlot` that records source/object/port/time provenance and produces no sound this round.
- Static pre-resolution accepts complete Newton-derived measured pre-loads for horizontal force/moment balance, side-gripper friction and eccentric A-on-B support pre-load. Analytic statics and load redistribution are removed: missing evidence rejects sustained-contact compilation, and telemetry without sustained-contact evidence uses the two-body path. Only external-support reactions enter equilibrium diagnostics.

Pending by user decision:

- The formal loaded/unloaded desktop measurement of load removal's effect on the 562 Hz decay, including the real capture conditions and uncertainty.

```mermaid
flowchart LR
    INPUT["authored objects · holds · loads · events"] --> GROUPS["half-open interval groups"]
    GROUPS --> CLIPS["complete clip per group"]
    CLIPS --> SUM["samplewise sum"]
    EVENTS["event endpoint collision law"] --> DIRECT["direct radiation once"]
    SUM --> TOTAL["modal + direct pressure"]
    DIRECT --> TOTAL
    TOTAL --> GATE["energy · finite float32<br/>authored-group PCM [-1, 1]"]
    STATIC["measured statics + friction diagnostics<br/>562 Hz measurement pending"] -.-> GATE
```

## Running the checks

```bash
# Whole engine suite, including the architecture invariants
pytest -q tests/sensors/pbr_engine/

# Architecture only: dependency matrix, cycles, import breadth, file sizes
pytest -q tests/sensors/pbr_engine/test_architecture.py

# Baseline: exact float32 samples against golden_v10; debt must be empty
python scripts/acoustic_golden.py --check
python scripts/acoustic_golden.py --check-known

# Scene fingerprints and the debt ledger
pytest -q tests/sensors/pbr_engine/test_scene_migration.py
pytest -q tests/sensors/pbr_engine/test_golden_debt.py

# The one-assumption guard
pytest -q tests/sensors/pbr_engine/test_single_assumption.py

# Per-canary movement against the baseline, before deciding a re-record
python scripts/acoustic_shift.py

# Re-record after an intentional physics change outside the migration
python scripts/acoustic_golden.py --update
```

`--check` is red for any unrecorded movement, and the pytest gates also fail whenever debt remains. `--check-known` reports approved historical movement; it does not waive a current debt failure. The historical migration used `--check-known` against v5 to inspect exactly `cup` and `nest`, then recorded v6 once. The wood shear-axis revision measured its four movements against v6 and recorded v7 after approval. The rail free-edge revision measured its one movement against v7 and recorded v8 after approval. The v8 → v9 physics corrections were reviewed against v8, and the follow-up H3 wrapper correction replaced the reviewed v9 buffers in place after recording the four-canary movement above. The later modal-inertia corrections were measured against the reviewed v9 buffers and recorded as v10 after reviewing the two-canary movement below. `--update` is not part of a per-commit migration: it is allowed once per stage after the movement table and physical reasons are recorded. Earlier golden versions remain in the tree.

`test_architecture.py` reads the module-level import graph and fails on a forbidden domain edge, an import cycle, a wildcard import, an eager domain package initializer, a root-facade import inside a domain, an import-breadth overrun, or an engine file at 300 lines. `material/preset/catalog.py` is exempt from the size limit: it is one authored data table, and a line-count split would invent a boundary the data does not have.

Three fluid comparisons in `tests/sensors/pbr_engine/test_fluid_acoustics.py` and the native-fluid ordering check in `test_render_stability.py` skip when the externally distributed SDT binary is absent. They are the only skipped tests in the engine suite when a native library has been built.

## Native parity

`tests/sensors/pbr_engine/test_native_parity.py` compares the built SDT-free kernel against `tests/sensors/pbr_engine/reference_kernel.py`, an independent scipy decimation and damped-pole implementation of the same C ABI. It skips when no library is built; the SDT bridge gate below builds a library that contains the kernel, so a full engine run verifies parity even without a standalone kernel build. Build one explicitly with

```bash
python scripts/build_native.py
```

and point `PBR_NATIVE_LIB` at a specific library to test another build. Parity is checked at `rtol=1e-9` against the reference, plus determinism across two calls and rejection of malformed event rows (`-2` for an out-of-range time, `-3` for a non-positive approach speed).

## SDT bridge gate

`tests/sensors/pbr_engine/test_native_bridge_gate.py` builds the optional bridge against the stub SDK in `tests/sensors/pbr_engine/sdt_stub/`, checks that the built library exports every symbol Python binds, and constructs `PBRPhysicalRenderer` from it so the renderer opens one handle. It then renders the eleven golden canaries through that renderer, so the path the release uses is compared against the baseline and not only the Python oracle. The bridge compiles only when `PBR_BUILD_SDT_BRIDGE=ON`, so without this gate it has neither a build nor a test. The stub declares the API the bridge calls and nothing more: the gate covers the bridge's own code and its agreement with Python, not compatibility with a particular SDT revision.

## Relationship to the release audit

The 91-scene release gate is an external audit: it needs `SENSETWIN_SONIC_BENCH_ROOT` and the release manifests, which are not part of this checkout. `scripts/audit_acoustic_geometry.py` is the geometry part of that gate; it refuses to run without the release root (exit `2`) instead of silently passing.

## 2026-12 physics corrections

The approved corrections are implemented in code and focused acceptance tests. Historical statements about an analytic fallback describe the earlier implementation; the contracts below supersede that behavior. `golden_v9.npz` is the reviewed exact-float32 baseline after the v8 → v9 corrections and the follow-up H3 wrapper correction; the corrected v9 buffers replace the earlier v9 recording in place. `golden_v8.npz` remains unchanged as the immediate v8 → v9 movement reference.

- Every free-field aperture, wall Ritz gain and volume source uses \(\rho_0\omega/(4\pi)=\rho_0f/2\). Body and graph radiation damping use the far-field solid-angle mean of cross-component coherent gains, never receiver pressure squared.
- A cylindrical shell uses wall thickness \(t\) for its ring frequency and \(k_a=\pi r/H\), consistent with axial shape \(\sin(\pi z/H)\). Clamped Ritz frequencies use exact curvature moments and \(N_xN_y\) inertia normalization.
- Loaded receivers use exact acceleration \(a=f-2\gamma v-(\omega^2+\gamma^2)q\). `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` state a numeric value, generalized coordinate and SI unit; a duct uses \(Q\) in m³ with kg/m⁴.
- `RECEIVER_DISTANCE_M = 1` m is a fixed engine constant, not a new public API; pressure-per-force formulas carry it explicitly.
- Sustained-contact groups require complete measured preloads. Analytic statics and load redistribution are removed; missing evidence rejects sustained-contact compilation, and telemetry without sustained-contact evidence uses the two-body path. Only external-support reactions enter equilibrium diagnostics.
- Automatic windows use the following capture's duration for continuity. Multi-world application filters acoustic membership before requiring member poses, and pose conversion returns unit quaternions on every principal-axis branch.
- The source scheduler adds expected powers only for independently scheduled random events; shared-event tracks remain coherent. Per-sample RSS is not an independence rule. Default `grain_axis` keeps the historical longest-L/middle-R/shortest-T ordering.
- Every public `group_impact`, assembly and timeline path shares one full-space budget → gain → float32 → finite → clip finalizer. Continuous power and discrete event energy have separate per-sample credit terms:

\[
\mathrm{credit}_i = \frac{Z_0}{4\pi}P_i + \frac{Z_0f_s}{4\pi}\sum_j E_j\delta_{ij}.
\]

The discrete term is applied once at each event's aligned sample. Metadata reports the corresponding input work without PCM factors as `credited_work_j = sum(P)/f_s + sum(E)`.

### Reviewed v8 → v9 movement

| Canary | Peak | RMS | Centroid Hz | Max absolute sample movement | Physical reason |
|---|---:|---:|---:|---:|---|
| `box_center` | 0.0759795 → 0.0760059 | 0.00316989 → 0.00317002 | 562.142 → 562.510 | 2.405e-4 | H3 far-field radiation power |
| `box_edge` | 0.0150239 → 0.0150323 | 0.000671171 → 0.000671444 | 605.274 → 605.713 | 5.571e-5 | H3 |
| `cup` | 0.338112 → 0.387395 | 0.00444615 → 0.0190155 | 3838.726 → 4299.996 | 0.524255 | H2 axial modes enter the band; H3 |
| `guide` | 0.196483 → 0.136540 | 0.0120941 → 0.00861252 | 853.172 → 301.329 | 0.147549 | M7 telemetry uses the two-body path without measured preloads; H1/H3 |
| `mat` | 0.0740032 → 0.0736319 | 0.00485829 → 0.00481617 | 206.870 → 206.318 | 1.32938e-3 | H3 |
| `nest` | 0.481123 → 0.482486 | 0.0395554 → 0.0434188 | 6707.388 → 6799.940 | 0.957433 | H2 axial modes enter the band; H3 |
| `slide_hit` | 0.0849689 → 0.0824547 | 0.00205690 → 0.00198852 | 1087.109 → 997.658 | 9.43347e-3 | H3 |
| `slide_miss` | unchanged | unchanged | unchanged | 0 | no affected source path |
| `tape` | 0.111121 → 0.111120 | 0.0164622 → 0.0164620 | 2076.049 → 2076.044 | 2.515e-6 | H3 |
| `wood_light` | 0.0622305 → 0.0909660 | 0.00156661 → 0.00383623 | 1425.882 → 1760.716 | 0.137165 | H3 |
| `wood_strong` | 0.528719 → 0.902420 | 0.0115649 → 0.0252584 | 1839.642 → 1990.303 | 0.681977 | H3 |

The large sample movements in `cup` and `nest` accompany the intentional H2 spectrum change, not a global gain change. `slide_miss` remains bit-identical. The rail canary metadata now records `contact_plan='two_bank'` and `two_bank_reason='missing_measured_preloads'`; no measured evidence was synthesized to preserve the old group path.

### Reviewed v9 corrected baseline replacement

The follow-up H3 correction makes live aperture wrappers participate in the far-field solid-angle mean instead of falling back to receiver pressure squared. This intentionally changes radiation damping for four canaries; the other seven remain unchanged. The reviewed `golden_v9.npz` buffers are replaced in place with the corrected renders, without creating a separate golden version. The replacement commit is `ab4e5b0`; the file's `meta_json.git_commit` intentionally retains the original `6eec3c5` recording commit, and failure output labels it `recorded_commit` so it is not mistaken for the replacement revision. The approximate maximum absolute sample movements below compare the pre-replacement and corrected v9 renders.

| Canary | Approximate maximum absolute sample movement | Physical reason |
|---|---:|---|
| `guide` | 2.8e-5 | H3 live wrapper far-field damping for the rigid plate/boundary aperture |
| `slide_hit` | 2.2e-7 | H3 live wrapper far-field damping |
| `wood_light` | 5.7e-7 | H3 live wrapper far-field damping |
| `wood_strong` | 3.3e-6 | H3 live wrapper far-field damping |

### Reviewed v9 → v10 movement

The reviewed physics repairs align generalized modal inertia with radiating shapes. Clamped and simply supported circular plates use their exact mean-square shape integrals; shell cap ring/axial modes use the real cap-lobe area integral in both body and graph compilers, and aperture pickups are sorted with their modes. The rail line-stiffness, listener-phase, independent-process power, source/listener budget, per-contact friction and fluid-damping-unit corrections remain covered by focused acceptance tests and leave these eleven canaries bit-identical.

| Canary | Peak | RMS | Centroid Hz | Max absolute sample movement | Physical reason |
|---|---|---|---|---:|---|
| `cup` | 0.387394845486 → 0.387398034334 | 0.0190154598331 → 0.0190073166221 | 4299.99562894 → 4302.79839153 | 0.00964534422383 | Clamped/simply supported disk inertia matches the radiating mode shape |
| `nest` | 0.482486099005 → 0.480673223734 | 0.0434187538976 → 0.0434163154541 | 6799.94013567 → 6800.30483588 | 0.00513613224030 | Shell cap area-integral inertia aligns body and graph with aperture pickups |
| Other nine | unchanged | unchanged | unchanged | 0 | No affected shape-inertia path |

`tests/sensors/pbr_engine/v10_movement.py` records the measured metrics, and `test_golden_debt.py` verifies both the recorded movement and that no other canary moves. The reviewed v9 file remains unchanged as the immediate movement reference; v10 metadata names v9 as its predecessor. No gain, contact input or peak gate was changed to hide this movement.

### Reviewed acceptance-anchor updates

These are recorded calibration or headroom-anchor changes caused by the approved physics corrections; the measurement tolerances themselves were not relaxed.

| Anchor | Previous | Current measured / calibrated | Reason |
|---|---:|---:|---|
| Cup centroid upper band | 4200 Hz | 4299.996 Hz; upper anchor 4600 Hz | H2 axial lobes at 3.62/5.50 kHz plus H3 |
| Cup 300–2000 Hz share lower bound | 0.10 | 0.06525; lower anchor 0.05 | H3 far-field damping |
| Cup active level upper bound | -35 dBFS | -32.5437 dBFS; upper anchor -30 dBFS | H2/H3 |
| Backed-pad hardwood calibration | -38.1 dBFS | -40.143984 dBFS calibration, -40.0627 dBFS measured | H3 changes modal decay distribution; ±2 dB tolerance unchanged |
| Backed-pad steel calibration | -38.1 dBFS | unchanged; -46.4634 dBFS measured | remains inside the existing ±2 dB tolerance |
| Keyway peak headroom anchor | 0.16 | 0.1659203; anchor 0.17 | H3 far-field damping |

### Acceptance evidence

The table identifies the implemented contracts and focused acceptance coverage for this correction round. Historical complete-suite checkpoints are recorded in [2026-12 verification](#2026-12-verification); final P1–P5 focused gates are recorded under [Final implementation results](#final-implementation-results).

| Item | Implemented evidence |
|---|---|
| H1 | Wall gain uses the shared free-field operator; focused graph/body aperture and compact-limit checks cover the operator and its limit. |
| H2 | Focused analytic checks cover axial frequencies \(\pi r/H\) and shape \(\sin(\pi z/H)\); ring frequency still uses \(t\). |
| H3 | Focused checks cover recursive, non-mutating `with_receiver` through grouped and live wrappers, default-table/rigid/named-boundary far-field parity, coherent component cancellation and the compact dipole \(1/3\) ratio. |
| H4 | Focused checks separate continuous \(Z_0P_i/(4\pi)\) credit from discrete \(Z_0f_sE_j/(4\pi)\) sample credit, and independently compare final radiated joules with input work for continuous, discrete and mixed cases. |
| H5 | Focused checks cover the shared group/assembly/timeline finalizer, high-energy clipping and finite float32 output. |
| M1 | Focused independent Gauss-integration checks cover four clamped modes, including mixed-order cases. |
| M2 | Focused analytic state-derivative checks cover loaded acceleration and complex pressure across frequency. |
| M3 | Focused window checks cover variable-duration contiguous captures while real gaps remain rejected. |
| M4 | Focused application checks cover external-only worlds as no-ops without member poses or lost telemetry/cadence. |
| M5 | Focused checks call the actual granular entry and verify energy addition for two independent unit tracks, including phase inversion, while shared-event surface tracks retain coherent addition. |
| M6 | Focused physical-axis checks cover all three `grain_axis` choices, permuted dimensions, end-face normals and directivity, plus independent body/graph axial-gain quadrature. |
| M7 | Focused full-wrench checks cover complete three-dimensional force and moment residuals, contact torque, \(r\times F\), eccentric horizontal loads and tilted normals; unmeasured sustained groups reject and telemetry uses the two-body path. |
| M8 | Focused coefficient and inverse-distance checks state the fixed 1 m scale for volume and panel-front sources. |
| M9 | Component/assembly inertia records are self-describing; focused checks cover duct \(Q\) in kg/m⁴ with unchanged mechanics. |
| L1–L4 | Documentation matches the implemented Rayleigh, modal-pressure, plate and cantilever formulas, including \(\rho_0\omega/(4\pi)=\rho_0f/2\). |
| L5 | Documentation distinguishes instantaneous wrench, window impulse and average preload units. |
| L6 | Focused quaternion checks cover unit length for principal-axis 180° and arbitrary-axis round-trips. |
| L7 | Focused legacy-adapter checks preserve raw contact couple, add the midpoint lever exactly once, and cover eccentric contact, shifted group origin and reversed endpoints. |

The real desktop 562 Hz load-removal measurement remains pending. GPU runtime validation is recorded in [2026-12 verification](#2026-12-verification). The v8 → v9 movement, corrected v9 replacement and v9 → v10 movement above are the reviewed records for these correction rounds; future physics changes require the same measurement and explanation before another baseline replacement.

## Final implementation results

This section records the final acoustic-engine regression, the separate audio/simulation outcome, focused gates and measured results for the final optimization round. It keeps these final results separate from the historical checkpoints below and does not claim an all-repository pass.

### Final acoustic-engine regression (2026-12-12)

The final post-review `tests/sensors/pbr_engine` run reported **2255 passed, 5 skipped, 256 warnings** in **182.49 s**. The first pre-repair round took 327.93 s, so the final wall clock fell by approximately 44.3%.

The separate audio/simulation run reported **226 passed, 2 skipped, 1 failed** in **30.58 s**. The sole failure was `test_loaded_kit_module_fails_before_launch_scan`; it reproduced with the same `DID NOT RAISE` failure in a clean worktree at HEAD `8b564e6`. It is a known baseline failure, not introduced by this round, and its repair remains outside this change. These are scoped suite results, not an all-repository pass.

### Post-review ABI and complexity closure

The legacy ABI's null `force` and `dforce` validation regression was repaired. The native/bridge focused gates reported **48 passed**, and the P1 complexity-closure gates reported **67 passed**.

### T5 frame compilation and test duration

`rigid_field` vectorization and a read-only elastic-shape cache retained bitwise equality across every field of the real `ModalBank` and `CompiledAssembly` results.

| Case | Before (s) | After (s) | After RSS (MB) |
|---|---:|---:|---:|
| Rigid frame hotspot | 163.75 | 5.680 | 88.34 |
| Elastic frame case | 151.03 | 26.714 | 159.78 |
| Combined | 314.78 | 32.39 | — |

The shape cache added approximately 9.8 MB. The frame, rail and golden focused gates reported **87 passed**.

### T3 opt-in parallel test infrastructure

`scripts/test_pbr.py` is opt-in and defaults to four pytest workers with `--dist loadfile`; the test extra declares the parallel-test dependency. An explicit native-target cold build fell from 15.088 s to 12.103 s. Worker collection measurements were:

| Workers | Collection time (s) | Peak RSS (MiB) |
|---|---:|---:|
| 4 | 12.112 | 3705 |
| 8 | 12.936 | 7349.7 |

The default remains four workers because eight increased collection time and roughly doubled memory. Native-result and wheel caches are not implemented. The 4.70 s whole-repository AST scan is not the current bottleneck.

### H1 focused regression repair

The H1 reference-phase regression was repaired. The 200 mm `single_tap` and metadata focused gates reported **85 passed**.

### P1 source-domain compilation A/B (2026-12-11)

The A/B used the same RTX 5070 machine, `build/native-p3` Release, BLAS/OpenMP thread counts of one, a 0.45 s clip with four static microphones, and three alternating old/new rounds.

| Round | Before (s) | After (s) | Before peak RSS (MiB) | After peak RSS (MiB) |
|---|---:|---:|---:|---:|
| 1 | 3.2699 | 0.8460 | 127.6 | 130.5 |
| 2 | 3.3024 | 0.8294 | 134.6 | 131.6 |
| 3 | 3.3188 | 0.8580 | 132.8 | 130.8 |
| Median | 3.3024 | 0.8460 | 132.8 | 130.8 |

The median render time fell by 74.4%, and every output sample matched bitwise. Each observation now performs one source-domain compilation and one pulse preparation. Ten bank readouts remain necessary for the reference plus four microphone outputs, with two banks per output.

### P3 shared pulses and additive bank ABI (historical pre-refactor)

At that checkpoint, the three existing impact exports kept their signatures and behavior. The then-additive `sdt_pbr_render_principled_bank_from_pulses` export consumed read-only precomputed force-pulse and derivative tables, added one bank into caller-cleared audio, accepted the existing fixed/per-sample listener gains and never cleared audio. Group execution prepared the pulse table once per observation and made one additive bank call per group in compiled-plan order. The completed generic `sdt_pbr_run_jobs` ABI replaces this historical additive ABI.

### P2 diagonal moving-listener projection A/B (2026-12-11)

The final independent-spawn group used 21,600 samples and a 20 m/s moving listener for each configuration; earlier trial rounds are not mixed into these results.

| Modes | Full wall time (s) | Diagonal wall time (s) | Wall change | Full peak RSS (B) | Diagonal peak RSS (B) | RSS change |
|---|---:|---:|---:|---:|---:|---:|
| 37 | 3.0653716 | 2.4305261 | -20.71% | 1,014,865,920 | 119,709,696 | -88.20% |
| 51 | 4.7513041 | 2.8224660 | -40.60% | 1,866,235,904 | 121,704,448 | -93.48% |

Checksums and retarded-time iteration counts matched exactly between the full and diagonal paths.

### P4 contact drain staging A/B (2026-12-11)

The final A/B round used an RTX 5070 with Warp 1.20, fifteen alternating paired samples, 100 operations per sample, twenty warm-up operations, contact capacity four, one active contact and two bodies. The table reports that round's paired medians and p95 values.

| Path | Drain median (ms) | Drain p95 (ms) | End-to-end median (ms) | End-to-end p95 (ms) |
|---|---:|---:|---:|---:|
| Fused drain baseline | 0.597895 | 0.613395 | 0.780368 | 0.818885 |
| Pinned staging | 0.193614 | 0.226523 | 0.252889 | 0.291811 |

In the final fifteen-sample alternating round, median drain and end-to-end times each fell by 67.6%. The drain reduced fifteen D2H transfers to one, and the checked sample ranges did not overlap. The P4 focused suite reported **68 passed**.

### Final native optimization results (2026-12-11)

Only constant SVF coefficient caching was retained from P5. Cached and uncached outputs matched bitwise. At 4,800, 48,000 and 480,000 samples, the recorded render-time reductions were approximately:

| Voice | 4,800 samples | 48,000 samples | 480,000 samples |
|---|---:|---:|---:|
| Fluid | 20.1% | 19.8% | 19.9% |
| Friction | 13.1% | 13.8% | 13.3% |

Time-varying slosh, auxiliary-slosh and cup filters still recompute coefficients per sample. The default native path remains scalar with MSVC `/fp:strict` and GCC `-ffp-contract=off`; fast-math and `-march=native` are not used, and no AVX2 runtime dispatch remains. Contact reserve/scratch reuse, static-listener modal-gain hoisting and AVX2 experiments did not meet the performance gate or regressed and were reverted or removed; no allocation or SIMD speedup is claimed.

## 2026-12 verification

### Historical checkpoint before the reviewed correction round

The earlier unified run covered `tests/sensors/pbr_engine`, `tests/sensors/audio` and `tests/sim/test_newton_contact_snapshot.py`: **1998 passed, 4 skipped**. The skips were the existing external-SDT/opt-in capture gates. The run used the pinned acoustic environment and emitted only the existing geometry-fallback warnings. These are historical results, not acceptance evidence for the corrected v9 baseline.

At that earlier checkpoint, focused gates also passed: 79 H3 radiation tests before the final body one-sided alignment, 88 H3/body-graph tests after it, 191 modal-inertia tests, 65 vessel/solid/shell tests, 135 physical-plan gates, 36 golden/debt/dependency tests, 108 audio-layer tests and 21 Newton snapshot tests. New helper modules satisfied the function-length and cyclomatic-complexity limits; documentation links, math delimiters and `git diff --check` were validated.

### Historical corrected-v9 status

The corrected `golden_v9.npz` passed the complete acoustic engine suite: **1912 passed, 4 skipped**. The skips are the existing external-SDT and opt-in capture gates; the warnings are the existing geometry-fallback warnings. The audio sensor suite, Newton contact-force tests and Newton snapshot suite add **135 passed**. The exact golden check reports `max_abs_diff = 0` for all eleven canaries. The rail settling gate now uses the independent coherent multimodal decay reference with its 25 ms tolerance unchanged.

### Historical v10 verification (2026-12-11)

At that checkpoint, the final `golden_v10.npz` passed the complete acoustic engine suite: **2094 passed, 4 skipped**. The skips are the existing external-SDT and opt-in capture gates; the warnings are the existing geometry-fallback warnings. Newton contact-force, architecture and single-assumption gates add **28 passed**. The exact golden check reports `max_abs_diff = 0` for all eleven canaries. `--check-known` reports two approved v9 → v10 movements (`cup`, `nest`); all other canaries are unchanged. The first full run exposed eight connected regressions from the shape-inertia correction; body/graph cap inertia, absolute listener-phase expectations, the midspan frame-rail contact and the two affected scene fingerprints were corrected before this passing run.

### GPU automatic-contact runtime acceptance

**Historical record (2026-12-11, schema v1).** This run predates the clean schema-v4 contract; the current reader rejects its artifact.

On 2026-12-11, a real NVIDIA GeForce RTX 5070 run used Warp 1.20.0, CUDA toolkit 13.4, driver 13.5, PyTorch `2.15.0+cu132`, one environment and the `ovrtx` renderer. `SenseTwin-CubePlate-v0` ran five control steps with automatic contacts enabled through the production environment wiring. The cube was the acoustic member, the table its external support, and every other actual model shape was explicitly ignored so contact-role coverage was complete. CUDA Graph capture remained enabled. The Python capture wrappers ran zero times during replay, as expected because replay reuses captured device work; device capture sequences advanced from `200` to `1000` in increments of `200`.

The five saved batches each contained 202 contacts, including inactive zero-force contacts. Automatic application rejected inactive contacts before acoustic port matching, retained one cube/table support and produced one measured preload window. Offline mapping and group rendering consumed the reloaded artifact directly: PCM peak was `0.1435297578573227`, credited work was `2.2676666666666665 J`, radiated energy was `3.99719216580648e-05 J`, and clipping was false. The artifact was ZIP-format `.npz` schema version 1 and was loaded through the then-current production pickle-free reader. This validates the historical GPU acquisition-through-rendering path; it does not replace the pending physical 562 Hz measurement or establish performance on other GPU/driver combinations. The one-off validation scripts and artifact were temporary and are not part of the repository.

After the GPU wiring changes, the combined acoustic engine, simulation, automatic-mapping and environment-wiring regression run reported **2033 passed, 6 skipped, 1 failed**. The sole failure was the existing `test_loaded_kit_module_fails_before_launch_scan`; it reproduced independently on clean baseline commit `ab4e5b0`, and neither the preflight implementation nor its test changed. A focused rerun of the changed tests and golden regression reported **58 passed** alongside that same baseline failure. The separate real-scene CUDA Graph audit had already passed **2 tests** with `SENSETWIN_CAPTURE_AUDIT=1`.

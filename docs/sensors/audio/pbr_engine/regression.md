# Acoustic Engine Regression Baseline

The ordinary canaries are pinned to the **current pinned golden** as reference PCM, with a same-process determinism check and exact float32 comparison. [tests/sensors/pbr_engine/golden.py](../../../../tests/sensors/pbr_engine/golden.py) is the version authority through `GOLDEN_VERSION`; documentation does not own a parallel version number. The shared comparator's analytic tolerance supports diagnostics, while the ordinary-canary gate requires exact sample equality. The canary debt ledger must be empty.

## Task evidence manifest

Run `python -m scripts.audit_acoustic_tasks OUTPUT.json` from the repository root in the project environment. The [audit](../../../../scripts/audit_acoustic_tasks.py) checks registered defaults before collector overrides and live scene binding. Use the resulting manifest to group follow-up runs by missing prerequisites.

```mermaid
flowchart LR
    R[Live registrations] --> I[Inventory reconciliation]
    C[Coverage priorities] --> I
    I --> H[Compatibility only]
    I --> D[Official task defaults]
    D --> A[Scene declarations and observable contact evidence]
    A --> M[Manifest with episode untested]
```

The [coverage inventory](coverage.md#task-inventory) supplies the first mechanism to verify. Scene objects and benchmark synthesis hints alone cannot establish acoustic binding. A blocked default may gain contact mappings, substep capture or receivers during setup. Even a complete declaration needs a live probe and independent episode evidence under the contact criteria below. Keep episode results separately keyed by task and run identity.

## Contact acceptance

These checks define acceptance criteria. Record results with input identity, hardware, backend and sample rate.

```mermaid
flowchart LR
    S[Solver fixtures] --> A[Archive round trip] --> R[Render comparisons]
    R --> E[Energy and timing]
    R --> P[Performance]
```

| Fixture | Required evidence |
| --- | --- |
| Ceramic mug and wood rack | Inspect the mixed six-dimensional contact and rolling resistance length in the solver. |
| Sliding, rolling, spin and mixed motion | Isolate each work contribution, reverse pair order, vary manifold loads and compare substep sums with independent pointwise calculations. |
| Stationary or unloaded pair | No fresh friction excitation. A previously excited bank can decay. |
| Overlapping impact and friction | Keep one event at the original time, location and energy. Check totals across window splits. |
| Older archive and damaged current archive | Reject obsolete versions and missing required evidence before rendering. |
| Stereo contact window | Generate a current archive in the test, then check radiation submissions, task count and exact stereo PCM. |
| Modal impact on a separate CUDA stream | Order input and output consumers on their producer streams. Check launch placement and numerical parity while forbidding host transfers and global synchronization during evaluation. |
| Live, collection, training, replay and export | Compare causal feature prefixes, aligned pressure, channel order and work. Force a renderer failure and verify no substitute audio is published. |
| Representative short and long runs | Compare warmed capture cost per step, render time per audio second and peak host and device memory against the same workload before the change. Report cold preparation separately. |

## Authored groups

The legacy/statistical authored `group_impact` path has a separate representation contract: every interval group renders a complete unfinalized clip, those clips are summed linearly, and one finalizer applies gain, float32 conversion, finite-value rejection and normalized PCM clipping to the completed clip. No interval group is individually limited or normalized. The automatic pairwise path instead uses its object-level modal energy ledger, with microphones as pure pressure readout. The real desktop 562 Hz load-removal measurement and real external SDT runtime validation remain separate physical-validation work.

## Pinned inputs and authorities

| Item | Authority | Contract |
|---|---|---|
| Golden version and buffers | [tests/sensors/pbr_engine/golden.py](../../../../tests/sensors/pbr_engine/golden.py) | Selects the current pinned golden, renders the canaries and compares PCM plus metadata. |
| Canary definitions | [tests/sensors/pbr_engine/fixtures.py](../../../../tests/sensors/pbr_engine/fixtures.py) | Builds the one-assumption observations represented by the golden. |
| Dependency pins | [sensetwin/sensors/audio/pbr_engine/constraints.txt](../../../../sensetwin/sensors/audio/pbr_engine/constraints.txt) | Records the NumPy, SciPy and SoundFile versions used to render the baseline. |
| Scene fingerprints | [tests/sensors/pbr_engine/scene_records.py](../../../../tests/sensors/pbr_engine/scene_records.py) | Records each scene family's structural bank fingerprint. |
| Canary debt | [tests/sensors/pbr_engine/golden_ledger.py](../../../../tests/sensors/pbr_engine/golden_ledger.py) | Records unresolved canary movement; acceptance requires an empty ledger. |

The shared comparator checks `max |actual - want| <= atol + rtol * max |want|` for each buffer. [test_golden_regression.py](../../../../tests/sensors/pbr_engine/test_golden_regression.py) adds exact float32 equality and strict peak-headroom checks for ordinary canaries. [test_golden_debt.py](../../../../tests/sensors/pbr_engine/test_golden_debt.py) rejects unrecorded movement and stale debt. [test_dependency_pins.py](../../../../tests/sensors/pbr_engine/test_dependency_pins.py) checks that the declared pins, golden metadata and tolerance constants agree.

Measure an intentional physics change with `scripts/acoustic_shift.py` and explain it before recording a new baseline with `scripts/acoustic_golden.py --update`. Both commands use the [historical playback scale and rounding order](render/physics.md). Check headroom before clipping. The pressure returned by the renderer is in pascals and may exceed one pascal. Retain earlier golden buffers and measured movements as test fixtures.

The box, vessel and guide strikes exercise [point recoil](physics/physics.md#surface-compliance). Strike location changes the effective pulse mass through the participating modes. The guide also checks the mechanical work of an unheld punch independently by summing force times board displacement over each sample and accounting for the outgoing motion. The moving two-channel window checks the shared group drive without a second pickup scale and pins both playback samples and quantized output.

## Verification layers

The [spectrum contact checks](../../../../tests/sensors/pbr_engine/test_spectrum_contact.py) integrate the sealed panel pickup over the contact cell with Gauss quadrature and compare generated modal pressure against a frequency-domain response driven by an independent fine-scale contact pulse. The guide uses the analytical step response of the slab to held loads. These checks reuse the compiled structural bank and material parameters. They test numerical consistency and work accounting. Absolute sound levels still require measurements.

```mermaid
flowchart TD
    GOLDEN["current pinned golden<br/>version authority: golden.py"] --> EXACT["ordinary canaries<br/>exact float32 + headroom"]
    EXACT --> DEBT["empty canary debt"]
    FORMULA["analytic and independent references"] --> EQUIV["double mathematical equivalence<br/>serial / scheduled / fallback"]
    EQUIV --> INVARIANTS["physical energy and state invariants"]
    NATIVE["native ABI and bridge gates"] --> PARITY["native / reference parity"]
    STREAM["bounded streaming benchmark"] --> PCM["PCM determinism + provenance<br/>boundedness + state ABI"]
    EXACT --> ENGINE["engine regression suite"]
    DEBT --> ENGINE
    PARITY --> ENGINE
    INVARIANTS --> ENGINE
    PCM --> ENGINE
    ENGINE --> PHYSICAL["separate physical validation<br/>562 Hz measurement · external SDT"]
```

| Layer | Current verification entry | Boundary |
|---|---|---|
| Architecture | [test_architecture.py](../../../../tests/sensors/pbr_engine/test_architecture.py) | Dependency matrix, import cycles, wildcard imports, eager initializers, import breadth and file-size limits. |
| Golden and debt | [test_golden_regression.py](../../../../tests/sensors/pbr_engine/test_golden_regression.py), [test_golden_debt.py](../../../../tests/sensors/pbr_engine/test_golden_debt.py) | Exact ordinary-canary PCM, peak headroom, scene fingerprints and empty debt. |
| Single acoustic assumption | [test_single_assumption.py](../../../../tests/sensors/pbr_engine/test_single_assumption.py) | One registered radiation operator and unit conversion; statistical sources retain declared provenance and anchors. |
| Independent physical references | [rail_reference.py](../../../../tests/sensors/pbr_engine/rail_reference.py), [pad_reference.py](../../../../tests/sensors/pbr_engine/pad_reference.py) | Rail modes, decay and tap response; pad shear, pressure and landing behavior independent of the production graph compiler. |
| Paper tear and adhesive peel | [Public contact gates](../../../../tests/sensors/pbr_engine/public_gate_material_contacts.py), [sheet decay](../../../../tests/sensors/pbr_engine/test_sheet_decay.py) | Require silence before onset, identical prefixes, no new packets after work ends and silence once the last [compact wave](render/physics.md#causal-packets-and-shared-motion) drains. Emission through cutoff plus the remaining tail must account for the released packet energy at the sheet's radiation efficiency. |
| Native parity | [test_native_parity.py](../../../../tests/sensors/pbr_engine/test_native_parity.py) | Built SDT-free kernel against the independent SciPy reference, determinism and malformed-input rejection. |
| Native bridge | [test_native_bridge_gate.py](../../../../tests/sensors/pbr_engine/test_native_bridge_gate.py) | Optional stub-SDT bridge build, symbol binding and renderer construction. Stub coverage does not establish external-SDT compatibility. |
| Bounded render benchmark | [Sonic Collide full-render benchmark](render/README.md#sonic-collide-setup-and-full-render-benchmark) | Motion-first impacts, physical direct radiation, active friction, explicit funding, bounded memory, artifact provenance, repeat determinism and atomic publication. |

Serial, scheduled and scratch-fallback native execution use double mathematical equivalence against analytic/reference tolerances and physical invariants, not bitwise equality. Ordinary golden canaries remain an exact regression gate. The [native execution contract](README.md#native-execution-architecture) owns dispatch, scheduling and failure atomicity; the [rendering physics](render/physics.md#native-block-execution) owns the numerical policy.

## Scene and model contracts

The graph compiler is checked through analytic equivalence and property tests in `tests/sensors/pbr_engine/test_graph_*.py`, rather than a separate golden set. The sealed lid, double panel, guitar Helmholtz limit, port reciprocity and radiation/damping bound are independent checks. Every accepted body resolves through its scene template; an unmatched description raises `SceneUnavailable`.

The rail reference assembles the Kirchhoff/shear plate basis, rigid coordinates, Hertz line faces and bench-leg springs independently. `rail_boundary_reference.py` adds the four static-condensed free-edge coordinates. The structural reference is the first coupled slab bending or free-edge mode at both 170 mm and 200 mm spacing, with a 2% reduced-model tolerance. `rail_tap_reference.py` predicts the dominant attack, body and tail frequencies and their retention; settling uses coherent multimodal decay with independent structural and radiation losses, a -30 dB threshold and 25 ms agreement tolerance. The L–T plate convention and radial Hertz-contact role are defined in [physical models](physics/physics.md).

`pad_reference.py` derives pad shear frequency, modal inertia, Hertz patch and perimeter pressure from material and geometry. Its independently recorded hardwood calibration is corrected by predicted work, striker modulus and the bench's incoherent power share. Landing tolerance is 2 dB for both strikers; port frequency and pressure have 5% tolerance, and low-frequency centroid has 15% tolerance to admit the bench's low modes. These bands describe physical behavior rather than the current render's measured value.

`measure_single_tap.py` defines `drop20_db` as the envelope difference from -10 ms to +20 ms about the peak and returns `None` when either sample is silent. Rail decay uses the centered metric when pre-onset energy exists and the compatibility metric otherwise. Mutation tests reject a 20% mode move, excessive decay, a silent tail and pad-level drift beyond tolerance.

## Running the checks

```bash
# Whole engine suite, including architecture invariants
pytest -q tests/sensors/pbr_engine/

# Architecture only: dependency matrix, cycles, import breadth, file sizes
pytest -q tests/sensors/pbr_engine/test_architecture.py

# Current pinned golden: exact float32 samples; debt must be empty
python scripts/acoustic_golden.py --check

# Scene fingerprints and the debt ledger
pytest -q tests/sensors/pbr_engine/test_scene_migration.py
pytest -q tests/sensors/pbr_engine/test_golden_debt.py

# Single-assumption guard
pytest -q tests/sensors/pbr_engine/test_single_assumption.py

# Measure per-canary movement before deciding a re-record
python scripts/acoustic_shift.py

# Record a new pin only after an intentional physics change is reviewed
python scripts/acoustic_golden.py --update
```

`--check` fails on unrecorded movement, and the pytest gates fail whenever debt remains. `test_architecture.py` also rejects a forbidden domain edge, an import cycle, a wildcard import, an eager domain package initializer, a root-facade import inside a domain, an import-breadth overrun or an engine file at 300 lines. `material/preset/catalog.py` is exempt from the size limit because it is one authored data table.

Three fluid comparisons in `test_fluid_acoustics.py` and the native-fluid ordering check in `test_render_stability.py` skip when the externally distributed SDT binary is absent. Native parity tests require a built kernel; `test_native_bridge_gate.py` can supply that build through the optional stub bridge.

## Native parity and bridge

`test_native_parity.py` compares the built SDT-free kernel with `reference_kernel.py`, an independent SciPy decimation and damped-pole implementation of the same C ABI. It skips when no library is built. Build one explicitly with:

```bash
python scripts/build_native.py
```

Set `PBR_NATIVE_LIB` to test a specific library. Parity uses `rtol=1e-9`, two-call determinism and malformed-event rejection: `-2` for an out-of-range time and `-3` for a non-positive approach speed.

`test_native_bridge_gate.py` builds the optional bridge against `tests/sensors/pbr_engine/sdt_stub/`, checks the symbols Python binds and constructs `PBRPhysicalRenderer` from it. The bridge compiles only with `PBR_BUILD_SDT_BRIDGE=ON`. The stub declares the API the bridge calls; this gate covers bridge code and Python agreement, not compatibility with a particular external SDT revision.

## Release audit boundary

The 91-scene release gate is an external audit requiring `SENSETWIN_SONIC_BENCH_ROOT` and release manifests that are not part of this checkout. `scripts/audit_acoustic_geometry.py` owns its geometry portion and exits `2` without the release root rather than silently passing.

## Prescribed load regression

Replay Collide frame 450, substeps 9 through 28, for the right finger and specimen. Recompute approximately +5.847 microjoules of net rigid work from the fixed evidence. If rendering context is missing, use a companion window for pressure. Compare with an independent unit-gain trajectory across zero rigid work, energy withdrawal, opposing loads, moments, chunk boundaries and free decay. Corrupt storage, loss and generated excitation separately and require rejection without partial publication, including under simultaneous external loading.

Cross all three [diagnostic levels](../README.md#rigid-work-diagnostics) with recording enabled and disabled. Compare pressure, ADC, state and enabled features within precision-specific tolerances. Include A04, robot reactions, patch pressure and generated friction. Verify a full 6 kHz seed 42 capture against replay of its own evidence. A fresh run can drift from the fixed example.

Repeat warmed measurements with matching device, RTX and physics settings. Compare full simulation, incremental audio and fixed-window timings, solve count, synchronizations, transfers and peak memory. Confirm disabled diagnostics skip dedicated work. Judge repeatable regressions against baseline variability on common completed intervals.

## Collide first interval

The measurements below predate prescribed-load accounting. Their rigid-work rejection is historical.

The [live benchmark](../../../../tests/sensors/pbr_engine/benchmark_collide_prefix.py) measures a single seeded control attempt after reset. Report accepted substep timings separately from elapsed time through rejection. An incomplete interval publishes no stereo observation. The camera comparison changes the configured views, keeping the Lab scene, robot and physics clock fixed.


On an RTX 5070 (12 GiB), Warp 1.20.0 and the native Release library, each row used one new process, seed 42, Panda, no tactile, the same initial action, and a pre-step sensor read outside timing. The camera runs configured OVRTX and requested scene and wrist RGB and depth. The 30 Hz environment advances 20 ticks at 600 Hz with 200 solved substeps per interval. Stereo pressure uses 8 samples per 6 kHz substep at 48 kHz. Both receiver implementations use FP64.

| Cameras | Receiver | Step + sensing + drain (s) | Accepted advances (s) | Readout within advances (s) | Advance P95 (ms) | CUDA Warp calls | Host launch time (ms) | Final drain (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Off | Audio off | 0.539 | — | — | — | 3904 | 223 | 0.047 |
| Off | Before | 12.073 | 10.913 | 10.035 | 185.3 | 4118 | 272 | 0.187 |
| Off | Shared transforms | 10.177 | 9.063 | 8.187 | 152.1 | 4118 | 253 | 0.184 |
| On | Audio off | 0.587 | — | — | — | 4004 | 238 | 0.163 |
| On | Before | 12.182 | 11.028 | 9.875 | 186.9 | 4218 | 257 | 0.303 |
| On | Shared transforms | 10.282 | 9.161 | 8.277 | 151.0 | 4218 | 243 | 0.212 |

The PBR attempts include the failure at capture 0, substep 66, where normal work exceeds the budget by roughly 31–32 nJ. The accepted totals and linear P95 cover only substeps 0–65 (11 ms of simulated time). The audio-off runs completed the control interval. The first-attempt times exclude setup, controller computation, export and the profiler summary. They cannot establish steady-state throughput or episode latency. A second attempt after an in-process reset during development failed with inconsistent solve evidence, so repetitions require separate processes.

[LoopProfile](../../../runtime/profiling.md) records the environment step, sensed read and explicit final CUDA synchronization. The Python Warp hook totals host time inside CUDA launch calls across these stages, including any blocking or setup. It misses native launches outside that API. The final drain measures remaining work only. CUDA event spans can include host idle time, so these measurements cannot isolate kernel or total synchronization costs.

### Replay and repeatability

A paired retry on the same no-camera live batch held solver evidence fixed. Accepted pressure bytes matched exactly, both attempts rejected the same normal-work excess (30.8024 nJ), and accepted P95 fell from 187.3 to 149.2 ms. The original advance and both retries ran before any further physics step.

Across the six independent runs, opening block state and action digests matched, while closing digests varied. In two additional no-camera runs per condition, closing block positions matched exactly. The largest differences in any linear and angular velocity component were 2.29 × 10⁻⁷ m/s and 1.23 × 10⁻⁶ rad/s between audio-off repeats, 3.50 × 10⁻⁸ m/s and 1.87 × 10⁻⁸ rad/s between optimized repeats, and 2.29 × 10⁻⁷ m/s and 1.23 × 10⁻⁶ rad/s across conditions. These boundary checks leave full trajectory invariance unverified.

### Reproduction

Run in the project environment with a fresh scratch directory as the working directory and the repository root on PYTHONPATH. Use one OpenBLAS thread. Export only the pre-optimization receiver from the repository into that scratch directory using the first command below from the repository root. Keep the benchmark and all other modules fixed at the measured implementation (`ab71b260` for the receiver).

```powershell
git show ab71b260^:sensetwin/sensors/audio/pbr_engine/physics/point_flight_cpu.py |
    Set-Content "$env:TEMP/point_flight_cpu.py"
$env:PYTHONPATH = $PWD.Path
$env:OPENBLAS_NUM_THREADS = "1"
Set-Location $env:TEMP
$bench = "tests.sensors.pbr_engine.benchmark_collide_prefix"
python -m $bench --off
python -m $bench
python -m $bench --camera --off
python -m $bench --camera
```

For the baseline, add the scratch directory to the physics package search path in a fresh process. Repeat with `--camera` after the final dash.

```powershell
@'
import os
from sensetwin.sensors.audio.pbr_engine import physics
physics.__path__.insert(0, os.environ["TEMP"])
from tests.sensors.pbr_engine.benchmark_collide_prefix import main
main()
'@ | python -
```


For the paired retry, load the old implementation under a second module name. The benchmark checks the digest of the concatenated pressure arrays from the 66 accepted advances and propagates unexpected failures.

```powershell
@'
import os
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tests.sensors.pbr_engine.benchmark_collide_prefix import main
from sensetwin.sensors.audio.pbr_engine import physics

path = Path(os.environ["TEMP"]) / "point_flight_cpu.py"
spec = spec_from_file_location(physics.__name__ + ".old_flight", path)
old = module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
main(reference=old)
'@ | python -
```

### Isolated costs

`python -m tests.sensors.pbr_engine.test_micro_opening` measured the isolated two-port patch over eight samples. Median time per substep across five sets of 500 CPU trials was 28.2 µs for the exact gap and 238 µs when fitting the gap within measured uncertainty.

The [rim-support fixture](../../../../tests/sensors/pbr_engine/test_support_footprint.py) took 270 ms per 100 ms plate render at both 10³ and 10⁸ N/m. For each stiffness, create a fresh reference renderer and observation, warm one render, then take the median of five sets of five stream-window calls on that observation. This includes the entire reference render with CUDA radiation. Neither isolated fixture establishes the incremental cost of adding a support or micro-opening to Collide.

## Collide sliding cost

Run `python -m tests.sensors.pbr_engine.benchmark_collide_slide` from the project root with the Release native library on PATH and one OpenBLAS and OpenMP thread. The [benchmark](../../../../tests/sensors/pbr_engine/benchmark_collide_slide.py) sets the specimen's initial velocity to 0.52 m/s along the table's Y axis after the seed 42 reset. This gives a short sliding segment without the scripted robot approach. The smooth control retains impact pulses and omits spatial texture. Reject a comparison without moving, modulated contacts and distinct stereo pressure in each measured interval.

```mermaid
flowchart LR
    C[Controller] --> N[Newton and contact capture]
    N --> L[Live sensor read including one audio session]
    L --> D[CUDA drain and stop full timer]
    D --> S[Advance other audio session]
    N -->|Identical completed batch| S
    L --> A[Paired online audio times]
    S --> A
```

Alternate which session is live in balanced blocks. Report direct elapsed step times separately from paired estimates. For each estimate use the measured full step less its live audio time as the common base, then add each measured online audio time separately. Neither denominator includes both sessions. Report uncertainty against the 2% full-step and 5% online audio budgets. The short segment cannot establish throughput over an entire scripted episode.

Compare the batched surface motion with an independent pointwise calculation before timing. Preserve the inventory and order of moving contacts and impacts, both endpoint velocities in both local frames, and the resulting unit-mean envelopes. The smooth session skips continuing loads and retains each new impact with stationary surface paths. Also time preparation and wrench application separately, including the renderer's copying and validation of reconstructed loads. Their paired sum measures the direct cost of the changed stages. Keep the full paired timings to detect additional effects downstream.

Use a fresh scratch directory for the logs and runtime artifacts. In PowerShell 7, set `$scratch` to that directory before running these commands from the repository root. The benchmark requires psutil.

```powershell
$env:PATH = "$PWD/build/native/Release;$env:PATH"
$env:PYTHONPATH = $PWD.Path
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$python = "$PWD/.venv/Scripts/python.exe"
$bench = "tests.sensors.pbr_engine.benchmark_collide_slide"
Push-Location -LiteralPath $scratch
try {
    & $python -u -m $bench --reverse > run1.txt
    & $python -u -m $bench > run2.txt
    & $python -u -m $bench --reverse > run3.txt
    & $python -u -m $bench > run4.txt
    & $python -m $bench --summarize run1.txt run2.txt run3.txt run4.txt
} finally {
    Pop-Location
}
```

### Sliding baseline

The `243fb1dd` point renderer and strict session ran on a Core Ultra 7 265K, RTX 5070 and Warp 1.20.0. Each fresh process used a Panda, OVRTX 64 × 64 scene RGB and depth, no tactile, 30 Hz control, 6 kHz solved substeps and 48 kHz stereo through ADC and Mel. The first two steps warmed both sessions. First-step times ranged from 4.76 to 5.60 s, excluding environment setup. Each of the next eight steps used the same solved batch for both sessions. Across four processes these 32 steps contained 59,000 captured points and 4,676 modulated sliding loads. Peak slip per interval ranged from 0.083 to 0.445 m/s. Peak absolute stereo differences ranged from 3.02 to 19.31 mPa. There were no impact pulses. Fresh solves varied slightly between processes.

| Wall time per control interval | Smooth mean / P95 (s) | Rough mean / P95 (s) | Overhead | Approximate 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Direct full step, 16 per mode | 4.008 / 4.819 | 4.080 / 4.998 | +1.80% | Different live solves |
| Paired full-step estimate | 4.040 / 4.822 | 4.110 / 4.830 | +1.72% | −3.45% to +6.89% |
| Paired online audio | 3.893 / 4.678 | 3.962 / 4.682 | +1.79% | −3.58% to +7.15% |

**Both budgets remain unconfirmed.** Direct overhead compares pooled means. Paired overhead averages the four within-process ratios of total times, with a Student t interval across processes. Paired full-step changes were −0.42%, +4.39%, −1.69% and +4.62% in run order. The dependence on session order limits inference from four runs. Preparing contact envelopes added 60.8 ms per step on average, about 1.5% of smooth full-step time. Profile that stage before optimizing. The two-session harness peaked at 5.28 GiB process working set and 70.9 MiB PyTorch allocations. Device-wide usage sampled after each pair reached 3.41 GiB. These figures include both sessions and cannot isolate incremental memory.

### Batched surface motion

The rerun used the same hardware and scene as the sliding baseline. Relative to `a5ca5143`, the timed point renderer batched the two endpoint projections and both local frame rotations per capture. The benchmark (Git blob `3305af68`) also collected Python garbage before timing each session to reduce order effects. Collection remained enabled during timing. The strict session remained at `9f07b89d`. After timing, the point renderer (`90f2676e`) restored original-row checks for legacy captures. Every measured capture had surface frames and ran those checks in both versions.

The four fresh processes alternated session order as above. First steps took 4.44 to 4.76 s. The 32 warmed intervals covered 59,000 points with 4,676 modulated sliding loads, no impacts and peak slip of 0.083 to 0.445 m/s. Peak stereo differences ranged from 3.02 to 19.31 mPa. The [scalar comparison](../../../../tests/sensors/pbr_engine/test_point_reconstruction.py) includes impacts and compares all retained paths and native envelopes exactly.

| Wall time per control interval | Smooth mean / P95 (s) | Rough mean / P95 (s) | Overhead | Approximate 95% interval |
| --- | --- | --- | --- | --- |
| Direct full step, 16 per mode | 3.807 / 4.486 | 3.875 / 4.552 | +1.79% | Different live solves |
| Paired full-step estimate | 3.831 / 4.482 | 3.857 / 4.508 | +0.68% | -0.07% to +1.43% |
| Paired online audio | 3.677 / 4.306 | 3.703 / 4.333 | +0.71% | -0.07% to +1.49% |

Both paired upper bounds cleared the respective 2% and 5% budgets on this segment. Full-step estimates increased by 0.37%, 1.31%, 0.27% and 0.76% in run order. Preparation added 14.6 ms per step and load application including copying and validation added 6.1 ms. Together they account for 0.54% of the smooth step and 0.56% of smooth online audio. The paired totals include the remaining 5.3 ms of average difference elsewhere in the sessions. Changes in collection timing and the smooth control limit direct comparisons with the earlier baseline.

Peak working set was 5.27 GiB, PyTorch allocations peaked at 70.9 MiB and sampled device usage peaked at 3.16 GiB across both sessions. An unrelated cached kernel of about 7 ms may have overlapped the four runs. The four-process intervals describe this short workload and leave full-episode variability open.

## A05 timing

For response solver qualification use the [paired accuracy and timing procedure](render/string_trials.md#paired-results). Compare the recorded library hashes with the build under test before applying those results.

Run `python -m tests.envs.benchmark_a05 OUTPUT solve` with the [seed 42 motion fixture](../../../../tests/envs/fixtures/seed42.npz). Use separate processes with `off`, `on` and `camera` in place of `solve` for the scripted prefix. Compare the first observation and subsequent control steps separately. Keep deep verification outside the online budget.

```mermaid
flowchart LR
    A[Prescribed trajectory] --> B[Restore separate sessions]
    B --> C[Compare pressure at both block sizes]
    D[Settled Bench script] --> E[Control and physics]
    E --> F[Optional live microphone observation]
    F --> G[Freeze recording]
    G --> H[Independent development replay]
    E --> I[Separate camera run]
```

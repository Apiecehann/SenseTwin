# Principled Physical Acoustic Engine

One-sentence responsibility: turn authored simulation telemetry, USD/config geometry and SI material priors into 48 kHz listener pressure directly at true microphone poses, with an object-level modal energy ledger for automatic pairwise audio and unchanged legacy pressure-budget accounting, without task identifiers or variant-letter branches in the physics.

The engine is organized by domain, not by historical layer number. Each domain may import only the domains below it; the module-level import graph is enforced by `tests/sensors/pbr_engine/test_architecture.py`. Extraction is the one consumer of a physics helper: it calls `resolve_strike_kinematics` to complete event speeds and contact times, but it never compiles a plan and never imports render.

```mermaid
flowchart TD
    subgraph CORE["core/ — contracts"]
        C1[constants · shapes · flow]
        C2[observation payload<br/>objects · hold timeline · loads · robot slot]
        C3[contact law]
        C4[calibration]
    end
    subgraph MAT["material/ — data"]
        M1[si prior · knobs]
        M2[preset · library]
    end
    subgraph EV["evidence/ — scene evidence"]
        E1[usd parser]
        E2[assets · bodies · scaling]
        E3[apply · projection]
        E4[warnings · deformation · release]
    end
    subgraph PHY["physics/ — compilation"]
        P1[bodies · bank]
        P2[modal]
        P3[body · group timeline · impact · slide]
        P4[loaded · strike]
    end
    subgraph EXT["extraction/ — observation"]
        X1[branches per mechanism]
        X2[granular]
        X3[pipeline · dsp]
    end
    subgraph REN["render/ — pressure"]
        R1[dispatch]
        R2[rigid · slide · joint · soft · fluid · granular · assembly · group]
        R3[kernels]
    end
    NATIVE["native/ C ABI"]
    SUP["supplement.py"]

    MAT --> CORE
    EV --> CORE
    EV --> MAT
    PHY --> CORE
    PHY --> MAT
    EXT --> CORE
    EXT --> MAT
    EXT --> EV
    EXT --> PHY
    REN --> CORE
    REN --> MAT
    REN --> EV
    REN --> PHY
    REN --> NATIVE
    SUP --> CORE

    click CORE "core/README.md" "core module"
    click MAT "material/README.md" "material module"
    click EV "evidence/README.md" "evidence module"
    click PHY "physics/README.md" "physics module"
    click EXT "extraction/README.md" "extraction module"
    click REN "render/README.md" "render module"
```

## Modules

| Module | Responsibility | Documents |
|---|---|---|
| `core/` | Shared contracts: constants, shape vocabulary, staged signal, observation payload, contact law and calibration. | [core](core/README.md) |
| `material/` | SI material priors, knobs, authored presets and the measured-strip library. | [material](material/README.md) |
| `evidence/` | USD parsing, asset inventory, geometry/material join and shape warnings. | [evidence](evidence/README.md) |
| `physics/` | Modal banks with coordinate/SI-unit inertia metadata, the generic element/junction graph compiler, scene templates, contact laws, impact/slide plans, held receiver with exact acceleration, required measured preloads and strike completion. | [physics](physics/README.md) |
| `extraction/` | Prefix-causal observation extraction, including granular scheduling. | [extraction](extraction/README.md) |
| `render/` | Per-mechanism 48 kHz listener pressure at true microphone poses, radiation kernels, the approved automatic pairwise modal energy ledger, legacy source-domain accounting and native binding. | [render](render/README.md) |
| `supplement.py` | Controlled WorldSonus neural fluid texture blended onto a physical track. | This page |
| `native/` | The C ABI of the principled impact kernel, including its direct listener export, and the optional SDT voices. | This page |

The formulas behind the physical models are recorded next to the code that owns them: [contact and modal formulas](core/physics.md), [physics models](physics/physics.md), [rendering physics](render/physics.md) and [extraction physics](extraction/physics.md).

## Dependency direction

| From \ To | core | material | evidence | physics | extraction | render |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| **core** | — | ✗ | ✗ | ✗ | ✗ | ✗ |
| **material** | ✓ | — | ✗ | ✗ | ✗ | ✗ |
| **evidence** | ✓ | ✓ | — | ✗ | ✗ | ✗ |
| **physics** | ✓ | ✓ | ✗ | — | ✗ | ✗ |
| **extraction** | ✓ | ✓ | ✓ | ✓ | — | ✗ |
| **render** | ✓ | ✓ | ✓ | ✓ | ✗ | — |

The event-kinematics helper in `physics/strike.py` is the only physics surface extraction reads; contact-law primitives stay in `core/`, so extraction never needs the plan compiler.

A few function-local imports remain for lazy registry lookups and optional heavy dependencies; the architecture test allows them only when they follow the same matrix.

## Automatic pairwise and legacy accounting

The approved automatic pairwise path and the legacy/statistical path share source compilation and direct microphone propagation, but not energy accounting. Automatic pairwise audio assigns vibration, radiated energy and physical loss to independent radiating modal owners; microphones are pure pressure readout. Legacy/statistical paths keep their existing one-metre source-domain pressure budget and listener-credit checks. The automatic path performs no budget-only reference render and grants no listener credit.

```mermaid
flowchart TD
    OBS["automatic pair sources<br/>signed bilateral port work"] --> OWNER["stable physical member identity"]
    OWNER --> GROUP["independent ModalBank / compiled group<br/>shared bench = one owner"]
    GROUP --> LEDGER["object-level modal energy ledger<br/>vibration + radiated + loss"]
    GROUP --> PRESSURE["pose-aware modal pressure"]
    PRESSURE --> MIC["microphone channels<br/>pure readout"]
    LEDGER --> META["modal_energy per owner"]
    OLD["legacy/statistical sources"] --> BUDGET["unchanged one-metre pressure budget"]
    BUDGET --> OLD_OUT["legacy listener credit + finalizer"]
    OLD_OUT --> OLD_MIC["legacy microphone pressure"]
```

A stable owner keeps cumulative radiated and loss energy across group switches and recontacts. A switch leaves the old bank decaying and starts the new bank at zero modal state; it does not reset cumulative physical output. The uncalibrated `friction_direct` opt-in is rejected because it has no audited owner/work allocation; default structural friction remains supported, and impact direct radiation keeps its separate existing event-cluster allowance. Native forced SI drive and the streaming object ledger are implemented. Test and real-render acceptance are recorded in [regression status](regression.md#verification-status), separately from the pending physical measurement. The [render boundary](render/README.md#automatic-pairwise-modal-energy-ledger) owns accumulation and microphone independence; the [physics ownership contract](physics/README.md#modal-group-energy-ownership) owns stable modal-group identity and radiation resistance.

## Listener and legacy-reference separation

The stage-3 spatial contract evaluates microphone pressure directly from resolved source/radiation geometry at the true world pose of each omnidirectional microphone. Any active legacy impact listener uses `sdt_pbr_render_principled_impacts_quad_listener`: static microphones pass one fixed retargeted complex gain per mode with stride `0`, while moving microphones pass per-sample gain tracks with stride equal to the sample count. The export evaluates listener pressure directly at the 48 kHz audio rate; the legacy no-listener exports remain unchanged. No one-metre waveform is scaled, delayed or otherwise converted into microphone audio.

```mermaid
flowchart LR
    OBS["microphone specs · true poses · frame"] --> CHECK{"any moving microphone?"}
    BANK["resolved modal surfaces"] --> STATIC["static retarget<br/>fixed gains · stride 0"]
    CHECK -->|"no"| STATIC
    BANK --> MOVING["moving retarget<br/>gain tracks · stride n"]
    CHECK -->|"yes"| MOVING
    STATIC --> EXPORT["native listener export<br/>direct pressure"]
    MOVING --> EXPORT
    EXPORT --> OUT["ordered listener pressure"]
    LEGACY["legacy no-listener exports<br/>unchanged"] --> LEGACY_OUT["legacy scalar pressure"]
    SOURCES["direct · compact · anchored statistical sources"] --> STATIC
    SOURCES --> MOVING
    REF["legacy/statistical one-metre render<br/>source-domain power and regression"] --> META["independent legacy budget metadata"]
    OUT --> LIMIT["per-microphone energy/credit<br/>legacy/statistical paths only"]
    META --> LIMIT
    AUTO["automatic pairwise modal energy"] --> AUTO_OUT["microphone pressure<br/>pure readout"]
```

The one-metre path remains available to legacy/statistical callers and regression. It supplies independent source-domain radiated-power and budget metadata, not a coefficient or waveform from which listener audio is derived. Automatic pairwise rendering does not invoke that reference path. The existing native listener export, modal ledger and forced SI drive integration are implemented. The [verification status](regression.md#verification-status) distinguishes focused coverage, recorded regressions and real-render acceptance from the pending physical measurement. The [microphone observation contract](core/microphone.md), [listener evaluation contract](physics/listener.md) and [render contract](render/README.md) own the detailed boundaries.

## Contracts

`core/observation.py` defines the payload crossing from extraction into physics and render. It carries authored `group_objects`, `group_holds` and `group_loads`, measured group and support preloads, event-time `GroupObject` frames, external-support records, the automatic-mode flag, geometry provenance fields, and the minimal `RobotSourceSlot` (`source_id`, `object_id`, `port`, `time_s`, `provenance`). The slot records provenance only and produces no sound this round. Core declares these contracts and does not depend on physics; render validates group identities, intervals and posed contact geometry at the boundary before dispatch.

Every radiating face and wall uses the same full-space \(\rho_0\omega/(4\pi)=\rho_0f/2\) radiation operator. Body and graph radiation damping use the far-field solid-angle mean of cross-component coherent gains, not receiver pressure squared. Loaded receivers use exact acceleration \(a=f-2\gamma v-(\omega^2+\gamma^2)q\). Legacy/statistical public group/assembly/timeline paths keep independent source-domain \(4\pi\) accounting with `credited_work_j = sum(P)/f_s + sum(E)` and `source_reference_energy_j` from one no-listener reference render; each listener channel applies its own geometry-corrected `listener_energy_j`/`listener_credit_work_j` check before the same gain → float32 → finite → clip finalizer. The automatic pairwise path instead reports `modal_energy` per radiating owner and uses microphone pressure only as readout, without listener credit or a budget-only reference render.

A contact's impulse, duration and peak force form an optional all-or-none measurement summary. A summary-free strike is legal and may take energy from `DiscreteStrikeEvent`; the group path still requires both endpoint identities. The contact record remains the single statement of contact kind, ports and direction.

`core/flow.py` carries `StageFinished`. A staged computation raises it instead of returning early, so a coordinator can turn the tail of a computation back into a normal return without threading a sentinel through every stage.

`physics/graph` is the framework's model interface: generic elements and junctions, compiled to a `ModalBank`. `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` are self-describing numeric values paired with a generalized coordinate and SI unit: m/kg for the existing length-referred mechanical coordinates and m³/(kg/m⁴) for a duct's volume-displacement coordinate \(Q\). Scene templates calibrate a generic graph to a specific object and are the only layer that may know a legacy `shape` name. The scene-first interface is complete: every accepted body resolves through `body_scene.RULES`, and an unmatched description raises `SceneUnavailable`.

## Contact-group timeline

`group_impact` composes authored N-object contact sets. Hold boundaries automatically partition time into half-open intervals, and an event on a boundary belongs to the new interval. Every interval group renders a complete clip; old and new group clips are summed so the old decay tail remains audible. `assembly_impact` is the single-object, no-sustained-contact special case with no direct radiation.

```mermaid
flowchart LR
    OBS["CausalSceneObservation<br/>objects · holds · loads · events"] --> BOUNDARY["render boundary<br/>identity · interval · posed contact validation"]
    BOUNDARY --> GROUPS["physics group plans<br/>escaped ids · immutable port rows"]
    GROUPS --> OLD["old interval group<br/>complete clip"]
    GROUPS --> NEW["new interval group<br/>complete clip"]
    OLD --> SUM["samplewise modal sum"]
    NEW --> SUM
    OBS --> DIRECT["event endpoint collision law<br/>direct radiation once"]
    SUM --> PRESSURE["modal + direct source geometry<br/>at true microphone poses"]
    DIRECT --> PRESSURE
    PRESSURE --> LISTENER["direct listener pressure"]
    PRESSURE --> BUDGET["legacy/statistical independent 1m budget<br/>radiated ≤ input"]
    LISTENER --> FINAL["legacy per-channel energy/credit<br/>finite float32 · |PCM| ≤ 1"]
    BUDGET --> FINAL
    AUTO["automatic pairwise modal pressure"] --> AUTO_MIC["microphone pressure<br/>pure readout"]
    AUTO --> LEDGER["modal_energy per owner<br/>vibration · radiated · loss"]
```

Each event derives its collision law from both endpoint ports' element materials and dimensions, `GroupObject` mass, curvature and static flag. Unsupported capabilities raise explicitly; the group path never guesses a shape. A silent bank suppresses only its modal contribution, not direct radiation. The [contact-group contract](physics/contact_groups.md) owns the detailed identity and timeline rules.

Sustained-contact compilation requires complete Newton-derived measured preloads and uses them directly for contact stiffness. Analytic statics is removed: missing measured evidence rejects a sustained-contact group instead of synthesizing loads, while telemetry without sustained-contact evidence remains on the two-body path. Internal member-member preloads set junction stiffness only; external-support reactions alone enter force/moment residual diagnostics against weights and declared loads. No path redistributes measured loads. Per-contact friction is diagnostic in both authored and automatic modes; grounded groups mark equilibrium residuals unevaluated rather than claiming zero imbalance. The formal desktop 562 Hz load-removal measurement remains pending and is not changed by this work. The separate three-stage outline's stage 3 remains arbitrary-action acceptance; it is distinct from the approved spatial-listener architecture. The earlier boundary/vessel migration is recorded only as history in [regression.md](regression.md).

## Spatial listener scope

The spatial path is omnidirectional and free field. It adds no room reverb, occlusion or absorption and does not change the online sensor's causal `64`-bin Log-Mel algorithm or observation shape. `RobotSourceSlot` remains provenance-only and silent. Phase-free statistical sources keep their existing power-versus-coherence scheduling and require physical anchors; independent random-event processes add expected power, while tracks sharing one event remain coherent. Missing anchors are errors rather than implicit receiver placements.

The later reviewed modal-inertia correction upgrades the exact-float32 legacy baseline to `golden_v10` and preserves v9 as the movement reference. The real desktop 562 Hz load-removal measurement remains pending by user decision. The direct listener export is implemented; its [verification status](regression.md#verification-status) distinguishes focused coverage, the recorded acoustic-engine regression and the pending physical measurement.

## Automatic-contact production boundary

The engine continues to consume objects, holds, events and measured preload evidence; it does not import simulation or classify Newton contacts inside physics or render. The implemented producer lives in the audio tier and crosses the existing observation boundary. `AutomaticContactRuntime` resolves configured labels against each control-step batch, retains immutable CPU captures and saves a versioned artifact. Offline loading and application select one Newton world, map shape/body identities to acoustic members, external kinematic supports or ignored ground, aggregate manifold points by canonical port pair, and classify candidate, sustained and released states with hysteresis before constructing records.

```mermaid
flowchart LR
    SIM["simulation<br/>control-step solved contacts + separate end poses"] --> RT["audio automatic-contact runtime<br/>label resolution · CPU history"]
    RT --> IO["versioned artifact<br/>manifest + numeric arrays"]
    IO --> AUTO["offline producer<br/>world filter · mapping · lifecycle"]
    MAN["manual declarations<br/>hardcoded glue · weld · bolt only"] --> AUTO
    AUTO --> OBS["core observation<br/>event-time GroupObject frames · holds · supports · preloads · diagnostics"]
    OBS --> PHYS["physics<br/>contact groups + signed bilateral port work"]
    OBS --> REN["automatic pairwise render<br/>object/modal-group energy ledger"]
    REN --> MIC["microphone pressure<br/>pure readout"]
    REN --> META["modal_energy per owner"]
    OBS --> LEGACY["legacy/statistical render<br/>unchanged pressure budget"]
    AUTO -. "transient collision" .-> EV["pairwise impact and segment producer"]
    EV --> OBS
```

Automatic mode supports rigid point/area auto mapping only; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Event-time poses are sampled snapshots, not continuous time-varying modes. Exact duplicate manual declarations win with a diagnostic and conflicts are errors. Telemetry holds and preloads are replaced. Each preload window is atomic: all active contacts must share complete consecutive control captures, and a gap or active-set change rejects the whole window. The [automatic contact model](physics/contact_groups.md#automatic-production-contact-model-approved-planned) is authoritative for production evidence. The approved [modal-ledger render boundary](render/README.md#automatic-pairwise-modal-energy-ledger) replaces shared pressure-budget accounting only for automatic pairwise audio; its native SI drive integration and streaming ledger are implemented, with verification recorded in [regression status](regression.md#verification-status). [Regression.md](regression.md) records existing acceptance gates and remaining physical-validation limits.

## Native libraries

The impact kernel is the only library an impulse render needs. Its C ABI has three unchanged impact exports: the legacy real-gain impact render, the legacy quadrature impact render, and `sdt_pbr_render_principled_impacts_quad_listener` for direct listener pressure. The listener export accepts fixed complex gains with stride `0` or per-sample gain tracks with stride equal to the sample count; it adds listener readout without changing either legacy export. The additive `sdt_pbr_render_principled_bank_from_pulses` export renders one bank from read-only precomputed contact pulses into caller-cleared audio; it accepts the same fixed/per-sample listener gains and never clears audio. The additive `sdt_pbr_render_principled_prepare_impact_pulses` export writes only compact force-pulse and derivative tables, so production preparation allocates no full-clip dummy audio, force or derivative buffers. Group rendering prepares one shared pulse table per observation, then makes one additive single-bank call per group in compiled-plan order. A renderer that also drives the liquid and friction voices opens `pbr_sdt`, which is built from the kernel sources plus the SDT voices, so Python binds every export it uses from one handle.

The additive forced-bank export `sdt_pbr_render_principled_bank_from_forcing` applies exact zero-order-hold modal dynamics to signed generalized acceleration tracks. Its energy companion measures independent signed port work and analytic radiation/loss integrals. The fixed-size `sdt_pbr_render_principled_modal_energy_forced_summary` export streams final and worst-case scalars; `sdt_pbr_render_principled_modal_energy_forced_summary_checkpoints` additionally returns cumulative signed work at sorted sample boundaries from the same pass. Forced impact preparation uses an absent seating track as the unit-seating sentinel rather than a clip-length all-ones buffer. These exports own no microphone state and publish outputs only after complete validation and rendering. The older direct-increment modal-energy export remains available with its original empirical recurrence and ABI.

```mermaid
flowchart TD
    subgraph KERNEL["Impact kernel sources"]
        EXPORTS[principled_exports.cpp<br/>C ABI] --> ORCH[principled_kernel.cpp<br/>plan requirements and order]
        EXPORTS --> LEGACY_EXPORTS["legacy real-gain + quadrature + listener exports<br/>unchanged"]
        EXPORTS --> ADDITIVE["single-bank additive export<br/>read-only pulses · caller-cleared audio"]
        EXPORTS --> PULSE_ONLY["pulse-only preparation<br/>compact pulse + derivative tables"]
        EXPORTS --> FORCED_AUDIO["forced-bank audio export<br/>exact ZOH modal dynamics"]
        EXPORTS --> FORCED_ENERGY["scalar summary + checkpoints<br/>signed work · radiated · loss"]
        FORCED_AUDIO --> ZOH[forced_bank.cpp<br/>per-mode state and readout]
        FORCED_ENERGY --> SUMMARY[forced_summary.cpp<br/>streaming scalars + work checkpoints]
        SUMMARY --> ZOH
        ZOH --> PSD[forced_speed.hpp<br/>analytic speed integral]
        PULSE_ONLY --> ORCH
        ORCH --> PULSE[contact_pulse.cpp<br/>contact pulse and decimation]
        ORCH --> BANK[modal_bank.cpp<br/>damped poles and radiation]
    end
    subgraph VOICES["SDT voice sources"]
        FLUID_API[sdt_fluid.cpp<br/>C ABI] --> VOICE[fluid_voice.cpp<br/>state and droplet schedule]
        VOICE --> BANDS[fluid_bands.cpp<br/>stream, cup and droplet bands]
        FRICTION_API[sdt_friction.cpp<br/>C ABI and LuGre pair]
        SHARED[sdt_runtime.cpp<br/>sample-rate session and owners]
        VOICE --> SHARED
        FRICTION_API --> SHARED
    end
    PRINCIPLED["pbr_principled<br/>always built, SDT-free"]
    BRIDGE["pbr_sdt<br/>needs the external SDT sources"]
    KERNEL --> PRINCIPLED
    KERNEL --> BRIDGE
    VOICES --> BRIDGE
    COMMON["pbr_common.h · pbr_dsp.h"]
    PRINCIPLED --> COMMON
    BRIDGE --> COMMON
```

| File group | Owns |
|---|---|
| `principled_exports.cpp` | The unchanged legacy/listener impact exports, additive pulse-only preparation and single-bank exports, forced-bank audio export and scalar energy exports; the only place the kernel is called from C. |
| `principled_kernel.cpp` | The requirements a plan must satisfy, pulse-only preparation and the order in which pulses and banks render. |
| `contact_pulse.cpp` | One impact event as a band-limited force pulse and its derivative. |
| `modal_bank.cpp` | One body's damped poles driven by the event pulse trains; the pole state and the radiation gain are native complex values. |
| `forced_bank.cpp`, `forced_energy.cpp`, `forced_summary.cpp` | Exact zero-order-hold forced state, signed port work, analytic radiated/nonradiative energy and streaming summaries with cumulative-work checkpoints. |
| `forced_bank.h`, `forced_bank_internal.hpp`, `forced_mode.hpp`, `forced_speed.hpp` | Forced-bank validation and state contracts, per-mode transition data and the cancellation-resistant analytic speed integral. |
| `modal_energy.cpp`, `modal_energy.h` | The older direct-increment modal-energy recurrence and its unchanged ABI. |
| `sdt_fluid.cpp`, `sdt_friction.cpp` | The two SDT exports: argument requirements, the session and the clip buffer. |
| `fluid_voice.cpp`, `fluid_bands.cpp` | The liquid voice's state, droplet schedule and spectral bands. |
| `sdt_runtime.cpp` | The per-image SDT session and the RAII owners for the SDT heap types. |
| `pbr_common.h`, `pbr_dsp.h` | Physical constants, requirement-list predicates and the filter primitives. |

The impact kernel, including the listener export, is SDT-free and keeps no state, so any thread may render with it. The SDT bridge cannot: SDT holds the sample rate and its generator state in process globals, so every SDT-backed entry point takes one session for the whole render. Concurrent bridge renders serialise within one loaded `pbr_sdt` DSO image; that mutex does not coordinate separately loaded images or direct SDT calls outside the bridge.

`native/CMakeLists.txt` builds the kernel as `pbr_principled`, and with `PBR_BUILD_SDT_BRIDGE=ON` the bridge as `pbr_sdt`; both targets compile the kernel sources. `scripts/build_native.py` drives CMake on MSVC and gcc. The bridge links SDT sources that this repository does not ship, so `tests/sensors/pbr_engine/test_native_bridge_gate.py` builds it against the stub SDK in `tests/sensors/pbr_engine/sdt_stub/` and opens the result with the real renderer. The stub fixes the ABI the bridge expects: the gate proves that the bridge's translation units agree with each other and with Python, not that they match any particular SDT revision. The instrumented stub target additionally provides deterministic resonator stepping and test-only DSP/state queries. `test_sdt_friction_decay.py` uses it to verify one body-resonator DSP call per sample across loaded, separated and recontacted frames, free decay under zero contact force, continuous recontact state, prefix causality and repeat determinism. Its mutation gates reject missing and duplicated separation DSP calls. These are bridge-control-flow checks, not physical SDT parity; an independent real-SDT comparison runs only when `PBR_REAL_SDT_LIB` names an available bridge and otherwise skips.

### Native optimization boundary

The final P5 change retains coefficient caching only for SVF filters whose cutoff, Q and sample rate are constant within a voice. Time-varying slosh, auxiliary-slosh and cup filters still recompute their coefficients per sample. The native build keeps the scalar path with MSVC `/fp:strict` and GCC `-ffp-contract=off`; it uses neither fast-math nor `-march=native`, and retains no AVX2 runtime dispatch. Contact-buffer reserve/scratch reuse, static-listener modal-gain hoisting and AVX2 experiments did not meet the performance gate or regressed, so those changes were reverted or removed. The measured constant-filter gains and bitwise cached/uncached comparison are recorded in [regression.md](regression.md#final-native-optimization-results-2026-12-11).

## Compatibility facades

The root modules `evidence_geometry.py`, `distributed_contact.py`, `presets.py`, `si_materials.py`, `usd_geometry.py`, `loaded_contact.py`, `granular_evidence.py`, `deformation_evidence.py`, `release_materials.py`, `geometry_warnings.py`, `sim_bridge.py` and `flow.py` remain importable for external callers. They are the only compatibility layer: engine subpackages must import concrete modules, never these facades. The extraction, physics and render surfaces have no facade of their own; import them from their domain packages.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` constructors (`PBRAcousticLibrary`, `PBRPhysicalRenderer`, `extract_scene_observation`) and the WorldSonus conditioning scripts (`scripts/render_sonic_bench_pbr.py`, which builds the native library and renders the 364-slot release).

Outgoing: ordered 48 kHz finite float32 listener pressure clipped to normalized PCM \([-1,1]\), plus path-appropriate metadata: object-owned modal energy for automatic pairwise audio or independent source-domain credited work for legacy/statistical callers. `render_mono_48k` remains the legacy static one-microphone interface, with automatic measured observations selecting their object-ledger route. The engine never writes datasets or videos itself.

## Verification

```bash
pytest -q tests/sensors/pbr_engine/
```

`tests/sensors/pbr_engine/test_architecture.py` enforces the dependency matrix, the absence of wildcard imports and eager domain initializers, the import-breadth budget and the 300-line file limit (one authored preset table, `material/preset/catalog.py`, is exempt because splitting it would invent a boundary the data does not have). The regression baseline and its pinned environment are documented in [regression.md](regression.md). Three fluid comparisons and the native-fluid ordering check skip when the externally distributed SDT binary is absent; the native parity tests use the kernel built by the bridge gate or by `scripts/build_native.py`. Focused direct-listener coverage lives in `test_native_listener.py` and `test_spatial_render.py`; the canonical [verification status](regression.md#verification-status) distinguishes focused coverage, the recorded acoustic-engine regression and the pending physical measurement.

## Documents

- [Core](core/README.md) · [Material](material/README.md) · [Evidence](evidence/README.md)
- [Physics](physics/README.md) · [Extraction](extraction/README.md) · [Render](render/README.md)
- [Regression baseline](regression.md)

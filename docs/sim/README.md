# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Those files are built from `paths` and their own metadata; they learn which task, robot and sensors to host from the configuration they are handed, and answer with resolved backends and facts.

`sim.preflight` is the non-launching validation seam used by every environment entry. It validates a deep copy of the task config against IsaacLab's launch rules, reports whether any component requires Kit, checks that a requested PPISP runtime is installed, and verifies that preflight did not import `omni`, `carb`, or `isaacsim`. The caller keeps its original config; only the environment's real launch resolves and mutates launcher placeholders.

Installation metadata has its own low-level seam: `sim.upstream` resolves third-party symbols, and `sim.install.models` owns model conversion. The install and backend packages meet at these modules.

The simulation stack targets IsaacLab 3.0.0. `sim.upstream` registers `sensetwin` as a Warp-native implementation source before the upstream manager environment adapts a task configuration. This is an origin declaration, not a second implementation: SenseTwin MDP terms already write Warp arrays and must not be mistaken for Torch terms looking for an IsaacLab twin.

OVRTX rendering uses IsaacLab's native per-camera render data, RGB-D products and batched submission. SenseTwin adds the cross-process RTX lifecycle guard, bounded synchronous step, and a narrow lookup bridge for IsaacLab's private renderer registry. Render-product creation, camera routing, and submission stay with IsaacLab.

PPISP remains an optional backend capability rather than a Kit dependency. The newton-warp and OVRTX paths both consume IsaacLab's `CameraCfg.isp_cfg`; camera calibration and the sensor-only dataset boundary belong to the sensors and recording modules.

A run that integrates soft bodies is built on `isaaclab_contrib.coupling`. The backend adapter is `sensetwin.sensors.tactile.backends.newton_coupler`: it sizes the soft entry, carries the contact-sensor slot, and exposes the per-substep seam a gel's carry and a specimen's clip loads use. `newton_pad_solver` and `newton_audio_coupler` state the two routes; cloth's legacy loop stays in `newton_audio_legacy`.

Rigid-contact observability has two products. `PairNormalForce` remains the aggregate normal-load reading used by task gates. The raw contact-force collector preserves each solver-substep contact's identity, wrench, normal and contact geometry in an immutable snapshot for offline acoustic compilation and diagnostics. It is an observation seam: it does not change the contact solver, infer a task, or replace the aggregate reading.

The automatic recorder owns a device-resident latest view and replaces it at each solved-substep boundary using that substep's pre-step body poses. One capture kernel publishes the latest view and advances its sequence counter from lane zero, including zero-contact captures, so one substep always costs one kernel launch. Contact capacity remains positive and bounded by the solver allocation; the control-end drain and the immutable batch schema are unchanged. Capture uses device buffers without host synchronization, while the CPU drain remains outside CUDA Graph.

On CUDA, the drain packs the count, sequence, both body-pose sets and all contact fields into one contiguous device staging buffer. A Torch-owned pinned host buffer receives one asynchronous device-to-host transfer, followed by one synchronization of that transfer's stream; typed views then construct the same immutable CPU tuples. The staging allocation remains alive through synchronization. Reset retains it for reuse; close and rebind synchronize before releasing it. Bind caches immutable CPU identity maps so draining does not copy them again. CPU and other non-CUDA devices retain the direct per-buffer drain. Packing, transfer and synchronization are rejected during Graph capture; the capture kernel remains the only recorded operation.

## Acoustic pair-summary acquisition

The audio tier additionally receives a compact per-control-step summary for each canonical unordered world/shape pair. Simulation accumulates occupancy, normal and tangential impulses, dissipated friction work, slip distance, first-occupied-substep closing speed, midpoint and normal, and longest absence from solved substeps. That first-contact geometry records the pair's first occupied substep: the midpoint is the mean of its endpoint points transformed to world space with that substep's pre-step body poses, and the normal is canonicalized to the pair's shape order. Occupancy counts pair-substeps rather than manifold rows, and its denominator includes zero-contact substeps. The accumulator preserves pre-step body poses and velocities because contact-point slip, work and first-contact geometry include rotation. Simulation acquires these summaries; the offline automatic-contact producer classifies their lifecycle and joins them to acoustic ports and materials.

```mermaid
flowchart LR
    SUB["solved substep contacts<br/>pre-step poses + velocities"] --> ACC["device pair accumulator<br/>fixed capacity · atomics"]
    ACC -->|"one control-step drain"| CPU["immutable CPU pair summaries"]
    CPU --> ART["audio artifact v2"]
    LATEST["legacy latest snapshot"] --> CPU
```

The summary table, fixed-capacity slots and staging buffers are allocated at construction or bind, not on every control step. Reset zeroes their contents while retaining those allocations and the identity bindings for reuse; close and rebind release and reconstruct them. Captured substeps perform device-only work; the single pinned transfer and its synchronization occur outside CUDA Graph. Summary draining has its own destructive interval contract and does not change the repeatable latest-snapshot read. Capacity overflow and invalid clocks fail explicitly. Missing capture intervals remain explicit artifact diagnostics and are handled offline: the producer rejects affected event/preload windows rather than interpolating across a gap. Environment ownership drains once at the completed control boundary, independently of whether an audio observation was requested, and composes with existing specialized solver managers.

## Optional acoustic source stage

`sensetwin.sim.audio` owns optional vibration/audio source simulation. It turns solved force and speed, an explicit control-step duration and current world pose into a device-resident source frame containing sanitized force/speed, impulse, activity, accumulated source energy, the material-weighted linear spectrum and pose. Its state is per environment; repeated delivery of one step id is idempotent, and reset clears only the selected environments and advances a generation.

The source stage runs on demand before the sensor stage when a caller needs its telemetry. It performs no ring buffering, Log-Mel conversion, observation packing, contact-driver recording or offline pressure rendering. `AudioSensor` remains the owner of sampling, ring state and the online Log-Mel observation. The [audio source contract](audio/README.md) owns the frame lifecycle and reset semantics.

The explicit `AudioStepRuntime` composes one source and one named sensor for environments that opt in. It owns the `(physics step id, reset generation)` cache, prepares once before physics, and exposes the resulting Torch view without host reads. A separate host-view helper is the recording D2H boundary. Default environment audio behavior is unchanged.

```mermaid
flowchart LR
    PRE["on-demand pre-step<br/>force · speed · dt · pose · step id"] --> SRC["optional sim.audio source<br/>impulse · activity · energy · linear spectrum"]
    SRC -->|"latest AudioSourceFrame"| SENSOR["AudioSensor<br/>sampling · ring · Log-Mel"]
    SRC -->|"source telemetry"| CALLER["explicit caller"]
    SENSOR --> OBS["policy observation + recording"]
```

## Warp 1.17 APIC/Torch State Bridge

`sensetwin.sim.backends.apic_torch` is the optional state boundary for Warp 1.17 API Capture (APIC) graphs. It accepts only the validated 1.17.0 runtime and defaults to FP64 without converting data. Torch views retain their shape, strides, and storage offset; their Warp wrappers use allocation-wide bounds so independently wrapped views of one Torch storage share an APIC region. `wrap` initializes Warp before using the Torch adapter, so it also works as the first bridge call in a fresh process.

`LoadedGraph` requires an explicit `layouts` mapping with one `TensorLayout` per bound template and graph parameter. Each layout records the capture-side Warp dtype, Warp-adapter shape and byte strides, Torch storage offset in bytes, and whole-storage byte size. Warp 1.17 loaded-graph metadata retains only region byte size, so these caller-supplied capture facts cannot be recovered from the graph. The bridge rejects missing, extra, or mismatched names and validates dtype, shape, strides, storage offset, allocation size, and graph-region size exactly before binding. Equal byte size alone never establishes compatibility, including between `vec3d`, `float64`, `int64`, and `uint64`.

```mermaid
flowchart LR
    T["Torch-owned state<br/>strided views · storage offsets"] --> W["allocation-wide Warp views"]
    W --> L["live APIC CUDA graph<br/>Warp-owned capture stream"]
    L --> T
    T -->|"Torch D2D push"| G["loaded APIC graph regions"]
    G -->|"Torch D2D pull"| T
    G --> R["CUDA Graph replay<br/>same graph stream"]
```

A live graph records a Warp-only target on a Warp-owned stream, with Torch routed to that stream for replay and state mutation. The caller preloads kernel modules and keeps source tensors alive; the bridge retains every captured region base, including capture-time scratch, until close. Native Warp 1.17 live APIC replay keeps that scratch allocation and persists its contents across replays unless a recorded operation overwrites them. A loaded graph instead serializes graph-scoped scratch by size and relies on the recorded operations to reconstruct the scratch needed for replay; it does not inherit the live capture's scratch history. Scratch-dependent loaded results therefore follow the recorded-operation baseline rather than prior live replays. The bridge does not insert device-to-host copies or resets to hide this difference. A loaded graph owns its parameter regions and exposes their stable `get_param_ptr` addresses as Torch views. Push, pull, and replay enter the exposed `torch_stream` themselves, and callers route other Torch state mutations through it. These operations use no host copies or steady-state synchronization. Outstanding Torch aliases retain their loaded graph, and close synchronizes only during teardown.

Warp 1.17's native `set_param` and `get_param` are not part of this boundary: they issue host/device copies even for device pointers, and `get_param` synchronizes. APIC save remains an explicit boundary outside steady state and snapshots device regions to host. Capture targets must not contain Torch operations because APIC serialization records Warp operations only. The bridge depends on private Warp 1.17 internals: `wp._src.types.type_size_in_bytes`, array `_ref`/`_owner` retention, and `graph._apic_capture._regions` for live-region lifetime inspection. The exact-version guard limits this exposure but does not make those internals a public contract. Other Warp versions are rejected until their bridge behavior is validated.

## Incoming Connections

Higher layers ask simulation to preflight a task config, install or verify a runtime, resolve an upstream backend symbol, declare their Warp-native source, apply process-wide physics settings, construct a Stage, provide a Newton/Warp/OVRTX behavior, collect raw solver-substep contact forces, or update the optional acoustic source stage with solved contact inputs. Installation requests are validated by the installer and capability checker. Physics requests identify a preset and required sampling margin.

## Outgoing Connections

Simulation returns preflight facts, a booted capability/session record, resolved backend symbols, process-level configuration values, backend objects or callbacks, requested raw contact-force snapshots, the latest optional acoustic source frame, and optional Warp 1.17 APIC/Torch state bridges. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions.

Read [rendering.md](rendering.md) for the OVRTX lifecycle and native multi-view boundary.

Read [audio/README.md](audio/README.md) for the optional source-stage boundary.

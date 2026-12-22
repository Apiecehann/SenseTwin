# Simulation

Simulation owns process-level simulation configuration, backend adapters, dependency installation, probing, and boot.

Source ownership is split between `sensetwin/sim/install/`, `sensetwin/sim/backends/`, and `sensetwin/sim/config.py`. Those files are built from `paths` and their own metadata; they learn which task, robot and sensors to host from the configuration they are handed, and answer with resolved backends and facts.

`sim.preflight` is the non-launching validation seam used by every environment entry. It validates a deep copy of the task config against IsaacLab's launch rules, reports whether any component requires Kit, checks that a requested PPISP runtime is installed, and verifies that preflight did not import `omni`, `carb`, or `isaacsim`. The caller keeps its original config; only the environment's real launch resolves and mutates launcher placeholders.

Installation metadata has its own low-level seam: `sim.upstream` resolves third-party symbols, and `sim.install.models` owns model conversion. The install and backend packages meet at these modules.

The simulation stack targets IsaacLab 3.0.0. `sim.upstream` registers `sensetwin` as a Warp-native implementation source before the upstream manager environment adapts a task configuration. This is an origin declaration, not a second implementation: SenseTwin MDP terms already write Warp arrays and must not be mistaken for Torch terms looking for an IsaacLab twin.

The OVRTX adapter owns lifecycle guards, bounded synchronous steps, renderer lookup and joint preview scheduling. IsaacLab retains camera registration, pose publication and sensor readback.

```mermaid
flowchart LR
    B["Bench preview"] -->|Observer request| A["Simulation adapter"]
    B -->|Normal sensor read| C["Vision and IsaacLab"]
    C -->|Camera batch| A
    A -->|Scheduled products| N["OVRTX"]
    N -->|Results by path| A
    A -->|Sensor products| C
    A -->|Copied observer frames| B
```

PPISP remains an optional backend capability rather than a Kit dependency. The newton-warp and OVRTX paths both consume IsaacLab's `CameraCfg.isp_cfg`; camera calibration and the sensor-only dataset boundary belong to the sensors and recording modules.

A run that integrates soft bodies is built on `isaaclab_contrib.coupling`. The backend adapter is `sensetwin.sensors.tactile.backends.newton_coupler`: it sizes the soft entry, carries the contact-sensor slot, and exposes the per-substep seam a gel's carry and a specimen's clip loads use. `newton_pad_solver` and `newton_audio_coupler` state the two routes; cloth's legacy loop stays in `newton_audio_legacy`.

## Incoming Connections

Higher layers ask simulation to preflight a task config, install or verify a runtime, resolve an upstream backend symbol, declare their Warp-native source, apply process-wide physics settings, construct a Stage, or provide a Newton/Warp/OVRTX behavior. Installation requests are validated by the installer and capability checker. Physics requests identify a preset and required sampling margin.

Before a preview sensor read, [Bench](../envs/sim2real_bench/README.md) supplies the observer layer, view bindings and sampling request. Simulation combines those products with the next synchronous camera submission on the same renderer, completes any additional observer work separately and makes one set of copied frames available for that capture. A failed or abandoned capture must leave no request or frames for a subsequent read.

### World-specific welds

[Bench](../envs/sim2real_bench/README.md#episode-scoring) supplies attachment declarations before Newton builds the scene. A weld can only join bodies in the same world. Simulation groups equality constraints by world and keeps each attachment mapped to its own row as the ordering changes.

```mermaid
flowchart LR
    B[Bench declarations and scene width] --> I[Initialize welds in every world]
    I --> M[Newton equality constraints]
    E[Attachment event] -->|Selected worlds and optional relative pose| U[Update selected rows]
    R[Episode reset] -->|Default enabled states for selected worlds| U
    U --> M
    M --> S[Solver]
```

Reset restores the declared enabled states and leaves stored relative poses intact. A task that attaches bodies at an episode-specific pose must provide that pose when it binds them again. An update without a world selection applies to every world.

### Solved rigid contact forces

`newton_pair_force.py` owns individual normal-force reads and access to solved Newton contacts. `newton_pair_batch.py` owns batch eligibility and reduces all queries in one pass over the contacts.

Automatic batching requires a nonempty set of native monitors with unmodified reads, a shared Newton manager, one CUDA device and a common shape and environment layout. Selectors remain fixed for the lifetime of a batch.

```mermaid
flowchart LR
  Buffer[Solved rigid contacts] --> Match[Match shape groups in either order]
  Queries[Pair selectors] --> Match
  Match -->|Once per matching query| World[Assign environment from first group]
  World --> Sum[Sum absolute normal loads per query and environment]
  Sum --> Sample[Current device sample in newtons]
```

If both shapes belong to the first group, the first shape in contact order determines the environment. Contacts without an assigned environment contribute nothing. Overlapping queries each receive the full contribution. A query with no matching contacts in a world yields zero.

Missing solved forces raise an error even on an empty sample. Batch reads skip the kernel at zero capacity and check device and storage size only for contact buffers the kernel accesses. Negative shape indices contribute nothing. A shape or environment index beyond the layout invalidates the sample. Direct reads raise an error. Deferred reads carry the failure on the device for [Bench](../envs/sim2real_bench/README.md) to check at publication.

Batch results follow query order within each environment and remain valid until the next read. Callers that retain them across samples must copy them. Individual reads still return independent snapshots.

## Outgoing Connections

Simulation returns preflight facts, a booted capability/session record, resolved backend symbols, process-level configuration values, and backend objects or callbacks. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions.

Read [rendering.md](rendering.md) for the OVRTX lifecycle, scheduling and limits of rendering equivalence.

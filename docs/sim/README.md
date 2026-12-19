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

## Outgoing Connections

Simulation returns preflight facts, a booted capability/session record, resolved backend symbols, process-level configuration values, and backend objects or callbacks. Runtime, sensors, robots, content, tasks, and tooling consume these outputs. Simulation does not know which task is being run.

Read [physics.md](physics.md) for preset decisions.

Read [rendering.md](rendering.md) for the OVRTX lifecycle, scheduling and limits of rendering equivalence.

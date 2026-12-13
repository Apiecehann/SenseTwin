# Optional Audio Source Stage (`sensetwin.sim.audio`)

One-sentence responsibility: simulate optional per-environment vibration/audio source excitation on the caller's Torch device without producing a sensor observation.

The stage is an on-demand pre-step. A caller that needs source telemetry invokes it after obtaining solved force/speed and the current pose, and before any downstream sensor processing. It is not an implicit physics hook and does not change environment, policy or recording behavior. CPU is available as a NumPy-oracle/reference execution device; CUDA is the default online device.

```mermaid
flowchart LR
    IN["solved force + speed<br/>dt · world pose · step id · env mask"] --> VAL["sanitize + validate<br/>device-resident"]
    VAL --> EXC["impulse + activity"]
    EXC --> ENV["per-environment energy decay"]
    MAT["precomputed material spectrum"] --> SPEC["linear source spectrum"]
    ENV --> SPEC
    VAL --> FRAME["latest AudioSourceFrame<br/>valid until update/reset"]
    SPEC --> FRAME
    FRAME --> SENSOR["AudioSensor<br/>sampling · ring · Log-Mel"]
    FRAME --> TEL["explicit telemetry consumer"]
```

## Boundary

The source stage owns force/speed sanitization, the positive force-rise impulse, thresholded activity, exponentially decaying source energy, the material-weighted linear spectrum and pose passthrough. It mirrors the excitation constants and formulas used by `AudioSensor.ingest`; the material spectrum and decay are computed once at construction rather than once per step. `sensetwin.sim.audio.materials` owns the shared material profiles and frequency coordinates, so simulation has no dependency on the sensor package; `audio_driver` re-exports those same objects for compatibility.

`AudioSensor` owns sampling, its frame ring and online Log-Mel conversion. The source stage performs neither ring buffering nor Log-Mel conversion and does not emit a policy observation. Contact-driver recording remains with the audio sensor/export path, and offline pressure rendering remains with `sensetwin.sensors.audio.pbr_engine`. PBR implementation files stay in their existing `docs/sensors/audio/pbr_engine/` location for ownership and history, but conceptually they belong to the rendering stage rather than to this source stage or the online sensor patch.

## Frame and state contract

`AudioSourceSimulator` is constructed for a fixed environment count and material profile. Its numeric frame tensors are float32 Torch tensors on the selected device: scalar-per-environment force, speed, impulse, activity and energy; an `(E, n_mels)` linear spectrum; and `(E, 7)` world poses. `valid_mask` is a boolean tensor identifying environments included in the latest update.

The simulator retains the latest frame object. Callers must treat that object and its tensors as valid only until the next `update` or `reset`; retaining it across either boundary does not freeze a historical sample. Invalid environments do not advance impulse/energy state and publish zeroed numeric outputs with a false validity bit.

`step_id` is a caller-owned non-negative integer clock. Repeating the latest `step_id` returns the current frame without changing state, even if the supplied inputs differ. A new id advances the state once. `dt` is clipped to the same `1e-4`–`0.25` second interval as the online sensor; a caller can therefore provide either a clamped control duration or the raw elapsed duration.

`reset(env_mask)` clears the selected environments' previous force and energy, invalidates their current frame outputs and increments `generation`. Unselected environments retain their state. Reset also clears the duplicate-step guard so the next update is evaluated explicitly. The generation is exposed on the simulator and frame so consumers can discard references from before a reset.

## Connections

**Incoming.** Simulation callers provide solved force, speed, an explicit duration, current world pose, a monotonic step id and an optional environment mask. The inputs remain on the selected Torch device; the stage does not copy them to the host.

**Outgoing.** The stage returns the latest `AudioSourceFrame`. An online caller may pass force/speed to `AudioSensor.ingest` and retain the remaining frame values as source telemetry. The source frame is not itself a `kind: audio` observation. The receiving sensor boundary is documented in [sensors/audio](../../sensors/audio/README.md).

## Failure modes and verification

NaN and infinite force/speed values become zero before the excitation formulas; negative force/speed are clamped to zero. Non-finite pose rows are excluded by `valid_mask` rather than propagated. Wrong tensor dtype, device or shape is rejected before state mutation. A reset with no selected environments still advances generation but changes no numeric state.

Run the focused CPU/CUDA parity and boundary suite from the repository root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:WARP_CACHE_PATH = "C:\temp\SenseTwin\audio-source-stage\"
.\.venv\Scripts\python.exe -m pytest tests/sensors/test_audio_source_stage.py --timeout=600
```

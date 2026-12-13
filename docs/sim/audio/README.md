# Optional Audio Source Stage (`sensetwin.sim.audio`)

One-sentence responsibility: simulate optional per-environment vibration/audio source excitation on the caller's Torch device without producing a sensor observation.

The stage is an on-demand pre-step. A caller that needs source telemetry invokes it after obtaining solved force/speed and the current pose, and before any downstream sensor processing. It is not an implicit physics hook and does not change environment, policy or recording behavior unless a task explicitly opts into the bounded step coordinator. CPU is available as a NumPy-oracle/reference execution device; CUDA is the default online device.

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

## Bounded step coordinator

`AudioStepRuntime` is the opt-in composition point for one `AudioSourceSimulator` and one named `AudioSensor`. Its input callable returns device-resident force, speed, duration, world pose and optional validity mask for the state before a physics step. `prepare(step_id)` calls that provider once, advances the source once and calls `sensor.ingest_device` once. The cache key includes both the physics step id and the source reset generation.

| Concern | File |
|---|---|
| Explicit disabled-by-default source opt-in | `config.py` |
| Step/generation cache and source-to-sensor composition | `runtime.py` |
| Explicit recording CPU/NumPy conversion | `host.py` |

```mermaid
sequenceDiagram
    participant ENV as Environment pre-step
    participant RT as AudioStepRuntime
    participant SRC as AudioSourceSimulator
    participant MIC as AudioSensor device sampler
    participant POL as Policy
    participant REC as Recording boundary
    ENV->>RT: prepare(step_id)
    RT->>SRC: update(device inputs)
    RT->>MIC: ingest_device(frame)
    POL->>ENV: demand current pre-step prepare
    REC->>ENV: demand current pre-step prepare
    ENV->>RT: prepare(same key) — cached
    POL->>RT: view(sensor) — Torch, no D2H
    REC->>RT: host_view(sensor) — explicit D2H
```

Repeated `prepare` calls for the same key return the cached frame and device view without calling the provider, source or sensor again. A newer step advances exactly once. The environment's explicit policy and recording entry points demand preparation for the current physics step before reading; `env.step` uses the same call before physics. `AudioStepRuntime.view` itself never prepares implicitly, so a direct read before preparation is an error. Reset clears the selected source and sampler rows together, invalidates all cached views and advances the generation. When the same physics step is prepared again after one or more resets, the coordinator intersects their accumulated reset mask with the provider's validity mask (`None` means all environments), so only reset-and-valid lanes advance or resample; unselected source energy and sampler history remain unchanged. A different step uses the provider's normal mask and clears the pending reset state. A generation change observed from outside the coordinator also clears the sampler before allowing the same step id to be sampled again.

`host_view` is the only CPU/NumPy conversion boundary for the prepared audio view. It is intentionally separate from `prepare` and `view`, so online source simulation and sampling perform no host reads and recording pays for audio-view D2H only when it explicitly consumes the host view. This coordinator does not pack policy observations or write recordings.

## Frame and state contract

`AudioSourceSimulator` is constructed for a fixed environment count and material profile. Its numeric frame tensors are float32 Torch tensors on the selected device: scalar-per-environment force, speed, impulse, activity and energy; an `(E, n_mels)` linear spectrum; and `(E, 7)` world poses. `valid_mask` is a boolean tensor identifying environments included in the latest update.

The simulator retains the latest frame object. Callers must treat that object and its tensors as valid only until the next `update` or `reset`; retaining it across either boundary does not freeze a historical sample. Invalid environments do not advance impulse/energy state and publish zeroed numeric outputs with a false validity bit.

`step_id` is a caller-owned non-negative integer clock. Repeating the latest `step_id` returns the current frame without changing state, even if the supplied inputs differ. A new id advances the state once. `dt` is clipped to the same `1e-4`–`0.25` second interval as the online sensor; a caller can therefore provide either a clamped control duration or the raw elapsed duration.

`reset(env_mask)` clears the selected environments' previous force and energy, invalidates their current frame outputs and increments `generation`. Unselected environments retain their state. Reset also clears the duplicate-step guard so the next update is evaluated explicitly. The generation is exposed on the simulator and frame so consumers can discard references from before a reset.

## Connections

**Incoming.** Simulation callers provide solved force, speed, an explicit duration, current world pose, a monotonic step id and an optional environment mask. The inputs remain on the selected Torch device; the stage does not copy them to the host.

**Outgoing.** The stage returns the latest `AudioSourceFrame`. An online caller may pass force/speed to `AudioSensor.ingest` and retain the remaining frame values as source telemetry. The source frame is not itself a `kind: audio` observation. The opt-in coordinator passes that frame to `AudioSensor.ingest_device` and publishes the resulting Torch view to policy consumers; the separate host-view helper supplies recording. The receiving sensor boundary is documented in [sensors/audio](../../sensors/audio/README.md), and the environment opt-in is documented in [envs](../../envs/README.md#optional-device-audio-source).

## Failure modes and verification

NaN and infinite force/speed values become zero before the excitation formulas; negative force/speed are clamped to zero. Non-finite pose rows are excluded by `valid_mask` rather than propagated. Wrong tensor dtype, device or shape is rejected before state mutation. A reset with no selected environments still advances generation but changes no numeric state.

Run the focused CPU/CUDA parity and boundary suite from the repository root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:WARP_CACHE_PATH = "C:\temp\SenseTwin\audio-source-stage\"
.\.venv\Scripts\python.exe -m pytest tests/sensors/test_audio_source_stage.py tests/sim/audio/test_step_runtime.py --timeout=600
```

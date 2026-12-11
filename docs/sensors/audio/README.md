# Audio Tier (`sensetwin.sensors.audio`)

One-sentence responsibility: turn a physics step's contact force and end-effector speed into a causal `64`-bin Log-Mel observation, and export the telemetry an offline physical or neural renderer re-renders from.

The tier has two consumers and two synthesis paths. The online sensor (`audio_sensor.py`) builds a small, causal patch for a closed-loop policy. The offline engine (`pbr_engine/`) renders `48 kHz` pressure from recorded telemetry for SenseTwin-SonicBench and WorldSonus conditioning, and can also render an authored assembly graph that is not a telemetry recording. They share the telemetry and the driver export, not an implementation: the online patch is not a resampled engine render.

The offline engine can also receive raw Newton contact-force snapshots through `newton_contact.py`. The current adapter maps contact manifolds onto the support ports declared by a PBR scene and produces measured static preload evidence. The approved production automatic-contact producer will consume control-step solved-contact snapshots plus separately sampled control-step end poses, map shapes and bodies to acoustic members, external kinematic supports or ignored ground, and emit sustained-contact and preload evidence. It does not alter the online sensor, the causal Log-Mel patch, or the aggregate force used by task logic.

```mermaid
flowchart LR
  T["physics step: net contact force, end-effector speed"] --> S["AudioSensor.ingest — material-profile Log-Mel"]
  S --> M["64-bin Log-Mel patch per control step"]
  T --> D["contact driver: times, force, speed, activity, fill, impulses, energy"]
  D --> P["pbr_engine — offline 48 kHz pressure"]
  N["Newton control-step snapshots<br/>+ separate end-state pose samples"] --> A["automatic-contact producer (planned)<br/>mapping · lifecycle · canonical pairs"]
  L["current solver-substep trace"] --> LA["current newton_contact adapter<br/>measured-preload bridge"]
  A --> P
  LA --> P
  P --> W["SonicBench renders and WorldSonus conditioning"]
```

## Source ownership

| Concern | Files |
|---|---|
| The `kind: audio` entry, its per-step observation, its online patch and driver export | `audio_sensor.py` |
| Offline physical acoustic synthesis | `pbr_engine/` |
| Newton contact-to-PBR adaptation: current measured-preload bridge and planned automatic-contact producer | `newton_contact.py` |
| Offline ObjectFolder/AudioNet and modal oscillator voices | `audio_object.py`, `audio_modal.py` |
| Offline synthetic voices: impacts, pouring, bubbles | `acoustics.py`, `audio_pouring.py`, `audio_bubbles.py` |

## Contracts

**The online observation is causal.** `AudioSensor.ingest` consumes force and speed up to and including the current step, and the patch is shifted forward one frame; no frame depends on a later sample. The offline engine has its own prefix-causal extraction, but it is not on the sensor path.

**The logged patch has one stated shape.** It is float32 `(E, n_mels, n_frames, 1)` of normalised Log-Mel, `64` bins over `60 Hz`–`16 kHz` by default. `n_mels` and `sample_rate` are entry fields; `n_frames` is currently fixed at `16` in `AudioSensorCfg`, not an entry field. `sample_rate` is recorded as metadata and does not change the mel filterbank.

**State is per environment.** Modal and contact state is isolated per environment, so a batch of episodes produces a batch of independent sound and never a mix of them.

**The online excitation comes from the step.** `envs/sensed.py` passes net contact force and end-effector speed to `AudioSensor.ingest`; those are the online inputs. Slip velocity, discrete impulses, granular collisions and fluid fill level are inputs of the offline engine or the driver export, not of the online patch.

**The driver export is telemetry, not audio.** `contact_driver.npz` carries the episode's `times`, `force_n`, `speed_m_s`, `activity`, `fill_fraction`, impulse times and energies, plus the engine's metadata, so an offline renderer can re-render the episode at its own sample step (`256000` for WorldSonus) instead of resampling the online patch.

**Measured preload is optional on the current authored path, required in production automatic mode.** The current Newton adapter emits `MeasuredContactPreload` only from a stable pre-impact contact window. On that authored path, a supplied measurement must cover every load-carrying support port in its group; group statics never fills a partial measurement with analytic values, and the analytic free-body fallback remains available only when no measurement is supplied. The planned automatic producer instead supplies coherent control-step windows and never falls back to analytic statics or redistributes Newton loads.

**Automatic contacts have a narrower scope than authored groups.** Production automatic mode supports observed rigid point and area contacts only. Line/ring auto mapping, dynamic robot reaction, and soft/VBD contacts are explicitly unsupported. Transient collisions stay on the existing event path and never become static preload. Manual declarations are reserved for hardcoded glue, weld and bolt joints; an exact duplicate manual declaration wins with a diagnostic, while a conflict is an error. The [automatic contact model](pbr_engine/physics/contact_groups.md#automatic-production-contact-model-approved-planned) owns these rules.

**Two synthesis paths, two clocks.** The online sensor produces a Log-Mel patch at the control rate and never a `48 kHz` waveform. The offline path renders `48 kHz` pressure from the driver; the seeded modal stream, impact synthesiser and fluid voices are sample-clocked with their own default rate.

## Connections

**Incoming.** `envs` states the entry and the update period; the tactile tier's Newton coupling publishes the contact state the audio tier reads, so the two tiers hear and feel the same contact rather than each computing one. Simulation currently publishes raw solver-substep contact snapshots for the offline Newton adapter and will publish control-step solved-contact snapshots plus separately sampled control-step end poses for the planned automatic producer.

**Outgoing.** The tier publishes the spectrogram to `envs` for observation and recording, and writes the driver export as a run artefact. The acoustic engine's own contracts are documented at [pbr_engine](pbr_engine/README.md) and are not restated here.

## Extending

A new online material is a row in `_MATERIAL_PROFILES`; an unknown `audio_material` currently falls back to `plastic_hard_2`, so a study that needs a distinct timbre must add the row. The offline engine is separate: it resolves `SI_MATERIALS` and refuses an unknown name rather than guessing.

A new offline contact mechanism is a new extraction branch and, if it radiates differently, a new voice in the renderer — the engine's dependency direction is enforced by test, so a voice may read the observation payload and the material priors and nothing above them.

A new observation shape is an entry field for `n_mels` and `sample_rate`; the frame window is not yet an entry field and would need one before a study could state it.

## Failure modes

Silence is a correct output. A step with no contact activity yields no excitation, and the tier does not fabricate a sound to keep a spectrogram populated — a dataset whose audio is uniformly quiet is a dataset of quiet manipulation, which is information rather than a defect. An unknown online material sounds like plastic because the profile table falls back; an unknown engine material is refused. The driver export exists only for a run that carries the sensor, so a run that needs offline dubbing must record it.

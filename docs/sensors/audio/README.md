# Audio Tier (`sensetwin.sensors.audio`)

One-sentence responsibility: turn a physics step's contact telemetry into a causal `48 kHz` spectrogram observation, and export the uncompressed trace an offline neural audio renderer re-renders from.

The tier is the boundary between two very different consumers. A policy needs a small, causal, per-step observation. A neural audio renderer needs the whole episode's contact history at its own sample grid. Both are produced from the same telemetry, and neither is produced by recording the other.

```mermaid
flowchart LR
  T["physics step: normal force, slip velocity, impulse, granular collision, fill level"] --> X["pbr_engine extraction — prefix-causal"]
  X --> R["pbr_engine render — 48 kHz pressure"]
  R --> M["64-bin Log-Mel patch per control step"]
  T --> D["contact driver: times, force, speed, activity, fill, impulses, energy"]
  D --> N["offline neural dubbing at the renderer's own step"]
```

## Source ownership

| Concern | Files |
|---|---|
| The `kind: audio` entry, its per-step observation, its driver export | `audio_sensor.py` |
| Contact state read from the Newton model | `audio_object.py`, `audio_modal.py` |
| Offline synthetic voices: impacts, pouring, bubbles | `acoustics.py`, `audio_pouring.py`, `audio_bubbles.py` |
| Physical acoustic synthesis | `pbr_engine/` |

## Contracts

**The observation is causal.** A step's spectrum is built from contact telemetry up to and including that step; the engine's extraction is prefix-causal so no window can lean on a future sample. That is what makes the signal usable as a closed-loop observation rather than a post-hoc sonification.

**It has one stated shape and unit.** The logged patch is float32 `(E, n_mels, n_frames)` of normalised Log-Mel, `48 kHz` with `64` bins over `60 Hz`–`16 kHz` by default, and both numbers are entry fields rather than constants of the sensor.

**State is per environment.** Modal and contact state is isolated per environment, so a batch of episodes produces a batch of independent sound and never a mix of them.

**Excitation comes from the step.** Normal force, tangential slip velocity, discrete impulses, granular collisions and fluid fill level are the inputs; nothing is synthesized from a task label, a file name or an episode index. The engine is task-blind by contract — no task identifiers and no variant-letter branches in the physics — so the same robot on the same material sounds the same in any task.

**The driver export is telemetry, not audio.** `contact_driver.npz` carries the episode's `times`, `force_n`, `speed_m_s`, `activity`, `fill_fraction`, impulse times and energies, plus the engine's metadata, so an offline renderer can re-render the episode at its own sample step (`256000` for WorldSonus) instead of resampling the online patch.

**Two synthesis paths, two clocks.** The sensor path renders at `48 kHz`. The offline helpers — the seeded modal stream, the impact synthesizer, the fluid voices — are sample-clocked with their own default rate and produce a waveform, not a spectrogram; a run that needs an audio file uses those, and a run that needs an observation uses the sensor.

## Connections

**Incoming.** `envs` states the entry and the update period; the tactile tier's Newton coupling publishes the contact state the audio tier reads, so the two tiers hear and feel the same contact rather than each computing one.

**Outgoing.** The tier publishes the spectrogram to `envs` for observation and recording, and writes the driver export as a run artefact. The acoustic engine's own contracts are documented at [pbr_engine](pbr_engine/README.md) and are not restated here.

## Extending

A new material is a prior in the engine's material table plus its preset row; a name with no SI prior is refused by resolution rather than guessed, because a spectrum invented for an unknown material is indistinguishable from a measured one in a dataset.

A new contact mechanism is a new extraction branch and, if it radiates differently, a new voice in the renderer — the engine's dependency direction is enforced by test, so a voice may read the observation payload and the material priors and nothing above them.

A new observation shape is an entry field, not a second sensor: `n_mels`, `sample_rate` and the frame window are what a study states.

## Failure modes

Silence is a correct output. A step with no contact activity yields no excitation, and the tier does not fabricate a sound to keep a spectrogram populated — a dataset whose audio is uniformly quiet is a dataset of quiet manipulation, which is information rather than a defect. The driver export exists only for a run that carries the sensor, so a run that needs offline dubbing must record it.

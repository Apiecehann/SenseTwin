# 04 Hardware — contact audio

## 16. Offline impact audio

`hardware/sensors/acoustics.py` consumes measured contact-onset events, never task phases.
An event records simulation time in seconds, body pair, world position in metres,
pre-step closing speed in m/s, resultant force in N and its one-step impulse estimate
in N.s. The force is the sensing body's contact resultant; it is not a resolved
normal force or a six-axis wrist wrench. The minimal scene has exactly one contact pair.

`tools/contact_audio.py` drops a dynamic cube onto a static ground with Newton
SolverMuJoCo at 240 Hz. A transition above the declared force threshold creates an
impact; continuous support creates none. A release below threshold rearms the detector.
The event time is the end of the measured physics step (uncertainty at most 1/240 s).
The pre-step downward velocity is the closing speed for this horizontal plane.
The reported position projects the cube centre onto z=0: it is a geometric
estimate for this scene, not a backend contact-manifold point.

Clatter's Core library generates each event in a fresh process with a supplied seed.
The upstream 0.1.4 CLI hides its public seed parameter and its trimmed host ignores
startup hooks. `tools/clatter/SeededImpact.cs` therefore builds a minimal CLI with the
pinned upstream Core sources and .NET 8, calling the public API without vendor edits.
A new Impact per event avoids wall-clock handling of repeated impacts.
Only impacts are supported. Clatter normalizes a fresh impact's amplitude independent
of its first collision speed. The adapter therefore multiplies its PCM by closing
speed / 1 m/s before the fixed mix gain. This explicit, uncalibrated excitation
law makes waveform energy scale quadratically with speed; it does not recover
unmeasured high-frequency contact vibration. The optional source revision and SDK are declared
in `deps/pins.py`. Clatter's Hippocratic License 3.0 is separate from the CC0 collection.

Audio placement is round(time_s * sample_rate), with at most half a sample rounding.
A fixed mix gain applies to all runs; exceeding PCM range raises instead of clipping
or per-file normalization. Same events, seed, built assembly and runtime give identical PCM.
No-contact events produce exact silence. Acoustic material, mass and resonance are
explicit inputs, separate from visual PBR and physical friction/stiffness.

The video is rendered every eighth physics step at 30 fps. Its frame zero is the
initial state; audio and video share simulation time zero and duration. WAV remains
the lossless reference; AAC in MP4 may add codec delay. The first nonzero waveform
sample may follow the event because the synthesizer has an attack envelope.
This is an offline engineering prototype, not a calibrated acoustic simulator or
an online policy observation. `tests/hardware/test_acoustics.py` checks the contract;
`tests/integration/test_contact_audio.py` checks real contact and deterministic Clatter.

Clatter's public API is in
[ExternalEntryPoint.cs](https://github.com/alters-mit/clatter/blob/79cac6cbe3f7c452ba28b56c7da4a0124ad04806/Clatter/Clatter.Core/ExternalEntryPoint.cs).

## 17. Rigid modal audio and water-sound backends

The reusable source models live in `hardware/sensors/audio_object.py`,
`hardware/sensors/audio_modal.py` and `hardware/sensors/audio_bubbles.py`.
They generate waveforms from excitation or bubble state; no recorded sound file is
used as the sound source. Their optional, pinned upstream sources and demo assets
are declared in `deps/pins.py:AUDIO_SOURCES` and installed by `tools/audio_assets.py`.
Python dependencies are already carried by the platform; FluidSound additionally
needs CMake, a C++11 compiler and Eigen 3.4. Upstream files stay read-only.

`ObjectFolderAudio` loads the author's demo AudioNeRF, normalizer, modal frequencies
and damping coefficients. It predicts signed modal gains from object-frame vertex
positions in metres and dimensionless excitation coefficients. These coefficients
are not calibrated forces or sound pressure levels. Model layers and checkpoint
values are unchanged; an unused training import is excluded for audio-only use.
Only the supplied object's acoustic response is validated, not arbitrary materials
or shapes. Physical friction and visual appearance do not define acoustic material.

`ModalStream` keeps one complex mode state per environment, with an integer sample
clock. A block accepts impulses at explicit sample offsets and emits float32 mono
waveforms, preserving ring-down between blocks. Empty blocks are silent until an
excitation; reset clears selected environments. Out-of-block events are refused,
and waveforms are never peak-normalized inside the generator. The same object may
share a cached basis across environments. Microbenchmarks exclude physics, learned
gain prediction, propagation and policy inference unless stated otherwise.
`render_batch` accepts one dense excitation matrix at the block start, avoiding a
Python loop over environments. Zero rows represent no new contact. The general
event path remains available for different within-block event times.

`FluidSoundAudio` invokes the pinned official CPU solver on a bubble file containing
radii, frequencies, trajectories and birth/merge/split/end events. It retains raw
oscillator output; listening gain is an output concern. Coupled and uncoupled
schemes are explicit configuration. This backend consumes a complete trajectory:
it is not an online liquid simulator or a camera-to-audio generator.

`tools/audio_validate.py` is the platform's validation entry point. Its rigid
scenario uses the platform's Newton solver and an acoustic-demo mesh, compares
the direct renderer against the author's DSP, and checks silence, excitation,
contact timing, deterministic replay and chunk continuity. Its liquid scenario
first checks controlled bubbles, then the official GlassPour scene and a bubble
count sweep. Seed, device, raw arrays, WAVs and measurements accompany the outputs.
Examples are `examples/audio_validate/run.sh` and `examples/audio-liquid/run.sh`.
Rigid-drop audio is produced inside each Newton step's observer, preserving modal
state between steps; it does not read the future collision trace. API timings
include event validation and are reported separately from dense matrix-kernel
and gain-network measurements.
The liquid scenario's optional `--bubble-file` accepts a custom trajectory and
checks both official integration schemes; `examples/audio-from-pour/run.sh`
uses approximate events exported by the online pouring environment.

These are platform source-generation experiments. They do not by themselves add
a microphone to every manipulation task, calibrate radiation/room acoustics, or
establish a policy-learning improvement.

`PouringAudio` is an online, uncoupled bubble-bank approximation. Log-spaced
sub-grid radii determine Minnaert frequencies and viscous/acoustic radiation
decay; thermal damping uses an explicit fixed quality-factor approximation.
Per-particle seeded radius selection and first-arrival kinetic energy determine
excitation. Geometry and arrival detection belong to `docs/02-tasks §16`.
The source is causal and uncalibrated, with no pressure/SPL or realism claim.
Its fixed modal basis supports batched environments; MPM throughput must be
measured separately and cannot be inferred from acoustic-kernel timings.

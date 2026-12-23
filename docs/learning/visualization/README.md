# Visualization

One-sentence responsibility: turn recorded or same-run causal observations and automatic-contact evidence into duration-bounded, atomically published PBR audio and additive replay reports without rerunning simulation.

## Offline datasets

The [committed drive baseline](../../envs/sim2real_bench/audio_events.md#committed-drive-baseline) supports independent A04 and A05 capture. Run `python -m sensetwin.envs.sim2real_bench.physical_replay episode.zip` in a fresh process to verify the archive. The frame stream exposes the state and commanded action after each control advance alongside the physical intervals that produced that state. Join by episode and zero-based control index. For sample rate R, frame i owns samples from round(i R / 30) up to but excluding round((i + 1) R / 30). Use the same absolute boundaries for adjacent windows to prevent drift. Solver timestamps retain the simulation offset from settling. The headless stream supplies the drive and timing basis for future rendering. Existing video export and strict reference comparisons remain separate.

```mermaid
flowchart LR
    B[Bench capture] --> D[Committed scene and timeline]
    D -->|Frame poses| V[Existing video renderer]
    D -->|Physical drive and initial conditions| G[Offline acoustic evolution]
    G --> M[Read-only microphone variants]
    M --> O[Aligned dataset]
    V --> O
    D -->|Original actions, states and results| O
    B -.-> T[Optional diagnostics]
    G -.-> T
```

Open the drive with `physical_archive.replay`. Pass a single stateful renderer to `physical_replay.observe` for the whole sequence. It receives each verified frame and its sample window, including silence. Keep the drive open until the stream is exhausted. Publish only after all frames and output lengths pass validation.

Generate a separate observation with `python -m sensetwin.envs.sim2real_bench.physical_dataset episode.zip microphones.json variant.npz --solver MODULE:build`. Select a trusted installed solver factory for the recorded task. The JSON below requests one stationary channel and one moving cardioid with a two-tap response, independent noise and a half-open listening window. Positions are in world metres and times in seconds after settling.

```json
{
  "rate": 16000,
  "channels": [
    {"name": "reference", "seed": 14, "xyz": [0, 0, 1]},
    {"name": "moving", "seed": 88, "times": [0, 1],
     "xyz": [[0, 0, 1], [0.1, 0, 1]], "facing": [0, 1, 0],
     "omni": 0.5, "response": [0.8, 0.2], "noise_pa": 0.0001,
     "windows": [[0.1, 0.9]]}
  ]
}
```

Join the NPZ to video using the drive digest and control index. Each row carries the action time, original command, resulting state and sample boundaries. The full sensor configuration orders the columns of the delivered pressure and active mask. Preserve the outcome and initial state alongside this variant. The variant contains no video frames and leaves the source drive and recorded policy inputs intact.

Validate the [Bench archive](../../envs/sim2real_bench/README.md#interval-ownership) before rendering. Identify missing evidence explicitly. Use the same [audio](../../sensors/audio/README.md) solve and accuracy checks on recorded partitions without invoking Newton, repeating online budget decisions or changing the policy trajectory. Frame poses alone omit substep contacts. Preserve original timestamps and sensor settings and label generated variants separately from policy observations.

Query the directional field for stationary, moving or multichannel receivers. Allow independent placement, channel selection, directivity, response, sample rate and noise with saved per-channel seeds. A single pressure trace cannot recover directionality. Apply anti-aliasing and revalidate any higher-rate solve from the original drive. Changes to room, materials or physical occluders require a different physical experiment.

With debugging disabled, generate each variant in a fresh process from drive alone for both tasks. Check video, action and audio alignment, unchanged channels and noise repeatability. Compare a separate same-configuration online run. Observation windows crop outputs only. Disable then restore receivers and compare physical state, energy and overlapping pressure with continuous observation, including late echoes, residual vibration and contact history.

## Archive comparison

No production format has been selected. Compare the same committed trajectory, model and accuracy target across three independently recoverable representations.

| Representation | Recovery | Cost to include |
| --- | --- | --- |
| Drive | Integrate from the opening | Full prefix |
| Drive and snapshots | Restart at the nearest preceding complete checkpoint | Sweep checkpoint spacing including contact and propagation history |
| Continuous solution | Locate an event-bounded segment and evaluate its state | Coefficients, internal histories and any required drives or snapshots |

Blind-test A04 scraping, A05 plucking, long decay and delayed reflections across processes. Never fit across discontinuities. Probe segment interiors and both sides of releases and arrivals. Compare historical queries and resumed evolution separately with uninterrupted execution. Check new receiver support, bitwise agreement, waveform errors, event order, energy residuals and first failure.

Report total bytes on disk before and after compression, bytes per simulated second and increment over drive alone including metadata, index and required history. List shared static assets separately. For random queries record bytes read, actual recomputation span and restore latency. Distinguish direct evaluation from reintegration. Use recovery accuracy and storage evidence for selection and report conflicting outcomes for review. Timing has no pass threshold.

## Contact replay

An explicit [measured point renderer](../../sensors/audio/README.md#shared-contact-evidence) selects the live transaction for archived feature replay. The archive supplies each interval's endpoints in microphone order. Replay initializes acquisition with the archived settings and microphone noise seed, so changes to the model library cannot alter recorded settings. Restarting replay creates independent history.

```mermaid
flowchart LR
    A[Verified archive] --> C[Control interval and poses]
    C --> T[Audio interval transaction]
    A --> M[Ordered models and noise seed]
    M --> T
    T --> F[Pressure and causal Mel from ADC samples]
```

`replay_intervals.py` joins each archived increment with the current scene and listener endpoints for the [shared interval clock](../../sensors/audio/README.md#shared-contact-evidence). Automatic replay requires both endpoint frames for the objects and microphones in each interval. An absent stream fails the interval even if a static pose is available. When the capture binds an observation digest, replay rejects a different scene. Archive chunk sizes and export overlap settings do not alter this sequence. Compare pressure before PCM conversion and compare causal Log-Mel with identical channel order and feature dimensions. A different renderer precision can consume the same evidence in a fresh session. Exact equality is expected only with matching deterministic computation.

Replay and same-run export align the observation clock and contact evidence before requesting [contact audio](../../sensors/audio/README.md#contact-audio). Automatic-contact finalization checks the entire archive against the [strict capture requirements](../../sensors/audio/README.md#shared-contact-evidence) before rendering, including for a supplied apply manifest. Automatic WAV export consumes the same ordered measured point intervals as live and replay features. The archive must identify its source observation. The measured report accumulates signed normal and friction work, radiation and loss from each verified step and takes stored vibration energy at the final boundary. Normal contact includes sustained pressure. Impact-only attribution and separate radiation or loss shares for co-driven sources remain unavailable and are reported as null. Measured empty intervals can yield a silent recording. A failed render must leave the published product intact.

```mermaid
flowchart LR
    D[Recording] --> V[Finalization]
    R[Runtime] --> V
    V -->|one control interval| A[Audio] -->|validated pressure| W[Atomic WAV publication]
    A -->|pressure before encoding| M[Causal Log-Mel comparison]
```

## Observation windows

The reader owns one forward cursor per record kind for the lifetime of the archive. Each cursor advances independently so alternating between kinds never requires decompressing an earlier part of the recording again. On first access and forward jumps the cursor discards records before the requested start as it scans. The requested interval includes pre-roll and excludes the stop sample. Only overlapping records and the neighbors needed to bracket a window stay buffered.

```mermaid
flowchart LR
    A[Observation archive] -->|compressed records| C[Independent cursors]
    C -->|events and poses| B[Bounded overlap buffers]
    B --> W[Observation window]
    A -->|requested audio samples| W
```

## Source ownership

`observation_reader.py` owns the archive and assembles windows. `observation_stream.py` seeks stored audio fields and advances ordered record cursors. `replay_audio.py` validates recording duration and formats replay reports. `render_driver.py` owns the shared finalization boundary, streaming render execution, provenance binding and atomic PCM commit. `render_validation.py` supplies finalization manifests, isolated telemetry roots and excitation checks, while `render_driver_metrics.py` computes scalar window energy deltas.

## Incoming connections

Runtime collection supplies same-run observation/contact sidecars after environment close. Recorded replay supplies an RRD-derived duration plus an observation artifact and required automatic contacts for recorded contact replay. The Sonic Collide benchmark supplies lazy artifacts and an already measured apply manifest when it needs separate apply-boundary resource evidence.

## Outgoing connections

The module returns ordered PCM16 listener audio and additive encoded-WAV, event and energy metrics. Runtime consumes these products for `audio/rendered.wav`, `video_pbr.mp4` and `summary.json`; the benchmark consumes render manifests and per-channel hashes for formal acceptance. Observation format, NPZ schema and native renderer contracts remain unchanged.

```mermaid
flowchart LR
    SAME["same-run sidecars"] --> FINAL["shared duration-bounded finalization"]
    REPLAY["recorded replay inputs"] --> FINAL
    BENCH["benchmark apply evidence"] --> FINAL
    FINAL --> VALIDATE["fixed structure check<br/>post-apply finite excitation"]
    VALIDATE --> RENDER["bounded streaming render"]
    RENDER --> TEMP["temporary PCM16"]
    TEMP --> REPORT
    TEMP --> CHECK{"archive exhausted and coverage complete?"}
    CHECK -->|yes| PCM["atomic PCM16 publication"]
    CHECK -->|no| DROP["discard temporary file"]
    RENDER --> REPORT["additive replay metrics"]
    FINAL --> TEL["fresh temporary telemetry root<br/>automatic renders only"]
    click FINAL href="#streaming-finalization-contract"
```

## Streaming finalization contract

Every consumer uses `finalize_observation_render`. Finalization checks scene structure before applying contacts. Event-only replay requires excitation in the first window. Automatic replay accepts quiet lead-ins and fully silent recordings when measured evidence covers the observation. Missing evidence or nonfinite applied inputs prevent publication.

Automatic WAV replay validates each batch during rendering and checks the total duration before publication. The report accumulates channel and global levels from the encoded samples as they are written. The gate spans render boundaries and excludes the final partial block from gated levels only.

Automatic finalization binds the actual contacts archive SHA-256 and its declared policy/code identities. Each invocation receives a distinct temporary telemetry root, removed after success or failure, so repeated renders can publish to the same output path without reusing diagnostic records. Contact cores and render tails cannot exceed the observation duration. The endpoint batch at `t=T` remains available to complete the last half-open core, but a new core starting at `T` is skipped.

The render manifest carries the applied-contact scalar work and onset metrics, including captured work, allowance and push-onset count, independently of the base observation. Replay energy audits use those applied values and retain base-observation accounting only as a compatibility fallback. Event reports distinguish rendered impacts, generated contact impacts and push onsets; the existing impact count remains unchanged. These are additive scalar diagnostics and do not introduce event or friction arrays into manifests.

The [render session contract](../../sensors/audio/pbr_engine/render/README.md#streaming-render-session) owns state continuity and PCM ordering. The [runtime collection connection](../../runtime/README.md#same-run-pbr-audio-collection) owns same-run lifecycle, and the [Sonic Collide benchmark](../../sensors/audio/pbr_engine/render/README.md#sonic-collide-setup-and-full-render-benchmark) owns formal acceptance and publication.

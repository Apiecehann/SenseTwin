# Impact listening

This opt-in audio diagnostic isolates normal impacts between the specimen and support in registered rigid scenes during controlled gravity releases.

```mermaid
flowchart LR
    Scene[Registered scene with release pose] --> GPU[Newton GPU steps]
    GPU --> Evidence[Pair load and body motion]
    Evidence --> Check[Validate trace and bound work]
    Check --> Modes[Empirical support vibration]
    Modes --> Listen[Listening gain and WAV]
    Evidence --> Archive[Replay evidence]
    Archive --> Check
```

A release replaces the grasp and transport phases. Only solved specimen–support loads excite sound. A vertical relative motion approximation bounds available impact energy. The empirical support response and playback gain serve listening comparisons and do not establish microphone calibration, robot success or full scene acoustic acceptance.

## Capture and replay

Run `python -m scripts.impact_capture Tap outputs/pbr_acoustic_preview/empirical/tap` or `python -m scripts.impact_capture Bounce outputs/pbr_acoustic_preview/empirical/bounce` with the CUDA Newton backend. Each trial starts in a fresh process. Tap concatenates three independent releases. Bounce uses one release. Each solver substep advances separately for pair force sampling.

Run `python -m scripts.impact_listening outputs/pbr_acoustic_preview/empirical/tap outputs/pbr_acoustic_preview/empirical/bounce` to replay the saved captures. The renderer rejects missing strikes, discontinuities and inconsistent vertical momentum. It excludes resting contacts and slow settling. Each pulse receives a small empirical fraction of the lesser of vertical energy loss and compressive work. The audio engine supplies plate frequencies and mode shapes. The mounted plate approximation assumes wood for the supported board and stone for the heavy slab. The mixed waveform also undergoes an energy check before per-clip listening gain. Use the accompanying metrics for absolute level comparisons.

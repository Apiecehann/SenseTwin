# Slide listening diagnostic

This opt-in audio diagnostic isolates sliding between the specimen and the support in the registered Sonic Slide task.

```mermaid
flowchart LR
    Task[GPU Slide scene] -->|Pair force and relative motion| Capture[Saved evidence]
    Capture -->|Sliding work estimate and travel| Replay[Empirical roughness and resonances]
    Replay --> WAV[Listening WAV]
    Replay --> Metrics[Gain and work report]
```

Run `python -m scripts.slide_capture` followed by `python -m scripts.slide_listening` from the repository root. Replay reads the saved evidence without starting the simulator. It estimates work from translational slip and solved contact loads. Rotation, grip, impacts and calibrated radiation are outside this listening test. The empirical transfer and playback gain do not establish absolute sound pressure.

The scripted expert failed to lift the specimen during the trial. The diagnostic starts the block on the support and guides it through four passes by applying horizontal velocity increments and cancelling rotation at each step. It uses empirical low friction and point contact with one solver update per sample. Each interval contributes the negative dot product of solved horizontal force and relative displacement. An energy-producing interval invalidates this approximation and stops replay. A causal smoothing window distributes excitation over a short decay, including gaps between intermittent contacts. Relative position samples the same roughness on each pass.

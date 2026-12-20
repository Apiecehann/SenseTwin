# A01 empirical cup preview

The optional empirical A01 factory estimates impact sound from the fixed mug during a [Bench](README.md) pour.

```mermaid
flowchart LR
    P[PBF substep] --> F[Resolve cup floor projections]
    P --> K[Estimate particle kinetic energy drop]
    K --> B[Select strongest admissible impact]
    F --> B
    B --> S[Particle pulse stream]
    S --> D[Delayed geometric spreading]
    D --> R[Bench microphone and replay]
```

Select `sensetwin.envs.sim2real_bench.empirical_a01:factory` with the [strict audio runner](audio_events.md). The archive identifies empirical estimates pending calibration. An interval without an admissible impact supplies no new excitation. Endpoint kinetic energy loss is an upper budget for the preview, since fluid interactions can also change particle energy. Only a fraction of the strongest resolved floor projection contributes. Side contacts, free surface events, entrainment and changing cavity modes are omitted.

Pulse marks, yield and propagation are assumptions. Delay uses the far edge of the source region to avoid early arrivals. Use independently measured transfers and receiver calibration for physical validation.

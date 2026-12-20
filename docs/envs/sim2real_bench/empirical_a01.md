# A01 empirical cup preview

The optional empirical A01 factory estimates stream sound from the fixed mug during a [Bench](README.md) pour.

```mermaid
flowchart LR
    P[PBF substep] --> F[Resolve cup floor projections]
    P --> K[Estimate particle kinetic energy drop]
    K --> B[Select strongest admissible impact]
    F --> B
    B --> W[Stored acoustic energy]
    W --> S[Continuous pour stream]
    P --> N[Completed cup volume and smoothed net inflow]
    N --> S
    S --> D[Delayed geometric spreading]
    D --> R[Bench microphone and replay]
```

Select `sensetwin.envs.sim2real_bench.empirical_a01:factory` with the [strict audio runner](audio_events.md). The archive identifies empirical estimates pending calibration. An interval without an admissible impact supplies no new excitation. Endpoint kinetic energy loss is an upper budget for the preview, since fluid interactions can also change particle energy. Only a fraction of the strongest resolved floor projection contributes.

The fourth empirical version passes completed work, accumulated cup volume and a causal average of net volume flux to the [pour renderer](../../sensors/audio/pbr_engine/render/pour.md). Fill assumes an initially empty cup and a cylindrical approximation to its inner profile. The stream persists across solver intervals as stored work dissipates. Continuous turbulence and air entrainment are empirical estimates. No entrainment measurements are available. Net inflow is a proxy for mixing intensity and can understate the entering stream when water also leaves the cup. Earlier and measured archives retain their original renderers.

Pulse marks, yield and propagation are assumptions. Delay uses the far edge of the source region to avoid early arrivals. Use independently measured transfers and receiver calibration for physical validation.

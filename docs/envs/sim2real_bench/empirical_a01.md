# A01 empirical cup preview

The optional A01 factory estimates pouring sound from particle motion in the fixed mug during a [Bench](README.md) episode.

```mermaid
flowchart LR
    P[PBF substep] --> C[Cup occupancy including prefill]
    P --> J[Descending particles in cup]
    J --> F[Floor projection or nearby slower water]
    F --> A[First qualifying slowdown per particle]
    C --> E[Archived interval evidence]
    A --> E
    E --> R[Fill, arrival flux, relative speed and work]
    R -->|After interval ends| S[Pour renderer]
    S --> D[Delayed geometric spreading]
    S --> R2[Independent one-metre source report]
    D --> M[Bench microphone and replay]
```

Select `sensetwin.envs.sim2real_bench.empirical_a01:factory` with the [strict audio runner](audio_events.md). Cup occupancy includes particles in flight below the rim. The fifth preview estimates entry into the receiving water from proximity to a slower particle in the solver kernel and downward relative motion. A resolved floor projection takes precedence. Only the arriving particle supplies work, once per episode, bounded by both its kinetic energy drop and the loss of normal motion relative to the receiving water or floor. Missed contacts and later mixing can therefore leave energy unrepresented. Energy transfer to other water can also appear as loss.

Each rendered block carries a source report for the elapsed samples before microphone propagation. The just-completed interval can excite only subsequent samples. Replay reconstructs the report from the same evidence. The sixth preview keeps the fifth preview's arrival model and divides the decaying surface energy between sound and internal loss. The archived model selection preserves the original surface response.

Each completed interval supplies its evidence even in silence. The [pour renderer](../../sensors/audio/pbr_engine/render/pour.md) receives no new work without qualifying arrivals. Acoustic yield, air entrainment, effective cylindrical cup profile and propagation are empirical assumptions pending calibration. Delay uses the far edge of the source region to avoid early arrivals. Earlier archives retain their original renderers, including the fourth preview based on the strongest floor correction and smoothed net cup flux.

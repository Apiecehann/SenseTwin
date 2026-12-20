# Microphone observation contract

One-sentence responsibility: define how resolved audio entries and runtime world poses become the microphone specifications, poses and sample frames carried by `CausalSceneObservation`.

The existing `kind: audio` gains placement through `bind`, `pos` and `rot`, and a task may declare multiple named instances. A binding names the frame the microphone follows; `pos` and `rot` place it relative to that frame. A world binding is fixed. The audio tier resolves each entry independently and preserves declaration order as the microphone order in every frame.

```mermaid
flowchart LR
    CFG["kind: audio instances<br/>bind · pos · rot"] --> RESOLVE["audio tier<br/>entry resolution"]
    MODEL[Resolved acquisition settings] --> SPEC
    RESOLVE --> SPEC["MicrophoneSpec<br/>stable identity and resolved configuration"]
    SIM["runtime body/world transforms"] --> POSE["MicrophonePose<br/>true world pose at a stated time"]
    SPEC --> OBS["CausalSceneObservation"]
    POSE --> OBS
    OBS --> FRAME["MicrophoneFrame<br/>ordered per-microphone sample clip"]
    FRAME --> RENDER["render_spatial_48k<br/>n_mics × n_samples"]
```

## Contracts

- `MicrophoneSpec` is the resolved listening identity and configuration. It belongs to the sensor entry, not to a rendered buffer, so one specification can be followed by many poses and frames.
- `MicrophonePose` records the microphone's actual world position and orientation at an explicit time. It is sampled from the bound frame's runtime transform, composed with the entry placement; it is not a rest-pose offset or a pose inferred from rendered audio.
- `MicrophoneFrame` is the time-aligned clip associated with a set of poses. Every frame has the same microphone count and order as its specifications, and each channel covers the same sample interval.
- The offline PBR producer reads these three roles through `CausalSceneObservation`; physics and render do not resolve task entries or reach back into simulation for a pose.
- Task microphones are omnidirectional. Orientation is recorded as part of the true pose but creates no directivity response.
- A moving microphone requires a sample-aligned world pose track. The runtime's recorded true world poses are the source of that track; render does not infer listener motion from source motion or rendered audio.
- Missing, non-finite or time-inconsistent listener geometry is rejected rather than replaced with a default one-metre receiver.

## Boundaries

Each microphone carries its immutable acquisition settings, including overrides. New specifications default to the empirical reference model. The scene carries a separate microphone noise seed when acquisition uses a different random stream from the trial. The renderer produces pressure independently of acquisition. Microphone placement does not add room reverb, occlusion or absorption, and it does not change `RobotSourceSlot`, which remains provenance-only and silent.

The [listener rendering contract](../physics/listener.md) owns static and moving evaluation. The [render contract](../render/README.md) owns the output shape, propagation and pressure finalization.

## Directional reception

The [detached room stream](../physics/listener.md#detached-room-evaluation) accepts a separate polar response. The default and the existing task renderer remain omnidirectional.

```mermaid
flowchart LR
    A[Direction toward last wave contribution] --> L[Microphone coordinates]
    P[Current microphone rotation] --> L
    L --> F[First-order polar gain or measured impulse response]
    F --> C[Causal pressure channel]
```

Local positive X points forward. First-order response blends pressure and signed forward cosine. Measured responses use the closest sampled unit direction in the microphone frame, resolving ties in acquisition order. Supply calibrated causal pressure filters at the engine sample rate with propagation removed. Sparse angular sampling can produce steps on rotation. Reception applies to each arriving pressure before summation and has no effect on emitted power.

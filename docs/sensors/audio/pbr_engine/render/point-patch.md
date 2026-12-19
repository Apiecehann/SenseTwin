# Continuous normal patch trial

The detached point stream can replace one normal load with the force history of a measured stationary patch. `point_patch.py` binds the calibration to a normal increment and carries the fitted gap alongside the verified point state.

```mermaid
flowchart LR
    A[Completed normal impulse] --> C[Check bilateral region and load]
    B[Calibrated site and independent banks] --> C
    C --> D[Fit unilateral history]
    G[Measured closing gap and uncertainty] --> D
    P[Accepted gap and bank motion] --> D
    D --> E[Shared native work]
    D --> F[Elastic storage]
    E & F --> H[Check closing work and rigid work budget]
    H -->|Accepted| I[Continuous readout and next state]
    I --> P
```

Start from rest with a measured uncompressed gap. Keep the same site and frozen scene throughout the stream. Supply gap evidence even through quiet intervals so the solver can check for unobserved contact. A quiet interval must have zero impulse and no remaining compression. The rigid work budget still comes from the capture. Fitting an impulse does not grant extra work.

The trial rejects missing evidence, mismatched geometry, shared banks, additional points, tangential loads and tracked motion. A failed interval leaves the prior result available for retry. The ordinary detached point trial and production playback retain their existing defaults.

# Continuous normal patch trial

For impulse-only evidence, the detached stream can reconstruct a stationary patch force history under a calibrated contact law. Preserve the measured impulse and carry the fitted gap alongside the verified point state. A supplied pressure history remains prescribed under the [load contract](../README.md#load-provenance).

```mermaid
flowchart LR
    A[Completed normal impulse] --> C[Check bilateral region and load]
    B[Calibrated site and independent banks] --> C
    C --> D[Fit unilateral history]
    G[Measured closing gap and uncertainty] --> D
    P[Accepted gap and bank motion] --> D
    D --> E[Shared native work]
    D --> F[Elastic storage]
    E & F --> H[Check modeled closing work and acoustic balance]
    H -->|Accepted| I[Continuous readout and next state]
    I --> P
```

Start from rest with a measured uncompressed gap. Keep the same site and frozen scene throughout the stream. Supply gap evidence even through quiet intervals so the solver can check for unobserved contact. A quiet interval must have zero impulse and no remaining compression. Count the reconstructed load once.

The trial rejects missing evidence, mismatched geometry, shared banks, additional points, tangential loads and tracked motion. A failed interval leaves the prior result available for retry. The ordinary detached point trial and production playback retain their existing defaults.

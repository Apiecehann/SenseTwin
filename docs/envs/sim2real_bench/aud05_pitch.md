# A05 empirical pitch

The [empirical preview](aud05.md#empirical-preview) uses native calibration to estimate opening prestress once per episode. [Seed 42 calibration](../../../tests/envs/test_a05_calibration.py) checks the opening model independently of the [mechanical refinement criterion](../../sensors/audio/pbr_engine/render/strings.md#production-sample-policy). The task evaluates shaft motion independently.

```mermaid
flowchart LR
    Opening[Settled nominal pitch] --> Inverse[Discrete string dispersion]
    Loads[Top, cavity and radiation] --> Compliance[Bridge compliance]
    Inverse --> Preload[Opening preload]
    Compliance --> Preload
    Preload --> Model[Progressive pick and coupled string]
    Motion[Blade and relative shaft motion] --> Model
    Model --> Pressure[Receiver WAV] --> Estimate[Free decay pitch]
    Motion --> Score[Nominal motion score]
```

For new instruments, harmonic propagation preserves the linear modal frequencies. The fixed-end calculation therefore uses the target angular frequency directly and accounts for spatial discretization and bending. The seed 42 replay fixture supplies its frozen opening preload directly. A compliant bridge changes effective speaking length by approximately tension times transverse compliance. The dominant bridge polarization contributes most to receiver pressure. Its in-phase compliance adjusts prestress to first order. The approximation uses continuous cavity modes and neglects string loading of the top during this estimate. The subsequent time-domain solve includes the full coupling.

The original shaft sensitivity applies throughout the episode. Changes in compliance during tuning, simultaneous polarizations and ongoing shaft motion can leave a residual pitch error. This estimate targets the benchmark's 388–460 Hz range. It supplies no calibration for a physical instrument. Archived runs retain their own model and preload.

## Listening check

Run `python -m tests.envs.pitch_a05 listening.wav 2.59 4.02` with the actual receiver release times in seconds. Use the last exit from each contact plus propagation delay. The estimate refines the strongest Hann-windowed spectral peak between 370 and 480 Hz over 30–230 ms after each release. The window must contain free decay at a steady shaft position. A weak signal, body resonance or overlapping stroke can bias the result. Report cents relative to A440 separately from nominal score.

## Prescribed semitone comparison

Run `python -m tests.envs.a05_interval` from the repository root with the [seed 42 motion fixture](../../../tests/envs/fixtures/seed42.npz). The `outputs/pbr_acoustic_preview/empirical/a05_interval` directory receives a full receiver WAV, a short comparison (original first) and metrics. This acoustic experiment makes no claim about robot reach, grip, speed or tuning success.

```mermaid
flowchart LR
    Archive[Seed 42] -->|Pick motion and acoustic model| Solve[Coupled solve from rest]
    Archive -->|Relative shaft timing| Turns[Prescribed tightening]
    Target[Target and opening interval] --> Turns
    Target -->|Compensated opening preload| Solve
    Turns -->|Original gearing| Solve
    Solve -->|Receiver pressure| Compare[Matched gain comparison]
    Archive -->|Original pressure| Compare
```

Opening one semitone flat keeps the full excursion within the preload estimate's range. A sharp opening of the same size would exceed 460 Hz. Scaling and reversing the relative shaft excursion between the first and last plucks preserves the timing of all three turns. This assumes an actuator capable of the larger travel. Only the short comparison edits the gaps between plucks.

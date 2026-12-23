# Explicit contact mechanisms

## Event isolation target

For penetration $e$ positive in compression, a verified bound $|e''|\le A$ limits deviation from the endpoint chord by $At(h-t)/2\le Ah^2/8$ over a smooth interval of duration $h$. Thus two strictly same-sign endpoints exclude an interior root only under this test when both magnitudes exceed the bound. Otherwise isolate roots with bounds or subdivide. Equal endpoint signs alone can hide grazing or two crossings.

```mermaid
flowchart LR
    O[Opening state] --> B{All switches excluded?}
    B -->|Yes| T[Integrate smooth segment]
    B -->|No| I[Isolate earliest event or refine]
    I -->|Located| E[Advance to event and update memory]
    E -->|Remaining interval| O
    I -->|Unresolved at limit| F[Discard trial and report interval]
```

Check stick and slip thresholds and load switches alongside opening. Retain continuous compression without prescribing a release time. Compare known grazing and repeated roots against a refined independent trajectory. Treat unobserved motion between measured substeps as an evidence gap. The operating-load method below remains a one-way baseline.

## Existing operating load

The renderer uses a nonlinear law only for a calibrated special contact. A changing load alone stays on the ordinary [linear path](README.md#interval-execution).

```mermaid
flowchart LR
    A[Newton operating load] --> B[Baseline plus incremental reaction]
    M[Prescribed movement] --> C[Contact increments]
    B --> H[Exact held modal response]
    F[Other modal loads] --> H
    H -->|Reciprocal displacement| C
    C --> L[Opening and friction law]
    L -->|Perturbation| B
    H --> S[Compare local subdivisions]
    S -->|Retry from opening| H
    S -->|Accepted| R[Motion, work and carried storage]
    R --> P[Acoustic readout]
```

`native_nonlinear.py` batches connected components on fixed bases. Supply the Newton operating load once per contact. A positive load establishes the reference compression. Motion then changes the reaction around that operating point. For example, a 2 N preload on a 100 kN/m foundation implies 20 µm of compression. A further 5 µm of elastic closure increases its endpoint reaction by 0.5 N. A 20 µm opening unloads it completely. Neither the measured baseline nor that trajectory feeds back to Newton. Other modal loads must exclude this same excitation. Prescribed movement represents an independent support or surface motion.

The local frame places separation first, followed by two tangential directions and the three rotations about those axes. A finite effective radius converts angular changes to equivalent surface travel and maps traction back to torque. A point has zero rotational resistance at its centre. The lever arm of an off-centre force remains part of the translation pickup. Carry the elastic state and operating parameters together with modal motion. Parameter changes occur at fixed opening deformation before motion. Report their storage change separately from baseline work on the modes and work of prescribed movement against the incremental reaction.

Within an audio sample, hold the external loads and move prescribed surfaces at constant velocity. Compare the motions of successive dyadic subdivisions, resolving opening or slip transitions more finely. Retry only that sample and connected component. Exhausted refinement rejects the batch without publishing any state. Output mean velocity and mean acceleration over the elapsed sample directly from the accepted endpoints. This causal box average never replays averaged forces to recover motion.

## Stationary patch stream

`point_patch.py` uses the motion-driven specialization. A measured gap alone drives a calibrated normal foundation between two stationary independent banks. The recorded impulse identifies matching evidence. It does not determine the gap or enter as an additional load. Start from rest with an uncompressed patch. Supply the closing gap at every completed substep, including silence. Keep the same site, scene and calibration throughout the stream. A missing contact must have no compression or reaction.

The detached stream retains its own prefix admission checks. A pressure limit or invalid evidence rejects a candidate without consuming its opening state. The calibrated normal stream excludes additional points, tangential loads and tracked motion. The general coupled interface accepts multiple contacts and independent rotations.

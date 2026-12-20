# Empirical pour

The fourth empirical renderer in `pour_flow.py` converts admitted work into continuous sound at one metre.

```mermaid
flowchart LR
    W[Completed wall work] --> Y[Empirical acoustic yield]
    Y --> R[Energy reservoir]
    R --> M[Mixing reservoir]
    N[Smoothed net inflow] --> S[Shear and entrainment bands]
    F[Air column from fill] --> C[Broad cavity band]
    T[Shared stochastic excitation] --> S & C
    S & C --> P[Continuous filtered pressure carrier]
    P --> D[Release energy through carrier]
    M --> D
    D --> A[Source pressure]
```

The two stores smooth sparse transfers before radiation. Each sample spends a bounded fraction of the second store, so the carrier cannot supply energy. The filters retain their state across solver windows. Slowly varying entrainment bands represent a changing mixture of unresolved air pockets. No individual impact starts a pulse. Decay times, spectral shapes, random variation and yield are uncalibrated.

## Archived versions

The optional empirical pour stream in `pour_stream.py` models liquid impact sound from completed wall work and vessel geometry.

```mermaid
flowchart LR
    N[Smoothed net inflow] --> I[Mixing intensity]
    I --> B[Overlapping bubble chirps]
    I --> T[Finite turbulent wake]
    F[Air column from fill] --> T
    B & T --> P[Combine and normalize pressure]
    W[Admitted floor work] --> G[Scale by available acoustic energy]
    P --> G
    G --> M[Signed pressure overlap]
    M --> E[Check cumulative energy]
```

Version three spreads each contribution over a finite decay. Faster filling shifts energy into a sustained turbulent component with broad vessel and shear bands. Random release times and bubble sizes preserve small splash transients. The spectral shapes and decay are empirical. Flow alone cannot inject energy. Cumulative radiated energy at one metre must stay within admitted work. Version two retains the shorter isolated packets for replay.

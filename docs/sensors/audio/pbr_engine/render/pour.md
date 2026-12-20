# Empirical pour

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

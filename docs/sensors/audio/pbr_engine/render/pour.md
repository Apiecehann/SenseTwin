# Empirical pour

## Jet and receiving pool

`pour_jet.py` estimates signed pressure at one metre from a jet striking an open cylindrical vessel. The caller renders up to each solver boundary before admitting that completed interval once. An arrival contributes kinetic loss, fresh liquid flux and normal approach speed. Retained liquid sets the depth independently of arrivals. The caller owns contact identification, work attribution and propagation to the microphone.

```mermaid
flowchart LR
    Loss[Completed work] --> Store[Decaying mixing energy]
    Jet[Flux and speed] --> Rate[Stochastic air capture rate]
    Rate --> Cloud[Bubble breakup and surface transmission]
    Store --> Cloud
    Store --> Shear[Continuous turbulent surface forcing]
    Vessel[Fill and vessel geometry] --> Column[Open column response]
    Cloud & Shear --> Column
    Column & Cloud & Shear --> Sum[Signed superposition]
    Sum --> Check[Debit radiated energy]
    Loss --> Check
    Check --> Pressure[Source pressure]
```

The air column follows the quarter wavelength of the remaining headspace with an open end correction. Each short cluster drives the fundamental and the next audible odd mode using the geometry at entrainment. A resolved rise requires enough liquid displacement relative to vessel area. A shallow receiving layer limits pocket size. The unresolved pocket population uses inverse-radius resonance and breakup into smaller pockets. A normal-incidence pressure transmission estimate sets the relative weight of underwater radiation against surface motion before energy normalization. Surface turbulence persists between clusters. Neither a solver step nor a particle directly schedules a sound.

Every emitted sample draws from the accumulated acoustic allowance, including interference. A block with excess energy fails before publication. Discard the stream after such a failure. Advance through quiet periods to release stored motion. The acoustic yield, interface coupling, damping, event statistics and turbulent spectrum are empirical assumptions. The model assumes room-temperature water and air and omits wall vibration, room paths and resolved multiphase motion. It supplies no calibrated material identification.

## Continuous flow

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

# Empirical pour

The optional empirical pour stream in `pour_stream.py` models the sound of an uncalibrated liquid impact. A seeded distribution of effective bubble sizes and release delays spreads each impact into short rising tones. A damped air column response varies with fill. The signed sum preserves phase cancellation, and cumulative radiated energy at one metre must stay within admitted work. The caller supplies completed intervals and vessel geometry.

```mermaid
flowchart LR
    W[Admitted floor work] --> B[Delayed bubble packet]
    F[Estimated air column length] --> C[Damped cup mode]
    W --> C
    B & C --> M[Signed pressure overlap]
    M --> E[Check cumulative energy]
```

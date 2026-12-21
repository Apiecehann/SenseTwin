# Empirical tin radiation

The tin renderer predicts one-metre pressure from particles striking a sealed cylindrical shell. Independent calibration remains unavailable.

```mermaid
flowchart LR
    Contact[Measured contact intervals] --> Drive[Estimated closing work]
    Drive --> Draw[Seeded signed contact excitations]
    Drive --> Yield[Nominal yield by event]
    Geometry[Shell mass, geometry and fill] --> Modes[Loaded wall, lid and air modes]
    Draw --> Modes
    Draw --> Bed[Settling envelope and friction texture]
    Modes --> Sum[Signed pressure including tails]
    Bed --> Sum
    Sum --> Path[Receiver propagation]
    Sum --> Audit[Integrated one-metre radiation]
```

Sheet thickness follows from shell mass and area. The collision clearance in the solver wall would overestimate steel thickness. Ring bending supplies the lower partials, the end plate adds a lid mode, and trapped air contributes an axial resonance. Fill mass lowers frequencies and shortens decay.

A resolved strike uses a finite half-sine impulse. Seeded modal participation selects its sign and distribution before the strike reaches the shell. The excitation scale uses the expected response of the modal ensemble. A strike has the same drive whether the shell is ringing or quiet.

The continuous sand model applies signed settling envelopes to one filtered friction carrier. Grain diameter and assumed sliding speed set its passband. The excitation uses the filter's expected variance and the prescribed settling duration. Earlier archive families select a delayed shower or separate rolling texture. The sand stream advances the strike generator independently to preserve subsequent bead draws. The optional listening comparison skips selected bead drives while consuming their draws.

Every source adds pressure linearly across time and audio block boundaries. The [source report](physics.md#particle-sources) integrates the realized sum before propagation. Coincident drives can reinforce or cancel. The empirical yield estimates establish an excitation scale and cannot close a mechanical balance.

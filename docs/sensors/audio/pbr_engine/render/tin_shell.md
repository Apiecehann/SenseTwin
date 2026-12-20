# Empirical tin radiation

`tin_shell.py` estimates the one-metre pressure of particles striking a sealed cylindrical tin when no independent acoustic calibration is available.

```mermaid
flowchart LR
    Geometry[Shell mass, dimensions and material estimate] --> Modes[Wall bending, end plate and trapped air]
    Fill[Fill mass and contact regime] --> Modes
    Selection[Optional diagnostic exclusions] --> Events
    Events -->|Excluded bead| Draw[Advance strike randomness without radiation]
    Impact[Admitted contact work] --> Events[Resolved strikes and pooled grain work]
    Events --> Bed[Shared settling power]
    Bed --> Friction[Continuous friction pressure]
    Grain[Grain scale and filtered random texture] --> Friction
    Friction --> Combine
    Mix --> Combine[Combine independent powers]
    Events --> Force[Finite contact excitation]
    Force --> Ring[Decaying modal pressure]
    Modes --> Ring
    Ring --> Mix[Energy bounded overlap with retained pressure]
    Combine --> Receiver[One metre pressure and event ledger]
    Mix --> Tail[Pending tail]
    Tail --> Mix
```

The model estimates uniform sheet thickness from total mass and area. The solver's containment wall includes collision clearance and cannot directly specify a steel gauge. In-plane ring bending supplies the lower partials, a clamped circular end adds its own resonance, and the enclosed air contributes an axial resonance. Mounting, seams and fill coupling enter through estimated frequency splitting and damping. A distributed grain bed damps the shell more than isolated beads of the same total mass.

Sand transfers a small assumed fraction of each completed interval’s dissipated work to one moving bed. The power rises gradually and settles over a finite window. A single seeded friction texture continues across contacts and audio blocks. Its broad passband models strongly damped grains with a high frequency scale estimated from sliding speed and diameter. No individual low shell modes are resolved under this loading. Each contribution to the power envelope is normalized against the same texture over its support, preserving its allowance even across block boundaries. Silence resumes when the last allowance expires.

Resolved bead strikes excite several modes at once. A seeded draw varies modal participation and polarity. Overlapping bead pressures add linearly, choosing the polarity with a nonnegative cross term and solving for the amplitude whose incremental integrated squared pressure equals the event allowance. Where the two fills overlap the renderer sums their independent powers with the stronger pressure’s sign. These phase choices are empirical approximations.

Earlier archives retain their original pulses, showers or separate rolling envelopes. The continuous bed uses an independent random stream and advances the original strike sequence to preserve later bead sounds. The model assumes no external handling sound or room response.

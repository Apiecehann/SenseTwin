# Empirical tin radiation

`tin_shell.py` estimates the one-metre pressure of particles striking a sealed cylindrical tin when no independent acoustic calibration is available.

```mermaid
flowchart LR
    Geometry[Shell mass, dimensions and material estimate] --> Modes[Wall bending, end plate and trapped air]
    Fill[Fill mass and contact regime] --> Modes
    Impact[Admitted contact work] --> Events[Resolved strikes and pooled grain work]
    Events --> Bed[Distributed shear and rolling with dense microimpacts]
    Bed --> Mix
    Modes --> Bed
    Events --> Force[Finite contact excitation]
    Force --> Ring[Decaying modal pressure]
    Modes --> Ring
    Ring --> Mix[Energy bounded overlap with retained pressure]
    Mix --> Receiver[One metre pressure and event ledger]
    Mix --> Tail[Pending tail]
    Tail --> Mix
```

The model estimates uniform sheet thickness from total mass and area. The solver's containment wall includes collision clearance and cannot directly specify a steel gauge. In-plane ring bending supplies the lower partials, a clamped circular end adds its own resonance, and the enclosed air contributes an axial resonance. Mounting, seams and fill coupling enter through estimated frequency splitting and damping. A distributed grain bed damps the shell more than isolated beads of the same total mass.

Resolved strikes excite several modes at once. Each pooled sand impact feeds a longer rolling and shear envelope and a shorter bed of random microimpacts. The assumed grain diameter sets the spacing of the fine contacts. Broad filtering approximates friction and scattering, with a smaller contribution from the loaded tin modes. Both components share one pressure budget. Earlier archives replay their short showers. The new bed uses a separate random stream while advancing the original strike sequence to preserve downstream bead sounds. A seeded draw varies modal participation and polarity. Pressure adds linearly across overlapping tails. For each addition the renderer chooses the polarity with nonnegative cross term and solves for the amplitude whose incremental integrated squared pressure equals the event allowance. This keeps overlapping pressure smooth and preserves the budget including unplayed tails. The phase choice is an empirical approximation. The model assumes no external handling sound or room response.

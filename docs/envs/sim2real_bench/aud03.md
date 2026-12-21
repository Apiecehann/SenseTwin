# A03 canister sorting

The scene assigns each opaque tin a physical inventory and sorts it by episode truth after four measured strokes.

```mermaid
flowchart LR
    Sample[Episode permutation and poses] --> Reset[Tins and independent rigid fills]
    Reset --> Solve[Common rigid contact solve]
    Solve --> Tins[Tin motion]
    Solve --> Grains[Particle motion]
    Tins --> Check[Stroke and placement checks]
    Grains --> Check
    Sample --> Expert[Expert destination]
    Expert --> Solve
```

All three 60 g shells retain the sealed tea jar exterior. The hollow collider uses the bench shake tin's 14 wedges, 3.8 mm wall, 6 mm floor and 5 mm lid within the A03 exterior. Only the two filled tins receive particles. Free bodies exchange momentum with each other and the shell through the scene solver. Each reset places both inventories at the sampled owners, including when ownership changes between episodes.

The bench weight-matched shake task supplies five 4 g steel beads, the 5.5 mm visual radius and bead contact settings. The sphere follows that visual radius. Sand uses the same total 20 g divided among 27 equal spherical parcels on a three-by-three-by-three lattice. Their radius preserves solid volume at the repository mineral stone prior of 2600 kg/m³. Sand uses that prior's friction and leaves restitution to the solver. These are simulation references. Real fill weights, grain distribution, wall dimensions and pair contact response still require measurement. The parcels cannot establish grain-scale contact rates or calibrated acoustic excitation.

The expert uses the assignment only for placement. Success requires the assigned class, four strokes and upright placement near the target, with the fill retained. The final particle positions in the tin frame support inspection. A terminal check cannot exclude transient escape. No acoustic claim follows from the assignment, motion or success.

## Measured fill audio

```mermaid
flowchart LR
    Scene[Newton body and shape ownership] --> Filter
    Points[Complete solved point increments] --> Filter[Fill against shell only]
    Filter --> Transfer[Signed impulse and midpoint relative motion]
    Loss[Independent point loss measurements] --> Transfer
    Transfer --> Events[Resolved beads and statistical grain events]
    References[Independent size and speed references] --> Events
    Events --> Response[Measured shell to microphone response]
    Response --> Receiver[Strict pressure and observed features]
    Filter --> Archive[Replay evidence]
    Loss --> Archive
    References --> Archive
    Response --> Archive
```

The single-world strict path binds physical bodies after settling. It accepts either solver ordering and includes the floor and lid. Empty shells contribute no fill drive. Interparticle contacts, expert assignments, custom events and pair summaries supply no acoustic energy. Each loaded point must have verified solver ownership. Replay uses the same relative linear and angular velocity endpoints, point force and free couple as online rendering.

Independent measurements must bound each point's dissipated work and supply the actual sand grain size. The parcel transfers its work once. The [particle renderer](../../sensors/audio/pbr_engine/render/physics.md) uses independent event counts per joule for unresolved grains. The response for each emitting region includes propagation delay, shell filtering and the fixed receiver at the Bench sample rate. Each interval becomes audible only after its completion. A recording covers the observed window, including any silence before arrivals.

This isolates the fill contribution. It omits external handling and interparticle radiation. Measurements and provenance are supplied by the calibration provider and need independent experimental review. The repository supplies no such calibration.

## Empirical impact preview

The optional `sensetwin.envs.sim2real_bench.empirical_a03:factory` estimates normal impact sound pending independent calibration. Its replay archive identifies the empirical model and preserves the solved contacts. The measured path above remains separate.

```mermaid
flowchart LR
    Solve[Verified fill to shell points] --> Loss[Closing impact estimate]
    Solve --> Evidence[Empirical replay]
    Mass[Fill and shell masses] --> Loss
    Loss --> Select[Preview selection]
    Solve --> Support[Recent bead support and rolling history]
    Support -->|Diagnostic only| Select
    Select --> Events[Resolved strikes and distributed sand motion]
    Priors[Assumed grain size, yield and pulse statistics] --> Events
    Events -->|Beads| Shell[Loaded tin modes]
    Events -->|Sand| Bed[Continuous friction driven by parcel work]
    Bed --> Air
    Tin[Mass, geometry and steel estimate] --> Shell
    Shell --> Air[Delayed attenuated direct path]
    Air --> Mic[Bench pressure and features]
    Evidence --> Loss
```

For each closing contact the preview budgets at most the normal midpoint work, net dissipative wrench work and loss of relative normal kinetic energy in a two-body translation model. This approximation ignores rotational inertia and simultaneous constraint coupling. It suppresses slow support contacts. The sand preview pools closing work over time to drive one continuous friction sound. Its low assumed radiation efficiency represents losses inside the bed. It cannot resolve individual grain trajectories or sustained slip without closing impacts. The path uses the farthest distance in the source region to avoid early arrivals. The preview supplies the [empirical tin renderer](../../sensors/audio/pbr_engine/render/tin_shell.md) with shell dimensions, a steel sheet estimate, fill mass and impact statistics. Acoustic yield, damping and transmission remain assumptions. Archives select the corresponding excitation family. Replay now sums signed pressures, so earlier archives can produce different waveforms. The mixer reports the realized one-metre source energy for each path separately from the assumed acoustic yield and microphone response. Real recordings and independently measured dissipation are needed to test the predictions.

The solver uses 27 rigid parcels of about 8.16 mm diameter for a 20 g sand load. The current acoustic preview assumes equivalent spherical grains of diameter 0.20 mm at the same density, about 1.84 million grains. This size is an empirical texture target. The previous 0.50 mm acoustic prior remains available through archive replay.

The separate `empirical_a03:diagnostic_factory` isolates suspected tabletop drift for listening comparisons. It flags wall strikes after sustained low-slip rolling on a level floor at tabletop height when the bead gains speed well beyond what the small observed drop alone could supply. The [tin renderer](../../sensors/audio/pbr_engine/render/tin_shell.md) receives this selection alongside the original drive. The archive retains every solved point. Relative motion cannot rule out external work or hidden particle contacts, so this comparison can omit real impacts. Use the ordinary preview for the complete fill contribution. Neither preview voices gripper contact.

# Continuous soundbox and shared air

The soundbox binds an installed instrument to a single pressure field and returns the passive response of its shared saddle for a trial interval.

```mermaid
flowchart LR
    S[Strings] <-->|Net force and common velocity| B[Bridge and saddle solid]
    B <-->|Bonded footprint| T[Perforated top]
    T <-->|Rim displacement and rotation| R[Flexible ribs]
    R <-->|Rim displacement and rotation| K[Supported back]
    T <--> A[One shared pressure and velocity field]
    R <--> A
    K <--> A
    A --> O[Passive observation]
```

Use the installed shape as the origin and apply increments about static string tension. A distributed footprint on the saddle transmits translation and moment. Bond the solid base to the top including through-thickness rotation. Thin isotropic Kirchhoff plates share an axial wall strain and consistent inertia around the outline. The unrolled wall has an independent periodic bending field, zero lateral motion at its edges and elastic rotation coupling to both plates. The back rests on an elastic line support. This small-motion approximation omits in-plane panel strain and rib curvature stiffening. The same wood modulus approximates bridge and saddle elasticity. The assembly retains the sparse structural coordinates without a frequency mask.

Use a Cartesian stair-step acoustic boundary on the panel planes and outline. Leave the hole faces connected so pressure can return from outside. Resolve the cavity and aperture explicitly and refine the air grid separately from the structure. Acoustic faces use the thin skin approximation, omitting the small bridge relief and hole neck thickness. Each face drives its two sides with opposite signed normal velocities relative to the mesh. Apply the transpose of the same trace to the signed pressure reactions. Prescribed mesh work and swept energy remain separate. Use open outer boundaries for free radiation or reflecting boundaries for an enclosure.

Solve the implicit midpoint structural balance with the shared air reaction for the same interval. Structural viscosity is stiffness proportional with loss calibrated at a declared reference frequency. Condense the simultaneous solution to the saddle for the string solve. Commit only the final field and structural endpoint together. A failed linear solve, unresolved aperture, unstable air step or exhausted refinement budget must surface to the caller.

Refine panel spacing, rib harmonics and solid elements together. Compare the saddle static and transient compliance across resolutions. This checks structural resolution at the sampled ports. Time step, wet response, phase, work and air mesh convergence still require independent checks before rendering. The [vented modal reference](assembly_graph.md#vented-soundbox-reduction) uses a different physical model.

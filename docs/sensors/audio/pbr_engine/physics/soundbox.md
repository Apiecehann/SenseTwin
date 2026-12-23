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

### Continuous string closure

The [string propagator](../render/strings.md#continuous-string-target) keeps sine coefficients in a local orthonormal material frame. Each span has an affine extension from axial take-up and three components of saddle travel. The saddle follows constant acceleration between structural endpoints. Evaluate the complete mass form including both extensions, their cross term and their projections onto the sines. The affine extensions have zero curvature. Testing bending energy against the sines gives the simply supported end condition with shear transmitted through the interior acceleration.

```mermaid
flowchart LR
    D[Prescribed take-up and pick trajectory] --> S[String and local contact histories]
    S -->|Summed incremental world force| B[Structural and air trial]
    B -->|Midpoint saddle velocity| S
    S & B --> W[Work and refinement checks]
    W -->|Accepted| O[Joint state and air samples]
    W -->|Rejected| R[Retry from unchanged opening]
```

Each boundary effort combines the projected inertia, drag and mean stress minus the distributed pick force projected onto that extension. Charge the preload against take-up only. The installed saddle balances its static load, so subtract the constant saddle force from the reaction and its potential from storage. Compare the integrated work of the varying end force against the midpoint box work. Check contact work against propagated velocities independently. Neither mismatch may be assigned to damping.

Recompute from the same physical initial state when adding modes or changing the grid. Refine the history, step length, nonlinear solve and material quadrature independently. Compare signed work, material fields, saddle response, contact transitions and acoustic observations on a common clock. A rejected candidate exposes no successor through the committed session.

Refine panel spacing, rib harmonics and solid elements together. Compare the saddle static and transient compliance across resolutions. This checks structural resolution at the sampled ports. Time step, wet response, phase, work and air mesh convergence still require independent checks before rendering. The [vented modal reference](assembly_graph.md#vented-soundbox-reduction) uses a different physical model.

# Assembly graph compiler

## Unified physical identity

The target graph gives each physical element, oriented port and connection a unique identity in its scope. Resolve references before reduction. Preserve the mapping back from compiled coordinates to physical owners, including free rigid motion, each storage term and each radiating surface. A shared body has one state even when several ports sample it. Reject duplicate loads, incompatible dimensions or normals, conflicting restraints, invalid mass or stiffness and negative dissipation. Check constraint rank before discarding redundant rows.

```mermaid
flowchart LR
    A[Geometry and measured or estimated properties] --> M[Physical elements]
    M --> P[Oriented ports]
    G[PrescribedMotion or Fixed anchors] --> J[Selected glue constraints]
    P --> J
    P --> L[Relative deformation and fluid loads]
    J --> C[Constrained equilibrium]
    L --> C
    C --> D[Independent dynamic coordinates]
    C --> R[Reaction and moment recovery]
```

Use SI geometry in the local reference configuration. Separate load-bearing geometry from collision proxies and visual textures. Derive mass, stiffness and radiating area from dimensions, section, material axes and boundary conditions. Identify measured or empirical moduli, losses, roughness and calibration by source and applicable conditions. Geometry alone cannot identify a loss factor. Preserve the [element families](#elements-are-reduced-models-not-meshes) and the measure and orientation of point, line, area, ring, volume and frame-line ports.

Reuse modes and radiation only under equivalent geometry, materials, supports and loading. Rebuild affected dependencies on change or an incomplete key. Finish preparation before use. Contact locations, motion, random streams, histories and listener delays stay with the session. At a topology change project physical displacement and velocity into the new equilibrium coordinates and account for any change in stored energy against external work.

### Continuum elements

Select beams for slender regions, plates or shells for thin walls and three-dimensional elasticity for thick solids and complex joints. State where dimensional reduction applies. For small-strain solids solve $\rho\ddot u=\nabla\cdot\sigma+b$ with material stress, body force density and actual boundary tractions. Use the corresponding reduced balance and natural boundary terms for each lower-dimensional region. Verify disks, rods and porous layers against their constitutive models. Document assumed properties that a statistical spectrum cannot determine.

Preserve every valid discrete coordinate before port projection, including complete degenerate subspaces. Separate rigid zero modes, constraints and instabilities by physical origin. Resolve instabilities explicitly. Refine spatial order, mesh and integration independently until static compliance, port response, work and mode subspaces converge. A fixed root list or candidate count provides no such test.

Assemble the perforated top, independent back, sides and bridge through distributed ports. Validate individual components and joint forces, moments and work before comparing whole-body compliance, shapes and bridge response. Refining the old supported top cannot recover independent back motion.

### Basis refinement

A prescribed finite basis is a comparison experiment. In automatic builds, compare complete spectral families using the same load functional across refinements. Project the static inverse stiffness and the dynamic displacement response onto work-conjugate ports. Compare the work of a finite force pulse separately. Test the resolved elastic response apart from rigid motion, which otherwise masks discrepancies at low frequency. Isolated point loading on a three-dimensional continuum requires a finite contact area for static compliance.

```mermaid
flowchart LR
    F[Fixed physical footprint] --> T[Force and velocity trace]
    Q[Spatial integration] --> T
    E[Complete elastic families] --> P[Projected response and work]
    T --> P
    P -->|Unresolved| E
    P -->|Converged| G[Assembly with rigid coordinates]
    P -->|Exhausted refinement| X[Compilation error]
```

For an uncalibrated free vector plate the rectangular bending field is a tensor product of mass-orthogonal Legendre polynomials. Remove the constant and both linear fields from the bending space and carry them in the rigid frame. Use the actual areal inertia and the material bending and twist rigidities. All four edges have natural moment and shear conditions. This thin-wall approximation omits thickness shear and rotary inertia. Check these assumptions independently when modelling thick handles. Legacy calibrated panels and constrained edge lifts use their declared trial shapes.

Compare the rectangular contact ports separately from the unforced edge probes. Bound the largest principal angle through four times the fundamental frequency using the mass inner product. A two-port steel strip with a spring on its second cell passes the elastic transfer and pulse tests against six more polynomial orders. A pulse one hundred times faster exceeds the work tolerance in that example. Changing force duration requires checking the response again.

The moving-contact adapter evaluates the same footprint at the displaced centre and applies the difference to the original elastic rows. The rigid wrench retains its supplied moment. Rectangular cells use exact separable integration. A disk uses a Gaussian pressure profile restricted to its face, normalized after clipping, with analytically integrated azimuth and separately refined radial quadrature.

An automatic vector cylinder uses a smooth distributed traction over its end or barrel, with quadratic weights favouring the application point. The commanded rigid moment is independent of the pressure average. The finite reference path retains the original point sampling for comparison.

The clamped wall uses a gauge-wide average to avoid ideal point loading of Mindlin shear. Choose the wall basis using probes at the corners, edge midpoints and centre before projecting individual strikes so future contacts cannot change an earlier response. Integrate the receiver kernel directly against tensor-product polynomials, checking a second quadrature. For radiated power use their analytical plane-wave transforms at infinity.

For a shear-corrected rectangular wood panel, high-order frequencies grow linearly with wavenumber. Unit coupling to every mode then gives logarithmically divergent static compliance. For an unclamped scalar panel without a fixed physical port, probe a uniform square pressure patch one panel thickness wide, limited by the shorter span. This assumes that transverse load spreads through the gauge before reaching the bending midplane. It applies to both isotropic and shear-corrected panels, including narrow guides where many longitudinal orders precede the next transverse order. The two signed sinc factors average the supported sine shapes over the footprint. This representative probe selects the basis independently of the strike position. Actual physical port projections retain their declared footprints and can fail refinement for singular point loads.

The block model resolves orthogonal bending families with shear and rotary corrections plus the fundamental stretch and twist per material axis. It omits mixed three-dimensional stresses. A statistical mode count supplies no displacement field for reciprocal drive, so it contributes no extra resonances. Supported disks use radial Jacobi polynomials in squared radius with the displacement condition imposed at the rim. The clamped space also enforces zero slope. The complete curvature form couples these coordinates.

In automatic structural refinement, hold the first trial's lowest positive angular frequency fixed. Compare the static response, complex displacement at Laplace frequencies with imaginary parts equal to this rate and four times this rate and real parts half the imaginary parts, and net elastic work of unit-height raised-cosine pulses at both rates. Require relative Frobenius changes at or below 2% per probe against a larger basis. Retain the tested space and fail on exhausted refinement. This is a component test. Local events shorter than the probes, high-frequency resonances and cancellations in an assembled transfer need further checks against the intended loads. The scalar families use representative modal loading envelopes. Their convergence does not certify every drive, the complete elastic continuum, or the exterior acoustic quadrature.

For the shear-corrected wood rail slab, project a gauge-wide uniform cell at each strike and bearing sample. This models load spreading to the midplane and keeps the width fixed as the spectral order increases. It is an assumption about transmitted pressure, independent of the Hertz width used for contact stiffness. The unloaded fibrous model uses odd quarter waves along its effective drainage path. A loaded pad uses radially symmetric drained modes under a parabolic footprint. These are effective compressive families.

A free beam uses the nonzero free-free Euler-Bernoulli roots, retaining both hyperbolic end fields. The scalar member models only its selected deformation family. The shell reference represents cosine lobes and the first axial half wave. Refining its circumferential spectrum leaves out the orthogonal sine family and higher axial branches. The sealed-lid and double-panel presets remain explicit two-coordinate comparison models.

Before diagonalization separate exactly disconnected coordinate groups using the mass, stiffness and constraint incidence. Preserve the global constraint rank and all null vectors. This keeps structural symmetry zeros exact when unrelated eigenvalues differ by many orders of magnitude.

A compile-time probe checks only its stated load distribution and time scales. Faster or more localized forcing needs a separate refinement check. The test cannot establish correctness of an empirical constitutive law or convergence of acoustic radiation.

### Static reference and support

Apply constraints direction by direction. An unwired optional support exerts no force or moment. A mechanical area mount requires a structural surface. Air and duct area ports belong to the acoustic domain. Other loads still apply. An unloaded free beam end has zero shear and bending moment. Glue to a prescribed trajectory follows its selected motion and exchanges reaction work. Recover the moving constraint contributions to velocity and acceleration when eliminating coordinates. A missing required drive is an error. A floor is a physical vibrating surface with its own supports. Open air boundaries follow [wave conditions](radiation.md#shared-wave-domain).

The physical compiler uses the assembly cache for structural data. Its key includes explicit anchors and restraints. Dynamic contacts add their endpoint pickups before reduction and retain their ordered identities for the session. The assembly keeps the constrained reference configuration, independent displacement basis, retained mode shapes and reaction maps in original component coordinates. Legacy audio bank selection does not apply to the full-spectrum compiler.

For each mount the compiler resolves axes in the assembly frame. Reference positions set the lever arms for moments about anchors. Offsets describe displacement from that geometry. Rigid plates and blocks supply rigid angular traces. Reject rotations without an angular trace. For redundant but compatible constraints use minimum-norm reactions. Reject inconsistent displacements and unsatisfied static balance. Anchor wrenches report the load on the support. Spring wrenches follow extension and velocity, while glue wrenches follow the unbalanced generalized force before constraint reactions.

Use ordinary `glue` to a `Fixed` anchor for the stationary specialization of `PrescribedMotion`. A fixed endpoint declared directly in the assembly inherits the structural port position and normal. Use explicit anchors for shared origins, channel selection or moving supports. Constrain only the selected relative translations and rotations at their assembly offsets. For a linear constraint \(C_f q_f+C_g q_g=d\), substitute the known anchor configuration \(q_g\), solve \(C_f q_f=d-C_g q_g\), and retain the mapping from constraint reactions to each anchor wrench. Here \(d\) is the assembled offset in the selected channels (m or rad). Only the free part of \(q_f\) evolves.

The structural solve samples each connected moving anchor in the assembly frame at the same physical instant. The transpose of the wrench map converts small translations and rotations and their first two derivatives into constrained motion. Lift these into component coordinates and subtract their inertial, damping and stiffness forces before projecting onto free modes. A finite mount uses displacement and velocity relative to the moving anchor. The compiled operators stay immutable while the caller owns motion histories and modal state.

For an isolated structure, implicit midpoint stepping evaluates drive motion and applied force at the interval centre. The negative dot product of the load on each anchor with its linear and angular velocity gives input power. Midpoint quadrature integrates that power over the step. Refine the time step to check work for varying motion. The joint instrument solver requires stationary anchors until it accepts prescribed histories.

A fixed anchor may carry force and moment but has zero linear and angular velocity, hence zero [power](coupled_evolution.md#port-work). Sharing a fixed anchor transmits no vibration between objects and imposes no acoustic pressure condition. Assign elastic storage and damping to a finite support, external work to a prescribed moving base and dynamic coordinates to a transmitting baseplate.

For `spring`, `support`, `line_support`, `line_contact`, `ring_contact` and `contact` assemble stiffness and damping from relative motion. For translation use point stiffness (N/m) directly, integrate line density (N/m²) over length and area density (N/m³) over area. Apply the corresponding measures to damping. Preserve totals already integrated over a ring. Use bilateral tangent stiffness only while preload maintains contact. Treat `fluid` through signed volume change and acoustic load.

### Instrument migration

The physical compiler binds all saddles to one dry body, either supplied with its acoustic loads or reduced from the structure. Each named structural bridge samples that same reduction. One pick selects a strand. Both sources use the existing instrument compiler, preserving the coordinate order and the joint solver's state ownership. Mixed independent bodies and multiple picks require a different solver and fail compilation.

Map `StringElement` to a prestressed string, `BridgePort` to a three-axis trace, `Saddle` to a connection and `PickContact` to a compliant pick and its interaction. A bridge may itself carry mass and compliance. Replace the separate `InstrumentGraph` topology and state with these graph identities while retaining joint native solves where required. Check the selected solver's capacity at compile time. The current response session handles one pick, one exterior port and at most one cavity. Reject unverified combinations. Migrate callers after checking units, work and equivalent responses. The [current instrument path](#connected-time-domain-elements) and [linear junction compiler](#junctions-are-constraints-or-energy-blocks) below describe existing behavior.

### Vented soundbox reduction

See the [continuous soundbox](soundbox.md) for the coupled spline, rib and bridge formulation.

For a star-shaped outline around a round opening, use a uniform tensor product of cubic splines for each Kirchhoff displacement field. Refine the cell spacing independently of the frequency cutoff. Split the polygon edges and the circular arc at grid crossings and integrate cell moments by Green's theorem. Split bonded footprints at the same grid lines. Drop basis functions with negligible supported inertia and normalize the remaining coordinates by their diagonal masses before the dense native solve. Cache only the projected dry response under the full geometry, material, restraint and grid specification. Integrate mass and curvature energy over the actual footprint, excluding the opening on the top. The bonded bridge shares top displacement and slopes. Its effective inertia and the saddle's lever arm enter the same basis. Interpolate axial motion through the side walls between the two edges and support the back perimeter elastically. Apply the assembled eigenproblem to these dry matrices before projecting the saddle and volume traces.

```mermaid
flowchart LR
    Top[Perforated top] <--> Sides[Side walls]
    Sides <--> Back[Back with elastic support]
    Top <--> Bridge[Bonded bridge and raised saddle]
    Bridge --> Modes[Dry mass-normalized modes]
    Back --> Modes
    Modes <--> Strings[Strings at settled preload]
    Modes <--> Gas[Uniform cavity pressure]
    Gas <--> Plug[Air plug with free inertia]
    Plug --> Flow[Signed outward volume flow]
    Modes --> Flow
    Flow <--> Disk[One exterior impedance]
```

Given the installed string positions and tensions, recover the free reference by solving static modal balance with the summed saddle forces. The vent is open at rest, so its free displacement cancels the plates' static volume change. Include bridge travel when recovering the required axial take-up. The joint solver evolves increments around that balanced state. Adding the steady saddle force to the incremental drive would apply preload twice. Keep the air plug's dry frequency zero. Only the explicit load supplies cavity stiffness and only the exterior supplies radiation loss.

## Equilibrium and response

Freeze separable static forcing at the interval midpoint. Recenter the perturbation while preserving physical position and velocity. Include a given constant load once, either through the equilibrium shift or the forced solution. Keep cavity compliance, free inertia and nonzero initial storage. Evaluate geometric forces in physical coordinates and differentiate the residual actually used in the split.

```mermaid
flowchart LR
    S[Physical state] --> E[Shift equilibrium]
    E --> F[Forced propagation without new port loads]
    F --> P[Trial port motion]
    B[Constrained and damped response] --> P
    P --> C[Corrected state and residual checks]
    C -->|Refresh midpoint| F
    C -->|Consistent| W[Original storage and work]
```

For a mass-normalized undamped mode, the unit-force displacement response is $2\sin^2(\omega h/2)/\omega^2$. At zero frequency use $h^2/2$ for displacement and $h$ for velocity directly. With diagonal response $R$ and motion map $B$, the port response is $B R B^T$. Include actual constraints, implicit midpoint damping and split order in the applied operator. Cache full and subdivided operators separately. Changing model, step, mapping, linear coefficients or damping invalidates affected entries.

Check the corrected port residual and midpoint nonlinearity separately. Refresh frozen terms only when inconsistent. Verify merged damping and endpoint force reuse against full propagation, including changes of input or state that invalidate reuse. An element without a verified response participates in a full solve.

One-sentence responsibility: turn an authored graph of physical elements and junctions into one mass-normalized modal bank whose resolved surfaces and source data drive direct listener pressure through the generic native job ABI, while preserving the independent one-metre source-domain reference.

The compiler is the framework layer. It knows a finite vocabulary of physical elements and constraints, never an object name or a scene name. A scene template chooses elements, dimensions, materials, ports and calibration values; the template is the only place that knows a legacy shape. The compiler does not import the scene templates.

A spec describes one object. A group of objects is those specs placed at their poses and named under their escaped member identity, compiled by this same compiler: the group layer sits above it rather than beside it, so a group adds no second eigensolver and no second vocabulary. Poses transform port positions, port normals and record directions together. Point and area holds require coincident endpoint positions and a contact normal collinear with both face normals, without requiring opposite authored face-normal signs. Repeated `contact_ports` and self-referential contacts are rejected before compilation. [Contact groups](contact_groups.md) states the timeline and identity layer.

```mermaid
flowchart LR
  subgraph SCENE["Scene layer — object definitions"]
    TMPL["scene template<br/>geometry · material · ports · calibration"]
    SPEC["AssemblySpec"]
    TMPL --> SPEC
  end
  subgraph FRAME["Framework — physics/graph"]
    SPEC --> ELEM["element builders"]
    ELEM --> COMP["ComponentModel"]
    SPEC --> JUNC["junction assembly"]
    COMP --> JUNC
    JUNC --> EIG["reduction + eigensolve"]
    EIG --> BANK["ModalBank"]
  end
  BANK --> RENDER["existing render kernel"]
```

The compiler exists because a shape enum cannot express a sealed double wall, a guitar body or a multi-cavity object without another branch in `body_modes.py`. Every body shape bucket now resolves through a scene template; both interfaces meet at `ModalBank`.


```mermaid
flowchart TD
  subgraph AUTHOR["Authoring"]
    PRESET[presets]
    SPEC[AssemblySpec<br/>elements · junctions · ports]
  end

  subgraph COMPILE["Compile time — physics/graph"]
    ELEM[ComponentModel builders<br/>plate · shell · air_volume · duct]
    JUNC[junction assembly]
    RANK[rank-revealing reduction]
    EIG[generalized eigensolve]
    BANK[ModalBank + port pickup rows]
  end

  subgraph RUNTIME["Run time — listener evaluation"]
    OBS[CausalSceneObservation<br/>objects · holds · loads · events · microphone poses]
    DISP[render/ group or single-object assembly]
    STATIC{"all microphones static?"}
    KERN[static retarget<br/>fixed gains · stride 0]
    MOVING[moving retarget<br/>gain tracks · stride n]
    PREP[serial per-channel materialization<br/>listener/context/cache dependencies]
    ABI[sdt_pbr_run_jobs<br/>synchronous generic native ABI]
    OUT[ordered 48 kHz listener frame]
  end

  PRESET --> SPEC --> ELEM --> JUNC --> RANK --> EIG --> BANK
  OBS --> DISP
  BANK --> DISP --> STATIC
  STATIC -->|"yes"| KERN --> PREP
  STATIC -->|"no"| MOVING --> PREP
  PREP --> ABI --> OUT
```

## Independent cavity precomputation

The physics module offers a separate interior pressure solver in `cavity_modes.py` and `cavity_fem.py`. Use it in place of the graph's lumped air volume for a given connected region. Its uniform mode already supplies the full static compliance. A neck inertance can exchange work through an aperture to produce Helmholtz resonance. Adding a second compliance or a separate Helmholtz source for that region would duplicate stored energy.

```mermaid
flowchart LR
  Box[Rectangular dimensions and patches] --> Cos[Neumann cosine modes]
  Mesh[Conforming tetrahedra and boundary triangles] --> FEM[Linear finite elements]
  Cos --> Basis[Volume normalized modes and patch means]
  FEM --> Basis
  Basis --> State[Lossless interior pressure state]
  Wall[Wall dynamics] -->|inward speed| State
  State -->|mean pressure| Wall
  Neck[Aperture dynamics] -->|inward speed| State
  State -->|mean pressure| Neck
  Neck -->|outward speed| Exterior[Exterior radiation]
  Exterior -->|pressure load| Neck
```

The arrows to wall, aperture and exterior dynamics describe the caller's coupling contract. The standalone solver advances only the interior. Supply disjoint patches in a fixed order, with uniform normal speed held over each interval. Positive speed points into the cavity. The exterior receives the opposite speed at an opening. Multiply interval-mean pressure by patch area and inward displacement to obtain work delivered to the interior. The driver owns the equal and opposite reaction and must solve any simultaneous load balance. No exterior radiation or empirical damping is included.

Both bases assume homogeneous stationary air and rigid boundaries away from the driven patches. The box uses [rigid-wall separation](https://jontalle.web.engr.illinois.edu/uploads/473.F18/Lectures/Chapter_9.pdf). The mesh uses the [Helmholtz weak form](https://docs.fenicsproject.org/dolfinx/v0.1.0/python/demos/helmholtz2D/demo_helmholtz_2d.py.html) with consistent mass. Supply a valid non-overlapping mesh of one connected interior. Check mesh and modal convergence over the required band before using the result. The dense mesh eigensolve is intended for small offline models.

## Connected time-domain elements

An instrument graph describes one shared dry modal body, named nonlinear strings with prescribed nuts, one pick at an interior node and optional acoustic loads. Supply the dry modes directly or derive them from a linear assembly with the radiation resistance removed before attaching the exterior. The instrument compiler resolves each string to one saddle on a named three-axis bridge port. Different saddles can sample different positions and orientations of the same modes.

```mermaid
flowchart LR
    N[Nut boundary] --> S[Named string element]
    P[Pick] <-->|Material contact| S
    S <-->|Saddle| J[Local bridge frame]
    J <-->|Three components| M[Shared dry modes]
    O[Other strings and saddles] <--> M
    M <--> A[Cavity and exterior loads]
```

String declaration order fixes the nut drive columns and interior coordinate ranges. Saddle order has no effect. Reject duplicate names within a family, missing or repeated saddles, unused ports, unknown references and repeated acoustic states. Multiple saddles may share a port. Supply a right-handed orthonormal frame for each saddle with its first axis from nut to bridge. Compose each bridge trace with the string frame. The resulting map projects body velocity onto all three local axes. Its transpose returns local force to the same generalized coordinates, preserving power even when strings have different orientations. A shared mode has one state regardless of how many junctions use it.

## Time-domain string and bridge model

The [physics module](README.md) prepares the mechanical system for [causal rendering](../render/strings.md). The native response job evaluates compliant contact and advances the coupled state, reporting mean structural velocity and interval work. Supply the compliant body's mass-normalized structural modes and bridge traces, including any independent aperture inertia as a zero-frequency coordinate. Use dry structural damping when loading the exterior explicitly. Include each cavity, aperture inertia, radiation load and contact once.

```mermaid
flowchart LR
  Handle[Prescribed pick trajectory] -->|work| Tip[Compliant rounded tip]
  Tip --> Spring[Linear or progressive flexure storage]
  Tip --> Heat[Normal damping and tangential slip losses]
  Tip <-->|force and motion| Node[Interior material node]
  Peg[Prescribed axial take-up] -->|work| Strings[Prestressed stiff strings]
  Node <--> Strings
  Strings -->|Optional strain rate loss| Heat[Internal dissipation]
  Strings <-->|bridge displacement and reaction| Body[Shared structural modes]
  Body <-->|inward speed and force| Inside[Interior pressure]
  Body <-->|outward speed and force| Outside[Exterior radiation]
```

An optional stiffness-proportional loss acts on relative span velocities, including the moving bridge. The prescribed nut is excluded from this loss by applying it only to transverse motion. The implicit solve and reported heat use the same positive semidefinite resistance, so shorter wavelengths decay faster without a separate receiver filter.

Use a common local frame per string with axial motion first. The nut moves away from the bridge for positive take-up. Both end nodes are massless and freely rotating. Interior lumped masses support axial motion and two transverse polarizations. Each span adds half the squared transverse slope to the axial strain. The static bridge preload is balanced by the support. Tuning work includes that preload. This small-strain approximation couples axial and transverse motion through stretching, alongside linear bending and viscous losses. See [Bilbao et al. on coupled string motion](https://www.pure.ed.ac.uk/ws/portalfiles/portal/296060635/Bilbao2022ENOC2022PianoString.pdf). Torsion is outside this model without rotational inertia and torque coupling evidence.

Prescribe the unloaded tip centre relative to one undeformed interior node. Use the combined contact radius and effective normal stiffness from pick compliance. The one-sided spring represents flexure, with regularized sliding friction along the contact tangent. This reduces [plectrum bending and sliding](https://dafx10.iem.at/papers/PerngSmithRossing_DAFx10_P93.pdf) to one localized contact. Resolve the pass around the node with small steps. Long sweeps along the string and sharp edge snagging require a distributed model. Separation removes the force without adding a release impulse. Start separated and supply continuous positions at every step.

Progressive flexure starts with zero stiffness and increases stiffness linearly to the specified value over a shallow entry region. Deeper compression retains that stiffness. Optional normal damping scales with elastic load and closing speed, with unloading limited to prevent attraction. Normal heat contributes to mechanical damping. Sliding uses the resulting compressive load.

The [sample policy](../render/strings.md#production-sample-policy) selects the mechanical integration for the coupled port solve. Apply the same port map to mean velocity and its transpose to reaction force. Opposite traces represent the two sides of an opening. Interval boundary work balances changes in mechanical storage including pick flexure, mechanical and sliding loss, and signed work delivered to each acoustic state. Check mesh and time convergence in the intended band. Reject slack strings and unresolved steps.

## Elements are reduced models, not meshes

An element contributes generalized coordinates with a mass matrix, a stiffness matrix, a structural loss factor and port maps. A port map is the element's normalized motion at that port, so a junction never needs a mesh node.

| Element | Basis | Ports |
|---|---|---|
| `plate` | Kirchhoff bending modes; rectangular or circular planform | point, area mean, ring |
| `shell` | open-cylinder ring and axial wave families | point, ring |
| `cap` | spherical-cap shell: lip ring, axial and axisymmetric cap families | point, ring |
| `solid` | bulk modes of a block (orthotropic standing modes) or a sphere (spheroidal family) | point, area mean |
| `rod` | scalar thin rod or vector free solid cylinder | point |
| `beam` | rectangular one-dimensional member: bending or axial family | point |
| `thick_plate` | thick stock: tread bending and surface waves with shear and rotary inertia | point, area mean |
| `porous` | resting fibrous layer: drained-frame compression modes | point, area mean |
| `layer` | compliant layer: shear of a backed layer or loaded compression of a cushion | point, area mean |
| `wall` | clamped-free Mindlin panel: foot-clamped bending modes | point |
| `frame` | planar rigid perimeter: heave and two in-plane tilts, with optional physical section area | four named full-edge lines |
| `frame3d` | rectangular cage: six rigid-body coordinates or twelve consistent axial/Euler–Bernoulli/torsion rails sharing eight corners | 24 named full-edge lines; elastic joins use `frame_line` |
| `air_volume` | two low-frequency Ritz coordinates: piston and first axial half-wave, using an equivalent area and height | area or volume |
| `air_column` | one open-pipe quarter-wave coordinate with an end correction | area or volume |
| `duct` | one air-plug inertance for a neck or soundhole | area or volume |

A port is explicitly typed. A point port is a single force/displacement channel, an area port is the area-weighted mean over a surface, a ring port is a sampled circumference, and a line port is a sampled straight interface with an explicit length and direction. An elastic frame's `frame_line` is a sampled straight interface with three channels per sample: normal displacement \(w\), its along-edge slope \(dw/ds\), and twist \(\theta\) about the edge axis. A junction that needs a channel count it did not receive fails at compile time; it is never silently broadcast.

A port also states the outward normal of the face it sits on. That normal is the surface, not the force: a contact record carries the direction it drives the ported body, and `graph/port_signal.py` compares the two to give the port's scalar row a sign. A contact along the outward normal pulls the face, one against it presses, and a contact that is not normal to the declared face is rejected. A thin plate can therefore port both faces at the same coordinate, and the two rows differ by that sign rather than by a second mode shape. At a group hold, the record normal is checked for collinearity with both face normals; their authored signs are not required to be opposite.

A spec states a second port set beside its contact ports: the support ports, the places where another object may meet it. The two sets are separate because the questions are separate — a place can be struck without being a place something rests on, and the vessel's floor rim is exactly that, while its lip carries a nested object and is never struck. A member of a group also has a pose, so the same port reaches the group frame through one transform instead of a per-object convention.

A solid's bulk basis follows its geometry: a rectangular block and a sphere have different eigenfamilies, so `solid_basis` chooses `block` or `sphere` and is not a new element kind. A legacy scalar solid port is a lumped drive: every bulk mode is excited equally because the legacy model resolves no mode shape. A cylinder would add a basis only if its own eigenfamily enters; the legacy `solid_cylinder` is a rod model and stays outside this element.

### Sphere point traction

```mermaid
flowchart LR
  P[Local surface point and force] --> B[Affine displacement basis]
  B --> R[Translation and rotation]
  B --> E[Five shear strains and dilation]
  R --> A[Surface normal velocity]
  E --> A
  A --> S[Spherical radiation integral]
  B --> V[Reciprocal point velocity]
```

A free homogeneous isotropic solid sphere can opt into vector traction at outward radial point ports. The six rigid motions use the centre of mass and the sphere's own inertia. The first-order Rayleigh–Ritz approximation retains the full symmetric strain tensor so that rotating the point cannot change the available elastic subspace. Integrating the squared linear displacement over the ball gives one fifth of its mass for each unit Frobenius strain in rim displacement coordinates. The shear quintet follows the quadrupole estimate of [Bastrukov, 1994](https://doi.org/10.1103/PhysRevE.49.3166). Volumetric stiffness follows from bulk modulus times squared dilatation integrated over the ball. These are low-order estimates. They omit higher spatial orders, local indentation and elastic torsion. Rigid spin has identically zero normal surface speed.

### Free solid cylinder

The vector rod uses a centred cylinder along local x with length between one and two diameters. An explicit comparison budget rounds down at an incomplete multiplet. It accepts surface point loads on the barrel or either end of a homogeneous isotropic solid. The scalar thin-rod approximation remains available separately. A short cylinder needs three-dimensional elasticity because transverse shear and section deformation can contribute appreciably.

```mermaid
flowchart LR
    Geometry[Length, diameter and material] --> Ritz[Volume mass and strain energy]
    Ritz --> Modes[Six rigid motions and elastic modes]
    Contact[Measured local surface point] --> Work[Reciprocal force and pickup]
    Modes --> Work
    Modes --> Surface[Outward motion of end disks and barrel]
    Surface --> Aperture[Surface radiation]
```

The free-boundary [Rayleigh–Ritz formulation](https://doi.org/10.1016/0020-7683(92)90112-7) uses Cartesian polynomial displacements with exact cylinder moments. Rigid rotations use arc length at the radius. The low-order elastic subspace includes torsional, flexural and longitudinal motion and preserves complete frequency multiplets. The same displacement field supplies point work and surface velocity. Pure torsion has zero normal velocity. The model excludes bevels, anisotropy and clamped ends. For the Tap striker, the nominal envelope has length to diameter ratio 1.2, but the mesh has bevels and requires separate geometry evidence before admission.

### Circular plate traction

```mermaid
flowchart LR
    Load[Face point or uniform disk load] --> Frame[Local normal and two tangents]
    Frame --> Wrench[Force and moment about disk centre]
    Wrench --> Rigid[Six rigid motions]
    Frame -->|Normal| Flex[Elastic disk modes]
    Rim[Free moment and effective shear] --> Roots[Positive Bessel roots]
    Roots --> Flex
    Rigid --> Projection[Assembly eigenvectors]
    Flex --> Projection
    Projection --> Ports[Reciprocal drive and pickup]
    Projection --> Radiation[Polar disk radiation]
```

A rigid circular plate can opt into vector traction on its two planar faces. The circular dimensions are two equal radii and the thickness. The material density sets the homogeneous cylinder mass and moments of inertia. Tilt and yaw amplitudes measure displacement at the rim. A uniform whole-face force acts at the face centre. A point force retains its actual lever arm, including its height above the midplane.

Simply supported and clamped disks use their radial displacement fields relative to the moving rigid frame. Tangential loads drive rigid motion only. Side walls, prescribed rim lifts and independent mass overrides are outside the vector reduction.

For a homogeneous thin disk with vector traction and a free edge, the regular Kirchhoff solution combines ordinary and modified Bessel functions. Both radial moment and effective transverse shear vanish at the rim. Only positive elastic roots enter the bending bank. Heave and both tilts are already present in the six rigid coordinates, so uniform pressure excites heave alone. Unit area-mean square makes each elastic inertia equal to the disk mass. An explicit free-disk modal mass therefore specifies the total distributed mass for both rigid and elastic motion. Holding bending stiffness fixed scales frequencies by the square root of the density-derived mass divided by the specified mass. The same shapes supply point traction and polar radiation.

The numerical search covers nonnegative Poisson ratios through 0.5. Complete angular pairs share a common radial normalization with quadrature order growing with their wavenumber. Compare [Leissa, NASA SP-160, Table 2.5](https://ntrs.nasa.gov/api/citations/19700009156/downloads/19700009156.pdf#page=19) and the thin limit in [Senjanović et al., Table 3](https://am.ippt.pan.pl/index.php/am/article/download/v66p389/pdf/4009#page=13).

### Rigid solids can carry vector traction

The default rigid block keeps its three normal-contact coordinates: heave and two tilts. A block that opts into vector traction adds two in-plane translations and yaw, so side contacts and tangential contact motion have physical rigid coordinates rather than zero rows. The extra coordinates are opt-in; a scene that does not request vector traction keeps its existing bank.

Every rigid coordinate states the surface its motion moves. Heave uses the footprint piston, the tilts use their tilted faces, the two in-plane translations use the corresponding opposed piston-pair faces, and yaw uses the block's torsion face. Their generalized inertia, vector port maps, coherent aperture and radiation resistance describe the same motion. A driven coordinate with a silent placeholder aperture would exchange mechanical work without radiating pressure and is therefore outside the contract. The [complex radiation contract](radiation.md#rigid-solid-vector-traction) owns the shared aperture rule.

### Plate calibration is scene data

A plate's frequencies, mode shapes and modal masses are physical plate quantities. Its support loss, radiation weighting and port normalization are calibration; the scene supplies them as a `PlateProfile`. The framework does not branch on `flat_plate`: `flat_plate_scene` builds one `plate` element and sets the profile. `flat_table_scene` uses the same element with a table calibration: an isotropic bending basis, a constant radiating area per mode and a flat pickup. With no leg points it reproduces the legacy flat-table bank; with leg points it adds one `support` junction per leg.

The calibrated plate path reproduces the legacy flat-plate bank in the mass-normalized convention: frequencies and loss factors match, while the graph bank carries unit modal mass and pickups and radiation gains scaled by the square root of the legacy modal mass. The existing kernels use only the products `pickup / mass`, `gain * pickup / mass` and `gain / sqrt(mass)`, so the pair scaling preserves the rendered pressure. The pilot is checked at machine precision for all four legacy plate boundaries, for steel and wood, and for the flat table.

A multi-element scene cannot reuse the legacy single-plate port weighting for its ports: that convention folds radiation weights into every port map, which would also rescale an area port used by a cavity junction. `PlateProfile.physical_ports` keeps port maps tied to modal mass. Radiation is never a profile choice: every plate carries the aperture from `physics/radiation.py`, and the profile contributes structural loss and port coupling only. `box_scene` uses the physical port mode, so its cavity coupling is not modulated by output weighting.

A layer's load footprint, mobilized depth, boundary loss and port normalization are also scene data. `LayerProfile` supplies them; the framework's `layer` element chooses the shear family and never reads the load body's name.

### A plate can carry its rigid-body motion

A plate whose edges are its own bending basis cannot heave or rock: its edges are nodal, so a point near an edge carries almost no modal displacement, and a leg attached there cannot load the top. A scene may enable the plate's three rigid-body coordinates — a heave and a rock about each in-plane axis — which complete the basis with the motions every point of the plate shares. A `support` junction at a leg then couples the frame to the bending modes; a plate with no support keeps the coordinates at zero stiffness and the structural reference retains them as zero-frequency modes outside the positive-frequency bank, so an element that does not enable them keeps its exact bank.

Each coordinate is peak-normalized like a bending mode, carries the face its motion moves — a piston for the heave, a tilt for a rock — and states the plate's second side, so a top with air on both faces radiates as a dipole. A scene may state a physical rigid mass independently of the bending stock mass; that mass sets the heave coordinate's inertia and one third of it sets each rock's inertia, so a supported plate's rigid modes respond to the stated mass rather than silently inheriting the plate's bending mass. `assemble.py` reports the face of each mode's dominant coordinate, which lets a scene label a rigid mode after the motion it carries instead of after a bending order. `graph/scene_table.py` is the object that enables all of this; [the scene definitions](scene_definitions.md) state its leg data and why a support junction is enough.

The element vocabulary carries the rest of the statement: `ElementSpec.face_receiver`, `ElementSpec.face_position`, `ElementSpec.face_normal` and `ElementSpec.environment` let a scene say where its face sits, which way it faces, its legacy one-metre reference receiver and what stands behind it, so a face is measured from its own plane and a resting top can state open air. A group member additionally carries its complete rigid transform. The component compiler applies that transform once through a posed-aperture wrapper, preserving local modal geometry and the fixed group-frame reference receiver; static, moving and far-field projections all redirect through the same wrapper. A non-identity pose on a fixed or non-projectable aperture is rejected at compile time. Listener evaluation retargets the resolved face to each true microphone pose; the reference receiver does not supply an intermediate listener waveform. The framework applies the statement; it does not choose one.

### A named boundary port carries a static constraint coordinate

A supported plate is `sin(m pi u)` and a clamped one `sin(pi u) sin(m pi u)`: both vanish on the rim, so every bending coordinate is a node there and a junction placed on the edge exchanges no work with the plate. A scene that binds a frame rail or a ring to an edge therefore needs a coordinate that moves the edge itself, and the element states one only where a junction asks for it.

A legacy boundary `line` port that a junction names receives one **Craig–Bampton static constraint coordinate**: the plate's settlement when the port's own edge wave moves by one, the other boundary ports hold zero and every interior coordinate is free. The interface wave is the plate's first factor along the edge, the settlement across the plate is the lowest function that carries that edge from one to the held opposite edge, and the interior follows by static condensation of the plate's own modal coordinates onto the moving edge. The shape, its condensed stiffness and its mass coupling are therefore fixed by the plate's bending energy and boundary conditions; no damping, mass scaling or tuning coefficient enters. `graph/constraint_modes.py` states the mode and `graph/boundary_coordinates.py` appends the coordinate to the component: the element's stiffness stays block diagonal and its mass gains the condensed coupling, and every port map gains the coordinate's motion at that port.

Static condensation produces two different quantities. The **static correction** is the interior displacement caused by the boundary lift and is the only term evaluated at a physical port or radiated over the plate. The **mass coupling** is the static correction plus the lift's modal mass cross-term; it belongs only in the assembled mass matrix. Conflating them gives a port displacement with units of motion multiplied by inertia and is a correctness error, not a calibration choice.

The coordinate radiates through its **full static-condensed plate field**: the boundary lift plus the static interior correction, projected by the same coherent Rayleigh aperture as the plate's bending coordinates. It is not an edge-line radiator. The assembled mode sums those coordinate gains, and its radiation loss is derived from that same complex gain. A boundary coordinate states the shared panel face; an arbitrary condensed field states no single bending-wavenumber pair, so consumers cannot infer rigidity from a placeholder zero pair.

The coordinate is lazy. The assembler derives the ports the junctions name from the spec before it builds a component, so an element with no named boundary line port is built by the same code path as before, and only a port a junction names can add a coordinate:

```mermaid
flowchart LR
  SPEC["AssemblySpec<br/>junctions + contact ports"] --> NAMED{"a line port is named<br/>or an edge point has a footprint"}
  NAMED -->|"no"| SAME["the element unchanged<br/>same coordinates, same bank"]
  NAMED -->|"yes"| COORD["one static constraint coordinate<br/>edge line or local C² point bump"]
  COORD --> MAP["port maps gain<br/>the local or edge motion"]
  COORD --> MAT["K stays block diagonal<br/>M gains the coupling"]
```

A rectangular `point` port strictly inside one rim edge can state a local footprint radius, separate from a ring's `radius_m`. When a `contact`, `spring`, `glue` or `support` junction names that port, or the assembly lists it as a contact port, it receives its own local static constraint coordinate. The boundary lift is a compact C² along-edge bump times the same across-edge settlement used by a line coordinate: the bump and its first two derivatives vanish at the footprint limits, while its value at the contact is one. Each point therefore has independent local motion; it neither shares a line coordinate nor moves a distant edge segment. The plate's own bending energy and areal mass are integrated on composite Gauss panels split at every footprint limit, so a small footprint is resolved rather than sampled by a fixed whole-plate rule. The existing static condensation supplies the interior correction, condensed stiffness, mass coupling, port rows and full-field radiation aperture for these coordinates.

Local coordinates are lazy and additive: an unnamed point, an interior point, and an interior point listed as a contact port keep the component they had before. A point named by both a junction and the contact set still receives one coordinate, and a point can coexist with a named line without changing the line's coordinate. An activated boundary point must be strictly inside exactly one edge and state a positive finite footprint that fits without reaching either adjacent corner. Exact corners, edge-ambiguous positions, missing footprints and oversized footprints are authoring errors.

A `support` junction may bind a rectangular boundary point only when the scene states its `footprint_radius_m`; that explicit footprint activates the same local coordinate as a direct contact. An interior point keeps its nodal support, and an area port states a distributed foundation through its area mean. Neither requires a point footprint. A footprintless point on an exact rim is rejected at compile time with its full port name: the bending basis has a node there, so accepting the junction would add exactly zero stiffness and damping. The scene must state the contact geometry, use an area port, or choose a line/frame boundary. Exact corners remain outside the single-edge local contract. `table_scene` keeps its existing bank because its leg points are interior and its plate carries rigid-body coordinates.

A circular plate can carry a different lazy boundary basis. When a junction names its boundary `ring`, the scene's `rim_orders` declare the circumferential harmonics. Each order \(n\ge2\) has a regular radial lift \(g_n(r/R)\cos(n\theta)\) with unit rim displacement: clamped rims impose zero slope and simply supported rims impose zero moment. The polar Kirchhoff bending energy and areal mass give its stiffness and mass without a scene-tuned coefficient. Order zero is rigid heave and order one is a rigid translation/rotation-like motion, so neither is an elastic rim coordinate. The existing axisymmetric interior modes are angularly orthogonal to these lifts. Ring and point maps sample the same harmonic field, and a polar surface aperture radiates it. Joined rings must use more than twice the highest order's sample count; the vessel increases both sample counts with the circumferential basis.

### A frame line carries displacement, slope and twist

An elastic cage needs more than a normal edge displacement: its rail bends and twists, and the joined panel must present the matching kinematic traces. A named rectangular-plate `frame_line` therefore appends **six static boundary coordinates per edge**: four Hermite displacement coordinates for the two endpoint values and two endpoint slopes, plus two twist coordinates with linear endpoint traces. The endpoint slope coordinates carry the physical length scaling needed to represent \(dw/ds\). Channel-dependent across-normal interior bubbles enrich the lifts for independent multi-edge fields. They are fixed polynomial multiples of \(n^2(1-n)^2\), with double endpoint zeros rather than tuned physics coefficients, so every port sample keeps its exact Hermite displacement or linear twist trace while the condensed four-edge mass has full rank.

The base displacement lifts use a smoothstep settlement across the plate; the base twist lifts are linear across that direction, with the channel-dependent interior bubbles added to both. Static condensation onto the plate's Kirchhoff modes supplies the interior correction, condensed stiffness, mass coupling, port rows and full-field aperture for all six coordinates. No plate twist stiffness is tuned or invented: any plate-side contribution is the Schur-complement result of the enriched Kirchhoff energy, and the joined rail's Saint-Venant torsion supplies the cage's physical torsional stiffness. The interface transfers normal motion and kinematic slope/twist; it introduces no membrane-displacement channel.

The condensed boundary mass is then eigendecomposed and the coordinates are rotated to an orthonormal mass basis; every port row and full-field aperture row receives the same transform. Each static boundary coordinate owns its edge's `frame_line` trace and contributes zero to another edge's kinematic trace, while scalar ports and radiation still read its full condensed field. This edge-local interface contract avoids turning interior static coupling into extra rigid constraints at neighbouring rails.

```mermaid
flowchart LR
  RAIL["elastic frame3d rail<br/>w · dw/ds · theta"] -->|"three-channel glue"| EDGE["named full plate edge"]
  EDGE --> LIFT["exact Hermite/linear edge traces<br/>channel-dependent interior bubbles"]
  LIFT --> CONDENSE["static condensation<br/>onto Kirchhoff modes"]
  CONDENSE --> MASS["orthonormal boundary mass<br/>edge-local kinematic traces"]
  MASS --> FIELD["full plate field<br/>ports + coherent aperture"]
  TORSION["rail torsion"] -->|"physical twist stiffness"| RAIL
```

`frame_line` is a kinematic, two-port `glue` only. It cannot be used as a runtime contact or support port, and a panel cannot mix these coordinates with its legacy line/point boundary coordinates. The coordinate addition stays lazy: only a full edge named by a junction receives the six-coordinate block. [The physical models](physics.md#three-dimensional-box-frame) state the rail and condensation formulas.

## A rigid frame owns shared corner motion

Four independent edge amplitudes are not a closed frame: their one-sided corner slopes need not agree. A `frame` element instead owns three rigid normal-motion coordinates — heave and two in-plane tilts — and presents four consistently sampled line ports. Every edge reads the same affine field, so corner displacement and first derivatives agree by construction. The frame's mass matrix comes from its rectangular section, perimeter, material and those three trial shapes; its own stiffness is zero because this reduced element states a rigid frame.

```mermaid
flowchart LR
  subgraph FRAME["rigid frame"]
    H["heave"]
    X["tilt_x"]
    Y["tilt_y"]
    H --> TOP["top line"]
    X --> TOP
    Y --> TOP
    H --> BOTTOM["bottom line"]
    X --> BOTTOM
    Y --> BOTTOM
    H --> LEFT["left line"]
    X --> LEFT
    Y --> LEFT
    H --> RIGHT["right line"]
    X --> RIGHT
    Y --> RIGHT
  end
  TOP --> GLUE["four edge glues"]
  BOTTOM --> GLUE
  LEFT --> GLUE
  RIGHT --> GLUE
  GLUE --> PLATE["plate rigid-body traces"]
```

A plate joined to the planar frame enables its existing rigid-body coordinates, declares `frame_boundary`, and glues each full edge to the matching frame line. That declaration suppresses independent line-lift coordinates for those named edges; the plate's rigid-body traces are the interface. The common motion is affine and C1 at the corners. A frame may state its physical section area; omitting it retains the default square section. `box_scene(frame_section_area_m2=...)` opts the top panel into this planar rigid rim and is off by default. The default six-panel box retains its own canaries. The planar `frame` remains a normal-motion interface and has no radiating aperture of its own.

### A three-dimensional cage closes all six panels

The separate `frame3d` element owns the box's twelve edge rails and eight shared corners. Its 24 full-edge ports match the six panels' edges exactly. In the rigid form it has six generalized coordinates — three translations and three rotations — with consistent rail mass and zero own stiffness. In the elastic form every corner contributes three translations and three rotations, so all twelve rails share one 48-coordinate corner system. Each rail carries axial deformation, Euler–Bernoulli bending in both planes and Saint-Venant torsion from one consistent Hermite element; the elastic model therefore has six rigid-body modes before the panels restrain it.

```mermaid
flowchart TB
  subgraph PANELS["six plate panels"]
    TOP["top"]
    BOTTOM["bottom"]
    SIDES["four sides"]
  end
  subgraph CAGE["frame3d"]
    RIGID["rigid option<br/>6 DOFs · zero own K"]
    ELASTIC["elastic option<br/>12 rails · 8 corners · 48 DOFs"]
  end
  TOP -->|"edge glue"| CAGE
  BOTTOM -->|"edge glue"| CAGE
  SIDES -->|"edge glue"| CAGE
  CAGE --> APERTURE["coherent rail-surface aperture"]
  PANELS --> PAPERTURE["coherent panel apertures"]
  APERTURE --> SUM["one complex gain per assembled mode"]
  PAPERTURE --> SUM
```

The rigid cage keeps the existing scalar `line` interface: each panel uses its rigid-body traces and shares the cage's normal displacement at the edge. The elastic cage uses `frame_line` on both sides, adding along-edge slope and axis twist to that normal displacement. `box_scene(frame3d_section_m=(width,height), elastic_frame=False|True)` selects the cage explicitly; it is exclusive with the planar section-area option, and `elastic_frame=True` requires the three-dimensional section. The default box and separate planar-frame option retain their own contracts.

The elastic rail model is deliberately reduced. One Hermite element per rail gives dimensionless bending eigenvalues 720 and 8400 in each bending plane, while its linear axial and torsion fields use the \(\sqrt{12}\) reference. These are consistent Ritz references, not continuum-exact beam roots. The rectangular torsion constant comes from the convergent Saint-Venant series, and the complete rail damping matrix is \(C=\beta K\), not a diagonal loss approximation. [The physical models](physics.md#three-dimensional-box-frame) give the formulas and [the scene definitions](scene_definitions.md#closed-box) show how the option enters the box.

## Junctions are constraints or energy blocks

The graph has two junction classes, and the distinction is the reason the runtime bank does not grow with the edge count.

```mermaid
flowchart LR
  subgraph KIN["Kinematic constraints"]
    GLUE[glue]
    BASE[PrescribedMotion or Fixed] --> GLUE
  end
  subgraph ENERGY["Energy — M, K, D additions"]
    SPRING[spring]
    FLUID[fluid cavity compliance]
    SUPPORT[support elastic foundation]
    CONTACT[contact linearization]
  end
  KIN --> REDUCE[SVD nullspace N]
  ENERGY --> REDUCE
  REDUCE --> MR[M_r = NᵀMN<br/>K_r = NᵀKN]
  MR --> EIG[eigh]
```

- `glue` imposes motion constraints. Its rows enter a constraint matrix. The rank-revealing SVD removes redundant rows, and the nullspace carries only the motions the constraints leave free.
- `spring` is a rank-one stiffness and damping block between two ports.
- `fluid` is a lumped cavity compliance, optionally with a lumped air inertance and damping. Signed port motions form one volume-change direction: an area port carries its physical area, while a volume-displacement port always carries unit weight regardless of any incidental area annotation; the junction adds that direction's potential energy and, when an inertance is supplied, its kinetic energy. Length-coordinate damping uses \(\mathrm{N\cdot s/m}\); a junction with a volume-displacement port requires damping in \(\mathrm{Pa\cdot s/m^3}=\mathrm{N\cdot s/m^5}\). It is an energy block, not a constraint, because the wall may move and the cavity pressure responds.
- `support` is a finite elastic foundation from one port to a fixed base. It adds the same rank-one stiffness and damping as a spring, but with a fixed far end. Unlike rigid glue, it lets the supported point move, so a leg, foot or compliant mount has a finite impedance instead of a rigid boundary condition. It can also state a contact profile: its stiffness is then the same Hertz linearization a `contact` uses, with the far end rigid, so the series modulus comes from its own element and the damping mass is that element's own mass. That is how a pre-solved pre-load becomes a foot's stiffness.
- `line_support` is the distributed form of `support`: one line port contributes its sampled channels with a stiffness and damping per unit length. It is an energy block, not a constraint, so a rail or edge bearing has finite settlement and the runtime bank still carries no edge dimension.
- `line_contact` is the two-ended form: two line ports contribute the same sampled channels and a stiffness per unit length that is the series of the two faces'. It binds the rail slab to its baseplate and the baseplate to the bench, where both objects have modes and neither far end is rigid.
- `ring_contact` is the distributed ring form. A ring's scalar face load is broadcast to every sampled channel, while the stated total stiffness and damping are divided by the channel count before the channel outer products are summed. The assembled interface therefore represents one total scalar contact rather than one contact per sample. Both joined rings must resolve the highest shared harmonic with more than twice its order in samples.
- `contact` is a permanent two-port normal contact linearized at a static load. A scene supplies the load and contact curvature; the framework derives the tangent stiffness from the two element materials and the Hertz relation, and derives a default damping from a damping ratio and the two participating masses. Explicit stiffness or damping overrides the derived value. It is an energy block because the contact is a linear spring between the two ports rather than a kinematic tie; the model is bilateral, so opening and unilateral contact are outside this compiler.

The compiler adds every energy block first, then reduces the constraints, then solves the symmetric eigenproblem. A linear topology therefore leaves no edge dimension in the runtime bank: the edges exist only during compilation.

## Damping and radiation are explicit models

Each assembled mode receives a structural loss factor from the projection of the component and junction damping, plus a radiation loss derived from the mode's own radiation resistance. Most components contribute diagonal damping, but a component may state a full physical damping matrix. The elastic `frame3d` uses \(C=\beta K\) for its coupled rail coordinates, and the assembler projects that full matrix with the same constrained mode vectors rather than replacing it with independent modal losses. An element may scale its material and boundary loss before a parallel dashpot is added; the dashpot contributes `c / (2π f m)` independently of that scale. The vessel uses this separation so mount loss is identical in body and group compilation and does not grow when structural calibration changes. The two losses are added before the RT60 is formed, so the radiated share of the modal energy can never exceed the total damping budget. A mass-only air plug has no stiffness scale of its own; its dashpot is referred to a fixed low-frequency reference, and a cavity-absorption term is an explicit `fluid` junction damping rather than a measured material property. Volume-coordinate damping has its own field and unit so a length-coordinate dashpot cannot silently enter a \(Q\in\mathrm{m^3}\) equation. The guitar preset's A0 frequency is therefore principled, while its decay remains a placeholder until a measured cavity loss is available.

A plate, wall, beam, rod, thick-plate, solid, shell, cap, open air column, neck or `frame3d` element supplies a **coherent, retargetable Rayleigh aperture** from `physics/radiation.py`: each of its modes is described by a complex gain whose phase comes from the retarded surface integral, and the assembled mode sums the participating coordinates' complex gains. The conventional one-metre evaluation remains the legacy reference. Within each channel, Python serially materializes listener projections: static microphones supply fixed retargeted gains with internal stride `0`, and moving microphones supply per-sample gain tracks with internal stride equal to the sample count. The `sdt_pbr_run_jobs` ABI executes listener and bank work; oneTBB tasks never call Python. A frame aperture integrates the rail surfaces with the same axial, bending and twist fields that carry its forces; a framed box therefore adds rail and panel phasors before deriving listener pressure, reference pressure or radiation loss. Live aperture wrappers redirect their nested receivers without mutating the compiled component, so rigid plate coordinates and static boundary coordinates participate in the same solid-angle mean as ordinary plate modes. Fixed presets retain the explicit receiving-gain fallback for source-domain damping, not a reference waveform for listener conversion. An element's gain and its radiation damping are two uses of the same resolved radiation model. The flat plate body reuses its scene’s gain and radiation resistance. Converting from unit modal mass to physical displacement multiplies gain by the square root of the scene’s modal inertia and resistance by the inertia. A single plate therefore keeps one modal gain, while a multi-panel assembly can cancel or reinforce across its panels instead of adding their powers. The porous and layer families still use the diagonal power fallback, and a sealed cavity radiates nothing because its walls belong to the enclosing panels; a mixed assembly uses the aperture where it exists and the fallback elsewhere, which is explicit in `graph/assemble.py` rather than hidden in a scene flag.

A plate element also states the surface wavenumber each bending coordinate carries, and a rigid-body coordinate states the pair zero. The assembled bank carries those pairs when every mode names one, and `ModalBank.bending_modes` turns them into the mask a consumer asks for: bending means non-zero in both surface directions. A bank with no stated surface reports no bending mode, so a code path cannot mistake "this bank has no plate" for "this plate does not bend".

Every element that feeds a body row list also states the face each coordinate moves and the physical mass it carries. An assembled mode inherits the face and mass of its dominant coordinate, so a compiled scene can hand a body adapter a mode record — frequency, surface, wavenumber and mass — without the adapter recomputing a family's own formulas. The bank itself keeps unit modal mass; the per-mode mass is metadata for a caller that re-references the mode into another convention. A whole-resonator family states no per-mode faces because its compiled bank is the final answer and is never re-referenced; the wall and the rail are those families, while the closed box is a whole-resonator family whose faces come from its six plate elements.

The compact-assembly approximation is the current validity boundary: one face's aperture carries the retarded phase across that surface, including lobe cancellation and the radiation efficiency of the modal shape. A face states where it sits and which way it faces (`Face.position` and `Face.normal`), so a multi-panel object's faces no longer share one origin and one plane; a body with several faces is evaluated panel by panel. The local one-metre receiver belongs to the legacy reference convention. Listener evaluation instead uses each microphone's true world pose against those same resolved faces, with no intermediate one-metre waveform.

The listener architecture is omnidirectional and free field; it adds no room reverb, occlusion or absorption and does not alter the online Log-Mel algorithm. `RobotSourceSlot` stays silent and statistical sources require physical anchors. The real desktop 562 Hz load-removal measurement remains pending. Fixed-gain static and per-sample moving listener behavior use the generic native ABI and oneTBB dispatch. The [regression baseline](../regression.md#verification-layers) owns current verification, and ordinary canaries use the **current pinned golden** selected by [tests/sensors/pbr_engine/golden.py](../../../../../tests/sensors/pbr_engine/golden.py).

## Presets and the guitar topology

Two v1 prototypes and the M3 guitar preset are maintained:

- `sealed_box_lid` — a flexible lid over one sealed cavity. It reproduces the legacy two-coordinate Ritz reference exactly, because it uses the same plate mode and the same air basis.
- `double_panel` — two plates coupled by the compliance of a sealed gap. Its two modes match the two-degree-of-freedom formula that includes the plate's own bending stiffness.
- `guitar_body` — a top, back, rim, cavity compliance, soundhole air plug and fixed neck block. Its lowest mode is the Helmholtz A0 to within the rigid-wall formula, and the plug now radiates from its outer mouth, so the A0 decays through the soundhole; its loss factor still includes a cavity-absorption placeholder, so the topology is calibrated for mode placement, not for a measured guitar decay.

The guitar body is the M3 reference topology. The cavity is not a constraint; it is a `fluid` compliance, and the soundhole air plug is a `duct` inertance. The top and back are glued to the rim, and the neck block is fixed.

```mermaid
flowchart LR
  BRIDGE["bridge<br/>contact port"] ==>|"F(t)"| TOP

  subgraph PLATES["Material plates"]
    TOP["top<br/>plate"]
    BACK["back<br/>plate"]
  end
  subgraph SIDE["Rim"]
    RIM["rim<br/>shell or rigid wall"]
  end
  subgraph AIR["Air"]
    CAV{{"cavity<br/>fluid compliance"}}
    NECK["neck_air<br/>duct inertance"]
  end

  TOP ==>|"C1: edge ring glue"| RIM
  BACK ==>|"C2: edge ring glue"| RIM
  TOP -.->|"area mean"| CAV
  BACK -.->|"area mean"| CAV
  CAV -.->|"volume continuity"| NECK
  NECK -.->|"open-end radiation"| HOLE["soundhole<br/>radiation port"]
  RIM ==>|"C3 glue to Fixed"| HOLD["neck_block"]
```

The Helmholtz A0 is the low mode of the cavity compliance and the neck inertance; the plates shift it and add their own modes. The rigid-wall limit `A0 ≈ (c/2π)√(A_neck/(V L_eff))` is the acceptance reference, not the model itself. The soundhole is represented by its area and its air plug, not by a hole in a plate mesh; the model is therefore valid for A0 and the lowest cavity/plate coupling, not for soundhole diffraction. The plug radiates from its outer mouth only, because the cavity side is a pressure boundary; a free plug would take both mouths and radiate as a dipole.

## Compilation safeguards

The spec is validated before any component is built. Element and junction kinds, port ownership, channel geometry, finite positive dimensions and stiffnesses, unit face normals, and fields belonging to another junction kind are checked at the authoring boundary. Group composition additionally rejects repeated `contact_ports`, self-referential contacts, ambiguous escaped identities and inconsistent posed contact geometry. A `frame3d` requires a rectangular rail section, the elastic flag belongs only to that element, and `frame_line` is restricted to two-port kinematic glue. These checks reject malformed graphs before they can become an apparently valid but inert assembly.

The immutable spec keys the compile cache. Repeated compiles share the same `CompiledAssembly`, its bank and its numeric arrays, and every cached NumPy array is read-only so one consumer cannot alter later consumers' modes, gains, pickups or metadata. Cached `port_rows` and their backing arrays are immutable as well. Clearing the cache preserves values while replacing the shared objects.

The constrained stiffness determines how many independent motions have restoring force. Near zero, check its inertia after scaling each coordinate by its own stiffness scale. An unrelated stiff direction must not hide a soft mode or an instability. Reject resolved negative stiffness and report a numerical failure if the positive spectrum cannot be resolved.

## Validity domain and failure modes

- **Linear, permanent junctions.** Contact that opens, friction, gaps and per-sample port forces are out of scope. A `contact` junction is a linearization at one static load and does not model lift-off. They would need a state integrator that the current event-pulse kernel does not expose.
- **Low-frequency air.** The air element is a two-coordinate Ritz model, and the `fluid` junction is a lumped compliance plus an optional lumped inertance. A `fluid` junction resolves one cavity mode; neither model resolves higher cavity modes.
- **Point, area, ring, line and frame-line ports only.** A general surface interface is still represented by an area mean or a sampled boundary; a line interface is explicit, while an arbitrary curved contact is outside this vocabulary. `frame_line` is the elastic frame's three-channel kinematic edge, not a general shell or membrane interface.
- **Free-free assemblies.** Rigid motion remains in the constrained structural space. The difference between its dimension and the positive mode count gives the nullity. Only positive frequencies enter the damped oscillatory bank.
- **Degenerate modes.** A symmetric assembly has repeated eigenvalues, and the eigensolver's basis inside a repeated subspace is not unique. Per-mode radiation gains can rotate within that subspace; the total radiated power is the stable quantity.
- **Discretization.** The assembler projects every positive mode of the supplied element bases onto the ports and radiators. Assembly truncation is zero. Element discretization can still limit the represented spectrum.
- **Silence.** A fully constrained graph or one with only zero stiffness has an empty oscillatory bank. An ultrasonic resonance still contributes to mechanical response. Receiver bandwidth applies to the resulting pressure.

## Relationship to scene and group paths

Every body family has an authoritative scene template. The closed box moved whole; its recorded frame rows were a force partition rather than a joint, and the default box scene deliberately keeps its recorded canaries while opt-in planar and three-dimensional frames are separate physical choices. The rail plate is three graph objects bound by two `line_contact` junctions. The open vessel is a whole bank with matched non-axisymmetric floor rim harmonics, distributed `ring_contact` support and shared structural mount damping. The scene layer owns the mapping from a body description to a graph template; the framework never reads an object's shape. `group_impact` composes authored N-object timelines through this compiler, while `assembly_impact` remains the single-object, no-direct-radiation special case.

The graph-first interface authors scenes as `AssemblySpec` graphs, with each scene template owning the family's bank fingerprint. A deviation is allowed only for a missing binding between objects and is recorded as debt against the current baseline with its remedy. A scene template may carry calibration constants that look shape-specific; that is the intended boundary, not a framework branch.

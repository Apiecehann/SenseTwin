# Complex radiation contract

## Shared wave domain

The approved feedback path advances each connected region of air once. For linear acoustics in quiescent air, pressure $p$ and particle velocity $u$ satisfy

$$
\partial_t p=-\rho c^2\nabla\cdot u,\qquad
\rho\partial_t u=-\nabla p.
$$

Resolve spatially varying interior pressure and standing waves. Match pressure and normal flow across apertures. Apply outgoing radiation at open boundaries. For a solid normal $n$ pointing into air, impose $u\cdot n=v_s\cdot n$ at the current surface. Return traction $-pn$ to the solid. Project rigid and elastic material velocity together once. Charge the prescribed trajectory for reaction work in one-way runs and check opposite interface work in closed loops. Account for waves already in flight as boundaries move. Turbulence and vortex shedding require separate source models.

```mermaid
flowchart LR
    S[Moving surfaces] <-->|Signed pressure and normal velocity| A[Shared wave solver]
    A <-->|Aperture| I[Interior]
    A <--> W[Reflecting surfaces]
    A --> O[Energy leaving open boundary]
    A --> M[Read-only field queries]
```

A causal multiport propagation operator must preserve phase, delay, loss, stored wave energy, self returns and cross-body transmission. Deduplicate by surface and contribution. Listener paths that reject coincident endpoints or add observation delay cannot close this loop. Future ray methods must recover coherent signed pressure. Only continuous wave propagation is in production scope.

Check the first return to a stationary source at distance $d$ from a rigid infinite plane at $2d/c$, separately from direct self action. Check sign, amplitude, interference, higher returns and area-averaged feedback. Refine boundary integration and space-time propagation. Verify passivity, reciprocity where applicable, stationary and oscillating pistons, moving reflectors and receivers, Doppler shifts, replay and microphone independence. Compare known trajectories with sparse reconstructions separately from wave error.

### Moving Cartesian air domain

The shared air solver evolves signed pressure and all three particle velocity components on a moving rectilinear mesh. A tensor product discontinuous Galerkin approximation uses linear interpolation inside cells, endpoint quadrature and characteristic fluxes across faces. Apertures are ordinary connections between air cells. Each oriented solid face replaces only its incoming characteristic, so a returning wave reaches the same pressure trace as the local driving impedance.

```mermaid
flowchart LR
    M[Prescribed mesh trajectory] --> G[Moving cells]
    G --> F[Characteristic exchange]
    S[Relative surface velocity] --> F
    F -->|Quadrature of pressure traction| S
    F -->|Evolution and work ledger| A[Trial field]
    A --> C{Space and time checks}
    C -->|Retry from initial state| G
    C -->|Accepted| P[Committed field]
    P --> Q[Passive pressure and velocity queries]
```

The CPU is the reference and default. An explicitly selected CUDA device runs the same double-precision propagation and work quadrature through Warp. Device failures stop the trial. Each continuation owns its field, so a rejected candidate or a receiver query leaves the opening state intact. Compare integrated quantities within numerical tolerances because parallel sums may round differently.

```mermaid
flowchart LR
    H[Host mesh and drives] --> D[CUDA propagation stages]
    F[Resident opening field] --> D
    D --> T[Resident candidate field]
    D --> L[Host port loads and energy balance]
    T -->|Selected nodes| S[Host sheet exchange and receiver queries]
    S -->|Sheet velocity increments| U[Updated device field]
    T --> R[CUDA refinement comparison]
    R -->|Maximum normalized error| H
```

Surface normals point into air. The port input is relative normal speed. Mesh motion supplies normal transport once, including at unactuated walls. A fixed mesh with a velocity drive is the linearized stationary geometry approximation. To follow a moving reflector, move its mesh plane with the material. Planes can move independently while remaining ordered. Each time slab interpolates edge positions linearly. This representation requires conforming axis-aligned surfaces, consistent motion along shared mesh planes and fixed topology. It cannot represent arbitrary rotations or crossing planes. Both sides of an interior partition reflect unless an aperture interrupts the partition. An omitted outer boundary is rigid. Radiation faces suppress incoming normal characteristics, an approximation for oblique incidence. Check exterior extent separately when this error matters.

Current face area weights serve both velocity interpolation and pressure integration. Reaction is negative integrated pressure along the inward normal. For a prescribed mesh trajectory and constant relative speed over a slab, superposition gives an affine reaction on mechanical coordinates. Apply the transpose of the normal-speed projection to the surface force. Solve for the common velocity before advancing the accepted field. Separate supplied work from moving-volume energy transport, outgoing radiation, upwind dissipation and time integration residual. In particular, the swept energy term accounts for the moving integration boundary in the linear quiescent-air equations. Receiver interpolation samples the evolving field without adding a load or history truncation.

Let $e=(p^2/(\rho c^2)+\rho|u|^2)/2$ be the stored energy density, $w_n$ the mesh velocity into air and $v_n$ the total imposed velocity into air. Evaluate both boundary terms on the same characteristic trace. The residual over a moving interval is

$$
r=\Delta\int_{\Omega(t)}e\,dV+E_{\mathrm{rad}}+D_{\mathrm{upwind}}
-\int\!\!\int_{\Gamma(t)}p v_n\,dA\,dt
+\int\!\!\int_{\Gamma(t)}e w_n\,dA\,dt.
$$

A candidate step can be discarded without changing its input. For a prescribed trajectory, replay the physical interval with two time resolutions and nested spatial meshes. Keep physical patches and port identities fixed. Compare pressure and force averages over matching slabs, cumulative work and losses, and the interpolated fields at common interior points. Bound numerical dissipation and accumulated absolute energy residual separately from physical radiation. Resolve input variation in the initial time grid because aliased drives can agree across refinements. Reject inadmissible geometry, unresolved error or exhausted resources before publishing results. The fixed exterior and cavity reductions remain separate reference models. Do not attach those loads in parallel to the same resolved air.

The harmonic exterior reference accepts positive frequencies subject to the numerical resolution of the selected physical model. The tetrahedral reference can retain its entire discrete eigenspace. Finite frequency windows in reference reductions enable comparisons against specific analytic cavity modes.

## Modal observation baseline

One-sentence responsibility: define the retargetable complex radiation gain of a resolved modal surface, the apertures that produce it from a radiating surface, and how both compilers and the render kernels separate true listener pressure from the legacy one-metre reference.

```mermaid
flowchart LR
  S[radiating surface · mode shape] --> A[physics/radiation.py<br/>Rayleigh aperture]
  E[physics/sided_kernel.py<br/>second side · environment] --> A
  A --> C[complex g per coordinate]
  C --> G[graph assemble<br/>Σ φ_im g_i]
  C --> P[panel bodies<br/>g_i · √m_i]
  G --> B[ModalBank.radiation_gain]
  P --> B
  B --> R[Re g · velocity + Im g · acceleration/omega<br/>listener or reference pressure]
  A --> W[far-field solid-angle mean of |g|²<br/>cross-component coherence retained]
  W --> D[R_rad = 4π·mean/Z0 → eta → RT60]
  D --> BANK["ModalBank.radiation_resistance"]
  BANK --> OWNER["stable modal-group owner<br/>vibration · radiated · loss"]
```

## One retargetable complex value per mode

`ModalBank.radiation_gain` is a complex pressure per unit modal velocity. When evaluated at the conventional one-metre receiver it is the legacy reference gain; when evaluated at a true microphone pose it is the listener gain. Its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel:

\[
p_m(t)=\operatorname{Re}(g_m)\,v_m(t)
+\operatorname{Im}(g_m)\,a_m(t)/\omega_m .
\]

A real gain is the legacy velocity-only readout; it is not a special case in the kernel. A signed gain is valid: the sign belongs to the mode's radiation, not to the pickup. `ModalBank.gain_rad` and `quadrature_gain` are read-only real and imaginary views for old callers.

## Radiation resistance and modal ownership

`ModalBank.radiation_resistance` is the physical far-field resistance derived from the same coherent aperture integral as listener pressure:

\[
R_{\mathrm{rad},m}=\frac{4\pi}{Z_0}\overline{|g_m|^2}.
\]

The bar denotes the solid-angle mean over the directions the surface radiates into, with component gains summed before squaring. It is independent of microphone position and remains defined when no microphone is present. Structural loss remains separate; together they distinguish vibration, radiated energy and physical loss for the automatic pairwise modal ledger.

The ledger owner is an independent radiating bank or compiled group, identified by stable physical member identity. Contacts sharing that group share one ledger, including a shared bench. Group changes do not reset cumulative radiated or loss energy. The [physics ownership contract](README.md#modal-group-energy-ownership) and [render accumulation contract](../render/README.md#automatic-pairwise-modal-energy-ledger) own those lifecycle rules. The native forced ledger is implemented; the [current verification layers](../regression.md#verification-layers) record its checks.

### Listener projection versus one-metre reference

For a microphone at world position \(\mathbf r_\ell\), the same aperture is evaluated with \(R_\ell(\mathbf x)=|\mathbf r_\ell-\mathbf x|\) and the absolute propagation factor \(e^{-jkR_\ell}/R_\ell\). The one-metre formula below factors out \(e^{-jk}/1\) to express a reference gain relative to that receiver. Aperture `gain_at` and `gain_modal` keep that reference normalization; the spatial projection API explicitly selects absolute propagation phase for both fixed and sample-tracked microphones. That normalization does not turn the reference into listener audio: microphone pressure is computed directly from the source surface at \(\mathbf r_\ell\), including per-sample retargeting when the microphone moves.

For moving geometry, each surface point uses the standard emission/current-receiver pair

\[
R_i(t)=\lVert \mathbf x_i(\tau)-\mathbf x_r(t)\rVert,\qquad
\tau=t-R_i(t)/c_0.
\]

The source is sampled at \(\tau\), and the receiver is sampled only at \(t\). The shared solver's convergence fallback brackets \(R_i\) with \(D_{\rm now}/(1\pm V_s/c_0)\), where \(D_{\rm now}=\lVert\mathbf x_i(t)-\mathbf x_r(t)\rVert\) and \(V_s\) bounds source-node speed only. Receiver speed neither enters the bracket nor causes a subsonic rejection. Negative \(\tau\) clamps the source track to its initial pose; it never moves the receiver to an earlier pose. The [listener contract](listener.md) owns the solver API, posed local geometry and failure behavior.

```mermaid
flowchart LR
    SURFACE["resolved radiating surface<br/>mode shape + environment"] --> REF["1m reference gain<br/>source power · budget · regression"]
    SURFACE --> POSE["true microphone pose<br/>static or sample-aligned"]
    POSE --> DIRECT["direct complex listener gain<br/>absolute r and propagation phase"]
    REF --> META["independent source-domain metadata"]
    DIRECT --> PRESSURE["velocity + acceleration/omega<br/>listener pressure"]
    SURFACE --> FAR["far-field solid-angle mean"]
    FAR --> DAMP["radiation damping"]
```

Within each channel, Python serially materializes listener projections before native submission: static microphones supply one fixed retargeted complex gain per mode with internal stride `0`, and moving microphones supply per-sample gain tracks with internal stride equal to the sample count. These prepared inputs enter through `sdt_pbr_run_jobs`. Radiation damping remains the far-field solid-angle mean in both cases, never the squared pressure at one listener. The listener path is omnidirectional and free field, with no room reverb, occlusion or absorption; it leaves the online Log-Mel algorithm and silent `RobotSourceSlot` unchanged. The [regression baseline](../regression.md#verification-layers) owns current verification, and ordinary canaries use the **current pinned golden** selected by [tests/sensors/pbr_engine/golden.py](../../../../../tests/sensors/pbr_engine/golden.py). The real desktop 562 Hz load-removal measurement remains pending.

## The aperture

`physics/radiation.py` owns the aperture classes and is imported by both compilers, so the scattering surface is described once. A rectangular surface projects each mass-normalized mode shape to the conventional one-metre reference receiver:

\[
g_i(\omega)=\frac{\rho_0\omega}{4\pi}\int_S \phi_i(\mathbf{x})\,
\frac{e^{-jk(R(\mathbf{x})-1)}}{R(\mathbf{x})}\,dS
=\frac{\rho_0 f}{2}\int_S \phi_i(\mathbf{x})\,
\frac{e^{-jk(R(\mathbf{x})-1)}}{R(\mathbf{x})}\,dS,
\qquad R=\lvert \mathbf{r}_0-\mathbf{x}\rvert .
\]

Here \(k=\omega/c_0\), and the prefactor is the full-space \(4\pi\) Green's function written as \(\rho_0\omega/(4\pi)=\rho_0f/2\). Every free-field aperture, wall Ritz gain and volume source uses this same scale; only an explicitly `blocked` side applies the half-space image. The integral is evaluated on an adaptive Gauss–Legendre grid whose order follows \(k\) times the surface span. The common 90-degree far-field phase is dropped, so a compact source stays in phase with the velocity readout; the propagation phase across the surface is what makes the gain complex. The integral replaces the scalar \(\sigma(ka)\) amplitude, so a mode whose net volume velocity cancels radiates far less than an independent-lobe estimate.

The same integral over a curved surface describes a wall or a bowl. `physics/radiation.py` supplies the quadrature nodes of a cylinder's lateral surface and of a spherical cap, so a shell element only states its mode shapes and its reference receiver direction; listener evaluation retargets that resolved surface to the true microphone pose.

The mode shape itself lives in `modal/shapes.py` (panel, beam, disk and one-dimensional cosine), `modal/shell.py` (cylinder and cap lobes) and the frame modules' axial, Hermite bending and twist fields. A graph element and the legacy compiler call the same aperture operator, so a radiating face has one radiation definition; `radiation.py` owns the integral and its quadrature.

Which surface a mode radiates from is stated once in `physics/faces.py`: a face is a kind, a geometry, a reference receiver and the mode index on it, and it builds one aperture. The reference receiver conventions live in the same place as the faces that use them — a wall is heard broadside at mid-height, a cap off its axis, and a bench off its normal. `PlateAperture` measures the retarded distance from a supplied receiver position, so a true microphone pose and an off-axis reference are configurations of the same integral rather than separate apertures.

## The second side and its environment

A thin face is one surface with two sides. `physics/sided_kernel.py` names the second side — its thickness and the environment behind it — and the aperture integrates each side at its own retarded distance with its own weight:

| environment | sides | power directions | one-metre reference pressure | compact limit |
|---|---|---|---|---|
| `free` | front \(+1\), back \(-1\) | full sphere | \(\tfrac12(g_f-g_b)\) | dipole, \(\propto k h\) |
| `blocked(f)` | front \(1+f\), back \(-(1-f)\) | front half-space, doubled | front only | \(f=1\): the \(2\pi\) baffled value |
| `cavity` | none | none | zero | the assembly's fluid junction owns it |
| no back | front only | full sphere | \(\tfrac12 g_f\) | the one-sided free field |

The weights are relative and the one free-field constant still multiplies the sum, so a face without a back keeps its exact arithmetic. The environment is a boundary condition of the same integral, not a second gain: a `blocked` back doubles the front because the rigid plane images the source, while a `free` back carries the opposite normal, so two nearly coincident sides cancel to a dipole whose strength grows linearly with the thickness.

The body compiler states an environment where the object's role fixes it. A closed box's panels state the cavity behind them, which is the one-sided value they already had. The table object states `free`: both faces of its top see open air, and its legs are support junctions rather than a baffle. That statement is not cosmetic. A 35 mm top at 233 Hz is a dipole in the compact limit, so it radiates about \(10^{-2}\) of the power the one-sided face claimed, and its 200–700 Hz share leaves the mix. A body's own contact face stays unstated: a contact patch covers part of the face, so the truth is a fraction between an image and open air, and no observation carries that fraction.

The power that sets modal damping is the same aperture over far-field directions, not the receiving pressure squared. A free plate's one-metre reference pressure is its near field below a few tens of hertz, where the reactive dipole term is far larger than the radiated one, so both body and graph compilers form \(\overline{|g_m|^2}=(4\pi)^{-1}\int|\sum_i\phi_{im}g_i(\hat{\mathbf r},\omega_m)|^2d\Omega\) beyond the face's Rayleigh distance. Component gains are summed as phasors for each direction before taking the squared magnitude, preserving cross-component cancellation and interference. Neither the reference receiver direction nor a true microphone direction is substituted for this mean. A `blocked` face averages over the half-space it radiates into with the corresponding solid-angle normalization; a live face without a back averages over the full sphere.

## Body families

Every body family now radiates through the one aperture. The compilers use the same generalized-coordinate and SI-unit contract:

- `ComponentModel.modal_inertia` and `CompiledAssembly.mode_inertia` replace the `modal_mass_kg`/`mode_mass_kg` fields and are self-describing numeric values paired with their generalized coordinate and SI unit;
- the existing length-referred mechanical coordinates use m with inertia in kg;
- a duct uses volume-displacement coordinate \(Q\) in m³ and inertia in kg/m⁴, so its existing inertance and coupling are dimensionally correct;
- aperture gains are scaled to the declared coordinate exactly once and never relabelled as kg.

Both then use the same damping relation, which is what makes the radiation resistance and the radiated pressure two uses of one number rather than two models.

The legacy area-efficiency normalization is gone for every shape. It divided every gain by the square root of the summed radiated share, so a body's loudness depended on how many of its modes were excited. Radiation now only adds to the modal loss factor, so the radiated share is bounded per mode by construction and no global normalization is needed.

A family whose surface is not a panel still names its face: a block's bending mode is a cosine on the face it moves, its axial mode is a pair of end faces both moving outward along the stated physical x/y/z axis, with the transverse dimensions permuted to match (the pair's retarded phase is the free-free stretch), its torsion is the bilinear warp on the end face normal to the twist axis, and its continuum branch uses a representative cosine. A sphere carries the axisymmetric spherical harmonic of its order. A porous pad radiates its compression as a piston over the loaded footprint, not the whole pad.

### Rigid solid vector traction

An opt-in vector-traction block carries six rigid coordinates. The existing heave and two tilts keep their piston and tilt apertures; the two added in-plane translations use opposed piston-pair faces, and rigid yaw uses the torsion face. Each aperture is scaled by that coordinate's generalized inertia and contributes to the same complex gain, radiation resistance and modal damping as any other resolved solid coordinate. The [assembly graph](assembly_graph.md#rigid-solids-can-carry-vector-traction) owns when these coordinates exist.

This mapping gives side-impact rigid motion a nonzero physical radiation path through the ordinary radiation operator. It replaces a silent-aperture/zero-resistance placeholder, not a pressure gain or an efficiency target: if the coordinate is driven, its physical surface determines both listener pressure and radiated power. The default three-coordinate rigid solid and the reduced bulk-solid basis are unchanged.

## One free-field scale for volume and contact sources

The pad, porous layer, elastomer skin and pore breath are volume sources rather than modal faces, so they state their own moving area and force transfer. They use the same free-field \(4\pi\) radiation operator as the aperture. Their explicit one-metre coefficients are legacy reference/source-domain quantities; listener pressure uses source strength and the true source-to-microphone distance and delay directly. The bending-front pressure keeps its first-lobe geometric integral, which is a reduced description of the same outgoing wave rather than an independent level calibration.

The solid angle is physical, not a per-path factor. \(4\pi\) is the full-space Green's function, the correct one for a free-standing surface; \(2\pi\) is the half-space form for a piston mounted in an infinite rigid baffle, which is exactly the `blocked` environment: the image doubles the front pressure. A free-field face therefore uses \(4\pi\), and its \(R_{\mathrm{rad}}\) is the far-field power derived from the same directional gain. The one-metre sphere is only a convenient reference surface for source-domain accounting.

The audit now tracks only removed second assumptions; the remaining free numbers are measured inputs or the one conversion. The direct, pore, skin and slide pressure fields are physical source amplitudes under the one scale, not fitted pressure gains.

## Phase-free statistical sources

A pore jet, a fluid shear or bubble stream, a granular bed and a fracture cascade are not resolved surfaces. The engine does not solve the Navier-Stokes equations at the vortex scale, nor the contact equations at every grain or micro-crack, so refining one of these into individually sampled events would add detail without a defensible physical basis. They are modelled as phase-free statistical sources, exactly like a porous layer: their strength is a source-domain amplitude referenced to one metre for legacy accounting, and independent events add in power. Listener projection requires a declared physical anchor; the reference receiver is not that anchor. From the anchor and true microphone pose, listener pressure follows the same direct propagation geometry, while the power-versus-coherence scheduler remains unchanged.

The fluid voice keeps its SDT bubble/flow spectral model and its `SHEAR_SOURCE_AMP`/`BUBBLE_SOURCE_AMP` source strengths. These are source amplitudes of that statistical model, not microphone gains and not a second radiation operator. The registry in `physics/assumption_audit.py` names the class and the reason for each member, so a later change can see what is statistical and why.

## Curved shells

An open cylinder and a spherical cap reuse the aperture integral on their own surface. A wall's ring family is \(\cos(n\theta)\) on the lateral surface and its longitudinal family adds the first axial half-wave; a cap carries the same two families over its curved area plus a breathing mode whose normal displacement is uniform. Cap pickup ports evaluate the same `cap_lobe` field as the aperture, and the ring, axial and breathing inertias come from that field's spherical-area mean square.

The one-metre reference receiver sits at a fixed direction in the element frame, which is the element's reference directivity choice: a wall is heard broadside at mid-height, and a cap off its axis. A true microphone instead supplies its own world pose to the same resolved aperture. The reference offset is not cosmetic. Every \(\cos(n\theta)\) lobe integrates to exactly zero when a receiver lies on an axisymmetric body's axis, at any frequency, so an axial reference receiver would report that a bowl hardly radiates. Off the axis the same integral returns the mode's true multipole strength: very small in the compact limit, growing with \(k\) until the lobes radiate in their own right.

## Frame surfaces

A `frame3d` aperture integrates the four lateral faces of each rectangular rail. The rigid cage projects its six rigid-body fields; the elastic cage projects the same axial, Hermite bending and twist fields used by its member matrices. The resulting complex coordinate gains are mass-normalized with the frame and summed by the assembler.

In a framed box, rail and panel gains are added as phasors for each assembled mode before either listener pressure, the one-metre reference pressure or the radiation resistance is formed. The rail surface can therefore cancel or reinforce the panels, and the cavity contributes no separate source. The older planar `frame` element still has no aperture; this coherent rail radiation belongs to the opt-in `frame3d` path.

## The open mouth

An open pipe's quarter-wave mode radiates from its mouth. The mode puts the mouth at its velocity maximum, so the mouth moves as a piston whose phase is the mode's own phase: a strike leaves the mode ringing with a definite phase, and the radiated pressure inherits it. That is why the mouth needs no separate travelling-wave model — the standing wave is the mode, and the aperture only has to say that the mouth is the radiating surface.

A sealed cavity has no radiating surface at all: its walls belong to the panels and shell that enclose it, and those already carry their own apertures. Its gain is therefore exactly zero by construction, not an approximation.

A neck is two mouths. When both open into the field, the plug takes `(-1, 1)`: equal and opposite volume velocities, so the mouths cancel into a dipole that radiates roughly \(kL\) weaker than a single mouth and leads it by a quarter cycle. When one side faces a cavity that the graph already models, the plug takes `(0, 1)` and radiates as a monopole from its open mouth only. The two mouths are separate faces of one aperture, so the delay between them is the retarded phase, not a hand-set sign.

## Assembly and damping

`graph/assemble.py` evaluates each participating coordinate's aperture at the assembled mode frequency and sums

\[
g_m=\sum_i \phi_{im}g_i(\omega_m).
\]

A single panel therefore keeps one gain per mode; a multi-panel or framed assembly can cancel or reinforce across its panels and rails. The radiation damping is derived from the same value,

\[
R_{\mathrm{rad},m}=4\pi\,\overline{\lvert g_m\rvert^2}/Z_0,
\qquad
\eta_m=\eta_{\mathrm{struct},m}
+\frac{R_{\mathrm{rad},m}}{2\pi f_m m_m},
\]

where the bar is the far-field solid-angle mean over the directions the assembly radiates into. Each direction sums all live component gains coherently before squaring; a live one-sided aperture is retargeted over the full sphere just like a two-sided face. Only a fixed aperture that cannot be retargeted keeps the documented receiving-value fallback for source-domain damping; this fallback does not supply a one-metre waveform for conversion into listener audio. Mixed `blocked`/`free` assemblies have no single rigorous common acoustic domain; the reduced policy uses the first spectral component's declared direction set in component order, and a test pins that choice. The radiated share can never exceed the modal damping budget.

A graph boundary constraint coordinate radiates through the same plate aperture as the bending coordinates. Its source is the complete static-condensed displacement field, not the one-dimensional boundary line: the interface lift carries the edge motion and the static correction carries the interior settlement it induces. The port evaluator and the aperture therefore read the same field. Only the mass matrix adds the modal inertia cross-term to that correction.

## Adding radiated pressures

Every pressure that belongs to one source is added as a complex number. A magnitude sum is only correct where the sources are independent or where the summed quantity is a power; the table lists every such site.

| Sum | Rule | Where |
|---|---|---|
| Two drives on one surface | phasors | the bench shared by two seated bodies, `impact/stages.py` |
| A body and its mount | phasors | the pluck's own panel and its bench path, `render/joint` |
| Independent pore jets | power | `VolumeRadiator.puff_pa_per_n`, `math.hypot` |
| Independent sliding mechanisms | power | `p_tang` and `p_norm`, which merge the edge and rolling paths |
| An interface-coupling calibration | power | the slide plan's structural share |

The sliding texture and the pore jet are random processes: a roughness patch and a pore exhaust have no phase to carry, so their source-domain contributions are calibrated as powers at the same one-metre reference. Listener projection starts from each source's physical anchor, not that reference receiver. This independence belongs to the source scheduler for pore, fluid, granular and fracture processes: independent random-event processes may use independent phase expectations and add expected powers. Tracks driven by one shared event retain its common phase and add coherently. Per-sample RSS or `tanh` of a direct waveform sum is not the independence rule. Every other sum in the plan compilers is complex.

A sealed cavity contributes inertia and stiffness to the panels that radiate its motion. The [contact calculation](physics.md#surface-compliance) accounts for their motion when generating an isolated strike. The reported incident work is diagnostic. It never scales the pulse or pressure. A single listener's directional pressure cannot establish the total energy radiated over a sphere.

### The slide share uses the receiving body's own aperture

Here “receiver” means the mechanical body receiving contact motion, not a microphone. The guided slide's structural share still comes from the contact mobility partition, not from a radiation model. The edge and rolling pressure, however, now uses that body's own aperture efficiency: each mode contributes \(R_{\mathrm{rad}}/(R_{\mathrm{rad}}+R_{\mathrm{struct}})\) from its complex gain and its structural loss, band-weighted around the contact corner. The old area-efficiency estimate (`panel_radiation`) is gone; the slide events, joint mount, joint mechanism, granular bed, patch and captive paths all read the same aperture efficiency.

This does not replace the structural share with a damping ratio. The share answers how much interface work reaches the face at all; the efficiency answers how much of that face's stored energy leaves as sound. The two are different quantities, and the plan keeps both.

### The doubled bench

A body that rests on a bench carries the bench's modes in its own bank, so two seated bodies both carry the same surface. When one impact excites both, those two drives are one source and must be summed as phasors:

\[
p_{\mathrm{bench},m}=p_a\frac{g_a}{m_a}+p_b\frac{g_b}{m_b}.
\]

The two-bank plan did that sum numerically: it left it on the first bank and cleared the second. The group plan does not need the sum, and no longer performs it. A bench is a member of the one contact group its contacts connect, so its modes are compiled once and its surface is driven once by them. The formula stays as what the two banks used to add, and as the reason the fold was exact only while both banks described the bench with one phase — two different bodies on one bench do not, which is why the group replaced the sum instead of generalizing it.

### The pluck's mount

A plucked cantilever radiates from its own bending modes and, through the root force, from the bench it is clamped to. Both paths are driven by the same modal velocity, so they are one source: `render/joint` sums the bank's gain and the mount's pressure as complex numbers and reads the sum on the sine and cosine channels.

The mount's level is now the bench or base bank's own aperture efficiency, and its pressure uses the one free-field \(4\pi\) scale; the phase is the same face's retarded aperture phase, which is what makes the two paths addable. When the observation gives the specimen's dimensions, its base is a second such face and adds the same way.

## Coverage

| Radiator | Compiler | Aperture |
|---|---|---|
| `plate` (rectangular) | graph | `PlateAperture` |
| `plate` (circular) | graph | `CircularPlateAperture` for scalar radial bending, redirectable polar `SurfaceAperture` for vector-traction bending including free-edge harmonics, heave and tilts. In-plane motion has zero normal velocity on the disk. |
| `frame3d` (rigid or elastic cage) | graph | `SurfaceAperture` over the twelve rails' lateral faces |
| `wall` | graph | shared Ritz-wall aperture with the same free-field scale |
| `beam` | graph | `PlateAperture` |
| `rod` | graph | `PlateAperture` |
| `thick_plate` | graph | `PlateAperture` |
| `solid` block | graph | reduced bulk face; rigid option adds piston/tilt and opt-in vector-traction piston-pair/torsion apertures |
| `solid` sphere | graph | `CircularPlateAperture` piston (reduced face) |
| `shell` (open cylinder) | graph | `SurfaceAperture` on the wall |
| `cap` (spherical bowl) | graph | `SurfaceAperture` on the cap |
| `air_column` (open pipe) | graph | `CircularPlateAperture` piston at the mouth |
| `duct` (neck or soundhole) | graph | `SurfaceAperture` at its two mouths |
| body family: panel, box, shell, bowl, mouth, block, sphere, pad, rod, tread, frame | shape | the face's aperture |
| bench modes carried in a body bank (`table`, `table_heave`, `table_rock`) | shape | `PlateAperture` off its normal, and a two-sided piston or tilt for the frame |
| `porous`, `layer` | graph | fallback (graph path) |
| `air_volume` (sealed cavity) | graph | no radiating surface; gain is exactly zero |

`tests/sensors/pbr_engine/test_radiation_coverage.py` pins the graph element table: a new element either gets an aperture or is added to the documented fallback list. The body-family rows are pinned by `test_body_gains.py`, which compares a compiled bank with an independent Rayleigh quadrature. `test_radiation_surfaces.py` does the same for a cylinder wall and a cap, and pins the on-axis ring null that sets the cap's receiver direction. `test_air_radiation.py` pins the open mouth as a piston at the pipe's own quarter-wave frequency. `test_two_sided_radiation.py` pins the second side: both planes against a dense quadrature, the blocked image, the linear-in-thickness cancellation, the solid-angle weights and the far-field power.

`panel`, `block`, `cosine_tread`, `piston` and `tilt` are the face kinds that can carry a second side: a sheet with a known thickness and something behind it, or one rigid face of a panel that has the same air on both sides. Every other kind either integrates its whole closed boundary (a wall, a cap, a sphere), already states both of its faces (a piston pair, a disk pair) or has no known back. Asking a kind without a second side for one raises instead of silently dropping it. A rigid face that rocks needs a listener off its normal for the same reason a wall does: a tilt integrates to exactly zero on the normal at every frequency.

The legacy compiler's mode labels resolve through `physics/body/families.py`; every label now names a face, and [the one acoustic assumption](radiation_exact.md) records the contract and the statistical-source registry.

## Boundaries and failure modes

- **Unstated environment.** A face with no stated back is the one-sided free field, which is the earlier four-pi value. The tabletop is the one face whose role fixes it, and it states `free` with open air on both sides. A body's own contact face stays unstated, and the one-sided value is then a cap on what the model can say: the truth is a fraction between an image and open air, which the observation does not carry.
- **Reduced block and sphere faces.** A block's continuum branch uses a representative cosine on one face and the reduced pure bulk-torsion case is silent; the sphere uses its axisymmetric harmonic. These are reduced surfaces of the same integral, not a statistical magnitude, and a future basis refinement changes the shape, not the radiation rule. This bulk-basis limitation does not apply to the separate rigid yaw coordinate of an opt-in vector-traction block, which has the torsion aperture described above.
- **Near-field reference or listener.** The one-metre reference is the near field of a compact face below a few tens of hertz, and a nearby true microphone can also be in that near field. Neither receiving pressure is the radiated power; damping is therefore read from the far-field mean.
- **Quadrature resolution.** The solid-angle mean uses four Gauss nodes in \(\cos\theta\) and eight azimuthal samples, exact for a monopole and a dipole. A large face whose far field is a narrow beam is a first-order estimate, and raising the resolution changes the damping, not the receiving pressure.
- **Compact assembly.** The reference apertures share the local one-metre convention. Each face states its own position and normal, so a framed box measures retarded phase from each panel and rail surface in the box frame. Listener evaluation uses those same resolved faces at true microphone world poses; it does not reposition a reference microphone or derive a listener waveform from the one-metre render.
- **Even modes.** A symmetric panel's antisymmetric mode has zero net volume velocity, so its aperture integral is exactly zero at every frequency on the panel axis. That is the intended physical result, not a missing mode: the mode radiates as a multipole that does not reach an on-axis receiver.
- **Degenerate modes.** A repeated eigenvalue leaves the mode basis inside the subspace non-unique, so the per-mode complex gain can rotate within it. The total radiated power is the stable quantity; a symmetric assembly must not assume a unique per-mode phase.
- **Signed gains.** The native kernel accepts a negative real or imaginary gain. The old non-negative validation was a velocity-only convention, not a physical constraint.
- **A face without a bank.** The pluck's mount and base are non-resonant faces with no modal bank, so their level comes from the interface-coupling estimate and the aperture supplies only the phase. A synthetic click built directly in a render kernel (`_seated_face`) has neither a bank nor an aperture and stays an energy-consistent monopole.

## Coupled exterior load

The fixed exterior solver supplies one acoustic reaction and one coherent receiver field for prescribed structural and opening velocities.

```mermaid
flowchart LR
  G[Fixed radiating patches and rigid obstacles] --> B[Exterior boundary integral]
  W[Rigid side wall] --> B
  B --> Z[Complex force impedance]
  B --> H[Receiver pressure transfer]
  P[Analytic baffled disk] --> Z
  P --> H
  Z --> F[Passive oscillator fit]
  F --> A[Acoustic state]
  M[Mechanical and cavity driver] -->|Outward speeds| A
  A -->|Mean opposing pressure| M
  A --> S[Stored energy and exported work]
  M -->|Coherent velocity spectrum| H
```

Each port spans a uniform normal-speed region. An opening closes the acoustic mesh with a moving air patch. Subdivide it to resolve a nonuniform profile. The driver reverses the cavity inward speed, balances pressures and owns the shared velocity. It must remove any pre-existing radiation damping and exterior end correction for these ports. The field is an observation of the same work. Never charge receiver pressure or a separate opening loss to the ledger.

Use the [Rayleigh integral and disk solution](https://www.comsol.com/model/baffled-piston-radiation-10137) for an infinite rigid baffle. A perpendicular rigid wall contributes an in-phase image to both load and receiver field. The [exterior Helmholtz integral](https://www.boundary-element-method.com/helmholtz/manual/chap5/chap5intro.htm) handles stationary closed shells, including scattering by rigid faces. The constant-element approximation requires outward, watertight convex components with resolved gaps. Refine the mesh and frequency sampling until the desired observable converges. Reject poor conditioning, unresolved wavelengths, excessive reciprocity error and nonpassive samples. Air is homogeneous and lossless. Moving meshes, porous boundaries and interior resonances of the integral equation are outside this model.

Peak phasors use positive time phase. Half the real velocity-conjugate force product gives total average outgoing power, including interference. The runtime approximates that force law with damped oscillators with positive semidefinite coupling. Midpoint integration pairs interval speed with mean pressure, separating reversible near-field storage from irreversible export. Fit error constrains the matrix norms of impedance and resistance at the supplied samples. Near a cancellation null the relative error in a particular velocity pattern can be much larger. Use the full boundary solution to verify quiet patterns before relying on the fitted power. Check intermediate frequencies and temporal resolution before driving broadband motion. The frequency-domain field retains propagation phase independently of the load fit.

## Immersed structural sheets

```mermaid
flowchart LR
    S[Structural midpoint] -->|Normal trace plus imposed speed| J[Sheet impulse]
    A[Half step in shared air] -->|Interpolated normal speed| J
    J -->|Opposing transpose| S
    J -->|Mass weighted transpose| B[Second air half step]
    J --> W[Motion work and slip loss]
```

The immersed sheet approximation represents the pressure jump across a moving thin surface. Normal speed is interpolated from the acoustic grid at world surface gauges. The transpose spreads the reciprocal impulse into that same grid. A finite positive interface impedance penalizes slip. Mesh refinement increases impedance and checks the residual slip work, field and mechanical response. The sheet work equals the change of air kinetic energy during exchange plus slip loss. The structural solver uses dry stiffness and damping, with no second radiation loss. Propagation, dissipation and radiation use the shared grid once per step.

### A04 prescribed replay experiment

Neither solver demonstrated pressure convergence. The first A04 interval (seed 42) failed contact verification with a linear impulse discrepancy of $1.867\times10^{-7}$ N s. The experiment replayed its 129 prescribed normal speeds for 100 steps at 96 kHz with slip impedance fixed at $8\rho c$. The experimental boundary element method (BEM) used fixed synthetic thin screens and BDF2 convolution quadrature. This tests neither closed bodies nor a moving scrape with feedback.

Each entry gives the norm of the difference divided by the finer result's norm over matching times. Fields cover nine probes. Reactions sum impulses by face over each original step.

| Refinement | Pressure | Particle velocity | Reaction |
|---|---:|---:|---:|
| Grid, 100 to 50 mm | 106% | 79.79% | 168.87% |
| Grid, 50 to 25 mm | 91.01% | 90.63% | 108.55% |
| BEM, 86 to 207 pressure jump unknowns | 26.06% | 28.19% | 12.43% |
| BEM, 207 to 387 unknowns | 10.25% | 15.66% | 4.74% |
| BEM, 387 unknowns, halved step with held speeds | 72.897% | 66.47% | 0.866% |

At 100 steps the 25 mm grid received 341.830 pJ of work, with 174.377 pJ of slip loss, 60.502 pJ of numerical dissipation, 0.128 pJ exported and 106.824 pJ stored. Extending the 207-unknown BEM run to 384 steps with zero drive after step 100 gave 198.0312 pJ of work and 195.6762 pJ of slip loss. Independent retarded dipole integration over 512 directions estimated 1.3232 pJ radiated. The remaining 1.0318 pJ is unresolved.

For 100 steps the warm RTX 5070 grid replay at 25 mm took 0.995 s plus 0.047 s for probes. The 387-unknown CPU BEM needed 32.435 s for setup and 0.468 s to cache the response. Its median causal replay took 25.91 ms including probes but excluding the energy ledger. These timings omit contact, which consumed about 95% of five separately profiled coupled steps.

### A04 follow-up trials

These experiments isolate four costs or errors in the same failed interval. Only the contact trial advances coupled mechanics and grid air. The other three prescribe the recorded speeds. All timings are local wall times.

```mermaid
flowchart LR
    C[Contact trial] <--> G[Solid and grid air]
    G -->|Recorded normal speeds| B[Fixed screen replay]
    B -->|Original jumps| R[Retarded receiver trial]
    B -->|Replace load and observer| P[Passive shell trial]
    P --> E[Independent angular energy integral]
    B -->|Reassemble original load at frozen poses| K[Cache trial]
```

#### Reconstructing the comparison

Capture one A04 scrape frame with seed 42. Open the first candidate's first motion interval at refinement level 2 on CUDA. Bisect each 48 kHz interval. Record imposed sheet speed plus the normal trace of the mean of the two solid velocities, using the midpoint pose and opening displacement for each step. Repeat each speed on finer substeps. Use $\rho=1.204$ kg/m³ and $c=343$ m/s. The nine probe positions in millimetres are (495, −69, 55), (495, −69, −45), (495, −69, 155), (595, −69, 105), (495, 158, 55), (505, −249, 55), (505, −249, −45), (375, −249, 115) and (495, −69, 305).

Freeze nine faces at the first sampled positions and normals, using the face axes at 5 ms. At levels $l=0,1,2$ use $m=l+2$. Divide each rectangular span $L$ into $\max(m,\lceil L(1+0.7l)/(22\,\mathrm{mm})\rceil)$ cells. Use a centre and $m$ evenly spaced rings on the disc, $m+1$ on the target, with $6i$ points on ring $i$. For the source, project the disc mesh into its plane and add $m+1$ rings from 38 mm to the source radius with counts increasing from $6m$ to $12m$ in steps of six. Delaunay triangulate each face. Use continuous linear jumps with zero rim values and discard triangles with only rim vertices.

Map gauge speeds to free vertices by locally fitting a plane with weights $(1+(r/w)^2)^{-2}$ for distance $r$ and gauge width $w$. Call this map $B$ and the diagonal lumped areas $A$. For $k=s/c$ solve $(W(k)+kA/8)j=\rho sABv$ for jump $j$. Return impulse $\Delta t B^TAj$, take its dot product with speed for work and charge $\Delta t\,j^TAj/(8\rho c)$ for slip. Use a length $2N$ Fourier contour of radius $10^{-7/(2N)}$ for $N$ steps with BDF2 symbol $s=(3-4z+z^2)/(2\Delta t)$ unless specified.

The original $W$ pairs surface curls and adds $k^2$ times the paired normal basis functions through $e^{-kr}/(4\pi r)$. Quarter each triangle at edge midpoints and sample child centroids. Within 1.6 square roots of the source child area, integrate the radial kernel analytically from the projected target to each edge and use eight Gauss points along each edge. Average both integration orders. Original probes use the dipole kernel and its negative gradient divided by $\rho s$ at three permutations of barycentric coordinates $(2/3,1/6,1/6)$. Endpoint estimates extrapolate the current and previous midpoint fields with weights 1.5 and −0.5.

#### 1. Retarded receivers

**Core Idea.** Separate propagation error from load error by keeping the solved jumps and integrating each delayed arrival over the receiver interval.

Hold each jump constant from its left edge with zero prehistory. For distance $r$, direction $h$ from source to probe and source normal $n$, integrate $(n\cdot h)(j+(r/c)\dot j)/(4\pi r^2)$ at time $t-r/c$. Obtain particle velocity from the negative pressure gradient integrated in time and divided by density. Cache sparse delay bins with fractional offsets, using jump primitives to difference interval boundaries exactly in time. Use 24 by 24 Gauss points per triangle under the square-to-triangle map $(a,(1-a)b,(1-a)(1-b))$.

Average all substeps into the same 100 original intervals before taking norms. The CQ comparison uses midpoint samples. The endpoint results above answer a different question.

| Comparison | Pressure | Particle velocity |
|---|---:|---:|
| 387 unknowns, 96 to 192 kHz, original CQ | 68.223% | 61.763% |
| Same pair, retarded | 8.989% | 10.638% |
| 207 unknowns, 96 to 192 kHz, retarded | 8.700% | 10.907% |
| 207 unknowns, 192 to 384 kHz, retarded | 6.322% | 6.928% |
| 207 to 387 unknowns at 96 kHz, retarded | 8.923% | 12.156% |

At 387 unknowns, increasing the triangle rule from 16 to 24 points per axis changed both fields by less than 1% at either rate. Repeating identical jumps at double rate with a 12 by 12 rule reproduced combined interval averages within $2.2\times10^{-14}$ relative error. Solving again changed the averaged jumps by 1.14% relative to the coarse history. Work and slip stayed unchanged by observation at 220.850 and 125.305 pJ for 96 kHz, 220.851 and 125.510 pJ for 192 kHz. CPU setup at 96 kHz took 7.495 s and the median of seven batch observations took 19.28 ms. Keep the interval integral as a diagnostic. Both spatial and temporal sensitivity remain.

#### 2. Passive shell load

**Core Idea.** Give each quadrature dipole a finite spherical shell so that emission and reception use the same spatial average. This makes the radiation term a sum of squared amplitudes.

Use the four child centroids with area-weighted linear basis values. Retain a positive static matrix $S$ by extrapolating the original slip-free matrix as $(4W(h)-W(2h))/3$ at $h=10^{-3}$ m⁻¹ with 12 edge points and reach 2. For separated components without overlapping shells use the point dipole static interaction across components. Check the resulting matrix by Cholesky factorization. Add the normal-projected Hessian of the twice shell-averaged Green function minus its static limit, including overlapping pairs. The relative offset of two uniform radius-$a$ shell samples has isotropic direction and length density $r/(2a^2)$ on $[0,2a]$. The diagonal dynamic term is $k(1-e^{-2ak})/(24\pi a^2)$ before area weighting. Outside each shell multiply the centroid probe transfer by $\sinh(ka)/(ka)$.

For spatial wave vector $\xi$, subtracting the static Hessian and dividing by $k$ leaves the longitudinal projector $\xi\xi^T/|\xi|^2$ times $\mathrm{sinc}^2(a|\xi|)\,k/(|\xi|^2+k^2)$ with $\mathrm{sinc}(x)=\sin(x)/x$. The scalar rational factor is the mean of $1/(k\pm i|\xi|)$, each with positive real part for $\Re k>0$. Identical projection on both sides preserves positivity, and $S/k$ adds passive storage. At 207 unknowns the area-normalized real part of the original slip-free $W/k$ had 2, 14, 1 and 0 negative eigenvalues at BDF2 frequencies of 4, 8, 12 and 16 kHz. The 2 mm shells had zero in each check.

For an independent energy check use trapezoidal CQ at 207 unknowns and 2 mm radius. Drive for the original interval then prescribe zero speed through 4 ms. Subtract slip and static storage $q^TSq/(2\rho)$ with $q=\Delta t\sum j$ from work. Transform the zero-extended jumps at midpoint angles $\theta$ on $(0,\pi)$ and use the trapezoidal frequency warp $\kappa=2\tan(\theta/2)/(c\Delta t)$. For each Fibonacci sphere direction $d$, sum the transformed area-weighted jumps times $(n\cdot d)e^{i\kappa x\cdot d}\sin(a\kappa)/(4\pi a)$ over centroid positions $x$. Multiply the mean squared magnitude over angles and directions by $4\pi\Delta t/(\rho c)$.

| Steps | Work (pJ) | Slip (pJ) | Static (pJ) | Dynamic remainder (pJ) | Angular integral (pJ) |
|---|---:|---:|---:|---:|---:|
| 384 | 197.994389 | 196.561480 | 0.002389 | 1.430520 | 1.430433 |
| 768 | 197.988042 | 196.562545 | 0.002394 | 1.423103 | 1.425042 |

At 512 directions and 2,048 angles the differences were −0.0061% and +0.136%. Smaller 128 by 512 and 256 by 1,024 rules gave 1.426094 and 1.442208 pJ for 384 steps. Agreement is nonmonotonic. This estimates eventual radiation from the truncated jump history on warped time. It cannot measure how much had escaped by 4 ms or settle the earlier BDF2 balance.

| BDF2 comparison over the driven interval | Endpoint pressure | Endpoint velocity | Face impulses | All gauge impulses |
|---|---:|---:|---:|---:|
| 2 mm, 207 to 387 unknowns | 8.50% | 9.53% | 4.80% | 11.96% |
| 2 mm, 207 unknowns, 96 to 192 kHz | 71.25% | 63.48% | 0.66% | 0.78% |
| 2 mm versus original at 207 unknowns | 13.71% | 15.42% | 4.23% | 4.30% |
| 0.04 mm versus original at 207 unknowns | 53.78% | 47.47% | 48.16% | 49.64% |

For the 2 mm BDF2 runs at 207 and 387 unknowns, three CPU workers took 9.032 and 29.615 s for setup. Response compilation added 0.215 and 0.598 s. Median causal replay over 15 runs took 31.42 and 50.84 ms. Keep the passivity construction for further tests. Shrinking the radius at fixed quadrature changes the self interaction substantially. Joint radius, spatial and time refinement is still needed.

#### 3. Coupled contact cost

**Core Idea.** Batch contact points that stay compressed and stick throughout a panel, while retaining the original mesh decisions and energy checks.

Cache local geometry, motion projections and reference offsets for unchanged sample locations. Form affine stress increments from endpoint motion and projected solid displacement, carrying previous shear stress. Require consistent opening normal stress, positive compression and strict friction bounds along both axes at both ends. Fall back to the original contact step on an event or missing sample. Evaluate force, moment, generalized load and power at two Gauss times in double precision, either serially or with one CUDA thread per point in one block per batch. Return the samples to the original host refinement and storage checks.

| Implementation | Contact within 100 steps | Coupled steps excluding setup and probe reads |
|---|---:|---:|
| Original | 81.857 s | 84.857 s |
| Native serial CPU contact | 3.266 s | 5.745 s |
| RTX 5070 contact | 4.905 s | 7.958 s |

All runs used CUDA grid air. Across 300 contact evaluations the native paths made 900 calls with no fallback. The calls alone took 0.080 s on CPU and 0.521 s on CUDA including 648 MB of transfers. The two native runs produced identical saved arrays. Against the original, maximum absolute differences were $2.26\times10^{-16}$ Pa in pressure or less and below $2.44\times10^{-19}$ N s in linear contact impulse.

The contact totals in pJ were +78.641 modal work, −74,086.705 imposed work, zero heat and +74,008.064 stored energy change. The absolute balance residual stayed below $1.24\times10^{-18}$ J. Imposed motion supplied 341.8794 pJ. Multiplying the same impulses by the normal trace of solid velocity adds −0.0496 pJ, giving the 341.830 pJ of total sheet work reported above. Slip consumed 174.377 pJ, air loss 60.502 pJ and export 0.128 pJ. All three runs still failed the same $1.867\times10^{-7}$ N s impulse check. Prefer the serial batch for this sticking case. No sliding, separation or fallback performance was demonstrated.

#### 4. Reusing fixed geometry

**Core Idea.** Rigid motion preserves within-face distances and relative normals in a frozen solve. Rebuild interactions between faces whose relative pose changes and update receiver transfers separately.

Fit a proper rigid transform per screen from first to last sampled gauges by centred least squares. Move the opening mesh and normals without remeshing. At 207 unknowns and 101 complex BDF2 samples cache nine diagonal blocks including slip. Assemble the 36 unordered cross pairs with near corrections in both directions and fill the opposite blocks by transpose. Recombine, factor the full system and compile impulse and probe responses by solving for each gauge input and inverse transforming. Compare against full assembly at the same frozen endpoint.

| Operation | CPU time |
|---|---:|
| Full boundary assembly | 8.692 s |
| Self blocks, 22,544,816 bytes | 2.580 s |
| All cross pairs | 5.321 s |
| Recombine, probe transfer, LU, batch solve | 0.033, 0.106, 0.091, 0.013 s |
| Response compilation, causal replay | 0.211, 0.0254 s |

Relative differences from full assembly were $3.62\times10^{-13}$ for pressure, $3.66\times10^{-13}$ for particle velocity and $5.46\times10^{-13}$ for gauge impulses. Both gave 197.203624425 pJ work and 112.273870119 pJ slip. Moving from opening to endpoint changed those three observables by 0.241%, 0.351% and 0.614% relative to opening. The largest measured disc displacement was only 1.646 µm.

With only the disc moved, eight cross pairs took 1.227 s versus 8.131 s for full assembly, plus 0.185 s for recombination through solve. Shifting probes 10 mm along positive x took 0.0614 s for transfer and 0.0105 s for solve versus 8.225 s for full setup. Pressure changed 35.4% while impulses and work stayed identical.

Concurrent self and cross assembly with two and three workers took 7.098 s versus 7.902 s sequentially with five workers per phase. A preliminary run reversed the result at 9.319 versus 9.137 s. Preparing a hypothetical disc return in the background took 1.376 s overall. Replay covered only 0.034 s, leaving 1.342 s waiting.

Reuse blocks for repeated frozen configurations and receiver changes. The source mesh follows the opening disc footprint. A moving solve would need to resolve the changing gap and evaluate interactions between emission and reception poses even on the same body. These timings establish neither moving-history accuracy nor real-time scheduling.

#### 5. Fourier integration over panels

**Core Idea.** Integrate each linear triangle basis exactly against plane waves. Sum squared amplitudes with positive weights to preserve passivity without choosing a shell radius.

**Reject this quadrature for propagation.** Isolate the disc and target on the level 1 mesh. Apply a unit jump on all free disc vertices and sum the target response of $W/k$ over 120 BDF2 steps at 96 kHz. The minimum flight time is 28.54 steps. With 480 radial samples and seed 17, the early response can dominate even though the energy balance closes.

| Angular directions | Norm of first 16 samples divided by full norm | Peak index from zero |
|---|---:|---:|
| Original spatial kernel | $5.22\times10^{-8}$ | 59 |
| 4,096 | 60.76% | 0 |
| 8,192 | 25.60% | 0 |
| 32,768 | 2.326% | 58 |

Use the extrapolated static matrix $S$ from trial 2 across all components, before shell corrections. For unit direction $d$ and radial wavenumber $q$, integrate $(n\cdot d)e^{iqd\cdot x}$ against each basis. Form $G_q$ from the angular mean of the real and imaginary Gram matrices summed together, weighted by $q^2\,dq/(2\pi^2)$. Set $W=S+\sum_q G_q k^2/(q^2+k^2)$.

Use midpoint spacing 2 per metre up to 640 per metre, then 160 midpoint samples of $q=640/u$ on $0<u<1$ with Jacobian $640/u^2$. Split Fibonacci hemisphere samples equally between uniform directions and caps shared across distinct normals. For $b=(0.004\,\mathrm m\,q)^2$, map a uniform midpoint $z$ to $1-\cos\theta=z/(1+b(1-z))$. Weight by reciprocal mixture density and randomize azimuth per radius and cap with the seed incremented by each eight-radius batch's starting index. The 4 mm scale controls sampling only.

| BDF2 comparison from 207 unknowns, 4,096 directions, seed 7 | Endpoint pressure | Endpoint velocity | Face impulses | Gauge impulses |
|---|---:|---:|---:|---:|
| 8,192 directions, seed 17 | 0.406% | 0.321% | 0.117% | 0.198% |
| 640 tail samples | 0.446% | 0.318% | 0.061% | 0.186% |
| 387 unknowns | 8.758% | 10.523% | 4.713% | 11.921% |
| 96 to 192 kHz | 72.145% | 64.707% | 0.740% | 0.971% |

For the last two rows, trial 1's receiver averages with a 16 by 16 rule differed by 8.753% and 6.306% in pressure, 9.666% and 6.843% in velocity. Agreement on the driven record can hide errors between isolated screens.

| Unknowns and directions | CPU static | RTX 5070 Grams including transfer | CPU contour, probes and LU | Compile | Median of 15 replays |
|---|---:|---:|---:|---:|---:|
| 207 and 4,096 | 0.379 s | 4.327 s | 0.563 s | 0.206 s | 22.52 ms |
| 207 and 8,192 | 0.363 s | 8.202 s | 0.565 s | 0.208 s | 23.63 ms |
| 387 and 4,096 | 1.156 s | 15.567 s | 2.261 s | 0.522 s | 38.87 ms |

For 207 unknowns and 8,192 directions, switch to trapezoidal convolution quadrature at 96 kHz and append 284 silent steps. Of 197.966766 pJ input, slip consumed 196.168883 pJ, static storage held 0.002381 pJ and 1.795502 pJ remained. From zero, update each mode by $X'=((1+i c q\Delta t/2)X+\Delta t\,j)/(1-i c q\Delta t/2)$. Its summed energy $\sum_q X^*G_q X/(2\rho)$ matched the remainder to $2.04\times10^{-9}$ relative error. These modes can return energy. An independent far-field integral with new directions and $q=2\tan(\theta/2)/(c\Delta t)$ at midpoint angles on $(0,\pi)$ gave 1.806859, 1.806183 and 1.806233 pJ at 256 by 512, 1,024 by 2,048 and 2,048 by 4,096 directions by angles. The last exceeds the remainder by 0.598%.

#### 6. Contact events and adaptive refinement

**Core Idea.** Split each affine contact trajectory at touch, release and each axis's friction limit. Batch two Gauss evaluations per compressed segment on the CPU. Retain host refinement and retry the chart with the original solver for missing history, inconsistent opening pressure or unresolved event spacing.

Use 15 panels of $2^{-16}$ s on a square of side $1/64$ m with 64 accepted cells per panel. Set both stiffnesses to $2^{20}$ Pa/m and friction to $(0.5,0.25)$. Assign one quarter of displacement to modes and the rest to imposed motion. In units of $2^{-16}$ m, use these successive positions.

```text
(0,0,1) (0,0,1) (0,0,-1) (1,1,-1) (2,2,-1) (1.75,1.875,-1)
(.75,.875,-1) (.75,.875,1) (2,2,1) (2,2,0) (4,3,-1) (4,3,0)
(4,3,-1) (5,3.5,-1) (5,3.5,1) (7,5,-1)
```

The path tests interior and endpoint touches, sliding on recontact, separate and simultaneous yield, reversal and sticking. Both solvers matched all 384 touches, 2,176 nodes including 1,408 sliding, times, weights, forces, impulses and final stresses. Integrated work differed by at most $3.31\times10^{-24}$ J. Modal and imposed work, heat and storage change were -53.085387, -159.256160, +173.225999 and +39.115548 nJ with zero residual. The batch took 27.792 ms including 6.866 ms for fallback on the first open panel. The original took 806.034 ms.

On the unchanged A04 interval, contact took 2.904 s of 4.849 s coupled time excluding setup and probes. The 900 native calls took 0.1385 s with no fallback. Trial 3's energy totals and failed impulse check persisted.

For a stress test, hold settled modal displacement fixed on A04 chart (69, 27). Add translations at successive 96 kHz boundaries in units of (1.734296, 1.734296, 0.222346) mm, using peak opening compression for the normal unit and its first-axis yield displacement for both tangential units.

```text
(0,0,0) (2,0,0) (3,2,0) (2,1,0) (-2,-2,0)
(-2,-2,2) (-2,-2,3) (-2,-2,-1) (0,1,-1)
```

Both runs matched exactly across 25,952 accepted cell intervals, 123,546 nodes including 82,210 sliding, and 3,392 touches. With zero modal work, imposed work was -21.15696 mJ, heat +15.72007 mJ and storage change +5.43688849 mJ. The largest absolute panel residual was 0.556 nJ against a 1 nJ per-panel tolerance. The signed sum was -1.001 nJ. Refinement requested uncached material coordinates, forcing seven of eight panels back to the original solver. The hybrid took 74.796 s versus 73.130 s originally. Efficient adaptive contact still needs batched history reconstruction at new coordinates.

#### 7. Geometry at emission and reception

**Core Idea.** Cache interactions between fixed screens by lag. Recompute every pair involving the moving disc, including its own earlier poses.

Fit trial 4's rigid transforms from the opening gauges to each of 100 samples. Use 86 level 0 unknowns, triangle centroids without subdivision and the original near correction. For all 5,050 causal pairs, evaluate the stationary BDF2 kernel with source geometry at emission and test geometry at reception. For $a= r/(c\Delta t)$ generate the exponential coefficients from $b_{-1}=0$, $b_0=e^{-1.5a}$ and $l b_l=a(2b_{l-1}-b_{l-2})$. Subtract past jump contributions before solving each current block. Use the emission pose for fixed probes with a 200-point contour of radius 0.93.

| Five CPU workers | Boundary assembly | Probe transfer | Merges | Median march over three runs | Sum |
|---|---:|---:|---:|---:|---:|
| All screens moving | 10.697 s | 4.201 s | 0.007 s | 29.94 ms | 14.935 s |
| Only disc moving, including cache construction | 2.899 s | 0.535 s | 0.299 s | 32.57 ms | 3.765 s |

These component sums exclude mesh and pose preparation. Expanded boundary and probe histories occupied 298.8 and 125.1 MB. Work and slip were 140.112792 and 82.290917 pJ for full assembly, 140.112773 and 82.290911 pJ with reuse. Minimum cumulative work less slip was 1.411 pJ in both.

| Relative history differences | Pressure | Velocity | Gauge impulses |
|---|---:|---:|---:|
| Disc only versus all moving | $1.15\times10^{-8}$ | $3.04\times10^{-8}$ | $1.44\times10^{-7}$ |
| Opening geometry versus all moving | 0.00757% | 0.02668% | 0.10969% |
| Frozen disc self interaction versus disc only | 0.00100% | 0.00088% | 0.00055% |
| Fixed level 0 versus fixed level 1 | 203.73% | 151.19% | 35.32% |

Four disc self blocks at reception and emission indices (88,87), (99,93), (62,49) and (99,70) agreed with independent 400-point contour extraction within $8.19\times10^{-12}$ relative error. Mesh sensitivity dwarfs the motion effect. This tests geometry reuse in a stationary operator. Moving-boundary transport, energy exchange and accuracy over larger excursions remain unverified.

#### 8. Whole-step propagation delays

**Core Idea.** Advance the boundary kernel by the guaranteed whole steps of flight and restore them as an exact discrete delay. This suppresses early arrivals but leaves the original passivity defect.

For each pair of fixed screens, divide the Euclidean gap between their axis-aligned bounding boxes by $h=c\Delta t$ and round down to $d$. Multiply the corresponding BDF2 block by $(z e^{s\Delta t})^d$. All near corrections had zero shift. Leave probe transfers unchanged.

In trial 5's isolated test, use $d=28$. The first 28 samples contributed 0.1494% of the full response norm before shifting and $3.85\times10^{-8}$ of it afterwards. Reducing the contour radius from $(10^{-7})^{1/240}$ to $(10^{-12})^{1/240}$ reduced the shifted ratio to $3.85\times10^{-13}$. Including sample 28 raised it to 0.0404%. The shift protects only whole steps.

Extend the mesh recipe through level 3. Each row uses 100 steps at 96 kHz, four CPU workers for setup except two at 627 unknowns, and median solve time over seven runs including endpoint probes. The final columns compare against the next finer mesh using trial 1's separate 24 by 24 receiver averages and summed face and gauge impulses.

| Unknowns | Setup (s) | Solve (ms) | Work / slip (pJ) | Pressure / velocity change | Face / gauge change |
|---:|---:|---:|---:|---:|---:|
| 86 | 1.83 | 3.20 | 140.765 / 81.552 | 16.19% / 19.81% | 12.43% / 30.09% |
| 207 | 8.62 | 13.34 | 198.031 / 112.811 | 8.94% / 12.16% | 4.75% / 11.97% |
| 387 | 27.58 | 34.00 | 220.850 / 125.307 | 8.49% / 8.76% | 2.28% / 6.24% |
| 627 | 120.15 | 84.72 | 232.014 / 131.414 | — | — |

At 627 unknowns the receiver averages cost another 8.26 s to prepare and 16.76 ms to apply. Reducing the receiver rule to 16 by 16 changed both fields by less than 0.45%. The first jump agreed with a direct zero-lag solve within $7.02\times10^{-9}$ across all meshes. The finest disc child area had a median square root of 1.58 mm against a minimum disc–source centroid gap of 0.0554 mm. Spatial convergence remains open.

At 207 unknowns doubling the rate changed endpoint pressure and velocity by 72.55% and 66.82%, interval averages by 8.71% and 10.91% and gauge impulses by 1.29%. At 96 kHz shifting changed aggregate gauge impulses by only 0.215% against unshifted BDF2, yet the target face changed by 15.89%.

Minimum cumulative work less slip stayed positive on all four driven records. For arbitrary inputs, test the Hermitian part of $A^{-1/2}(W/k)A^{-1/2}$ without slip on the unit circle. At 207 unknowns the negative eigenvalue counts at 4, 8, 12 and 16 kHz remained 2, 14, 1 and 0 after shifting. The respective minima were −0.003094, −0.030734, −0.000735 and +0.002123.

#### 9. Exact interval integration of the shell load

**Core Idea.** Hold each jump constant and average the reaction over the receiving interval. Integrating trial 2's passive kernel with the same temporal basis on both sides preserves its work pairing and resolves fractional flight times.

Expand the slip-free shell operator $Y=W/k$ into terms $C e^{-kr}/k^m$ for $m=0,\ldots,3$. At lag $\ell$ replace each by $C h^m\Delta^2[(\ell-r/h)_+^{m+1}]/(m+1)!$, where $\Delta^2$ is the centred second difference in lag and the positive part vanishes before arrival. Beyond the last shell arrival retain the constant tail $hS$. Starting from rest, solve

$$
(Y_0+A/8)j_i=\rho c ABv_i-\sum_{\ell=1}^i Y_\ell j_{i-\ell}.
$$

For trial 5's 56 isolated unknowns the closest contributing centroids were 30.410 steps apart. Two 2 mm radii brought first possible contact to 29.290 steps. The cross block vanished at lags 0–28 and its summed magnitude peaked at 58. Repeating each input twice at 192 kHz and averaging consecutive outputs reproduced the 96 kHz operator within $2.23\times10^{-16}$ relative error.

| Unknowns, 2 mm radius | Static + lag setup (s) | Median of five marches (ms) | Work (pJ) | Slip (pJ) | Static storage (pJ) | Remainder (pJ) |
|---:|---:|---:|---:|---:|---:|---:|
| 86 | 0.16 + 0.91 | 10.84 | 140.747 | 81.762 | 58.333 | 0.651 |
| 207 | 0.77 + 5.84 | 106.47 | 197.992 | 113.200 | 83.786 | 1.00488 |
| 387 | 2.42 + 20.38 | 466.32 | 220.779 | 125.805 | 93.784 | 1.18949 |

These marches omit probe fields. After 100 steps charge $q^TSq/(2\rho)$ for $q=\Delta t\sum_i j_i$. For an independent energy check along each Fibonacci direction $d$, shift each area-weighted centroid pulse by $(-x\cdot d\mp a)/c$ with weight $\pm(n\cdot d)/(8\pi a)$. Split fractional delays linearly between adjacent time bins. Integrate the squared sum over all arrivals and multiply the directional mean by $4\pi/(\rho c)$. At 207 unknowns this gave 0.999659 and 1.001525 pJ at 1,024 directions with 32 subdivisions per step and 2,048 with 64. The latter falls 0.334% below the remainder.

Separately subtract static storage from the lag sequence, half of $hS$ at zero and all of $hS$ thereafter. Apply trial 8's slip-free area normalization to a 512-point Fourier transform of the remaining finite sequence. At 207 and 387 unknowns the smallest nonzero-frequency eigenvalues were $7.03\times10^{-9}$ and $3.65\times10^{-9}$. The DC minima were $-7.19\times10^{-12}$ and $-5.09\times10^{-12}$ against theoretical zero. This sampled check complements trial 2's positivity argument.

Successive mesh refinements changed face and gauge impulses by 12.46% and 30.11%, then 4.81% and 11.98%. At 207 unknowns solving again at twice the rate changed them by 1.61% and 1.83%. Halving the radius changed them by 1.44% and 1.66%. Exact temporal integration still leaves the spatial load unresolved.

#### 10. Reconstructing adaptive contact history

**Core Idea.** When refinement introduces material coordinates, reconstruct only their missing histories. Start from known open contact or admissible settled preload and replay prior affine motions in order. Retry ambiguous points individually.

Repeat trial 6's eight-panel translation stress test with a fixed pair and fixed chart bounds. Process up to 512 missing coordinates at once. The 47 batches covered 18,880 missing instances and 102,784 prior evaluations including preload. There were 2,676 current and 7,111 historical point retries. Whole-panel fallback fell from seven panels to zero. In a fresh comparison the original took 100.930 s and the batch version 14.775 s (6.83 times faster), including 0.214 s in 250 native calls.

All 34,592 ordered contact memories agreed exactly, including rejected coarse evaluations. Touch times and flags matched. Maximum differences were $1.74\times10^{-18}$ N in force, $8.48\times10^{-22}$ N s in linear impulse and $1.74\times10^{-18}$ J in integrated work or heat. Trial 6's energy totals and maximum 0.556 nJ panel residual persisted.

The synthetic 15-panel path took 42.235 ms versus 1,070.533 ms originally. On the unchanged 100-step A04 interval, contact took 4.854 s of 6.933 s coupled time, slower than trial 6's 2.904 s of 4.849 s. The impulse check still failed. Keep the existing sticking path for that case. Reconstruct history only for refinement with known initial state and unchanged chart bounds. Changing pairs or bounds remains untested.

**History limit for these trials.** Any prototype whose live storage or per-step work grows with elapsed history is diagnostic only. This rules out retaining the causal pair record in trial 7, replaying arbitrary past contact in trial 10 and extending whole-record convolutions indefinitely.

#### 11. Integrating linear jumps on nearby triangles

**Core Idea.** Preserve the variation of the jump across each nearby source triangle. This reduces the negative spectrum of trial 8's load but leaves a passivity failure at 4 kHz.

When any child pair meets the original near criterion in either direction, replace all 16 interactions of the parent pair. Project each test point onto the source plane at $P$. For source point $y$, set $u=y-P$, $z$ to the absolute distance from the test point to the plane, $r=\sqrt{z^2+|u|^2}$ and $D=(e^{-kz}-e^{-kr})/k$. For a linear basis $\phi$ and outward in-plane edge normal $\nu$, use

$$
\int_T\phi(y)\frac{e^{-kr}}{4\pi r}\,dA
=\frac1{4\pi}\int_{\partial T} D\left[
\phi(P)\frac{u\cdot\nu}{|u|^2}+\nabla_T\phi\cdot\nu\right]\,dl.
$$

Use $\phi=1$ for the curl term. Apply trial 1's square-to-triangle rule with $p$ Gauss points per axis on the test triangle and $q$ per source edge. Average the block with the transpose of the reversed pair. All replaced pairs have zero whole-step delay.

At $(p,q)=(5,16)$ the static $1/r$ integral on a unit equilateral triangle differed by −0.02755% from $4|T|^2\log 3$ and by +0.00201% from independent integration for a parallel copy 0.008048 side lengths away. For two separated disc triangles, $(9,18)$ agreed with direct order-30 product integration within $3.63\times10^{-12}$ in relative block norm at $k=1,40+100i,300+150i$ per metre.

Repeat trial 8 with four CPU workers, $(5,16)$ and seven marches. Setup and median march include endpoint probes. The last column uses separate receiver averages and compares with the next finer mesh.

| Unknowns | Ordered near pairs | Setup (s) | March (ms) | Work / slip (pJ) | Pressure / velocity change |
|---:|---:|---:|---:|---:|---:|
| 86 | 2,421 | 6.43 | 3.20 | 142.762 / 82.773 | 15.39% / 18.66% |
| 207 | 5,231 | 24.78 | 28.43 | 200.323 / 114.152 | 8.44% / 10.89% |
| 387 | 9,036 | 68.38 | 49.02 | 223.077 / 126.599 | — |

At 207 unknowns the correction changed pressure and velocity by 3.73% and 4.75% relative to the corrected fields. Increasing the orders to $(8,24)$ changed them by 0.021% and 0.045%. Trial 8's slip-free negative counts at 4, 8, 12 and 16 kHz fell to 1, 0, 0 and 0. The 4 kHz minimum moved from −0.000344 to −0.000339 at higher order. Including all zero-delay pairs with overlapping centroid-centred bounding spheres at $(5,16)$ raised the count at 4 kHz to seven. Extending the correction alone cannot establish passivity.

#### 12. Integrating continuous triangles over flight-time intervals

**Core Idea.** Pair trial 9's constant time intervals directly on the linear screen elements. Integrate the part of each source triangle that arrives during each interval, eliminating the shell radius.

Measure lengths in units of $h=c\Delta t$. For each test point $x$, clip each source triangle to successive balls of integer radius about $x$. Difference the clipped integrals to obtain moments of $1/r$, $1$, $r$ and $(y-P)/r$ over each band $l\le r<l+1$, where $r=|y-x|$ and $P$ is the projection of $x$ onto the source plane. Evaluate the moments analytically along the straight edges and circular arcs. The vector moment and the constant-basis $1/r$ integral give the linear-basis integral as in trial 11.

For each band, weight the paired curls divided by $4\pi r$ by $(l+1-r)^2/2$ at lag $l$, $1-(l-r)^2/2$ at $l+1$ and one thereafter. Weight the paired normal basis functions divided by $4\pi r$ by +1 and −1 at the first two lags only. Use trial 1's order-$p$ triangle rule for $x$, restore the area factor $h^2$ and symmetrize each lag. Use trial 9's solve and storage calculation with $hS$ equal to the constant tail.

With 56 isolated unknowns and $p=8$, the cross block first contributed at lag 28 and its summed magnitude peaked at 58. Repeating the inputs and averaging successive outputs at 192 kHz reproduced the 96 kHz operator to $2.51\times10^{-15}$ relative error. Raising $p$ from 8 to 12 changed the cross block by 3.81% but its sum over both spatial indices by only 0.137%. From 32 to 48 these changes fell to 0.0158% and 0.000406%. The tiny amplitude at lag 28 remains unresolved.

The full replay used three CPU assembly workers and 100 steps at 96 kHz. March times are medians of five runs without probes. The measured march retained the record. For fixed geometry the constant tail permits a running sum of older jumps once the last varying lag passes.

| Unknowns | $p$ | Assembly (s) | March (ms) | Work / slip (pJ) | Storage (pJ) | Remainder (pJ) |
|---:|---:|---:|---:|---:|---:|---:|
| 86 | 8 | 1.89 | 15.24 | 142.134 / 82.409 | 58.862 | 0.86328 |
| 207 | 8 | 7.59 | 224.80 | 199.905 / 113.925 | 84.587 | 1.39296 |
| 387 | 8 | 23.33 | 931.77 | 222.778 / 126.447 | 94.641 | 1.69003 |
| 627 | 6 | 27.79 | 1,317.57 | 233.680 / 132.407 | 99.396 | 1.87803 |

Applying trial 9's spectral test to the continuous triangles gave no negative nonzero-frequency eigenvalues. Across these meshes the minimum was $2.08\times10^{-7}$ and DC magnitudes stayed below $8.0\times10^{-14}$. At 45 logarithmically spaced angles from $10^{-8}$ to 0.012 radians per step, subtracting the DC matrix using $\cos(l\theta)-1=-2\sin^2(l\theta/2)$ and dividing by $\theta^2$ gave a minimum eigenvalue above 0.00138. Frequencies between samples remain unchecked. At 207 unknowns increasing $p$ from 8 to 12 changed face and gauge impulses by 0.034% and 0.055%. Doubling the rate changed them by 0.285% and 0.250%. Refining from 387 to 627 at fixed $p=6$ still changed them by 2.28% and 6.23%.

For an independent check of eventual radiation, difference consecutive jumps including the terminal return to zero. For each direction $d$, project each triangle onto the delay axis $-x\cdot d/c$ in physical units. Weight its piecewise quadratic density of jump differences by $(n\cdot d)/(4\pi c)$. Sum before squaring and integrate over all arrivals with trial 9's angular normalization. At 207 unknowns, 4,096 uniform Fibonacci directions with 128 bins per step gave 1.13958 pJ, 18.19% below the remainder.

Concentrate directions near the four distinct normals by allocating equal counts to each, with uniform polar midpoints on $(0,\pi)$, Fibonacci azimuths offset uniformly by 0 to 0.02 radians and random bin phase (NumPy seed 449). Divide each directional energy by $\operatorname{mean}_n[2/(\pi|n\times d|)]$. With 64 bins per step, 8,192 and 32,768 directions gave 1.413070 and 1.394485 pJ in 15.62 and 62.47 s. The latter exceeds the remainder by 0.109%. This integral includes waves still in flight at step 100.

##### Streaming the fixed-screen load

**Core Idea.** For a fixed mesh of diameter $L$, the load equals $hS$ at every lag from $D=\lceil L/h\rceil+1$ onward. Keep the last $D-1$ jump vectors in a ring. Multiply the sum of all older jumps by $hS$ once per step. After solving, add the evicted vector to that sum and insert the new jump.

At 207 unknowns, $p=8$ and 96 kHz, $L/h=154.808498$ and the last lag change occurred at 156. The 155 vectors and older sum occupied 258,336 bytes out of 54,291,960 bytes in persistent solver arrays. Against full convolution, 100 driven steps then 412 silent steps gave relative jump and impulse differences of $2.96\times10^{-14}$ and $1.54\times10^{-14}$. Five repetitions of the drive gave $7.43\times10^{-14}$ and $3.68\times10^{-14}$. All energy entries agreed within $4.4\times10^{-13}$ pJ.

Assembly took 5.81 s in this run. After 100 warm-up steps, eight blocks of 1,000 steps repeating the drive took 2.11–2.46 ms per step. Resident process memory was 125,788,160 bytes at every block end. Work per step and storage are independent of elapsed time for this fixed geometry. The static sum requires a common operator for all older poses.

#### 13. Shortening contact history after separation or sliding

**Rejected for continuous use.** Both storage and query time can grow linearly with elapsed history. Even uninterrupted sliding along one axis can leave the other axis dependent on the entire record.

**Core Idea.** Forget earlier motion when every point on the chart is open or both tangential components reach known friction limits everywhere. Reconstruct only the endpoint stress for each missing coordinate.

Repeat trial 6 on the same fixed disc chart with unchanged modal displacement. Bound preload using the mean strain plus or minus the disc radius times each strain gradient norm. Propagate pressure and trial shear bounds from translations. Pad displacements by $2\times10^{-7}$ m. For the 8.101 mm radius, rotation entry changes of at most $2\times10^{-7}$ contribute at most $2.30\times10^{-9}$ m per component and the modal contribution is at most $6\times10^{-11}$ m. This engineering margin applies only to the tested chart.

Clear history when the upper pressure bound is negative. For positive lower pressure, clip shear bounds to the friction limits. If each trial shear interval lies entirely beyond one signed limit even at maximum pressure, retain only the signs and the motion needed to recover that endpoint pressure. Otherwise retain the motion. At query time start from preload, zero or the signed limits and apply the remaining affine increments in order, counting only motion after touch. Fall back to trial 10 if the bounds or trajectory checks fail.

The original, batched replay and shortened history took 99.360, 22.988 and 13.692 s respectively. History queries fell from 10.377 to 0.462 s plus 1.83 ms to maintain bounds. The 18,880 missing instances required 22,848 retained motion evaluations versus 102,784 prior evaluations including preload. No query fell back. All 34,592 ordered memories matched the original exactly. The two batched runs also matched on every recorded load and event. The largest absolute panel residual remained 0.556 nJ.

For 128 coordinates alternate the settled pose with tangential offsets in trial 6's units for 8, 32 and 128 steps. At (4, 3) only one motion survived at each length. At (0.1, 0.05) and (4, 0.05) all motions survived. Median queries over five runs at 128 steps took 0.64, 40.22 and 38.09 ms respectively and agreed exactly with replay. Without opening or simultaneous saturation on both axes, history depth still grows linearly.

#### 14. Advancing a fixed set of material points

**Core Idea.** Precompute the material coordinates that refinement may request and advance all their stresses once per panel. New queries read current state directly. This bounds contact memory at the cost of updating points that refinement may never visit.

Bisect both disc chart coordinates at each level and place two Gauss nodes per axis in each tile. Include every tile through level 6. At levels 7–10 include every angle for the first eight radial tiles. The initial two-tile choice missed a request on the second panel of trial 6. Widen the band before restarting the run. This uses no future motion trace. Reject unsupported coordinates, changed pairs, bounds or modal displacement. Starting from settled preload, clear open endpoints and apply trial 13's post-touch friction update to closed endpoints.

For $S$ sites and $m=150$ modal coordinates, the cached projections require $O(Sm)$ storage and update work per panel. Indexed retrieval of $Q$ stresses takes expected $O(Q)$ work. At 83,284 sites, persistent arrays used 608,306,336 bytes including 1,998,816 for current stresses and the rest for geometry and preload. The index added about 792,176 bytes. These figures exclude scratch space.

Setup took 8.373 s. The eight panels took 12.040 s including 5.744 s for full updates and 13.358 ms for 18,880 lookups. There were 2,676 current retries, zero historical retries and no fallback. All 34,592 ordered memories and event flags matched the original. Maximum absolute differences in force and work were $1.735\times10^{-18}$ N and $1.735\times10^{-18}$ J. The peak absolute panel residual remained 0.556 nJ.

Separately, the narrower 37,204-site set covered trial 13's sticking and mixed tests at 8, 32 and 128 steps. Queries for 128 sites matched replay exactly and took about 60 microseconds versus 4–54 ms for replay. Advancing the set cost about 320 ms per step, roughly 41 s over 128 steps. The lookup savings alone do not establish an overall speedup. Coverage beyond the tested refinement patterns remains unverified.

#### 15. Retaining the emitting pose in a moving disc load

**Core Idea.** Give each selected disc pose its own copy of the seven disc basis functions. Share the other 79 functions. This lets trial 12's older sum retain the emitting geometry even after the disc moves.

Fit a rigid transform from the initial disc gauges to each recorded pose by least squares. Assemble trial 12 at $p=8$ over the union of poses, including interactions between different copies of the disc. Let $P_i$ distribute the physical jump at step $i$ linearly between adjacent pose samples by record index. For lag $l$ use $P_i^T H_l P_{i-l}$, keeping the slip and gauge maps in the original 86 coordinates. Store $P_i j_i$ in the ring and use its cumulative sum for static energy. The union diameter was $154.68564h$, giving 155 recent vectors and one older sum.

The reference assembled all 100 poses in 117.88 s and summed every emission directly. To exercise the tail, repeat the sequence 0 through 99 then 99 through 0 twice, taking the recorded speed at each index without changing its sign. This synthetic test spans 400 steps. Errors are relative norms against direct summation. The last column compares jumps from step index 156 onward.

| Pose indices | Peak position error (nm) | Jump | Gauge impulse | Later jump |
|---|---:|---:|---:|---:|
| 0 | 1,681 | 0.1876% | 0.2131% | 0.5636% |
| 0, 99 | 49.05 | 0.0899% | 0.0875% | 0.3039% |
| 0, 25, 50, 75, 99 | 8.53 | 0.0191% | 0.0163% | 0.0752% |
| Every tenth index plus 99 | 1.55 | 0.00358% | 0.00317% | 0.0141% |

With five poses the original 100 steps gave 0.00641% jump and 0.00548% impulse errors. Over 400 steps work, slip, static storage and remainder were 172.0860, 88.2238, 82.9936 and 0.86858 pJ versus 172.0707, 88.2130, 82.9889 and 0.86885 pJ directly. Snapping both runs to the same five poses reduced relative jump error to $2.81\times10^{-14}$ or less. Freezing all disc-to-disc blocks at the first pose changed the five-pose impulse by 0.195%.

Five poses took 2.922 s to prepare with three CPU workers. History used 142,272 of 16,554,728 solver array bytes. After 200 warm-up steps, eight blocks of 1,000 steps took 0.662–0.907 ms per step without probes. Resident memory was 88,268,800 bytes at every block end. Trial 9's spectral test on the expanded basis gave a minimum of $1.33\times10^{-10}$ at 256 nonzero frequencies. These checks cover a small prescribed displacement with a fixed pose set. They omit swept boundary work and cannot establish passivity for general motion.

#### 16. Resolving the disc rim and projecting the load

**Core Idea.** Concentrate triangles near the rim on both facing screens. Integrate the gauge fit against the linear basis and use the consistent mass matrix for slip.

Repeat trial 12 at 96 kHz. Replace $AB$ by $G=\int\phi B(x)\,dA$ using order 6 and return impulses through $G^T$. Replace $A$ in the slip term and loss by $M=\int\phi\phi^T\,dA$. For each probe integrate $(x-y)\cdot n/(4\pi|x-y|^3)$ against the linear basis over each flight band $l$ using clipped solid angles and edge moments. Apply weights $l+1$ and $-l$ at lags $l$ and $l+1$. Compare face and gauge impulses and nine probe pressures over the first 100 steps in that order, relative to the finer result.

On the original 387 to 627 refinement at $p=6$, changes were 2.28%, 6.23% and 9.05%. Using only $M$ gave 0.89%, 4.76% and 8.62%, only $G$ gave 2.28%, 5.87% and 9.01%, and both gave 0.89%, 3.65% and 8.57%. Pressure remained sensitive to the mesh.

For $n$ rings use $6i$ points at radius $R[1-(1-i/n)^2]$ for $i=1,\ldots,n$ around the disc centre, with $R=22$ mm. Project the centre and rings onto the source. Add a source ring of $6n$ points just outside the rim at the offset below, then four equally spaced radii from 38 mm to the source edge with 18, 24, 30 and 36 points. Keep the other screens at level 1. Setup includes projection and three-worker assembly at $p=6$. Times exclude meshing and probes.

| Rings | Offset (% of $R$) | Unknowns | Setup (s) | March (s) | Work / slip / storage / remainder (pJ) | Change to next mesh |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 2.0 | 489 | 11.334 | 0.843 | 245.893 / 138.754 / 104.670 / 2.469 | 0.196% / 1.122% / 1.145% |
| 8 | 1.6 | 585 | 13.805 | 0.963 | 249.350 / 140.697 / 106.157 / 2.496 | 0.0446% / 0.556% / 0.477% |
| 9 | 1.2 | 693 | 18.153 | 1.375 | 251.223 / 141.751 / 106.965 / 2.507 | — |

At eight rings raising $p$ to 8 changed the three outputs by 0.0197%, 0.0291% and 0.118%. The original 627-unknown result differed from the graded 693-unknown result by 4.316%, 12.365% and 20.766%. As a separate check, isolate the disc at $p=8$ with at least 36 rim points. Compare $\rho h a^T H_{\infty}^{-1}a$ for lumped areas $a$ against added mass $8\rho R^3/3$. With 5, 7 and 9 rings, uniform radii underestimated it by 7.45%, 5.34% and 4.09%, graded radii by 3.33%, 1.84% and 1.31%. The small changes between successive graded meshes do not bound absolute error.

#### 17. Reconstructing contact stress independently on each axis

**Core Idea.** Keep a separate starting stress and pose for each tangential axis. One axis can slide while the other retains its elastic displacement without recording every panel.

Use trial 13's chart and bounds. Start each component from preload, a signed friction limit reached everywhere, or the shear accumulated since local touch. Find the touch fraction by dividing the negative opening normal displacement by its increment. Add the net elastic shear change from the stored pose and clip at the local pressure limit. Clear both components on full separation. After partial sliding, retain this representation only if the lower bound on outward shear increment exceeds the upper bound on limit growth or the component saturates everywhere. Otherwise an earlier slip boundary can affect the result. Reject unresolved reversals, partial opening, changes of pair, chart or modal displacement, and motion outside the tested bounds.

With fixed modal displacement the history update uses constant space and work in elapsed panels. Queries at $Q$ arbitrary coordinates cost $O(Qm)$ for $m$ modes. Estimated owned state was 2,696–3,768 bytes excluding shared chart data, caches and scratch space. On trial 6's eight panels the following times include refinement and solving in the totals. Updates and queries are parts of those totals.

| Method | Field setup | Updates | 18,880 queries | Including field setup | Including fixture setup |
|---|---:|---:|---:|---:|---:|
| Independent axes | 0.165 ms | 1.067 ms | 313.514 ms | 6.630 s | 25.480 s |
| Trial 14 rerun | 10.443 s | 6.199 s | 13.828 ms | 24.360 s | 43.142 s |

All 34,592 ordered memories and event flags matched the original with 2,676 current retries and zero historical retries. Maximum force and work differences were $1.735\times10^{-18}$ N and $1.735\times10^{-18}$ J. Peak absolute panel residual remained 0.556 nJ. On trial 13's (4, 0.05) path, 128 updates took 4.255 ms versus 96.21 s for trial 14. Stresses at 128 sites agreed within $1.43\times10^{-14}$ Pa after 8, 32 and 128 steps.

At 1,024 coordinates sampled uniformly in chart coordinates with NumPy seed 2814, all eight panels matched pointwise replay exactly. Moving along the first axis through offsets 0, 0.85, 0.88, 0.91, 0.94, 0.97, 0.99 and 1.02 in trial 6's units grew the saturated set from 21 sites after the first move to all 1,024. Maximum stress error was $9.10\times10^{-13}$ Pa. Reversing from 0.91 to 0.85 triggered rejection. A general reversal still needs additional state.

#### 18. Accounting for swept energy at a moving screen

**Core Idea.** Track reflected wavefronts between two screens and integrate the energy swept by the moving screen on each side separately.

Use 25 independent one-dimensional columns with the recorded disc gauge areas held fixed (total 0.00152053084433746 m²). Point $x$ downwards from a stationary screen at $z=5$ mm. Place the moving screen at $g=0.005-z_{\rm disc}$ in metres. This inverted synthetic geometry isolates boundary motion. It represents neither the physical A04 air film nor a three-dimensional moving BEM. Difference the 100 poses at 96 kHz to give 99 constant speeds $u$ per column. Gaps ranged from 55.915 to 135.639 µm and peak speed was 1.910 mm/s.

Start at rest with outgoing waves outside. For slip impedance $8\rho c$, reflect each front with factor $R=0.8$ and launch a leftward change $-R\Delta u$ at each speed change. Advance at $\pm c$ to each intersection with $0$ or $g+ut$. Reject closed gaps and sonic or faster motion. Integrate between arrivals. For pressure $p$ and air speed $v$, use energy density $e=(p^2/(\rho c^2)+\rho v^2)/2$. Charge the work balance $+ue$ outside and $-ue$ inside per unit area and time, counting outward flux relative to each screen.

| Work (pJ) | Slip (pJ) | Swept outside (pJ) | Swept inside (pJ) | Export (pJ) | Final cavity energy (pJ) |
|---:|---:|---:|---:|---:|---:|
| 1691.374655636 | 1539.744588303 | 0.000163786 | −0.006647253 | 150.687539967 | 0.949010832 |

The unrounded imbalance was below $10^{-12}$ pJ. Freezing the gap while retaining the drive reduced final storage by 0.687%. For a separate 100 µm initial gap and constant Mach number $M=\pm0.01$, compare 37 equal steps through $37.2g_0/c$ with a geometric reflection series. Returns to the moving screen occur at $t_k=g_0[((1+M)/(1-M))^k-1]/(Mc)$. Relative errors in integrated pressure jump, storage and export were below $7\times10^{-16}$. Net swept energy was −1.587% of work during expansion and +1.610% during compression.

Reuse a front slot only when its remaining speed change is at most $10^{-28}$ m/s. Four slots per column failed this check. Increasing from 12 to 18 changed each energy by less than $3\times10^{-14}$ pJ. With 12 slots, nine consecutive blocks of forward speeds followed by negated speeds in reverse order took 2.523–2.676 ms per step. State arrays occupied 5,500 bytes and resident memory was 35,344,384 bytes at every block end. Wider gaps or weaker attenuation can exhaust the same budget.

#### 19. Retaining slip boundaries through reversals

**Core Idea.** Group points by friction limit. A reversal can leave a different last slip position in each interval of limits. Store those intervals and find the applicable one by binary search.

Hold trial 17's normal pressure, chart and modal displacement fixed. Let $x$ be the negative first-axis offset in units of 1.734295729 mm. Divide shear stress $\tau$ and friction limit $p$ by 4045.198958 Pa. The chart bounds give $p\in[a,b]=[0.844287486,1.001477113]$. For $r=\tau-x$, clip both initially linear bounds $-p,+p$ to $[-p-x,p-x]$ at each move. Clip preload between the resulting envelopes and add $x$ to recover stress. At trial 17's 1,024 sites, offsets 0.85, 0.88, 0.91 and 0.85 gave 21, 203, 424 and 0 strict slides. All flags matched pointwise replay and peak stress error was $3.202\times10^{-10}$ Pa.

For a nested path saturate at $x=-1.1$, leaving one curve $r=-p-x$. Add $2(-1)^{i-1}[b-(b-a)i/(N+1)]$ for $i=1,\ldots,N$. Independent updates $\tau\gets\operatorname{clip}(\tau+\Delta x,-p,p)$ at the quarter and three-quarter points of each equal strip confirmed alternating slopes of exactly $\pm1$. Each reversal adds a genuine piece. Alternating $x=-0.91,+0.91$ instead retained three pieces across both envelopes through 4,096 moves.

Compare a growing list for the single saturated curve with two preallocated envelopes of $B=N+1$ pieces each. The latter store an endpoint, slope and anchor per piece in $48B$ array bytes overall. Binary search finds the suffix replaced by clipping. Prepare both edits before committing either. Update and single-point query each cost $O(\log B)$ even when resetting to $x=-2$. Times below are medians of 11 runs, averaging the last 64 updates and 4,096 uniform limit queries (NumPy seed 2814).

| $N$ | Distinct pieces | Growing list (bytes) | List reset (µs) | Preallocated update / query / reset (µs) |
|---:|---:|---:|---:|---:|
| 64 | 65 | 7,004 | 23.3 | 3.184 / 0.940 / 7.7 |
| 256 | 257 | 25,348 | 77.4 | 4.686 / 1.062 / 13.0 |
| 1,024 | 1,025 | 100,548 | 293.8 | 6.019 / 1.187 / 15.5 |
| 4,096 | 4,097 | 394,308 | 1,165.5 | 7.092 / 1.289 / 16.9 |

At 16,384 points sampled uniformly by disc area (seed 2814), $B=64$ matched direct clipping exactly for the short reversal, 1,024 cyclic moves and 1,024 alternating moves starting negative with uniform magnitudes in [0.844, 1.01] (seed 43). Peak combined counts were 2, 3 and 24. For $N=1024$, budgets 64 and 512 rejected panels 65 and 513 counting initial saturation. Pose and queries remained unchanged. Budget 1,025 completed with 2,049 entries across both envelopes. No fixed piece count covers arbitrary nested reversals.

Extending the cyclic and random paths to 131,072 panels each with $B=64$ gave peak counts of 3 and 30. Arrays remained at 3,072 bytes. At every 16,384-panel checkpoint, queries at 128 sites matched direct incremental clipping exactly.

As a bounded approximation, sample both envelopes on 512 equal intervals and interpolate linearly. Compare with direct clipping in the 16,384-site runs, averaging elastic work by endpoint stresses and charging slip at the limit. The exact envelopes reproduced stress, work and heat with peak balance residual below $1.1\times10^{-10}$ nJ. Interpolation gave the following errors.

| Path | Peak stress error (Pa) | Strict slide mismatches | Total work / heat error (nJ) | Peak balance residual (nJ) |
|---|---:|---:|---:|---:|
| Cyclic | 0.0942 | 17,885 | −35.092 / 17.548 | 0.0343 |
| Random | 0.6206 | 10 | −138.614 / 0.438 | 0.3857 |
| Nested | 0.6194 | 1,025 | −140.881 / 6.132 | 0.3153 |

Every cyclic mismatch had at least one trial stress within $10^{-12}$ normalized units of the limit. Both stresses exceeded that distance for every random and nested mismatch. The diagnostic distance did not change the slide test.

#### 20. Refining the source beyond the disc

**Core Idea.** Vary the outer source mesh independently of the rim. Pressure contributions from the facing screens largely cancel, so a small change in work can accompany a large change at the probes.

Use trial 16's nine rings, 1.2% offset, level 1 elsewhere and $p=6$. Place $m+1$ equally spaced source rings from 38 to 102.5 mm with $6(m+i)$ points on ring $i=0,\ldots,m$. Compare the first 100 steps at 96 kHz against the finer mesh in each pair. Times for the finer mesh separate three-worker setup, marching and probe evaluation. Meshing is excluded.

| $m$ | Finer unknowns | Face / gauge / pressure change | RMS pressure difference (mPa) | Setup / march / probes (s) |
|---|---:|---:|---:|---:|
| 3 to 5 | 831 | 0.691% / 1.836% / 5.355% | 0.15933 | 26.663 / 2.123 / 0.092 |
| 5 to 7 | 1,041 | 0.216% / 0.538% / 2.200% | 0.06547 | 39.263 / 3.224 / 0.114 |
| 7 to 9 | 1,323 | 0.103% / 0.222% / 1.278% | 0.03803 | 58.575 / 4.714 / 0.133 |

Work changed by less than 0.00164% in each pair. Reference pressure was about 2.976 mPa RMS. The first two probes accounted for 72.68%, 81.98% and 86.16% of squared pressure differences. At $m=3$, the pressure norms from the disc and source nodes within 23 mm of the projected disc centre were 0.38165 and 0.30048 Pa separately, 0.09034 Pa together and 0.08930 Pa including all other nodes. Recombining the contributions reproduced the full pressure within $6\times10^{-17}$ Pa.

At $m=5$, raising $p$ to 8 changed face impulse, gauge impulse and pressure by 0.00507%, 0.00970% and 0.05440%. Adding two equally spaced 54-point projected rings between the offset ring and 38 mm at $p=6$ changed pressure by 4.453%. At $m=3$, raising the other screens to level 2 changed pressure by 0.213%. Increasing the rim count from 9 to 10 to 11 rings with offsets of 1.2%, 1.0% and 0.8% changed pressure by 0.453% then 0.320%. Trial 16's isolated added mass check at 11 and 13 rings underestimated the exact value by 1.074% and 0.792%. These separate checks leave global pressure convergence unresolved.

#### 21. Relaxation between reversals

**Core Idea.** A scalar slider needs only its current elastic shear at each material point. Recovering shear at arbitrary points across a continuous chart is a separate problem. Relaxation reduces the influence of old reversals but can leave every boundary distinct.

Use trial 19's units, preload and paths with $N=1024$, 16,384 area samples and one constant-speed panel per 96 kHz step. These are synthetic stress tests. For a Maxwell element with relaxation time $M=1,16,1024,10^6$ panels, set $q=e^{-1/M}$ and $\beta=M(1-q)$. Slide strictly when $|q\tau+\beta\Delta x|>p$. Clip this trial shear to $[-p,p]$. Integrate input work until and after reaching the limit, charging viscous heat at rate $\tau^2/M$ and sliding heat at $p|\Delta x-\tau/M|$ while sliding, in panel time. Multiply mean normalized force and energy by 0.833796 N and 1.446049 mJ respectively.

Store each envelope piece with its creation time so its slope decays as $\pm q^{\rm age}$. Against direct Maxwell updates, all slide flags matched, peak shear error was below $7\times10^{-11}$ Pa and peak panel imbalance below $3\times10^{-10}$ nJ. Independent ten-point Gauss integration before yield at 1,024 sites agreed on work and each heat within $6\times10^{-9}$ nJ per panel for increments $-2,0,0,2$ then 256 uniform draws on $[-2,2]$ (seed 2814).

Changing the law changed the results. On the cyclic path at $M=1024$, 62 flags differed from trial 19's law. Input work rose from 28.74653 to 29.13268 mJ with 0.39857 mJ viscous and 28.14985 mJ sliding heat. Holding $x=-0.91$ for 1,024 more panels relaxed force from -0.75035 to -0.27604 N and released 0.50651 mJ without sliding. Trial 19's force stayed at -0.75057 N.

Starting with zero shear, visit $x=0.9,-1.1$ to saturate $[a,0.91]$. Apply $\Delta x_i=(-1)^{i-1}(1+q)w_i/\beta$ with $w_i=0.91-(0.91-a)i/(N+1)$ for $i=1,\ldots,N$. Motion stayed within $[-1.1,0.9]$ but reached 333 m/s. Of 1,025 alternating slopes, double precision recovered the expected sign at paired quarter-strip samples in 28, 416, 1,025 and 1,025 strips respectively. All four runs rejected panel 65 with $B=64$ pieces per envelope. The same budget covered 131,072 cyclic or random panels with at most 52 pieces combined.

Arrays used $64B$ bytes. With $B=N+2$ and $M=1024$, median update / query / reset times were 11.35 / 1.75 / 16.50 µs at $N=1024$ and 13.49 / 1.91 / 19.40 µs at $N=4096$ (11 runs, last 64 updates, 4,096 queries, reset increment -4). Times exclude force and energy integration.

#### 22. Bounding the effect of discarded history

**Core Idea.** Propagate both extremes of unknown shear. Clipping cannot increase their separation, so each Maxwell step contracts uncertainty by at least a factor of $q$.

Start with known preload. Every $K$ panels start another envelope pair from $[-p,p]$ and replace the older pair once the newer one has advanced $K$ panels. In real arithmetic the midpoint error is at most $4045.198958\,b\,q^K$ Pa after replacement. For an illustrative 0.1 Pa target the four arrays of pieces use $96(2K+1)$ bytes. Time the last 128 updates and 4,096 single-site interval queries over five runs (medians). Use trial 21's alternating increments with $b$ replacing 0.91 and initial increment $-1.1/\beta$.

| $M$ | $K$ | Array bytes | Reversals | Update / query (µs) |
|---:|---:|---:|---:|---:|
| 1 | 11 | 2,208 | 4,096 | 7.18 / 0.89 |
| 16 | 170 | 32,736 | 4,096 | 13.50 / 1.04 |
| 1,024 | 10,864 | 2,085,984 | 32,656 | 20.04 / 1.44 |
| 1,000,000 | 10,609,348 | 2,036,994,912 | — | Estimate only |

At 16,384 sites on trial 19's 1,024 random moves, $M=1,K=11$ gave peak errors of 0.01577 Pa and 1.44 µN against direct Maxwell updates. Two site-panel intervals straddled a slide threshold. Continuing with the midpoint changed one strict flag and gave a peak imbalance of 2.20979 nJ because replacing the interval can change stored energy. Rejecting ambiguous steps instead stopped at panel 430 with queries unchanged. At $M=1024,K=10864$, tests with 128 sites and $N=32768$ on cyclic, random and both nested paths had no ambiguous flags and peak error below $5.3\times10^{-6}$ Pa. Floating-point interval endpoints missed direct shear by up to $1.85\times10^{-11}$ Pa in these longer runs.

No finite $K$ guarantees strict flags for arbitrary drives. At $p=0.92$, hold $\tau=\pm0.8$ initially at rest for $K$ steps then apply $\beta\Delta x=p$. The trials $p\pm0.8q^{K+1}$ give opposite decisions. The contraction also applies only to relaxing branches. A parallel rate-independent slider weighted by 0.1 retains $\mp72.814$ Pa after excursions to $\pm1.1$ and back to zero, however long the hold.

#### 23. Replacing contacts after a fixed travel

**Core Idea.** Accumulated slip and imposed travel give different lifetimes. Travel counts elastic motion too, so replacement can erase preload even without sliding.

For trial 19's nested path from zero shear, accumulate absolute plastic slip separately at the quarter and three-quarter points of each strip, starting from the largest limits. Through strip $j$ the slip grows as a constant initial contribution plus $O(j^2/N)$ because successive excesses grow in steps proportional to $1/(N+1)$. Before either sample reached 0.5 slip, 13, 25, 51, 102 and 204 consecutive strips retained alternating slopes for $N=64,256,1024,4096,16384$. This $\sqrt N$ growth defeats a fixed piece budget based on slip alone.

Instead split the contact into $K=16$ equal groups with first replacement distances $(i+1/2)L/K$ for $i=0,\ldots,K-1$, $L=8$. Accumulate $|\Delta x|$, split the panel at replacement, dissipate stored energy, reset shear to zero and repeat every $L$. Require $|\Delta x|<L$. Each additional retained reversal needs at least $2a$ travel, giving $B=1+\lfloor L/(2a)\rfloor=5$ pieces per envelope. Envelope and distance arrays used 3,968 bytes. At $N=4096$ the last 64 nested updates averaged 34.05 µs each and 4,096 single-site group averages took 13.99 µs each (seven-run medians).

At 1,024 sites the envelopes exactly matched direct group states. On the nested path with $N=1024$, input work of 238.876 mJ went to sliding (189.151), replacement (49.219) and increased storage (0.506), with peak panel imbalance below $2\times10^{-10}$ nJ. Without replacement, work was 66.175 mJ. Counting any strict slide before or after a reset in any group added 522,683 site-panel events and missed none of the original 526,917. Separately, at 256 sites and $N=128$, peak force differences from 512 groups fell from 26.70 to 1.52 mN as group count rose from 16 to 256.

Move to $x=0.4$ then repeat $0.45,0.4$ for 100 cycles. At 1,024 sites neither law slid. Replacement dissipated 0.14072 mJ and reversed final force from +0.33197 to -0.04169 N. The 0.5 spacing synchronized all 16 groups with the same phase. Integrating uniformly over travel ages gives mean birth position 0.425 and hence final force $-0.025(0.833796)=-0.020845$ N. The sign change survives exact age integration.

#### 24. Retaining Hertz–Mindlin pressure differences

**Core Idea.** One slope per interval of a reduced elastic foundation determines the shear traction across the disc. Cached integrals make total force and energy cheaper to update than a single local traction is to reconstruct for long histories.

Follow [Willert, equations 1–12 and 19](https://arxiv.org/pdf/2104.02436) for fixed indentation, one tangential direction and no elastic coupling or lateral displacement. Normalize radius, displacement, traction and force by contact radius, displacement to gross sliding from rest, peak friction limit and gross sliding force respectively. Energy uses the force times displacement scales. At foundation coordinate $0\le x\le1$ set $h=1-x^2$. Start at $u=y=0$ and for each monotone move set $y'=\operatorname{clip}(y+\Delta u,-h,h)$. On each interval $[a,b]$ in $x$, store $z=y-u$ linear in $h$ with slope $d$. At physical radius $r$ the traction is $\tau(r)=\sum d[p_b(r)-p_a(r)]$ with $p_b(r)=\sqrt{\max(b^2-r^2,0)}$.

Write $\langle g\rangle=1.5\int_0^1g\,dx$. Force $F=\langle y'\rangle$, storage $E=\langle (y')^2/2\rangle$, panel heat $H=\langle h|y+\Delta u-y'|\rangle$ and work $W=\Delta E+H$ follow from prefix integrals of $z,z^2,hz$. Binary search locates the suffix replaced by saturation. With $B$ preallocated pieces this costs $O(\log B)$ per update and $48B$ array bytes. A traction query sums up to $B$ terms.

For $N=1024$ alternate targets $+0.91,-0.91$ or draw $N$ uniform targets in $[-1.1,1.1]$ with NumPy default generator seed 43. For nested reversals first reach 1 then add $2(-1)^i(1-i/(N+1))$ for $i=1,\ldots,N$. Also test a ramp from 0 to 1 in 16 equal moves and targets $0.75,0.125,0.375,-0.875,0.5,1.5,-1.5,0.25$. Gross sliding on the ramp gave $(F,E,W_{\rm total},H_{\rm total})=(1,0.4,0.6,0.2)$.

Compare direct clipping at midpoints of 4,096 then 65,536 uniform $x$ intervals. Across all paths the largest absolute panel error among $F,E,W,H$ fell from $2.55\times10^{-7}$ to $9.35\times10^{-10}$. Reconstructing final traction from endpoint secants at 513 equally spaced $r^2$ values gave peak differences of 0.01045 and 0.002261. Independently, integrating the nested stack's traction back to $y$ via Willert's forward Abel transform at 33 strip midpoints agreed with direct clipping within $2.1\times10^{-16}$ using 12 Gauss points per strip after a quadratic endpoint substitution.

At $B=64$, 131,072 cyclic and random moves used at most 2 and 12 pieces respectively. Nested move 65 exceeded capacity before mutation. Each nested reversal adds a distinct slope interval. For $B=N+1$ at $N=1024$ and 16,384, update / traction query / reset to $u=-3$ took 12.56 / 11.06 / 22.6 and 14.67 / 46.12 / 25.2 µs respectively (nine-run medians, last 64 updates and 1,024 uniformly spaced radii).

#### 25. Keeping one slip front per cell

**Core Idea.** Bounding the number of slope changes preserves the elastic state at grid nodes. Erasing one reversal between nodes can move a later slip front across a query point.

Use trial 24's law and set $q=1-r^2$. The strict sliding region is $q<f$, where $f$ ends the prefix in $h$ satisfying $\operatorname{sign}(\Delta u)(y+\Delta u)>h$. Keep $M+1$ uniform nodes in $h$ and the latest surviving front in each cell. Remove overwritten fronts and interpolate linearly. Two double arrays need at most $16(2M+1)$ bytes. Both update and traction query cost $O(M)$.

Split at all knots and the new front. Apply three-point Gauss integration in $x$ per interval, exact for these quartics. Before compression integrate $y\Delta u+((\Delta u)^2-s^2)/2$ for work and $h|s|$ for heat with $s=y+\Delta u-y'$. Measure force and storage after compression. With all fronts retained, peak panel imbalance was below $5\times10^{-16}$ and strict flags matched direct clipping at 1,024 uniform $q$ samples (NumPy seed 2814) on trial 24's cyclic, random and nested paths.

At $M=64$ (2,064 bytes), cyclic results agreed to roundoff. Errors below are relative to retaining all fronts, in absolute normalized units with signed cumulative differences.

| Path | Peak traction / force error | Peak storage error | Total work / heat difference | Peak panel imbalance |
|---|---:|---:|---:|---:|
| Random | 0.08563 / 0.00006010 | 0.00003192 | −0.00022076 / +0.00004737 | 0.00003192 |
| Nested | 0.03222 / 0.00048501 | 0.00024917 | −0.00371277 / below $10^{-14}$ | 0.00006094 |

At $M=16,64,256$ peak nested traction errors were 0.03185, 0.03222 and 0.03173. The random path had 31, 0 and 0 sampled strict mismatches. Bounding $y$ from each enclosing node by its value plus or minus distance in $h$ and intersecting the bounds left 2,983, 204 and 11 ambiguous random decisions, including all 31 mismatches. Nested update / query times were 61.69 / 5.13, 73.43 / 5.38 and 123.05 / 6.50 µs (seven-run medians, last 64 updates and 1,024 queries at $q=0.946$).

For any even $M$, let $\delta=1/M$ and $(A,B,C)=(0.5,0.5,0.5)+\delta(0.625,0.25,0.375)$. Apply increments $1,-2A,2B,-2C$. The third move discards $A$. The fourth front shifts from $0.5+0.75\delta$ to $0.5+0.5\delta$. At $q=A$ the lower-limit margin $y-2C+q$ changes from $-\delta/4$ to $+\delta/8$, missing a strict slide. This held at $M=16,64,256,1024$.

#### 26. Projecting a Hertz patch onto modes

**Core Idea.** A centered radial load acts through its resultant on affine mode shapes because its first moment vanishes. Curved shapes can resolve the pressure distribution even when the resultant is unchanged.

Use the [A04 reference assembly](../../../../../sensetwin/envs/sim2real_bench/aud04_graph.py) with parallel identity frames. Fit $1,x,y$ to each [face's modal traces](../../../../../sensetwin/envs/sim2real_bench/aud04_continuous_geometry.py) at 25 gauges across 729 modes. Relative Frobenius residuals were below $2.58\times10^{-16}$ in both tangential components and 0.9055 / 0.9037 in the disc / source normal components. The interpolation reproduces affine fields, so the tangential reduction also applies to signed sums of concentric pressure differences in this frame.

Center a synthetic unit Hertz load at $(4,-2)$ and $(37,-19)$ mm respectively. Compare disc minus source modal loads at the centers against integration with $n=48$ Gauss–Jacobi points in squared fractional radius $t$, weight $\sqrt{1-t}$ and $4n$ uniform angles. At radii 1, 5 and 16 mm, relative vector errors stayed below $4.27\times10^{-16}$ tangentially but reached 0.003604, 0.10214 and 0.95155 normally. At 16 mm, $n=2,4,8,16$ reduced normal error to 0.02032, 0.000711, $3.43\times10^{-7}$ and $3.72\times10^{-13}$. Assembly and traces took 12.10 s excluding imports. All three components took 45.29 µs at the centers and 78.55, 188.75, 637.80 and 2,436 µs with cached quadrature respectively.

For a separate synthetic Fourier basis, trial 24's $p_1-p_c$ is half the projected thickness of a spherical shell. Normalize its area integral by $2\pi/3$. For center $X$, wave vector $k$, $K=|k|$, $c=\sqrt{1-u}$, $m=(1+c)/2$ and half-width $h=u/[2(1+c)]$, direct integration gives

$$
P(u)=6h e^{i k\cdot X}\left[m^2\operatorname{sinc}(Km)\operatorname{sinc}(Kh)+h^2\cos(Km)\frac{j_1(Kh)}{Kh}\right].
$$

Use $\operatorname{sinc}(z)=\sin(z)/z$ and spherical Bessel $j_1$ with $j_1(z)/z\to1/3$. At $X=(0.41,-0.73)$, direction $(0.6,0.8)$, $K=0,10^{-10},10^{-4},0.1,1,6,20,100,250,500$ and $u=10^{-18},10^{-12},10^{-6},0.2,0.91,1$, compare against the transverse chord density $0.75\min(u,1-x^2)$ integrated by 384-point Gauss quadrature on each side of $c$ on the positive half-axis and mirrored. Peak complex error divided by zero-frequency force was below $2.69\times10^{-14}$. Reversing from 0.91 to −0.37 gives $P(0.91)-2P(0.64)$ with resultant −0.595. Virtual work for standard normal cosine and sine increments (NumPy seed 2814) was 0.161854462607898 analytically and 0.161854462607882 by quadrature.

For 256 equally spaced magnitudes starting at zero and angles $2.4i$ radians starting at $i=0$, setup took 11.12 µs. At $u=0.64$ up to $K=20$, the formula took 51.72 µs versus 35.37 / 58.96 µs for cached 8 / 16-point rules with normalized errors $1.33\times10^{-6}$ / $2.06\times10^{-15}$. Up to $K=500$, it took 46.21 µs versus 224.05 / 361.10 µs for 64 / 128 points with errors 0.281 / $2.60\times10^{-14}$. Rule setup added 86.72 / 261.38 µs for the latter pair. Times are seven-run Python medians with one OpenBLAS thread.

Translation by phase prescribes the moving load. Rotation can mix normal and tangential traces. These tests establish neither a Hertz law for the flat contact nor a fixed memory bound for arbitrary reversals or coupled motion.

#### 27. Reusing radial moments across A04 patch sizes

**Core Idea.** Average the interpolation weights around each circle once. Integrating their polynomial interpolant against the Hertz profile then gives a polynomial in squared patch radius. The same coefficients serve all concentric terms of a reversal.

Use trial 26's A04 faces, centers and 48-point radial reference. Let $R=16$ mm and $A(t)$ be the 25 mean gauge weights on a circle of radius $R\sqrt t$ on one face. For $s=(r/R)^2$ the unit-load weights are

$$
B(s)=\tfrac32\int_0^1 A(st)\sqrt{1-t}\,dt.
$$

Sample $A$ at $t_j=(1+\cos(\pi(j+1/2)/n))/2$, $0\le j<n$, with $4n$ uniform angles starting at zero. Interpolate in shifted Chebyshev polynomials. For each sample $s=t_j$, interpolate the resulting polynomial $A(st)$ in $t$ on the same nodes and integrate each $T_k(2t-1)$ with moment $\tfrac38(-1)^k[0.5/(0.25-k^2)+1.5/(2.25-k^2)]$. Transform the samples of $B$ back to Chebyshev coefficients. This linear map sent each monomial $t^k$, $0\le k<n$, to $s^k\prod_{i=1}^k i/(i+1.5)$ within $1.29\times10^{-14}$ at the nodes.

Multiply the two sets of weights by their respective traces. Rotate the disc result by $25^\circ$ about $y$ before subtracting the source, giving $G(r)$. This tests component mixing with unchanged sampling geometry. At 1, 5 and 16 mm, center sampling gave relative $x$ load errors of 0.002370, 0.06476 and 0.4740. The $y$ component stayed affine. Test the signed combination $-G(16)+2(0.36)^{3/2}G(9.6)-(0.09)^{3/2}G(4.8)$ with radii in mm. The reference $x$ vector dotted with 729 standard normal increments (NumPy default generator seed 2814) gave 0.8234127418831543.

| $n$ | Peak relative $x$ error over five radii | Relative $x$ error on reversal | Fit / evaluate / reversal work (µs) | Direct quadrature at 16 mm (µs) |
|---:|---:|---:|---:|---:|
| 4 | 0.01857 | 0.003854 | 184 / 19.65 / 63.48 | 221 |
| 8 | 0.000550 | 0.00001451 | 717 / 21.12 / 62.30 | 727 |
| 16 | $2.05\times10^{-7}$ | $3.29\times10^{-9}$ | 2,682 / 20.10 / 62.29 | 2,717 |
| 32 | $2.25\times10^{-13}$ | $1.74\times10^{-14}$ | 16,440 / 21.66 / 66.01 | 15,931 |

Fit times exclude face assembly (12.95 s), the polynomial map and sampling offsets. Evaluation uses 5 mm. At $n=16$ direct quadrature gave relative $x$ error $1.85\times10^{-13}$ at 16 mm versus $2.09\times10^{-9}$ for the fit. Reuse saves repeated spatial integration at a fixed center. Translation changes the circular averages.

#### 28. Moving a patch across linear triangles

**Core Idea.** Each linear triangle needs only the mass and first moment of the load it intercepts. Integrating along its edges accounts for changes of slope inside the patch.

Use NumPy's default generator with seed 2814. Jitter each coordinate of the integer grid $[-4,4]^2$ independently and uniformly by up to 0.21, with $x$ varying fastest. Triangulate by SciPy Delaunay. Draw 81 by 256 standard normal nodal traces then 256 standard normal modal speeds. Move a unit Hertz load of radius $R=0.83$ through 65 equally spaced centers $X$ from node 39 to 41 inclusive, counting from zero.

For each triangle whose bounding box overlaps the patch box, use coordinates $p=(x-X)/R$, $z=\sqrt{\max(1-|p|^2,0)}$. On each counterclockwise edge let $n$ be the outward unit normal, $d=n\cdot p$ and $t$ the coordinate along the edge measured from the perpendicular foot. The divergence theorem gives mass and centered moment for density $3z/(2\pi)$ as

$$
M=\frac1{2\pi}\sum_e\int_e d\frac{1-z^3}{d^2+t^2}\,dt,\qquad
J=-\frac1{2\pi}\sum_e n\int_e z^3\,dt.
$$

Use the continuous limit at the origin. Inside the circle the mass integrand is $d[z+1/(1+z)]$. Substitute $t=\sqrt{1-d^2}\sin\theta$ for the interior primitives and use the swept angle outside. Multiply the row $(XM+RJ,M)$ by the inverse matrix of triangle vertex rows $(x_i,y_i,1)$ and accumulate at the three nodes.

Independently integrate vertical chords clipped to each triangle and the circle. Split at vertex and edge-circle intersection abscissae, map each interval by midpoint plus half-width times $\sin\theta$, and use 96 Gauss-Legendre points over $[-\pi/2,\pi/2]$. Integrate $z$ and $yz$ analytically along each chord. Peak relative modal load error was $2.43\times10^{-15}$. Modal power agreed with chord weights applied to nodal velocities within $1.51\times10^{-14}$. Total weight and center coordinates agreed within $4.45\times10^{-16}$. Center sampling and trial 26's polar rules with $n=16,32$ gave peak relative modal errors of 121%, 0.0432% and 0.00775% against 48-point chords. Seven-run median times per center including modal projection were 103 µs for edges and 13, 72 and 220 µs for these controls.

For trial 26's shell subtract $c^3$ times the weights at radius $cR$ from those at $R$. At $u=10^{-6},10^{-12},10^{-18}$ peak relative resultant errors rose from $2.41\times10^{-10}$ to 0.000293 to 1. Instead compute $1-c^3$ as $-\operatorname{expm1}(1.5\operatorname{log1p}(-u))$ and multiply by the outer spherical surface weights. These use density $1/(2\pi z)$ inside the circle and replace $z^3$ by $z$ in both edge integrals. Peak absolute surface weight discrepancy against 192-point chords was $8.22\times10^{-13}$. Relative resultant error stayed below $4.45\times10^{-16}$.

The surface approximation moves each projected shell point at most $Ru/(1+c)$. For a continuous nodal basis function with gradient norm bounded by $L$, the absolute weight error divided by shell force is therefore at most $LRu/(1+c)$, with $L=1.799$ rounded up over the local triangles. This bound assumes full coverage. At corner node 0 only 0.256951 of the unit Hertz load lay on the mesh. Extending boundary basis functions by zero can introduce a jump.

#### 29. Feeding modal velocity back into friction

**Core Idea.** Use the same moving patch weights to distribute force and read velocity. A scalar implicit solve then accounts for both bodies' response during the panel.

Use two synthetic banks of 32 unit-mass oscillators at rest. For $i=0,\ldots,63$ let $b=\lfloor i/32\rfloor$, $K=12(i\bmod32)/31$, $\omega=3+1.4K+b$ and damping $D=0.04\omega$. Prescribe $X(t)=0.75\sin(4t)$ on $[0,2\pi]$. For a unit-radius Hertz patch use

$$
g_i=(2b-1)\frac{3j_1(K)}K\cos[0.73i+(1-b)K\cos(2.4i)X(t)]
$$

with the amplitude factor set to 1 at $K=0$. Use midpoint $g$, panel duration $2h$ and mean drive speed $U=\Delta X/(2h)$. With componentwise division set $A=1+hD+h^2\omega^2$, $a=(v-h\omega^2q)/A$ and $r=hg/A$. Solve

$$
F=\operatorname{clip}\left(\frac{U+g^Ta}{1/4+g^Tr},-1,1\right),\qquad
\bar v=a-rF,\qquad S=U+g^T\bar v.
$$

Advance $q$ by $2h\bar v$ and set $v'=2\bar v-v$. At 4,096 panels, $F$ saturated on 85.64% of panels and agreed with $\operatorname{clip}(4S,-1,1)$ within $4.45\times10^{-15}$. Input work from $FU$ totaled 11.69125335, divided among heat from $FS$ (7.32467573), damping from $\sum D_i\bar v_i^2$ (1.93598776) and final oscillator energy (2.43058986). Peak cumulative imbalance was $5.33\times10^{-13}$.

Compare at 513 equally spaced times including endpoints, recomputing force with instantaneous drive speed and state. Peak absolute velocity feedback was 2.418. Against the analytic amplitudes at 4,096 panels, trial 26's polar integration of the complex plane waves with $n=2,4,8,16$ gave peak absolute force errors 0.28015, 0.00033352, $6.84\times10^{-14}$ and $6.67\times10^{-15}$. At $n=16$ peak modal velocity error was $2.11\times10^{-15}$. Using unit amplitudes for center sampling gave force error 1.67315 and heat 2.19684406.

| Panels | Peak absolute force error against 65,536 panels | Peak absolute modal velocity error |
|---:|---:|---:|
| 1,024 | 0.002682 | 0.001004 |
| 2,048 | 0.000836 | 0.000247 |
| 4,096 | 0.000197 | 0.0000609 |
| 8,192 | 0.00004766 | 0.0000148 |

With analytic amplitudes, time refinement still changed the trajectory despite the small energy imbalance. Analytic and $n=16$ quadrature setup took 32.1 and 1,995.6 µs respectively. With amplitudes cached, seven-run medians were 13.81 and 13.68 µs per panel. This test couples velocities through a memoryless friction law. The patch path and radius remain prescribed, and the test does not resolve local stick and slip histories.

#### 30. Subtracting concentric Hertz loads at each edge

**Core Idea.** Subtract the two analytic primitives before rounding their values. This preserves the finite shell thickness even when the inner radius rounds to the outer radius. Trial 28's surface approximation instead places the whole shell on the outer sphere.

Use trial 28's geometry and assembly. For $0<u\le1$ set $c=\sqrt{1-u}$, $b=u/(1+c)$ and resultant $N=b(1+c+c^2)=1-c^3$. At a point with $a=1-|p|^2>u$, the difference in heights is $u/(\sqrt a+\sqrt{a-u})$. Elsewhere it is $\sqrt{\max(a,0)}$. The same rationalization works inside the edge integrals.

Write $d,t$ for the absolute values of trial 28's signed edge coordinates $D,T$. For radius $s$ in outer-radius units put $a_s=(s^2-d^2)_+$, $z_s=\sqrt{(a_s-t^2)_+}$, $\theta_s=\operatorname{atan2}(t,z_s)$ and $\phi=\operatorname{atan2}(t,d)$. Integrating trial 28's edge terms from zero to $t>0$ gives, for $s>d$,

$$
\begin{aligned}
M_s&=s^3[\arctan(dz_s/(st))-\arctan(d/t)]
+d[(s^2+a_s/2)\theta_s+tz_s/2],\\
F_s&=-[3a_s^2\theta_s+tz_s(5a_s-2t^2)]/8.
\end{aligned}
$$

For $s\le d$ use $(s^3\phi,0)$. Seek $(M,F)=(M_1-M_c,F_1-F_c)$ before the common $1/(2\pi)$. Return zero for $T=0$ and $(N\phi,0)$ for $d\ge1$ before restoring signs. Multiply mass by $\operatorname{sign}(DT)$ and the first moment by $\operatorname{sign}(T)$, then take end minus start on each edge.

For $d<1$ write $a=(1-d)(1+d)$, $\delta=\min(a,u)$, $z=z_1$, $w=z_c$, $\ell=\max(d,c)$ and $h=\min(z^2,u)/(z+w)$ with $h=0$ if $z=0$. Use the radicand directly for $z^2$. Split the radius interval at $\ell$ so the part below $d$ contributes only swept angle. The angle subtraction identity gives $\theta_1-\theta_c=\arctan x$ with

$$
P=t^2+zw,\quad x=th/P,\quad Q=t^2+d^2zw+dx^2P,\quad
e=(1-d)(dzw-t^2)/Q,\quad k=(1-d)^2(1+d/2).
$$

Similarly $\arctan(dz/t)-\arctan(dw/t)-\arctan x=\arctan(ex)$. Collect the changes involving $h$ as

$$
m=\arctan(ex)+k\arctan x+dth/2,\qquad
f=th(5a-2t^2)-3a^2\arctan x.
$$

Near grazing, even these terms can cancel. When $x,|ex|<0.1$, collect linear terms using $a-P=zh$ and evaluate $L(y)=\arctan y-y$ by its alternating series from $-y^3/3$ through $y^{17}/17$.

$$
\begin{aligned}
g&=(1-d)d[(1+d)zw+x^2P]/Q,\\
m&=L(ex)+(g-dzh/2)x+kL(x),\\
f&=(2Pz^2-3azh)x-3a^2L(x).
\end{aligned}
$$

For $w>0$ rationalize the inner angle and separate the change in its radius factor using

$$
A=\operatorname{atan2}(-dt(d^2+t^2),(d^2w+ct^2)(c+w)),\qquad
B=\operatorname{atan2}(-bdtw,ct^2+d^2w^2).
$$

For $w=0$ use $A=-\arctan(d/t)$ and $B=0$. Factoring $1-\ell^3$ and $\ell^3-c^3$ gives

$$
\begin{aligned}
M&=m+\delta\frac{1+\ell+\ell^2}{1+\ell}A+B
+\tfrac32d\delta\theta_c+(u-a)_+\frac{d^2+dc+c^2}{d+c}\phi,\\
F&=-[f+\delta(3(2a-\delta)\theta_c+5tw)]/8.
\end{aligned}
$$

Omit the last mass term when $u\le a$.

Test $u=1,0.64,10^{-6},10^{-12},10^{-18}$. Continue trial 28's generator after drawing speeds. Draw 300 uniform $d$ on $[0,1)$ and put $v=\sqrt{1-d^2}$. Pair each $d$ with $v,v(1-u/2),v(1-u)$ and each $2d$ with a fresh uniform ordinate per trial value of $u$. For 64 logarithmically spaced $r$ from $10^{-18}$ to 0.1 add $(1-r,r),(r,r),(r,v)$ using the first 64 values of $v$. Against direct subtraction at 72 decimal digits on the same rounded inputs, peak absolute errors divided by $N$ over 1,392 endpoints per thickness were at most $4.82\times10^{-16}$ for mass and $4.24\times10^{-16}$ for first moment before division by $2\pi$.

Over all 65 interior centers, nodal weights divided by $N$ summed to one within $4.45\times10^{-16}$, reproduced each center coordinate within $5.56\times10^{-16}$ and had minimum at least $-1.36\times10^{-16}$. At $u=10^{-18}$ assembly and projection onto 256 modes took 173 to 254 $\mu$s per center across measurements (seven-run Python medians, one OpenBLAS thread).

Repeat the high-precision comparison through triangle assembly at every eighth center including both ends, corner node 0 and that node plus $(0.1,-0.13)$. Across all five thicknesses the peak absolute nodal discrepancy divided by $N$ was $2.78\times10^{-16}$ and peak relative Euclidean modal error was $1.66\times10^{-15}$ rounded up. The offset patch retained 0.23338568 of the load at $u=1$ and 0.24398284 at $10^{-18}$ without renormalization. The reference shares the rounded geometry and analytic primitives, so this checks cancellation and assembly accuracy on this mesh. It does not bound geometry errors or establish a physical rule for contact beyond the mesh.

Small absolute error can still erase a sliver of contact. At $u=1$, the triangle $(d,2),(d,-2),(3,0)$ with $d=1-10^{-10}$ intercepted the cap to the right of $d$. Integrating the chord load $3(1-x^2)/4$ from $d$ to 1 gives $(1-d)^2(2+d)/4\approx7.5\times10^{-21}$. The edge sum returned zero through cancellation.

#### 31. Closing the loop with a uniform displacement history

**Core Idea.** Trial 24 gives the work of a monotone move before committing it. Divide by the move to obtain the mean force for trial 29's implicit panel. One scalar history suffices when every point sees the same displacement increment.

Keep trial 29's oscillators and drive but fix $g_i=(2b-1)\cos(0.73i)$. Start from rest with zero contact state. Write $\delta$ for panel duration and use trial 29's $a,r$ with half-step $\delta/2$. Iterate

$$
\Delta u=\Delta X+\delta g^T(a-r\bar F),\qquad
\bar F=(\Delta E+H)/\Delta u.
$$

Initialize with the old force. Use that force for a zero move and clamp the quotient between the two endpoint forces against roundoff. Stop when successive displacement estimates differ by less than $2\times10^{-14}$, rejecting failure after 12 iterations. Commit once and advance with $\bar v=a-r\bar F$. Input work is $\bar F\Delta X$.

Separately project the endpoint traction onto nonaffine modes. Cache a vector per stack prefix. When a new front at $h=f$ replaces slope $d$ by $\sigma=\operatorname{sign}(\Delta u)$, add $(\sigma-d)P(f)$ to the surviving prefix using trial 26 at zero center and all 64 wave numbers. For full replacement use $d=0,f=1$ and an empty prefix. Multiply componentwise by $g$ for output. Only $g\bar F$ drives the oscillators. Feeding this diagnostic projection back would require a matching spatial velocity law.

At 4,096 panels the maximum was three iterations and six pieces. The arrays for 64 pieces including projections occupied 35,840 bytes. Trial 24's nested path rejected piece 65 without changing state. Seven-run Python median time including diagnostics was 117.51 $\mu$s per panel with one OpenBLAS thread. Input work 1.67515467 split into heat 0.27209109, damping 0.60840545, modal energy 0.78583944 and contact storage 0.00881869. Peak cumulative imbalance was $2.87\times10^{-13}$.

Compare 512 equally spaced panel endpoints excluding time zero. Direct clipping at 8,192 uniform $x$ midpoints with diagnostic loads $g_i\langle y\cos(K_i x)\rangle$ gave peak absolute differences of $1.05\times10^{-8}$ in force and $1.22\times10^{-8}$ in projected load. Replacing that projection by $gF$ gave 0.82825 load error. Against the stack at 32,768 panels, peak absolute force and modal velocity differences were 0.00002203 and 0.00003027. Exact integration of each piece still leaves time discretization error.

#### 32. Feeding spatially varying triangle velocities into sliders

**Core Idea.** Use the same matrix to sample modal velocities and return slider forces by transposition. This balances power for either of two slider laws. Their traction distributions and heat differ.

Fix trial 28's patch at center index 32. Let $\Phi$ contain the first 64 nodal traces with the first 32 negated. Use trial 29's drive and oscillators from rest. For $u_j=j/M$, $j=1,\ldots,M$, let $\Delta$ denote current minus previous grid value starting from $u_0=0$. Construct limits $h_j$, stiffness weights $w_j$ and rows $G_j$ as follows.

- **Reduced foundation (MDR).** Let $S(u)$ be trial 30's vector of shell weights with $S(0)=0$. Set $B_j=M\Delta S_j$, $k_j=-M\Delta(1-u_j)^{3/2}$ and append zero to both sequences. Use $h_j=u_j$, $w_j=k_j-k_{j+1}$ and $G_j=(B_j-B_{j+1})\Phi/w_j$. The differences project a piecewise linear foundation state through its changes in slope.
- **Independent physical annuli.** In normalized patch coordinates set $u=1-r^2$. Let $L_j$ integrate trial 28's nodal basis against $3\sqrt u/(2\pi)$ on $u_{j-1}<u\le u_j$. Difference concentric disks cut from the same outer Hertz profile. In trial 28's edge integrals for the disk $u\ge u_j$, replace $z^3$ by $\max(z^3,u_j^{3/2})$ in mass and by $(z^3-u_j^{3/2})_+$ in moment. Use $m_j=\Delta u_j^{3/2}$, $w_j=1.5/M$, $h_j=m_j/w_j$ and $G_j=L_j\Phi/m_j$. Each ring carries a constant fraction $y_j/h_j$ of its local Hertz limit.

For either law start at $y=0$. From trial 29's free velocity $a$, iterate componentwise clipping and modal feedback with panel duration $\delta$,

$$
\begin{aligned}
l&=\Delta X+\delta G\bar v,\qquad y'=\operatorname{clip}(y+l,-h,h),\qquad p=y+l-y',\\
\bar y&=y+(l-p^2/l)/2,\qquad
\bar v=a-\frac{\delta}{2A}G^T(w\bar y).
\end{aligned}
$$

Take $p^2/l=0$ at zero increment. Require maximum velocity change below $10^{-14}$ within 20 iterations. Advance as in trial 29. Endpoint force is $w^Ty'$, storage $w^T(y')^2/2$, panel heat $w^T(h|p|)$ and work $(w^T\bar y)\Delta X$.

| Law at $M=64$, 4,096 panels | Work | Heat | Damping | Modal energy | Storage | Peak cumulative imbalance |
|---|---:|---:|---:|---:|---:|---:|
| MDR | 2.38396999 | 0.86493279 | 0.52348038 | 0.94619853 | 0.04935829 | $1.77\times10^{-12}$ |
| Independent annuli | 2.29646717 | 0.64954525 | 0.58334168 | 1.01728078 | 0.04629945 | $9.84\times10^{-13}$ |

At trial 31's sample times compare peak absolute differences in force / modal velocity. Reassemble the weights independently using trial 28's 96-point chord quadrature, clipping the chord to each disk for the annuli. Compare separately with each law's own $M=512$ solution. Timings are seven-run Python medians with one OpenBLAS thread, using 2,048 panels for timing and omitting traction monitoring.

| Law at $M=64$ | Chord comparison | Grid comparison | Setup | Per panel |
|---|---:|---:|---:|---:|
| MDR | $1.41\times10^{-14}$ / $3.06\times10^{-15}$ | 0.00009569 / 0.0001582 | 11.73 ms | 58.75 $\mu$s |
| Independent annuli | $1.45\times10^{-15}$ / $3.22\times10^{-15}$ | 0.0006085 / 0.0001467 | 8.06 ms | 59.58 $\mu$s |

Reconstruct trial 24's traction with slopes $M(y_j-y_{j-1})$ and $y_0=0$. Across panel endpoints and nonzero knots $u_j$, peak $|\tau|/\sqrt{u_j}$ reached 1.00228031 at $M=64$ and 1.00234146 at 512. Clipping foundation values therefore failed to enforce the physical Coulomb bound. Independent annuli enforce it by construction but omit elastic coupling between rings.

#### 33. Releasing a preloaded patch into one radial mode

**Core Idea.** A passive release can violate the Coulomb bound even with continuous time and exact spatial integration. Constraining the physical traction changes the heat released.

Use the radial mode shape $r^2$ and start at full positive traction with stored energy 0.4. Release into a unit oscillator at rest on $0\le t\le1$ with no external work. In trial 24's foundation coordinates the corresponding velocity weight is $2x^2$. For increasing oscillator displacement $s$,

$$
y=\max(-h,h-2sx^2),\qquad
s''+0.04s'+s=G=\langle 2x^2y\rangle=-0.4+0.8(1+s)^{-3/2}.
$$

The slope changes at $x=(1+s)^{-1/2}$. Trial 24's reconstruction gives center traction $2\sqrt{1+s}-1$, above the unit limit for every $s>0$. Integrate with DOP853, absolute tolerance $10^{-14}$ and relative tolerance $10^{-12}$, accumulating $0.04(s')^2$ for damping. Apply 12-point Gauss integration on each side of the break for storage and heat $\langle h(y-h+2sx^2)\rangle$. At time 1, $s=0.16521306$, center traction was 1.1589006974 and heat was 0.0008618262. Storage, heat, oscillator energy and damping summed to 0.4 within $1.23\times10^{-15}$.

For comparison couple physical rings through a dense compliance matrix. On $t_j=j/M$ in squared radius let $\alpha_j$ be the signed fraction of the Hertz limit in ring $j$, initially one. Define $z_j=\operatorname{clip}((t_j-x^2)/h,0,1)$ and difference across ring edges,

$$
B_j=\frac{2h}{\pi}\Delta[\arcsin\sqrt{z_j}+\sqrt{z_j(1-z_j)}],\quad
K_{ij}=\langle B_iB_j\rangle,\quad
g_j=-\Delta(1-t_j)^{3/2}+0.6\Delta(1-t_j)^{5/2}.
$$

Use 24 Gauss points per interval between successive $\sqrt{t_j}$ for $K$. Unlike trial 32's independent annuli, changing one fraction now changes elastic displacements on other rings. With step $\delta$, velocity $v$ and $d=1+0.04\delta+\delta^2$, solve

$$
L=K+\delta^2gg^T/d,\quad f=K\alpha-\delta g(v-\delta s)/d,\quad
\alpha'=\arg\min_{|a_j|\le1}\left(a^TLa/2-f^Ta\right).
$$

Fix active fractions at their limits and solve the free linear system. Update the active set from components of $\alpha'+(f-L\alpha')/\operatorname{diag}(L)$ exceeding $1+10^{-12}$ in magnitude until unchanged. Advance $v'=[v+\delta(g^T\alpha'-s)]/d$, $s'=s+\delta v'$ where primes here denote the next step. Accumulate heat $\|f-L\alpha'\|_1$ and damping $0.04\delta(v')^2$. Backward Euler also removes

$$
\frac12[(\Delta\alpha)^TK\Delta\alpha+(\Delta v)^2+(\Delta s)^2]
$$

per step. Track this loss separately from heat. At 256 rings and 1,024 steps, the final center fraction was one, heat was 0.0308768085 and numerical loss was 0.00007393987. Including that loss, final storage $\alpha^TK\alpha/2$, oscillator energy, heat and damping closed the initial balance within $6.44\times10^{-15}$. At 128 rings and 4,096 steps heat was 0.0308727072. The box constraint bounds traction throughout each ring. The residual tests slip against ring averages, so it cannot establish the pointwise slip law inside a ring.

#### 34. Coupling physical rings to 64 radial modes through eight reversals

**Core Idea.** Trial 33's active set can enforce the friction law on ring averages during reversals. A separate reconstruction tests how much slip inside each ring this averaging hides.

Start trial 29's drive and oscillators with zero contact state. Write $\kappa_i$ for its wave numbers and $c_i=(2b-1)\cos(0.73i)$ for the signed amplitudes. Fix the patch and use radial traces $\phi_i(r)=c_iJ_0(\kappa_i r)$. With trial 33's basis and compliance set $m_j=-\Delta(1-t_j)^{3/2}$ and $G_{ji}=\langle B_j c_i\cos(\kappa_i x)\rangle$. Integrate on each foundation interval with 16 Gauss points mapped from $z\in[-1,1]$ to fractional position $(1+\sin(\pi z/2))/2$.

For duration $\delta=2h$ use trial 29's $A,a$. Solve trial 33's box problem with

$$
R=h^2G\operatorname{diag}(1/A)G^T,\quad L=K+R,\quad
f=(K-R)\alpha+m\Delta X+\delta Ga.
$$

Reuse the free Cholesky factor while the active set stays fixed. With $\bar\alpha=(\alpha+\alpha')/2$ advance as in trial 29 using $\bar v=a-h(G^T\bar\alpha)/A$. The slip residual $p=f-L\alpha'$ equals $m\Delta X+\delta G\bar v-K\Delta\alpha$. Midpoint work $(m^T\bar\alpha)\Delta X$ therefore charges $\bar\alpha^Tp$ to heat. The endpoint law instead gives $(\alpha')^Tp=\|p\|_1$.

At 64 rings and 4,096 panels, work 2.92237873 split into midpoint heat 0.99947017, damping 0.78725751, modal energy 1.10068668 and storage 0.03496437. Peak cumulative imbalance was $2.83\times10^{-13}$. Midpoint heat fell short of the endpoint sum by $7.02\times10^{-6}$, down from $2.85\times10^{-5}$ at 2,048 panels. The solve took at most six iterations. Without monitoring, seven-run Python medians were 2.65 ms for setup and 45.7 $\mu$s per panel over 2,048 panels.

The peak ring gap $(|p_j|-\alpha'_jp_j)/(m_j\delta)$ was $4.43\times10^{-13}$. To test locally, replace $p_j/m_j$ by

$$
l(r)=\Delta X+\delta\phi(r)^T\bar v-
\frac2\pi\int_0^{\pi/2}B(r\sin\theta)^T\Delta\alpha\,d\theta.
$$

Split at ring boundaries in foundation coordinates and use the same mapping with 12 Gauss points. At four uniform squared-radius midpoints per ring the peak $(|l|-\alpha'_jl)/\delta$ was 0.07893. Doubling quadrature order changed it by less than $4\times10^{-13}$, but using 16 probes per ring raised it to 0.08064. With four probes the peak fell from 0.16464 at 16 rings to 0.03956 at 256. These samples give no upper bound between probes.

Direct integration of $\phi$ against Hertz load with 24 points per ring in $\sqrt{1-r^2}$ reproduced $G$ within $2.43\times10^{-16}$. At trial 31's sample times compare peak absolute endpoint force and velocity differences and the absolute final midpoint heat difference.

| Change from 64 rings and 4,096 panels unless indicated | Force | Velocity | Heat |
|---|---:|---:|---:|
| Bounded least squares on the Cholesky factor, both at 512 panels | $3.94\times10^{-14}$ | $3.63\times10^{-14}$ | $1.97\times10^{-13}$ |
| 32 Gauss points | $4.89\times10^{-15}$ | $3.34\times10^{-15}$ | $5.45\times10^{-15}$ |
| 65,536 panels | 0.00001047 | 0.00003588 | 0.00002177 |
| 512 rings | 0.00008130 | 0.00002016 | 0.00011062 |

#### 35. Testing momentum, power and local friction on two free planar bodies

**Core Idea.** Applying equal and opposite tractions at common points preserves momentum even with an incorrect friction law. Test the traction limit and slip direction separately.

Use a fixed unit disk with independent shear springs of stiffness 6, initially unloaded. Keep their history at fixed spatial points as the bodies move. In planar position and angle coordinates start with

$$
x=(-0.5,0.18,0.2,0.37,-0.33,-0.6),\quad
v=(0.61,-0.14,1.15,-0.21,0.31,-0.49),\quad
M=\operatorname{diag}(1,1,0.56,1.4,1.4,0.81).
$$

Use $n$ uniform midpoints in $u=\sqrt{1-r^2}$ and $4n$ uniform angular midpoints around the disk. Each point $z$ has normalized area weight $w=2u/(4n^2)$ and traction limit $c=1.5u$. Let $J$ rotate by a positive quarter turn. At midpoint centers $x_A,x_B$ define $B_z\bar v$ as the difference A minus B of point velocities $\bar v_i^{\rm lin}+\bar\omega_i J(z-x_i)$. For uniform panels on $[0,1]$ solve

$$
d_z=\delta B_z\bar v,\quad T'_z=\operatorname{proj}_{\|T\|\le c}(T_z+6d_z),\quad
P=\sum_z w B_z^TT'_z,\quad v'=v-\delta M^{-1}P.
$$

Start with $\bar v=v$, recompute midpoint positions from $x+\delta\bar v/2$ and iterate $\bar v=(v+v')/2$ to maximum change below $10^{-14}$ within 25 iterations. Advance $x$ by $\delta\bar v$. With $p=d-\Delta T/6$, spring storage is $\sum w\|T'\|^2/12$, panel heat is $\sum w T'\cdot p$ and the endpoint traction removes another $\sum w\|\Delta T\|^2/12$ numerically.

At $n=8$ and 256 panels the peak linear momentum change was below $5.0\times10^{-16}$ and angular momentum change below $4.45\times10^{-15}$ about each of $(0,0),(3.2,-7.1),(-8.4,0.31)$. Peak power discrepancy between $P^T\bar v$ and $\sum w T'\cdot d/\delta$ was $4.45\times10^{-16}$ rounded up. All three projections below balanced energy within $1.23\times10^{-15}$ including numerical loss. Evaluate the peak gap $|c\|p\|-T'\cdot p|/\delta$ against the original limit throughout.

| Projection | Peak traction ratio | Peak gap | Heat | Numerical loss |
|---|---:|---:|---:|---:|
| Disk | 1 | $1.35\times10^{-14}$ | 0.587511 | 0.002335 |
| Clip each component to $[-c,c]$ | $\sqrt2$ | 0.72474 | 0.554003 | 0.002844 |
| Disk of radius $0.65c$ | 0.65 | 0.76084 | 0.522156 | 0.001542 |

With the original disk, 4,096 panels reduced numerical loss to 0.000147 and gave heat 0.589290. At 256 panels compare 64 evenly spaced endpoints with $n=64$. Raising $n$ from 8 to 32 reduced peak velocity error from 0.00433 to 0.000206 and force error from 0.01042 to 0.000753.

Move the probes to quarter cells in $u$ and three-quarter cells in angle, preserving each spring's traction fraction. The peak gap was 0.23057 at $n=8$ and 0.11826 at 32. Instead replay each body's midpoint motion with fresh histories on a separate $n=48$ grid at angular cell fraction 0.427. The gap stayed below $1.53\times10^{-14}$, but the replayed forces and moments differed from those driving the bodies. Peak power discrepancy fell from 0.00885 to 0.000569 as the driving grid grew from 8 to 32. Local consistency under replay leaves a quadrature error in the feedback. This test omits patch transport and elastic coupling between springs.

#### 36. Following two slip fronts during passive release

**Core Idea.** In trial 33's release, positive slip near the center accounts for most of the heat. Test a self-similar sticking annulus between that core and a rim slipping in the opposite direction.

Write $t=r^2$ for squared radius and use dots for time derivatives. Normalize traction $\tau$ to limits $\pm\sqrt{1-t}$, initially at the positive limit. Assume the sticking interval is $ab<t<b$ with constant $a$ and $b=e^{-w}$ decreasing from one. Seek the traction decrease per unit oscillator displacement $s$ as

$$
-\partial_s\tau(t)=\sqrt b\,Q(t/b),\qquad
Q(z)=\frac{h(X(z))}{\sqrt{1-X(z)^2}},\qquad
X(z)=\frac{z-a}{\ell}-1,\quad \ell=(1-a)/2,
$$

with $Q=0$ outside $(a,1)$. For $z(\theta)=a+\ell(1+\cos\theta)$ the elastic displacement decrease per unit $s$ at $t=by$ is $bV(y)$, where

$$
V(y)=\frac{4\ell}{\pi^2}\int_0^\pi
\frac{\mathcal K(1-m)}{U}h(\cos\theta)\,d\theta,\qquad
U=\sqrt y+\sqrt{z(\theta)},\quad m=\left(\frac{y-z(\theta)}{U^2}\right)^2.
$$

Here $\mathcal K$ is the complete elliptic integral of the first kind with parameter argument. Sticking requires $V(y)=y$ on $[a,1]$. The inner front leaves the traction at its initial limit, so cancel the inner singularity with $h(-1)=0$.

**Logarithmic collocation.** Use $x_i=\cos(\pi(i+1/2)/n)$, $i=0,\ldots,n-1$. At $y_i=a+\ell(1+x_i)$ and source $y_j$, form $U,m$ as above. Split the kernel with $B=2\mathcal K(m)/\pi$, $C=\mathcal K(1-m)+B\log\sqrt m$, setting $B=1,C=\log4$ on the diagonal. Integrate the logarithm against Chebyshev polynomials $T_k$ using

$$
L_{ij}=\log2+2\sum_{k=1}^{n-1}T_k(x_i)T_k(x_j)/k,\qquad
A_{ij}=\frac{4\ell}{\pi n U}\left[C+B\left(L_{ij}+\log(U^2/\ell)\right)\right].
$$

Solve $A h_{\rm nodes}=y$, interpolate $h=\sum_{k=0}^{n-1}h_kT_k$ and find the zero of $h(-1)$ by Brent's method on $[0.1,0.8]$ with absolute tolerance $10^{-14}$. At $n=16$ this gave $a=0.708873778742067$. Integrating the tangent against unity and squared radius gives total and modal force slopes

$$
\frac{dF}{ds}=-C_F b^{3/2},\quad C_F=\frac{3\pi\ell}{2}h_0=1.13448596487950,\qquad
\frac{dG}{ds}=-C_G b^{5/2},\quad C_G=\frac{3\pi\ell}{2}[(1-\ell)h_0+\ell h_1/2]=1.05626016432021.
$$

**Front motion.** At the outer front the accumulated decrease must equal twice the initial limit. For $S=ds/dw$ this gives a Volterra equation on $0<w\le0.16<-\log a$,

$$
\int_0^w e^{u/2}Q(e^{-u})S(w-u)\,du=2\sqrt{e^w-1}.
$$

Substitute $u=wp^2$, divide by $2\sqrt w$ and integrate over $0<p<1$ with $k$ Gauss points. Solve for the degree $n-1$ Chebyshev expansion of $S$ by collocating at $w_i=0.08(1+x_i)$. At $(n,k)=(16,96)$, checking 513 equally spaced positive $w$ values with 80 Gauss points gave minimum $S=1.06626$ and maximum relative saturation residual $1.67\times10^{-15}$.

**Heat and motion.** The signed slip per unit $s$ is $b[V(y)-y]$. Weight it by the positive limit across the core to obtain $I$ and across the entire patch to obtain $J$. The rim contributes $I-J$ to heat because its traction is negative.

$$
I=\frac32 b^2\int_0^a\sqrt{1-by}\,[V(y)-y]\,dy,\quad
J=C_F b^{3/2}-C_G b^{5/2}/2-0.4,\quad
\dot H=(2I-J)v.
$$

Use $y=a(1-p^2)$ for $I$. To evaluate $V$, split the angle interval at $\theta_*=\arccos(\operatorname{clip}(X(y),-1,1))$ and map $\theta=\theta_*+(\theta_{\rm end}-\theta_*)p^4$ toward either end. Use $k$ Gauss points per integral on $[0,1]$. Integrate trial 33's oscillator and damping with the same DOP853 tolerances, $\dot w=v/S(w)$, $\dot s=v$, $\dot G=-C_G b^{5/2}v$ and $G(0)=0.4$.

At time one, $w=0.14356382$, $ab=0.61407291$, $b=0.86626552$, $s=0.16702951$, $v=0.27718842$ and $G=0.25253402$. Of heat 0.030871525117844, the core supplied 0.030136076623480. Changing $(n,k)$ to $(8,24)$ or $(24,128)$ changed heat by less than $2\times10^{-14}$. Direct rim integration using $y=1+(1/b-1)p^2$ gave a less accurate check of $J$. The final absolute signed rate discrepancy fell from $6.32\times10^{-7}$ at 24 points to $1.03\times10^{-8}$ at 96.

**Independent checks.** Recover $\tau(t)=\sqrt{1-t}-\int_0^w e^{-u/2}Q(te^u)S(u)\,du$. At 1,025 equally spaced points across the final sticking annulus the traction fraction decreased from one to within $5\times10^{-12}$ of minus one. On 512 uniform samples on each side excluding the fronts, $V(y)-y$ was positive on $[0,a)$ and negative on $(1,e^{0.16}]$.

Reconstruct the foundation state $Y(x)=(2/\pi)\int_{x^2}^1\tau(t)/\sqrt{t-x^2}\,dt$. Integrate the initial state analytically as $1-x^2$. For the decrease integrate history up to $\min(w,-\log x^2)$, splitting where $x^2e^u=a$. In the inner Abel integral use $t=e^{-u}z(\theta)$ and $\theta=\arccos(\operatorname{clip}(X(x^2e^u),-1,1))(1-p^2)$. Split the final $x$ integral at $\sqrt{ab},\sqrt a,\sqrt b$ and use 48 Gauss points per interval with fractional position $\sin^2(\pi p/2)$ for $x$, history and $p$. This gave $E=\langle Y^2\rangle/2=0.3153683088091276$ and $\langle2x^2Y\rangle$ within $1.12\times10^{-16}$ of $G$. With damping $D=0.001394026747707$, the absolute balance error $|E+H+D+(s^2+v^2)/2-0.4|$ was $2.67\times10^{-15}$ rounded up.

Trial 33's independent 512-ring solve gave heat 0.03087422824174 and 0.03087290254394 at 2,048 and 4,096 panels. First-order time extrapolation gave 0.03087157684613, about $5.17\times10^{-8}$ above the moving-front result. These numerical checks support the assumed branch for this monotone release. They neither prove the inequalities everywhere nor establish that the fronts retain this form after a reversal.

#### 37. When nested reversals restore the traction field

**Core Idea.** A reversal can move an interior slip front as well as the rim. Test a formula that tracks only rim slip against two different initial fields.

Prescribe $s$ in trial 33's ring problem. Use trial 34's 16-point quadrature and masses, $L=K$, $f=K\alpha-g\Delta s$, $F=m^T\alpha$, $G=g^T\alpha$ and midpoint heat $\bar\alpha^T(f-K\alpha')$. If the active set fails to settle in 100 iterations, use bounded least squares on the Cholesky factor with tolerance $10^{-14}$ and restart the active set.

**Reversing trial 36.** Start at the positive limit and advance from zero to $s_*=0.16702951$, then to $s_*-0.08$ and back to $s_*$. With 512 rings and 1,024 equal steps per leg, two intervals reached the positive limit at the turn, $0.412109375<t<0.712890625$ and $0.92578125<t<1$. Relative to the first visit to $s_*$, the return gave

$$
\Delta F=-0.000888517109,\quad \Delta G=0.00005133661,\quad
H_{\rm loop}=0.0011362747843,\quad \max|\Delta\alpha|=0.11590.
$$

Halving the step count changed each of the first three quantities by less than $3.1\times10^{-9}$. The ring edges approximate the fronts. At $t=0.60$ trial 36 still has $\alpha=1$, so adding the rim solution below for $d=0.08$ would give the impossible fraction 1.05023.

**A field with room for the reversal.** Manufacture $\alpha_0(t)=\operatorname{clip}(4-8t,-1,1)$. Alternate decreases and increases of $s$ starting at zero, with successive widths $(0.08,0.06,0.04,0.02,0.02,0.04,0.06,0.08)$. For distance $d$ traveled on a leg set $b=1/(1+d)$ and add the following traction increment on a decrease, subtracting it on an increase.

$$
D(t,d)=2\left[\sqrt{1-t}-\frac{\sqrt{(b-t)_+}}{b}\right],\qquad
\partial_d D=\begin{cases}(2t-b)/\sqrt{b-t}&t<b,\\0&t>b.\end{cases}
$$

Trial 36's Abel integral of this derivative gives $2x^2$ for $x^2<b$ and zero beyond. Thus the elastic displacement rate on a decrease is

$$
e(t)=\frac{4t}{\pi}\int_0^{\arcsin\sqrt{\min(1,b/t)}}\sin^2\theta\,d\theta.
$$

The slip rate $t-e(t)$ vanishes inside and is positive on the rim. Both rates reverse sign on an increase.

To check the bound throughout each leg, cancel adjacent equal widths. The remaining widths decrease, so their alternating sum of $D$ integrates $\partial_dD$ over disjoint intervals in $[0,0.08]$. For $b_{\min}=1/1.08$ and $t\le0.625$ this gives

$$
|\alpha-\alpha_0|\le\frac{0.08}{\sqrt{(b_{\min}-0.625)(1-0.625)}}<0.239.
$$

The increment is nonpositive below $b_{\min}/2$ and nonnegative above $0.5$. Between those points the initial fraction lies between zero and 0.30. For $t>0.625$ the initial fraction is $-1$ and the derivative is nonnegative, with total available increment at most $2\sqrt{1-t}$. On the current slipping rim every preceding uncancelled width also saturates $D$, giving exactly the required alternating fraction $+1,-1$.

Integrating $D$ against $3/2$ and $3t/2$ gives the two load increments. Weighting the slip magnitude by $3\sqrt{1-t}/2$ gives heat rate $0.4-b^{3/2}+0.6b^{5/2}$. Hence

$$
F_d=2(1-\sqrt b),\quad G_d=0.8(1-b^{3/2}),\quad H_d=0.4d-F_d+G_d/2.
$$

Cancel load increments in pairs but add heat on every leg. The exact cycle heat $2\sum_{d\in\{0.02,0.04,0.06,0.08\}}H_d$ is approximately 0.000354939060198. At 4,096 midpoints in $t$ and 32 equal advances per leg, 16-point Gauss integration gave peak fraction magnitude one and slip gap below $2.23\times10^{-16}$.

With midpoint samples of $\alpha_0$, 512 rings and 128 steps per leg, peak turn errors in $F,G,H$ relative to the initial state were $5.74\times10^{-7},1.12\times10^{-6},1.27\times10^{-8}$ rounded up. Separately, loading from the positive limit to $s=0.75$ before the sequence with 512 steps per leg gave loop heat 0.000354967822 and both return load errors below $3.24\times10^{-14}$. This second preparation has only numerical support.

A stack of four widths emptied after each of 10,000 cycles, accumulating heat 3.549390602. Attempting a fifth nested width of 0.01 after the first four left the stack and heat unchanged and raised overflow. This representation requires space for the deepest open nesting and covers only the tested class of nested strokes.

#### 38. Refining rings where their averaged slip hides a violation

**Core Idea.** Solve trial 34 on groups of rings and test the individual rings before accepting each panel. Compare accuracy at similar running time as well as similar numbers of unknowns.

Start with $M$ uniform parents in squared radius, each covering four fine rings. Let $P$ repeat each group fraction on its constituent rings. With trial 34's fine matrices solve the box problem for $a$ using $P^TLP,P^Tf$ and form

$$
\alpha'=Pa,\quad p=f-L\alpha',\quad
\eta_j=\frac{|p_j|-\alpha'_jp_j}{m_j\delta}.
$$

Split every unsplit parent with any $\eta_j>0.16/M$ and repeat the panel until no further split is requested. For the next panel merge only siblings all at the same signed limit. Both operations preserve the old fine fractions exactly. Rebuild the grouped matrix on changes and initialize active signs from those limits.

Use 4,096 panels and a uniform 512-ring reference. Compare peak absolute component errors at 512 equally spaced endpoints and the final midpoint heat error. Sample trial 34's local gap at four midpoints per fine ring. Timings are seven-run Python medians without monitoring.

| Mesh | Mean unknowns | Setup (ms) | Panel ($\mu$s) | Local gap | Force error | Velocity error | Heat error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform 74 | 74 | 2.47 | 36.40 | 0.07426 | 0.00006471 | 0.00001229 | 0.00001639 |
| 64 parents | 74.07 | 51.37 | 129.68 | 0.03938 | 0.00001877 | 0.00000652 | 0.00003032 |
| Uniform 208 | 208 | 34.84 | 126.59 | 0.04384 | 0.00001079 | 0.00000161 | 0.00000106 |
| Uniform 256 | 256 | 52.74 | 182.13 | 0.03956 | 0.00000484 | 0.00000072 | 0.00000229 |

The 64-parent solve peaked at 82 unknowns with 773 assemblies. Transfer changed storage by at most $1.12\times10^{-16}$ and peak cumulative imbalance was below $3.08\times10^{-13}$. On accepted groups use $P^Tp$ and $P^Tm$ in the gap and sum $\|P^Tp\|_1$ for endpoint heat. The peak group gap was $4.88\times10^{-13}$ and endpoint heat exceeded midpoint heat 0.999389862 by $6.93\times10^{-6}$. Taking absolute values before grouping counts opposing residuals within one group separately.

For 32 parents the peak fine-ring gap was 0.00499982. Changing the local probes to fractions $(j+0.37)/12$, $j=0,\ldots,11$, with 16-point quadrature raised the sampled local gap from 0.05570 to 0.05724. Tightening the split tolerance from 0.005 to 0.001 with the original probes gave 0.05600 at 61.43 mean unknowns. Refinement controls averages and leaves variation within the finest rings unresolved. Dense fine matrices still require quadratic storage. At similar panel cost the adaptive run improved the sampled local gap over 208 uniform rings while losing accuracy on all three integrated comparisons.

#### 39. Carrying shear history across a moving disk

**Core Idea.** Attach trial 35's springs to body A and move the contact disk across them. Test whether rotating the observer changes the load and how much energy interpolation removes from the springs.

Label A's material points by their initial positions $q$. At panel midpoint time $u$ let $r=q-(0.75u,0)$ and retain $\|r\|<1$ with limit $1.5\sqrt{1-\|r\|^2}$. Let $R$ rotate through A's change of angle since the start. Evaluate trial 35's relative velocity at the common world point $z=x_A+R(q-x_A(0))$. Use midpoint centers and angles and apply the spring update in A's axes with $d=\delta R^TB_z\bar v$. Rotate the updated traction back by $R$ for both bodies' loads. Keep trial 35's iteration and initial conditions.

**Two ways to carry the state.** On a fixed material lattice take square midpoints of spacing $1/n$ over the swept region $[-1,1.75]\times[-1,1]$ with weights $1/(\pi n^2)$. Start entrants unloaded, charge departing springs' stored energy to exit and clear them.

Alternatively use $2n$ midpoint angles $\theta$ on $[-\pi/2,\pi/2]$. At $r_y=\sin\theta$ use $2n$ midpoint samples across the chord with spacing $a=\cos\theta/n$ and weight $a^2/2$. Read the previous row at index $j+0.75\delta/a$, extending by zero. For bracketing tractions $L,U$ and fractional index $\lambda$ set

$$
T_0=(1-\lambda)L+\lambda U,\qquad
C=(1-\lambda)\|L\|^2+\lambda\|U\|^2.
$$

With $T$ the previous array, charge $\sum w(\|T\|^2-C)/12$ to exit and $\sum w(C-\|T_0\|^2)/12$ to interpolation loss. The latter is the weighted sum of $\lambda(1-\lambda)\|U-L\|^2/12$. Use $T_0$ as the old traction in trial 35's heat and endpoint loss.

| Method at 256 panels | Heat | Endpoint loss | Exit | Interpolation loss |
|---|---:|---:|---:|---:|
| Material 96 | 0.436088 | 0.003914 | 0.000201 | 0 |
| Material 16 | 0.436389 | 0.003924 | 0.000197 | 0 |
| Chord 16 | 0.419919 | 0.003568 | 0.003588 | 0.017205 |
| Chord 64 | 0.432068 | 0.003729 | 0.000918 | 0.004536 |

All four balanced energy within $1.67\times10^{-15}$ including these charges. Against material 96 at 64 equally spaced endpoints, peak component differences in velocity, A's force and A's moment were 0.000422, 0.001512 and 0.001807 for material 16 versus 0.004749, 0.012135 and 0.010586 for chord 16. Seven-run median panel times at $n=16$ were 231 and 242 $\mu$s respectively. At 4,096 panels material 16 gave heat 0.438616 and exit 0.0000131. For chord 8, raising the count from 256 to 4,096 reduced endpoint loss from 0.003486 to 0.000220 while interpolation loss rose from 0.029686 to 0.030477.

**Observer replay.** Replay the same midpoint motions with positions transformed by $z\mapsto Q(u)z+u(0.17,-0.24)$ for rotations of angle $\Omega u$, $\Omega=0,3.7$. Differentiate this map for velocities and add $\Omega$ to both spins. Store shear in observer axes and rotate its remapped history by A's intervening rotation including observer spin before projecting. Undo $Q$ on A's force and compare the two observers' forces and moments.

At $n=8$ and 256 panels the peak discrepancy was below $6.11\times10^{-16}$ on the moving chords. Omitting history rotation raised it to 0.93616 despite a unit peak traction ratio and gap below $1.52\times10^{-14}$. With zero disk speed and trial 35's polar grid attached to A, the corresponding discrepancies were below $2.78\times10^{-16}$ and 0.54532. This checks the contact update under replay. The prescribed footprint, choice of A as history carrier, independent springs and disposal of exit energy remain assumptions. The experiment does not determine where released energy goes in a deformable body.

#### 40. Coupling an analytic rim to interior rings during reversal

**Core Idea.** Let the rim advance by an unknown distance on each leg of trial 37's first loop. The interior can then slip independently while both regions contribute to one elastic displacement.

Split at $T=0.89$ in squared radius. Initialize $M$ uniform interior rings with the Hertz-weighted averages of trial 36's recovered fractions at $s_*=0.16702951$, clipped to $[-1,1]$. Use its $(16,96)$ front solve, 48 Gauss points for history and trial 34's mapped rule with 12 points per ring for averaging. On $T<t<1$ start at the negative limit. Use trial 37's $D$ with $\sigma=+1$ on the decrease and $-1$ on the return. Reset $q=0$ each leg and set

$$
\tau_{\rm rim}(t)=-\sqrt{1-t}+\mathbf1_{\sigma<0}D(t,q_{\rm turn})+\sigma D(t,q).
$$

Here $q_{\rm turn}$ is the first leg's final $q$. Restrict trial 33's $B,K,g$ to the interior rings. Let $Y$ be trial 36's Abel transform of the rim alone and $U=B^T\alpha+Y$. To evaluate $Y$, the transform of $\mathbf1_{t>T}\sqrt{(b-t)_+}$ for $b=1/(1+q)>T$ is $(b-z)_+$ at $z=x^2\ge T$. Below $T$ it is

$$
(b-z)\left(1-\frac2\pi\arcsin\sqrt{\frac{T-z}{b-z}}\right)-\frac2\pi\sqrt{(T-z)(b-T)}.
$$

For $h=-\Delta s=\sigma\,0.08/N$ take $A=\sigma\partial_qY$ at the predicted midpoint of $q$, using the preceding advance or $|h|$ initially. With $c=\langle BA\rangle$, $k=\langle A^2\rangle$ and $j=\langle2x^2 A\rangle$, solve

$$
p=hg-K\Delta\alpha-cd,\qquad c^T\Delta\alpha+kd=hj,\qquad q'=q+\sigma d.
$$

Apply trial 33's box condition to $\alpha'$ and $p$, eliminating the scalar $d$ with two solves on each free set. For $c,k,j$ use 16 mapped points per interior foundation interval and integrate the outer polynomials exactly. Interpolate these coefficients at 20 Chebyshev roots over $[0,0.088]$. At 33 evenly spaced checks through 0.081 the largest absolute interpolation error for 64 rings was below $1.59\times10^{-13}$.

**Local check.** At each step use trial 34's angular reconstruction of $\Delta U$ to get elastic displacement $e$. Set $l=(ht-e)/|h|$ and test $|l|-\alpha'l$ with the endpoint fraction in each region. Compare the peak gap in each region and the peak integral weighted by $1.5\sqrt{1-t}$. Use four midpoints per ring and 256 extra midpoints for the analytic rim, with 12-point angular quadrature. The uniform control uses four per full-disk ring and trial 37's numerical preload. Timings are seven-run Python medians for the loop excluding preparation and probes.

| Method at 256 steps per leg | Step ($\mu$s) | Interior | Rim | Weighted |
|---|---:|---:|---:|---:|
| Interior 64 and analytic rim | 65.83 | 0.01504 | 0.0008613 | 0.00015259 |
| Uniform 160 | 64.21 | 0.004993 | 0.067511 | 0.00005818 |

The hybrid kept the sampled fraction magnitude at most one. The peak ring gap $(|p_j|-\alpha'_jp_j)/(m_j|h|)$ was below $6.48\times10^{-16}$ for the linearized solve. Replacing $cd$ by $\langle B\Delta Y\rangle$ gave $1.9152\times10^{-5}$, falling to $7.28\times10^{-6}$ at 512 steps per leg. With 12 interior probes per ring and 16-point quadrature the peak interior point gap grew to 0.02470 at 256 steps and 0.04913 at 512. The peak is sensitive to both sampling and step size.

**Loop check.** Estimate heat as $\sum hG_{\rm mid}-\Delta\langle U^2\rangle/2$, using mean ring fractions and the actual midpoint in $q$ for the rim. At 64 rings and 256 steps per leg the fitted distances were 0.08057353 and 0.07980368. Heat was 0.001132850 versus 0.001141448 from independently summing the weighted probe values of $|l||h|$. At 128 rings these gave 0.001135146 and 0.001137923.

At 256 and 512 interior rings the return $\Delta G$ was 0.000048617 and 0.000048631 respectively, still below trial 37's uniform 512-ring value 0.000051337. At 512 interior rings $\Delta F=-0.000890408$ and heat was 0.001136596. The rim formula alone would give fraction 1.05023 at $t=0.60$ on the turn. Coupling corrects that overshoot, but the remaining load difference and local gaps limit the evidence for a single rim coordinate.

#### 41. Interpolating bounded traction fractions across rings

**Core Idea.** A convex combination of bounded coefficients respects the traction limit. Test how much the choice of weights restricts slip in trial 34.

On a cell $[a,b]$ in squared radius interpolate adjacent coefficients with weights $(r,1-r)$. Use $r=(b-t)/(b-a)$ for linear interpolation and

$$
r=\sqrt{\frac{(b-t)(1-a)}{(b-a)(1-t)}}
$$

for the local square-root basis. Hold the last cell constant. For the quadratic variant use $(r^2,2r(1-r),(1-r)^2)$ with the square-root coordinate, sharing endpoints and again holding the last cell constant. This gives $2M-1$ coefficients on $M$ cells. For a global alternative take differences across consecutive knots $b$ of $\sqrt{(b-t)_+/(1-t)}$. Its support extends inward to the center.

For each weight $P_j(t)$ use trial 36's Abel transform of $P_j(t)\sqrt{1-t}$ as $B_j$. Use $m_j=\langle B_j\rangle$ with trial 34's $K,G$ and box solve. Reconstruct the fraction as $P^T\alpha'$ at the probes. For the global basis the foundation weights are differences of $(b-x^2)_+$. Direct integration of $m,G$ with 32 mapped points per physical interval exposed an inconsistent global probe reconstruction. With the square root applied before differencing, both direct checks agreed within $4.52\times10^{-17}$ at 128 cells. The corrected peak gap occurred at $t=0.73486328125$.

Use trial 38's 4,096 panels, 512-ring reference and error measures. Sample the local gap at the same 1,024 uniform midpoints for every row. For grading, map uniform knots by linear interpolation from $(0,0.05,0.13,0.28,0.65,0.84,1)$ to $(0,0.2,0.3,0.4,0.65,0.8,1)$. Timings are seven-run Python medians without monitoring.

| Basis and cells | Setup (ms) | Panel ($\mu$s) | Gap | Force error | Velocity error | Heat error |
|---|---:|---:|---:|---:|---:|---:|
| Constant 128 | 12.27 | 54.87 | 0.05781 | 0.00002390 | 0.00000575 | 0.000000409 |
| Local 128 | 22.59 | 55.42 | 0.07219 | 0.00002260 | 0.00000718 | 0.000000382 |
| Graded local 128 | 22.36 | 57.18 | 0.06056 | 0.00003244 | 0.00000401 | 0.000005094 |
| Linear 128 | 22.94 | 57.06 | 0.06920 | 0.00001921 | 0.00000338 | 0.000004523 |
| Quadratic 64 | 6.03 | 58.52 | 0.10664 | 0.00004082 | 0.00000719 | 0.000047043 |
| Global 128 | 5.67 | 93.12 | 0.05274 | 0.00811991 | 0.00623096 | 0.024739258 |

The local gap fell from 0.10334 through 0.07219 to 0.05910 at 64, 128 and 192 cells. Clustering knots at the rim with $t=1-(1-u)^2$ raised the 128-cell gap to 0.08810. At uniform knots, shifting probes to $(j+0.37)/1536$ for $j=0,\ldots,1535$ with 16-point angular quadrature gave 0.07377. Doubling assembly order from 16 to 32 changed sampled loads, velocities and heat by less than $4.0\times10^{-15}$ for local 128.

For local 128, work 2.92228738 supplied midpoint heat 0.99935916, damping 0.78726335, oscillator energy 1.10069508 and contact storage 0.03496979. Across the table the peak imbalance was below $3.17\times10^{-13}$ and the peak coefficient gap below $7.10\times10^{-13}$. The global basis gave the smallest sampled maximum but a peak spatial mean gap of 0.009274 versus 0.000258 for constant rings. Its shared coefficients constrain widely separated points together. A small peak alone misses the resulting errors in the integrated response.

#### 42. Summing sticking springs and packing moving-disk history

**Core Idea.** Trial 39's relative motion gives the same translation and spin coefficients to every material point. Sum the contribution of points guaranteed to stick during midpoint iteration and retain the full vector projection elsewhere.

In A's axes set $z_q=J(q-x_A(0))$, $C_q=[I\ \ z_q]$ and $b=R^TJ(x_A-x_B)$ at the midpoint. The unprojected traction is $T_q+C_q a$ with

$$
a=6\delta\begin{bmatrix}
R^T(\bar v_A^{\rm lin}-\bar v_B^{\rm lin})-\bar\omega_B b\\
\bar\omega_A-\bar\omega_B
\end{bmatrix}.
$$

Using the initial velocity guess, compute $a_0$ and retain as candidates all points with $\|T_q+C_q a_0\|\ge c_q-32\delta^2$. On the remaining points accumulate $\sum C_q^TT_q$ and $\sum C_q^TC_q$ once. Add the first sum and the second times $a$ to the candidates' projected force and moment sum in A's axes, then apply the common area weight. For local force $f$ and moment $M$, the world loads are $(Rf,M)$ and $(-Rf,-M-b^Tf)$.

Check $\|z_q\|<3$ on the lattice and require $\|(a-a_0)_{1:2}\|+3|(a-a_0)_3|\le32\delta^2$ at every iteration. This bounds the change of every trial traction by the reserved margin. Abort on a failed check or failure to converge within 25 iterations. The margin was sufficient on these runs. Other motions may require rebuilding the candidate set.

**History.** Store one byte per swept lattice point. Distinguish inactive points, projected points carrying one angle, points sticking continuously from the first panel carrying no individual value, and other sticking points carrying two components. Reconstruct the projected vector from the previous midpoint limit and angle. Reconstruct continuous stick with $C_q\sum a$ using three accumulated coefficients. Later entrants start at zero and need their own pair if sticking. A full array uses two doubles per lattice point.

| $n$ at 256 panels | Mean norm tests, direct | Mean norm tests, summed | Full bytes | Packed bytes, mean / peak | Direct / summed / packed ($\mu$s per panel) |
|---|---:|---:|---:|---:|---:|
| 16 | 3,434 | 2,415 | 22,528 | 7,614 / 10,928 | 237 / 294 / 378 |
| 64 | 54,799 | 38,542 | 360,448 | 121,306 / 172,992 | 2,090 / 2,044 / 2,616 |

Count one full candidate scan and reuse its norms for the first projection. Bytes cover persistent history payload only, excluding scratch arrays, geometry and object overhead. The packed run still expands the vectors each panel. Seven-run Python medians exclude setup and monitoring. The summed method saved about 30% of norm tests, with a small timing gain only at $n=64$. Packing increased time at both sizes.

**Checks.** At $n=16$ raising the panel count from 256 to 1,024 changed heat from 0.436389 to 0.438151, endpoint loss from 0.003924 to 0.001022 and exit from 0.0001973 to 0.0000487. At $n=64$ and 256 panels these were 0.436096, 0.003908 and 0.0002085. Across all three packed runs the peak energy imbalance was below $2.34\times10^{-15}$, traction ratio at most one, gap rate below $7.29\times10^{-14}$ and absolute power discrepancy below $1.18\times10^{-14}$. Packing changed individual traction components by at most $1.45\times10^{-15}$ and storage by less than $5.51\times10^{-18}$ per transfer.

Against direct projection at 64 equally spaced endpoints, peak component differences in velocity, A's force and moment were below $5.0\times10^{-16}$, $1.39\times10^{-14}$ and $1.71\times10^{-15}$ respectively. Final heat differed by at most $2.23\times10^{-16}$. Trial 39's rotating observer replay at $\Omega=3.7$ reproduced A's loads within $1.81\times10^{-14}$. These comparisons check the same prescribed material lattice and exit rule.

#### 43. Solving for three slip fronts on the first reversal

**Core Idea.** In trial 37's first loop, decrease $s$ by $d$ from $s_*=0.16702951$. Solve directly for the two bands sliding at positive traction, $a<t<c$ and $b<t<1$, in squared radius $t$. The intervening sticking annulus couples all three fronts. This removes trial 40's fixed interface and leaves the return leg open.

**Preload.** Write $A,B$ for trial 36's $a,b$ at $s_*$. Use its $(16,96)$ solve and find $W=-\log B$ by integrating $S$ to $s_*$ with 48 Gauss points and Brent's method on $[0.12,0.16]$. This gives $AB=0.61407291201783$, $B=0.86626551924030$ and initial loads $(F_0,G_0)=(0.83005457825889,0.25253402005521)$. Let $L(t)$ be the accumulated traction decrease from trial 36. Below $AB$ it vanishes, above $B$ it equals $2\sqrt{1-t}$, and between them integrate the history from $\max(0,\log(A/t))$ to $W$ with 48 Gauss points at fractional position $\sin^2(\pi p/2)$ for $0<p<1$.

**Eliminate the inner sticking disk.** Set $d_b=1/b-1$, $\delta=d-d_b$ and $\Delta\tau=D(t,d_b)+q(t)$ using trial 37. On $[a,c]$ prescribe $q=L-D$ to reach the positive limit. Set $q=0$ beyond $b$, where $D$ alone reaches that limit because $b>B$. Inside $a$, trial 36's Abel transform must satisfy $Y_q(x)=2\delta x^2$ for $x^2<a$. Inverting there gives

$$
q(t)=\sqrt{a-t}\left[-2\delta+\frac1\pi\int_a^b
\frac{q(z)}{(z-t)\sqrt{z-a}}\,dz\right],\qquad t<a.
$$

For $t\ge a$ put $\theta_t=\arccos\sqrt{a/t}$ and $P_a(t)=2t(\theta_t+\sin\theta_t\cos\theta_t)/\pi$. Removing the foundation interval $x^2<a$ from trial 36's kernel leaves

$$
R_a(t,z)=\frac4{\pi^2}\left[
\frac{\mathcal K(1-m)}{U}
-\frac{\mathcal F(\arcsin\sqrt{a/l}\mid l/r)}{\sqrt r}\right],
\quad l=\min(t,z),\quad r=\max(t,z),
\quad U=\sqrt t+\sqrt z,\quad m=((t-z)/U^2)^2.
$$

Here $\mathcal F$ is the incomplete elliptic integral of the first kind. Zero slip on $c<t<b$ requires $\int_a^b R_a(t,z)q(z)\,dz=\delta P_a(t)$. Write $q=E+h(X)/\sqrt{1-X^2}$ there, with $X=2(t-c)/(b-c)-1$. The cubic Hermite interpolant $E$ matches $L-D$ and its slope at $c$ and vanishes with zero slope at $b$. Use a centered slope with offset $10^{-6}$. Cancel the two inverse square root terms and match the inner Abel value at $a$ by solving

$$
h(-1)=h(1)=0,\qquad a\delta-\frac1\pi\int_a^b\frac{q(z)}{\sqrt{z-a}}\,dz=0.
$$

**Numerical solve.** For each candidate triple, move the known integrals to the right and use trial 36's $n$-node logarithmic matrix on $[c,b]$ for $h$. Subtract the incomplete term with weight $\pi(b-c)/(2n)$ per source. Use $k$ Gauss points with the preload mapping for smooth integrals, splitting $[a,c]$ at $AB$ and at $A$ when interior. For the complete kernel against $E$, integrate from the observation point toward each endpoint at fractional distance $\sin^8(\pi p/2)$. Interpolate the solved nodal values in Chebyshev polynomials. At $d=0.08$ use the Powell hybrid method from $(0.412,0.712,0.926)$ with tolerance $10^{-11}$ on the three scalar conditions.

Integrating the reconstructed increment gives

$$
\begin{aligned}
F-F_0&=2(1-\sqrt b)+a^{3/2}\delta+\frac3\pi\int_a^b q(z)\theta_z\,dz,\\
G-G_0&=0.8(1-b^{3/2})+1.2a^{5/2}\delta+
\frac3\pi\int_a^b q(z)[z\theta_z+\sqrt{a(z-a)}]\,dz,\\
H&=0.4d-(F-F_0)+(G-G_0)/2.
\end{aligned}
$$

The heat identity weights accumulated slip by the positive limit. It requires positive sliding with no subsequent release on this leg. At $(96,96)$ the ten residual evaluations gave $(a,c,b)=(0.411326754087866,0.712253729618758,0.925475421919949)$ and $(F,G,H)=(0.905052457468925,0.339511627509747,0.000490924517229485)$. Doubling both orders moved the fronts by less than $3.84\times10^{-11}$ and either force by less than $3\times10^{-16}$.

**Independent quadrature.** Evaluate the same restricted kernel directly as $4\mathcal F(\arctan\sqrt{(l-a)r/[a(r-l)]}\mid l/r)/(\pi^2\sqrt r)$. Split at the observation point and the preceding source breaks, including $c$. Use 80 Gauss points mapped by $p^4/[p^4+(1-p)^4]$. With $\beta=\arccos\sqrt{\min(1,b/t)}$ the accumulated slip for $t\ge a$ is

$$
u(t)=\delta P_a(t)-\int_a^b R_a(t,z)q(z)\,dz+
\frac2\pi\left[\frac tb(\beta+\sin\beta\cos\beta)-2\beta\right].
$$

At 128 uniform midpoints per region the two sticking fractions ranged over $[0.92211,0.99559]$ and $[-0.43294,0.98212]$ rounded outward. The minimum slips in the two sliding bands were $2.2441\times10^{-6}$ and $4.7237\times10^{-6}$. Integrating $1.5\sqrt{1-t}\,u(t)$ over both bands with 48 mapped points per smooth interval agreed with $H$ within $2.24\times10^{-17}$. Seven-run Python medians cover one turn solve including load recovery, excluding preload and checks.

| $(n,k)$ | Maximum sampled absolute slip on $(c,b)$ | Turn solve (ms) |
|---|---:|---:|
| (12,48) | $1.07\times10^{-8}$ | 11.75 |
| (24,48) | $1.72\times10^{-10}$ | 15.72 |
| (48,64) | $2.31\times10^{-12}$ | 31.80 |
| (96,96) | $4.71\times10^{-14}$ | 89.08 |

**Direction of motion.** At $d=0.005j$, $j=1,\ldots,16$, use $(32,48)$ from $(0.457-0.56d,0.625+1.08d,1-0.94d)$. Between samples $a,b$ decreased and $c$ increased. For unit advance the traction rate vanishes on both sliding bands. Solve $\int_c^b R_a(t,z)\rho(z)\,dz=P_a(t)$ on the sticking annulus with the same 32-node weighted basis. On the sliding bands evaluate the right side minus this integral using 512 Chebyshev nodes. At 128 midpoints per band the minimum rates of slip were $8.52\times10^{-5}$ and $0.00561$. These sampled signs support the assumed motion without proving continuous nesting.

#### 44. Checking when one ring solve can replace a stroke

**Core Idea.** If every sliding ring stays at the positive limit, its accumulated slip keeps the required sign. Summing the incremental equations then gives the same box variational inequality as a single advance from the initial field. Test this condition at every activation on trial 43's stroke and look for releases on the return.

Use trial 37's $K,m,g$ on uniform rings in $t$. Average trial 43's initial fractions with weight $\sqrt{1-t}$ using trial 34's 12-point mapped rule. Split the quadrature at $AB,B,A$ as well as ring edges and combine the subintervals within each ring. At 4,096 rings omitting those three cuts gave turn force 0.905052305681369. With the cuts the integrated preload matched both continuum loads within $5\times10^{-15}$ and the turn force rose to 0.905052455165635. The force increment changed by less than $6\times10^{-14}$, so comparing only increments would hide the preload error.

**Follow each activation.** Identify the initial sliding set $J$ by a trial advance of $10^{-7}$ and verify that these fractions already equal one. Restart from $\alpha_0$ at zero advance. On each piece set $v_J=0$, solve $K_{II}v_I=g_I$ on the remaining rings $I$, and compute the slip rate $u_i=(g-Kv)_i/m_i$. Check $u_J>0$ and $u_I\simeq0$. Advance $\alpha$ by $v$ times the smaller of the distance left and the first nonnegative bound hit $(\operatorname{sign}v_i-\alpha_i)/v_i$ for nonzero $v_i$. Check that the hit is positive in direction. Move that ring $i$ to $J$ and update the free inverse $R$ by subtracting $R_{:i}R_{i:}/R_{ii}$ before dropping its row and column.

Accumulate heat as $\sum_{\rm pieces}\Delta d\sum_{i\in J}m_i u_i$. Independently solve once with $f=K\alpha_0+0.08g$. For this nested path heat equals $\mathbf1^T[0.08g-K(\alpha-\alpha_0)]$ since only rings at the positive limit slip.

| Rings | Pieces | $F$ | $G$ | Event heat |
|---:|---:|---:|---:|---:|
| 512 | 115 | 0.905052292758 | 0.339511620728 | 0.000490877461 |
| 1,024 | 229 | 0.905052437697 | 0.339511670478 | 0.000490915751 |
| 2,048 | 456 | 0.905052498164 | 0.339511715611 | 0.000490915278 |
| 4,096 | 910 | 0.905052455165635 | 0.339511628474898 | 0.000490924129798 |

At 4,096 rings the smallest active rate was $3.4230072\times10^{-7}$ and the largest absolute free rate was below $4.936\times10^{-13}$. The direct and event solutions differed by at most $1.88\times10^{-11}$ in fraction and $2.53\times10^{-14}$ in either force. Summing the endpoint residual of the event solution gave heat 0.000490924129787. Compared with trial 43 the absolute errors in $F,G,H$ were below $2.31\times10^{-9},9.66\times10^{-10},3.88\times10^{-10}$ respectively. The discrete sign checks cover each linear piece on these meshes.

**Return counterexample.** Separately use trial 37's numerical preload with 512 rings and 512 equal steps per leg, including preparation. Compare the evolving field at intervals of 0.01 with a single solve from that leg's start using the signed distance. Excluding each leg's first step, count transitions from a bound to a different fraction. The decrease had zero releases. Its midpoint heat was 0.000490935912 versus 0.000490936405 from accumulated slip. By return distance 0.06 there were 14 releases and the largest sampled fraction discrepancy was 0.00209814. With 1,024 steps there were 16 releases and the discrepancy was 0.00209816. At 0.08 the two methods agreed within $5.35\times10^{-10}$ in fraction for both step counts. Agreement at the endpoint therefore misses a change in the return path and cannot justify using one solve for its history or heat.

#### 45. Resolving release on a drifting sine

**Core Idea.** A moving spring with a circular traction cap can keep sliding through a transverse reversal. A brief release can also escape an adaptive integrator. Use the curvature of the prescribed path to locate the phases where a release becomes possible. Trials 45–47 use dimensionless independent local springs, so the ring compliance of trials 43–44 is absent.

Carry the same initially unloaded springs through one cycle $r(t)=(bt,A\sin t)$, $0\le t\le2\pi$, $A=0.3$, $b=0.08$. Use $N$ midpoints $u_i=(i+1/2)/N$ with weights $2u_i/N$, extension limits $h=u_i/4$ and caps $c=6h$. Report the weighted sum of spring tractions as drive force.

**Stick.** Hold the slip coordinate $s=(x,y)$ fixed, initially zero. Set $T=6(r-s)$ and hold heat fixed. Find the first outward crossing of $|r-s|-h$. For $f=|r-s|^2/2$, split at both phases for each admissible root $z=\sin t$ of $f''=b^2+A^2+Ay z-2A^2z^2=0$. Insert the sign-changing roots of $f'=b(bt-x)+A\cos t(A\sin t-y)$ on these monotone pieces. From the current phase search the resulting intervals for a right endpoint with excess radius above $10^{-14}$ and use Brent's method on that bracket (absolute tolerance $10^{-15}$). A touch without outward motion needs no sliding interval.

**Slide.** Start $n=(\cos\theta,\sin\theta)=(r-s)/h$ at entry. With $v=r'$, $n_\perp=(-\sin\theta,\cos\theta)$, evolve

$$
T=6hn,\quad g=v\cdot n,\quad \theta'=v\cdot n_\perp/h,\quad H'=6hg.
$$

Stop at a downward crossing of $g=0$ and reset $s=r-hn$. There $g'=r''\cdot n+|v|^2/h$ since $v$ is tangent. Thus $g'\ge |v|^2/h-bA|\sin t|/|v|$. A negative slope at a zero requires $|v|^3<hbA|\sin t|$. When the inequality holds at $\pi/2$, end an integration segment at its equality on $(\pi/2,\pi)$ and again half a cycle later. These cuts test the end of each possible release region. Use DOP853 with relative tolerance $10^{-11}$ and absolute tolerance $10^{-13}$.

Solving for zero $g$ at the first cut along continued sliding gave grazing at $h=0.099153780271$, $t=1.922632256$. Increasing $h$ by $10^{-4}$ gave release and renewed sliding at 1.910553 and 1.947472. Without cuts the solver reported uninterrupted sliding after 0.324984. Independent projection on 1,048,576 equal steps gave 1.910549 and 1.947490. Unsplit integration also missed the intervals for increases of $10^{-5}$ and $10^{-6}$. At $h=0.125$ the two releases occurred at 1.781587 and 4.938779. With $b=0.3$ the curvature test excludes releases for all $h\le0.25$.

**Work and cost.** Continuous work equals heat plus the change in storage $|T|^2/12$. For each chord $d$ the discrete comparison uses projection $T'=\Pi_{|T|\le c}(T+6d)$ and slip $p=d-(T'-T)/6$. The prime on a discrete state denotes its updated value. Endpoint work satisfies

$$
T'\cdot d=c|p|+(|T'|^2-|T|^2)/12+|T'-T|^2/12.
$$

At 32 nodes the event solution gave heat 0.6153104534 and final storage 0.0937042236. Tightening relative tolerance to $3\times10^{-13}$ changed peak force components over 65 equally spaced phases by at most $1.70\times10^{-11}$. Against 256 nodes the maximum component discrepancies for 16, 32, 64 and 128 nodes were 0.001092, 0.000270, 0.0000642 and 0.0000128.

| Steps at 32 nodes | Peak component error against events | Absolute heat error | Extra endpoint loss |
|---:|---:|---:|---:|
| 4,096 | 0.00026422 | 0.00004980 | 0.00079782 |
| 16,384 | 0.00006611 | 0.00001246 | 0.00019952 |
| 262,144 | 0.00000413 | 0.00000078 | 0.00001247 |

The weighted work balance closed within $3.38\times10^{-13}$ across the projection runs. Median times over seven Python runs were 224 ms for events and 30.9 and 120 ms for 4,096 and 16,384 vectorized steps. The event calculation resolved timing at a higher cost than these two grids.

#### 46. How much stationary surface history survives translation?

**Core Idea.** Stationary springs under a disk of radius $a$ centered at $(Vt,0.5\sin 2\pi t)$ can contribute only while $|x-Vt|<a$. For $V>0$ this bounds the entire interval from first to last contact by $2a/V$ even if the transverse motion causes reentry. Reset on every exit. The bound requires prescribed motion, local springs and no surviving external state.

Use $a=1$ and $M$ panels per unit period. At each time midpoint sample the disk on fixed cell centers $(i+1/2,j+1/2)/n$ with weight $w=1/(\pi n^2)$. Round the center in grid units to the nearest integer pair and retain the $2n\times2n$ square around it. Copy overlapping cells by world index and zero new cells. For distance $\rho$ from the center use $c=1.5\sqrt{\max(0,1-\rho^2)}$. Discard inactive tractions and count their storage as exit loss. Apply trial 45's projection with the full endpoint chord, even on entry. Report the reaction $F=-\sum wT'$. Crossings between samples remain unresolved.

At $n=16,M=128$ compare each update with a full stationary grid using separate Cartesian components. For a fresh restart include $\lceil2M/V\rceil-1$ earlier panels before the last period.

| $V$ | Periods | Cell reentries | Peak traction difference from full grid | Peak last-period force change on restart |
|---:|---:|---:|---:|---:|
| 0.5 | 6 | 3,824 | $8.09\times10^{-16}$ or less | 0 |
| 2 | 3 | 344 | $9.56\times10^{-16}$ or less | 0 |

For $V=0.5$ input work 8.695834 split into heat 8.304686, endpoint loss 0.275098, exit loss 0.022433 and final storage 0.093617. The maximum cumulative defect before rounding was below $6.17\times10^{-15}$. Immediately after the upper turn the mean velocity was $(0.5,-0.07709)$ and the reaction $(-0.37026,-0.92001)$. The transverse force still pointed downward. Minimum last-period drive power $-MF\cdot d$ was $-0.53071$ as the springs returned energy.

For six periods at $V=0.5$ compare last-period force vectors at common midpoints. Doubling $n$ from 8 through 64 at $M=243$ gave successive peak changes 0.00588, 0.00141 and 0.000429. Tripling $M$ from 81 through 2,187 at $n=16$ gave 0.04755, 0.01610 and 0.00535. The complex traction array used 4, 16, 64 and 256 KiB at $n=8,16,32,64$. Median update costs over seven warmed batches of 256 panels were 12.5, 17.1, 36.5 and 164.9 microseconds per panel, excluding energy checks.

#### 47. Reusing a translated period with modal feedback

**Core Idea.** Trial 46's residence bound leaves modal memory intact. Compare consecutive periods in coordinates that follow both the contact patch and the phase of each spatial wave. A small remaining change bounds the error over a finite number of repetitions.

Use $r(t)=(2t,0.42\sin 2\pi t)$ from rest with trial 46's unit disk, $n=8$ and $M=64$. Evaluate the mask and caps at each chord midpoint. Use cell centers $z$ in $[-1,3)\times[-2,2)$ in the current period's frame. Six unit masses have angular frequencies $\omega=(5,7,6,6,9,9)$ and common damping coefficient $\gamma=1$. For the two waves take $k_1=(1.1,0.4),k_2=(0.7,-1.2)$ and $e_1=(0.6,0.8),e_2=(-0.8,0.6)$. With $B_i(z)=-e_i[\cos(k_i\cdot z),\sin(k_i\cdot z)]$ the velocity trace is $G_z=[I_2,B_1,B_2]$.

For panel duration $\delta=1/M$ and chord $D$ use $d_z=D+\delta G_z\bar v$ in trial 45's projection. With $h=\delta/2$, update componentwise by

$$
\bar v=\frac{v-h\omega^2 q-h\sum_z wG_z^T T'_z}{1+h\gamma+h^2\omega^2},
\qquad q'=q+\delta\bar v,\qquad v'=2\bar v-v.
$$

Start with zero load in this formula and alternate projection and velocity updates until successive velocities differ by less than $10^{-13}$ in Euclidean norm, failing after 25 iterations. Sum drive force $\sum wT'_z$ against $D$ for work. Add modal damping $\delta\gamma|\bar v|^2$ to trial 46's losses and modal energy $(|\omega q|^2+|v|^2)/2$ to storage.

**Period map $P$.** Shift the right half of the shear grid two units left and zero the vacated half. The last active disk lies entirely in the retained half. For column states apply $R^T$ to both $q,v$, where $R$ fixes the first two coordinates and rotates each wave pair by $2k_{ix}$. Indeed $G_{z+(2,0)}=G_zR^T$. Equal frequencies within each pair preserve energy. Over eight periods a laboratory calculation with traces $G_z(R^j)^T$ in period $j$ starting at zero agreed within $5.43\times10^{-16}$ in state norm and $3.34\times10^{-16}$ in force components.

**Finite repetition bound.** Write $\Delta$ for differences between two solutions with identical prescribed path, masks and caps. Let $E$ denote total storage and $\|s\|=\sqrt{2E(s)}$. The slip $p=d-(T'-T)/6$ belongs to the cap disk's outward normal cone at $T'$. Monotonicity gives $\Delta T'\cdot\Delta p\ge0$. Taking the difference of the modal equations and using midpoint work cancels the contact coupling, giving the panel identity

$$
E(\Delta s)-E(\Delta s')=
\delta\gamma|\Delta\bar v|^2+
\sum_{\rm active}w\left[
\Delta T'\cdot\Delta p+
|\Delta T'-\Delta T|^2/12\right]
+\sum_{\rm exiting}w|\Delta T|^2/12.
$$

Here the active sum uses zero old traction on entry. For nonnegative damping each panel is nonexpansive and the period shift and rotation preserve the surviving energy. Thus $P$ is nonexpansive. If the cached period starts at $s$ with $\varepsilon=\|Ps-s\|$, consecutive states differ by at most $\varepsilon$. Holding $Ps$ fixed for $m$ further periods costs at most $m\varepsilon$ in state norm. For maximum active weight $W=\max_{\rm panels}\sum_{\rm active}w$, Cauchy–Schwarz bounds the force vector error by $\sqrt{6W}m\varepsilon$.

For heat use $c|p|$ and $p=(I-\Pi)(T/6+d)$ with $\Pi$ projecting onto the disk of radius $c/6$. The residual map is nonexpansive. In the weighted norm $\|x\|_w^2=\sum w|x_z|^2$, old shear divided by six contributes at most $\|\Delta s\|/\sqrt6$ to the slip difference. The mean velocity difference is bounded by the incoming state difference and $\|G_z\|_2=\sqrt2$ since the polarizations are orthonormal. Hence the period heat has Lipschitz bound

$$
L_H=\sum_{\rm panels}\|c\|_w(1/\sqrt6+\delta\sqrt{2W}).
$$

Summing the errors of repeats 1 through $m$ bounds cumulative heat error by $L_Hm(m+1)\varepsilon/2$. These estimates assume exact discrete solves and arithmetic. They imply no guaranteed attraction to a periodic state.

**Measured reuse.** The first gap below $10^{-11}$ was $6.355024\times10^{-12}$ at period 46. Keep its force trace and final state and add its work and loss totals 210 more times. Substituting this measured gap into the exact-solve bounds gives $1.335\times10^{-9}$ for state, $3.293\times10^{-9}$ for force and $4.115\times10^{-6}$ for cumulative heat. Directly checking every skipped period gave peak state and force component discrepancies of $4.25\times10^{-12}$ and $8.59\times10^{-13}$ or less. Total heat differed by $8.42\times10^{-12}$ or less from marching all 256 periods (heat 600.884596). Absolute work defects were below $2.07\times10^{-10}$ for reuse and $6.29\times10^{-11}$ for marching. Median times over three runs were 0.265 and 1.463 seconds, a $5.52\times$ speedup for compact output excluding setup and verification.

**Failure checks.** Omitting the modal rotation yielded its own gap below $7\times10^{-16}$ at period 64 yet changed peak force components by up to 0.06609 and cumulative heat by $-2.74781$. With $\gamma=0.01$ the gap was still 0.02092 at period 64. Finally, at unit damping with 64, 128 and 256 panels the settled period heats were 2.34805, 2.36920 and 2.38124. At matching panel ends the finer force components differed from the 64-panel trace by up to 0.01525 and 0.02195 respectively. Reuse accuracy on one grid leaves time and space discretization errors unresolved.

#### 48. What stays constant during straight sliding?

**Core Idea.** Translate trial 46's unit disk at constant velocity $(2,0)$ on an unloaded, homogeneous plane. First suppress all modal feedback. In disk coordinates the half chord at height $y$ is $a=\sqrt{1-y^2}$. A stationary spring has travelled $s=a-x$ from the leading edge. The steady longitudinal traction and its first yield point are

$$
T(s)=\min\{6s,1.5\sqrt{s(2a-s)}\},\qquad s_y=2a/17.
$$

After yield the cap grows more slowly than the spring trial and then decreases. A spring initially inside the disk has traction $\min(12t,T(s))$ while it remains inside, since the concave cap cannot produce a smaller intermediate bound. New arrivals follow the steady profile. The cap never exceeds 1.5, so the whole profile has settled by $t=0.125$ even though a diameter takes one time unit to traverse. Integrating over the disk with weight $1/\pi$, write $u=2/17$ and $\theta=\arccos(1-u)$. The required drive force is

$$
F_x=1+\frac{4}{3\pi}\left[3u^2-\frac34\left(\theta-\frac{\sin 2\theta}{2}\right)\right]
=0.99383462686.
$$

**Coupled steady state.** Restore trial 47's modes and use $\delta=1/(2n)$. The disk advances one cell per panel. In its frame use cell centers in $[-1,1)^2$ and rotate both updated modal columns by $R_\delta^T$, where $R_t$ rotates the wave pairs by $2tk_{ix}$ and fixes the first two components. For a guessed generalized load $L$, trial 47's modal step with that load followed by rotation is affine, $m'=Am+b(L)$ for $m=(q,v)$. Solve the twelve scalar equations $(I-A)m=b(L)$. Then $\bar v=(v+R_\delta v)/2$. Sweep each row from positive to negative $x$, starting with zero traction and passing each result to the next cell.

$$
T_z=\Pi_{|T|\le c_z}\left(T_{\rm previous}+6\delta[(2,0)+G_z\bar v]\right),
\qquad L_{\rm new}=\sum_z wG_z^T T_z.
$$

Start at zero load and replace it until $|L_{\rm new}-L|<10^{-12}$, with a limit of 80 iterations. Each coupled case took seven. Check by independently shifting the shear one cell toward negative $x$, clearing exits and advancing one coupled panel. The largest state gap in trial 47's norm was below $1.51\times10^{-13}$. Times are single Python solves excluding setup and this check.

| $n$ | Uncoupled drive $F_x$ | Coupled drive $F_x$ | Coupled drive $F_y$ | Coupled solve (ms) |
|---:|---:|---:|---:|---:|
| 8 | 1.007881 | 1.007856 | −0.002973 | 1.44 |
| 16 | 1.001638 | 1.001581 | −0.003012 | 2.39 |
| 32 | 0.998050 | 0.997891 | −0.003028 | 3.82 |
| 64 | 0.996530 | 0.996335 | −0.003036 | 9.84 |
| 128 | 0.995051 | 0.994835 | −0.003037 | 32.82 |
| 256 | 0.994490 | 0.994268 | −0.003039 | 121.20 |

At $n=256$ the coupled drive power 1.98853528 split into heat 1.98280785, endpoint loss 0.00353413, damping 0.00146278 and exit loss 0.00073052. Steady power defects stayed below $4.4\times10^{-14}$ before rounding. Starting unloaded at $n=16$, the uncoupled state matched by $t=0.125$. The coupled state gaps at $t=0.125,8,32$ were 0.23373, 0.00403 and $2.48\times10^{-8}$. Including final storage, the coupled startup work defect through 32 was below $4.43\times10^{-13}$.

**Observation frame and negative control.** Recover laboratory modes by applying $R_t$ to each fixed column. At $n=64$ sample the wave part of $-G_z$ against laboratory displacement and velocity every panel for 20 time units. At $z=(0,0)$ the horizontal peak-to-peak spans were 0.03317 and 0.06122. At $z=(2t,0)$ both were below $1.3\times10^{-17}$. The velocity here samples the local material velocity. A constant drive can coexist with a varying signal at a fixed point.

One cell per panel always samples the same grid phase. Repeat with four panels per cell, evaluating caps and traces at offsets $j/(4n)$ for $j=0,1,2,3$ along the drive and shifting the grid after each group. After $64n$ groups from rest the last two groups agreed within $2.57\times10^{-10}$ per force component. Yet the within-group longitudinal spans at $n=8,16,32$ were 0.007959, 0.002007 and 0.000210. This repeating ripple on a homogeneous plane is a control for grid artifacts. Neither observation frame establishes acoustic silence in a real sliding contact.

#### 49. Can a nonperiodic wipe be restarted after a pause?

**Core Idea.** Trial 46's residence bound depends on forward progress. A pause preserves loaded springs and a small subsequent motion can leave most of that load intact. Test the uncoupled unit disk with a smooth deterministic path. Represent planar vectors by complex numbers and use $E(u)=u^3(10-15u+6u^2)$. Start at $p=-0.77$. On each unit interval $j=0,\ldots,7$ take $v=E(t-j)$ and

$$
q_j=(-1)^j(0.76+0.11\cos(2.4j))+0.19i\sin(1.9j),
\qquad r=p+(q_j-p)v+0.21i\sin[\pi v(1+j\bmod 3)].
$$

Set $p=q_j$ after each stroke. Hold at $p$ from 8 to 10. Through time 14 use $b=6\pi E((t-10)/4)$ and $r=p+0.018\sin b+0.012i\sin(\sqrt2 b)$. Use $M$ equal panels per time unit, chord midpoints for masks and caps, and full chords for projection. Compare trial 46's rolling window with a fixed board of cell centers in $[-2,2)\times[-1.5,1.5)$.

At $(n,M)=(16,128)$ the board counted 6,332 cell reentries. Work 11.22868657 split into heat 10.85067848, endpoint loss 0.26924596, exit loss 0.02619395 and storage 0.08256818. The peak reaction magnitude was 0.99818. Starting unloaded at either 8 or 10 gave a peak vector discrepancy over the final unit of 0.87379. Restarting at 12 gave 0.90552. Doubling $n$ changed the full trace by at most 0.001964 and tripling $M$ alone changed it by 0.02730 at common panel midpoints. The restart at 10 still gave errors of 0.87348 and 0.87417 respectively.

**Exact skips on this grid.** Process the first stationary panel. Its midpoint differs from the previous moving midpoint, changing the reaction by $3.63\times10^{-6}$ at the base resolution. Subsequent identical stationary panels project the same feasible traction and can reuse the reaction $(0.76834,-0.62504)$. Across all three grids this shortcut agreed with the board within $4.48\times10^{-16}$ in reaction norm. Evolving modes would invalidate the argument.

For a known prescribed block of 16 panels let $c_j$ denote centers, $d_j$ chords, $D_j=\sum_{\ell\le j}d_\ell$, $B=\max_j|c_j-c_1|$ and $A=\max_j|D_j|$. For a cell at $z$ with incoming traction $T$ set $\rho=|z-c_1|$. The triangle inequality guarantees sticking throughout the sampled block if

$$
(\rho+B)^2+\left(\frac{|T|+6A}{1.5}\right)^2<1-10^{-14}.
$$

Sum certified tractions as $\sum T+6ND_j$ for $N$ such cells, update them once at the end and count endpoint loss $3wN\sum_j|d_j|^2$. Clear cells with $\rho>1+B+10^{-14}$ and book their incoming storage as exit loss. Resolve all remaining cells panel by panel. At base resolution an average of 155 cells qualified for sticking and 868 needed individual updates per panel. Across the three grids the peak reaction, final cell traction and individual energy total discrepancies from direct marching were below $1.15\times10^{-15}$, $2.28\times10^{-15}$ and $4.30\times10^{-14}$. Direct work defects stayed below $3.40\times10^{-14}$.

Median Python microseconds per panel at $M=128$ over five runs after warmup include copying the starting state and producing every force sample. Paths were precomputed and detailed loss checks disabled.

| $n$ | Interval | Rolling | Reuse holds | Board with 16-panel blocks |
|---:|---|---:|---:|---:|
| 16 | Pause | 17.86 | 0.64 | 12.17 |
| 16 | Full path | 18.24 | 16.40 | 16.82 |
| 64 | Pause | 99.95 | 0.88 | 74.97 |
| 64 | Full path | 122.80 | 107.54 | 176.88 |

Reusing holds saved time at both resolutions. Classifying the whole board cost more than rolling at the finer spatial resolution. The block test needs future path samples and certifies only the discrete projections. It gives no guarantee about motion between samples.

#### 50. What must survive a change of contact partners?

**Core Idea.** Give both surfaces local tangential springs. On trial 49's wipe, round each midpoint to the nearest grid translation for pairing only. Keep the actual chord $d$. Use cell centers $u$ on the moving unit disk A, spacing $1/n$, weight $w=1/(\pi n^2)$ and cap $c=1.5\sqrt{1-|u|^2}$. The fixed board B covers $[-2,2)^2$. Start unloaded. The stiffnesses are 9 and $k=18$, giving series stiffness $g=9k/(9+k)=6$.

A common traction $T$ at the last paired cells reconstructs signed displacements $T/9$ on A and $-T/k_{\rm old}$ on B. Keep the previous translation and stiffness with the array. Recover $a=T/9$ in disk coordinates and $b=T_{\rm shifted}/k_{\rm old}$ at the new board partners, reversing B's sign for addition. Fill new sites with zero and clear departed sites. For surviving pairs use

$$
T_* = g(a+b),\qquad T'=\Pi_{|T|\le c}(T_*+gd),\qquad
p=a+b+d-T'/g,\qquad F=-w\sum T'.
$$

At $(n,M)=(16,128)$ an independent two-displacement calculation clipped the relative displacement at $c/g$ before splitting it between springs. Across 7,943 board reentries the maximum cell traction difference was $1.83\times10^{-14}$ or less. Replacing $T_*$ by $fT+(1-f)T_{\rm shifted}$ for $f=0,1,1/3$ gave peak force errors 0.05963, 0.01708 and 0.02399. The correct constant-stiffness weight on A is $2/3$. Storing one array works here because both previous fields can be recovered.

**Work balance.** First book stiffness work $\frac12(k-k_{\rm old})|b_{\rm old}|^2$ on every old board site. Charge removed spring energy at the new stiffness to release. On surviving pairs the incoming energy exceeds $|T_*|^2/(2g)$ by $|9a-kb|^2/[2(9+k)]$. This mismatch loss can occur even at zero chord. Endpoint loss is $|T'-T_*|^2/(2g)$ and slip heat is $c|p|$. Weight all sums by $w$. Summing $-F\cdot d$ gave baseline drive work of 11.210565, split into heat 10.810865, release 0.028885, mismatch 0.079995, endpoint loss 0.209697 and final storage 0.081124. Mismatch and endpoint losses describe the discrete update. Their physical dissipation has not been established.

Double $k$ on $[8.5,9.5)$ and remove contact on $[9,9.5)$. Stiffening at rest added 0.031258 work, generated 0.031258 heat and left the resultant unchanged to roundoff. Mismatch and endpoint losses of 0.012503 and 0.003126 reduced storage from 0.093774 to 0.078145. Lift released the remainder. Recontact started unloaded and the last unit's peak force difference from baseline reached 0.87234. Cumulative balance defects stayed below $1.30\times10^{-13}$ across all audited runs.

At $M=384$, doubling $n$ from 8 through 64 gave successive peak force differences 0.02516, 0.01362 and 0.00912. At $n=16$, tripling $M$ from 128 through 1152 gave 0.03096 and 0.01209 at common midpoints. Pairing still jumps on a fixed grid. At $M=1152$ ignoring a shift for one panel changed force by up to 0.01581. For $n=8,16,32,64$ the traction array occupied 4, 16, 64 and 256 KiB. Median Python costs were 12.3, 19.8, 43.5 and 233.9 microseconds per panel over five warmed runs at $M=128$ with precomputed paths and audits disabled.

#### 51. Can nonlocal contact restart from the same compact state?

**Core Idea.** Keep the wipe and disk, replace snapping with bilinear gathering $G$ from B at each translated disk center, and extend the board by one grid cell per edge. Use symmetric positive definite compliance matrices acting independently on each Cartesian component,

$$
C_{ij}=\alpha\delta_{ij}+\beta w\exp(-|u_i-u_j|^2/\ell^2),
\qquad
(\alpha,\beta,\ell)_A=(0.06,0.20,0.42),\quad
(\alpha,\beta,\ell)_B=(0.04,0.12,0.63).
$$

With B's sign reversed as above, set $C=\operatorname{diag}(C_A,C_B)$, $R=[I\ G]$, $H=RCR^T$ and $y=Rs+d$ for incoming displacement $s$. Start each solve at zero and iterate $T\gets\Pi_c[T+6(y-HT)]$ until the maximum component change falls below $2\times10^{-13}$. Scatter the load $L'=R^TT$ and retain $s'=CL'$. The transpose preserves work. Zero load outside the interpolation footprint can coexist with nonzero displacement there. A saved previous traction and its **previous** gather also reconstruct both fields for these fixed operators.

At $(4,32)$, 52 disk and 324 board nodes required 6,016 bytes for both displacement fields. The following peak differences in $w\sum T$ compare restarts with uninterrupted marching.

| Fields retained | After 4.21875 | After 10 | Final unit after restart at 10 |
|---|---:|---:|---:|
| Both | 0 | 0 | 0 |
| A | 0.18614 | 0.45179 | 0.32366 |
| B | 0.23044 | 0.57141 | 0.44332 |
| Neither | 0.42961 | 1.02319 | 0.89479 |

All early restart differences fell below $3.75\times10^{-11}$ in the final unit. Clearing B outside each current footprint after every panel gave peak error 0.001237. Folding $Gs'_B$ into $s'_A$ and clearing B gave 0.009512. Preserving today's relative displacement fails when tomorrow's gather changes.

**Checks.** A block solve retaining loads with iteration step 4.5 agreed within $1.52\times10^{-11}$ per load component. The original solve averaged 44.09 iterations and peaked at 57. Work 12.021840 split into heat $w\sum c|y-HT|$ of 11.210426, numerical loss $\frac w2\sum\Delta L\cdot\Delta s$ of 0.731877 and final storage $wL'\cdot s'/2$ of 0.079537. The maximum cumulative defect was $1.44\times10^{-12}$ or less. Tripling $M$ changed force by up to 0.11156 at common midpoints and raising $n$ to 6 by 0.03924. Median dense Python times over five marches were 721, 724 and 3,477 microseconds per panel for $(4,32),(4,96),(6,32)$. These coarse grids test restart consistency. They leave substantial discretization error.

**Dynamic counterexample.** At zero translation and zero initial displacement, couple a unit mass of stiffness 25 uniformly along A's first axis. For step $h=1/32$ set $D=1+25h^2/4$. Use $y=hv_0/D$ along that axis and add $wh^2/(2D)$ to every entry of $H$ to eliminate midpoint velocity. Identical unloaded contact fields with $v_0=\pm0.2$ gave opposite first resultants $\pm0.0406366$. Oscillator energy plus storage and endpoint loss matched initial energy within $2.1\times10^{-17}$. A dynamic restart also needs the oscillator state.

#### 52. Which sliding frequencies survive averaging over both profiles?

**Core Idea.** Isolate normal compression with full contact, no tangential springs and no radiation model. In moving disk coordinates use $H(u,r)=A(u)+B(u+r)$, with each profile a sum of cosines $a\cos(2\pi f\cdot u+\phi)$. All quantities are dimensionless.

| A frequency vector | A amplitude | A phase | B frequency vector | B amplitude | B phase |
|---|---:|---:|---|---:|---:|
| (1.5, 0.5) | 0.003 | 0.4 | (1.5, 0.5) | 0.004 | −0.9 |
| (4, −0.875) | 0.002 | 1 | (4, −1) | 0.002 | 0.4 |
| (11, 2) | 0.001 | −0.6 | (11, 2) | 0.001 | 0.5 |

Average with density $1.5\sqrt{1-|u|^2}/\pi$ on the unit disk. Each cosine with wave vector $k=2\pi f$ acquires factor $3(\sin x-x\cos x)/x^3$ for $x=|k|$, with value one at zero. The three B factors were 0.025038, −0.003078 and −0.000250. Compute $m=\langle H\rangle$ and $s=\langle H^2\rangle$ by applying the same filter to each term, expanding products at sum and difference wave vectors. Matched A and B waves have a zero spatial difference vector, so their product retains its changing phase at full weight.

For two unit masses starting at rest at zero, set $z=0.04-q_1-q_2$, $K=25$ and $\omega=(15,49)$. Use

$$
U=\tfrac K2(z^2+2zm+s),\qquad P=K(z+m),\qquad
F=\nabla_r U=K(z\nabla m+\tfrac12\nabla s),\qquad
\ddot q_i+2\dot q_i+\omega_i^2q_i=P-1.
$$

Here $P$ is normal load and $F$ is the horizontal drive force at fixed modal position. Only the latter directly samples the cross term in $s$. Integrate by implicit midpoint with endpoint averages for $m$. The exact panel input $K(\bar z\Delta m+\Delta s/2)$ supplies damping $2\Delta t|\bar v|^2$ and change in $U+\sum_i[(v_i^2+\omega_i^2q_i^2)/2+q_i]$. For $r=(2t,0)$ through time 14 at 512 panels per unit, input was $2.59843\times10^{-6}$ and damping $2.51964\times10^{-6}$. The maximum cumulative defect was below $10^{-17}$. On the wipe with 64 panels per unit, fixed-position centered differences with offset $10^{-6}$ checked both gradient components at $z=0.04$ within $9.30\times10^{-13}$.

**Spectral controls.** Use twice the Fourier magnitude divided by sample count on $[12,14)$ for positive interior frequencies. On the straight path B alone and both profiles gave the same three normal amplitudes to the precision shown.

| Cycles per time unit | $P$ | $F_x$ with B only | $F_x$ with both |
|---:|---:|---:|---:|
| 3 | 0.002991911 | 0.000943907 | 0.002305025 |
| 8 | 0.000176090 | 0.000154700 | 0.001093765 |
| 22 | 0.000006263 | 0.000017267 | 0.000850008 |

The 22 component grew about 49-fold in horizontal force. A alone gave zero horizontal force. Keeping only the first pair left the main line at 3 and a weak harmonic at 6. Doubling speed moved the three principal lines to 6, 16 and 44. Adding $0.42\sin(2\pi t)$ transversely at speed 2 along the first axis introduced strong neighbors at 2 and 4. On trial 49's wipe, modal speed decayed from 0.000359 to 0.0000483 during the pause. Across these paths $z$ stayed above 0.03995, exceeding the total amplitude bound 0.013. Smooth profiles gave constant load, zero horizontal force and zero modal velocity throughout.

**Sampling limits.** At 32 samples per unit the straight path's 22 line folded to 10 with amplitude 0.000850008. At 64 and 512 it appeared at 22. Against 512, maximum straight-path normal load errors at 32, 128 and 256 were 0.0001734, 0.0000237 and 0.00000483. Replacing analytic averages by disk midpoint sums, including the sampled weight on constant terms, gave errors of 0.007658, 0.000238 and 0.00000323 at $n=8,32,128$. Even a smooth disk translated over a fixed grid at speed 2 had a weight ripple repeating at $2n$ cycles per unit. Sampling 16 offsets per cell gave spans 0.01045 and 0.000264 at $n=8,64$. These tests distinguish geometry, grid phase and temporal aliasing in drive signals. They do not predict radiated sound levels.

#### 53. Can paired contact restart with roughness and modal feedback?

**Core Idea.** On trial 49's wipe, combine trial 50's paired springs with trial 52's two profiles and one tangential mode. The roughness sets the friction cap. The mode changes slip and feels the opposing traction. All quantities remain dimensionless.

```mermaid
flowchart LR
    Path[Path endpoints] -->|Profile heights| Cap[Normal load and cap]
    Path -->|Midpoint translation| Pair[Recover A and B displacements]
    Path -->|Chord| Project[Project traction]
    Prior[Previous traction and offset] --> Pair
    Pair --> Project
    Cap --> Project
    Project -->|Axial reaction| Mode[Midpoint mode solve]
    Mode -->|Axial displacement| Project
```

Use trial 50's grid and weight. For endpoints $r,r'$ let $d=r'-r$, $z=0.04+A(u)+B(u+r)$ and $z'$ use $r'$. With $K=37.5\sqrt{\max(0,1-|u|^2)}$, set $c=K(z+z')/2$ and $P=w\sum c$. Only pairing uses the rounded offset $s=\lfloor n(r+r')/2+0.5\rfloor$ componentwise. Recover $a=T/9$ and $b=T_{\rm shifted}/18$ by reading the old array for B at index increment $s-s_{\rm old}$, zero outside the array or disk. Start with zero traction, offset, position $q$ and velocity $v$.

Write $e$ for the first axis, $\Delta t=1/M$, $h=\Delta t/2$ and $D=1+h+25h^2$. Here $F$ is the tangential drive resultant, opposite to trial 50's reaction. Starting with $F=0$ on each panel, alternate

$$
\bar v=(v-25hq-hF_x)/D,\qquad
T'=\Pi_c[6(a+b+d+\Delta t\,\bar v e)],\qquad F=w\sum T'.
$$

Stop when the next midpoint velocity differs by less than $10^{-13}$, failing after 25 iterations. Advance $q'=q+\Delta t\,\bar v$ and $v'=2\bar v-v$. The normal compression is prescribed independently of this mode.

**Work balance.** Use trial 50's release, mismatch and endpoint losses with fixed stiffness 18 on B. For heat use $p=a+b+d+\Delta t\,\bar v e-T'/6$. Panel input is $F\cdot d+w\sum c(z'-z)$. The geometric term exactly supplies the change in $w\sum Kz^2/2$. The modal exchange cancels internally, leaving damping $\Delta t\,\bar v^2$ and modal energy $(25q^2+v^2)/2$.

At $(n,M)=(16,128)$ the geometric input was 0.00025045. Tangential work 10.653379 split into heat 9.945905, release 0.027958, mismatch 0.118174, endpoint loss 0.253436, damping 0.223043 and final shear and modal energies 0.077653 and 0.007210. Across the base and both refined wipes, the maximum cumulative balance defect was below $5.73\times10^{-12}$ and the largest cell defect $\left|p\cdot T'-c|p|\right|$ was below $2.06\times10^{-16}$.

**Restart and resolution.** At time 10, saving the $32\times32$ complex double traction array (16 KiB), previous offset, $q$ and $v$ reproduced every subsequent $F,v,P$ sample exactly with the same path and profiles. Clearing only $a$ or only $b$ on the first resumed panel changed peak force discrepancies to 0.55127 and 0.27563 respectively. Over the last unit they still reached 0.46328 and 0.21957. Both controls left $P$ unchanged. The repeat run took a median 47.54 microseconds per panel in Python with NumPy over five full wipes after warmup, excluding setup, path generation and audits.

Peak absolute differences from the base wipe compare force and load at common panel midpoints. For tripled $M$ the selected fine panel's endpoint velocity precedes the coarse endpoint by one fine step.

| Change | Tangential force | Modal velocity | Normal load |
|---|---:|---:|---:|
| Remove both profiles | 0.02151 | 0.001558 | 0.004115 |
| Remove A only | 0.00941 | 0.000927 | 0.001520 |
| Remove B only | 0.02063 | 0.001290 | 0.002595 |
| Double $n$ | 0.01997 | 0.001930 | 0.001740 |
| Triple $M$ | 0.02976 | 0.005341 | 0.000038 |

Spatial refinement changed force more than removing A. Temporal refinement changed it more than removing both profiles. Exact restart therefore leaves the size of the roughness effect uncertain.

**Straight slide.** Use $r=(2t,0)$ through time 24 at $M=256$ and trial 52's Fourier normalization on the final two units. The first moving profile wave gives $2\times1.5=3$ cycles per unit. Pairing steps occur at $2n$ even on smooth surfaces.

| $n$ | Rough $F_x$ at 3 | Rough $F_x$ at $2n$ | Smooth $F_x$ at $2n$ |
|---:|---:|---:|---:|
| 8 | 0.001905 | 0.003399 | 0.002346 |
| 16 | 0.002353 | 0.001590 | 0.001061 |
| 32 | 0.002490 | 0.000450 | 0.000417 |

The grid line dominated rough tangential force at $n=8$. The profile line dominated at both finer resolutions and in rough modal velocity and normal load throughout. Smooth force at 3 stayed below $1.55\times10^{-10}$. These mechanical signals distinguish a profile frequency from a moving grid artifact. The trial leaves radiation and audio fidelity untested.

#### 54. Can one traction array retain both surfaces' histories across a seam?

**Core idea.** Trial 50's reconstruction matched separate slider and board springs across a stiffness jump when the old pairing was retained. Clearing the patch when its center crossed the seam erased almost the entire drive force. Carrying both springs with the slider introduced energy.

The scene `P2/04_seam` in `assets/sonic_bench/catalog.json` describes a wooden slider crossing a stepped wood–metal joint. The local A–D driver archives contain no poses. This dimensionless control uses a synthetic path and a flat seam to isolate tangential history. It leaves the step, normal dynamics, material calibration, task replay and sound untested.

**Geometry and update.** Divide a unit slider into $n$ equal cells over a fixed board $[-2,2)$ with the same spacing. Index board cells from $-2n$ through $2n-1$. Slider stiffness is 9. Board stiffness $k$ is 9 on wood (negative indices) and 36 on metal. Start unloaded and move the center from $-1.5$ to $1.5$, back to $-1.5$, then to 0 and back to $-1.5$. Take signed steps $d=\pm1/M$. For each step with midpoint $x$, pair slider cell $u=0,\ldots,n-1$ with board cell $u+i-n/2$ where $i=\lfloor nx+1/2\rfloor$. Start with $i_{\rm old}=-3n/2$.

The reference keeps signed displacements $A$ on the slider and $B$ on the board. Clip $A-B+d$ at $\pm(1/9+1/k)$ to get $s$, then set $A'=ks/(9+k)$ and $B'=-9s/(9+k)$ and clear unpaired board cells. Compare $9A'$ with the following reconstruction from the previous traction $T$ and offset. Read $j=u+i-i_{\rm old}$, taking $b=0$ outside the old patch and looking up $k_{\rm old}(j)$ at the old board partner of $j$.

$$
a=T_u/9,\qquad b=T_j/k_{\rm old}(j),\qquad
g=9k/(9+k),\qquad T'=\operatorname{clip}(g(a+b+d),-1,1).
$$

Drive force is the patch mean of $T'$. Masking by board material before taking that same mean gives two contributions that summed to the total within $10^{-12}$. Across all resolutions the maximum cell traction discrepancy was below $4.22\times10^{-15}$ and $9A'+kB'$ vanished.

**Controls at $(n,M)=(64,512)$.** Reset clears both inputs when the rounded center changes side. Switch clears them only for slider cells whose board material changes. Glued uses $j=u$ for every cell, keeping its old stiffness in the denominator. Peak and integrated absolute force errors use the reconstructed run as baseline and $|d|$ as integration weight.

| History | Force before and after first center crossing | Peak error | Integrated error |
|---|---:|---:|---:|
| Reconstructed | 0.99316 → 0.99047 | 0 | 0 |
| Reset | 0.99316 → 0.01143 | 0.97905 | 0.43476 |
| Switch | 0.94223 → 0.92845 | 0.07305 | 0.15844 |
| Glued | 1 → 1 | 0.05761 | 0.27128 |

**Energy audit.** Subtract the incoming mean spring energy $\langle(9a^2+kb^2)/2\rangle$ from previous storage on each step. Accumulate positive differences as release and negative magnitudes as injection. Use trial 50's mismatch and endpoint losses, heat $\langle|a+b+d-T'/g|\rangle$, work $d\langle T'\rangle$ and storage $\langle T'^2/(2g)\rangle$. Work plus injection paid for all losses and final storage to within $3.68\times10^{-14}$ before rounding in these four runs.

| History | Work | Injection | Heat | Release | Mismatch | Endpoint | Final storage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reconstructed | 7.56297 | 0 | 7.08856 | 0.31951 | 0.04197 | 0.00963 | 0.10330 |
| Reset | 7.63930 | 0 | 6.91269 | 0.57348 | 0.03915 | 0.01068 | 0.10330 |
| Switch | 7.42466 | 0 | 6.80478 | 0.45765 | 0.04766 | 0.01127 | 0.10330 |
| Glued | 7.78456 | 0.25000 | 7.69444 | 0.01369 | 0.17054 | 0.04477 | 0.11111 |

Glued carries a wood displacement into a stiffer metal spring without supplying the extra work. Reset and switch pass the injection check while discarding history, so that check alone cannot establish correct transport.

**Resolution.** At $M=512$, successive doublings of $n$ from 16 to 256 reduced peak total force differences from 0.02718 to 0.00597. At $n=64$, doubling $M$ from 128 through 1024 changed force at common endpoints by less than $1.23\times10^{-15}$ on the aligned grid, even as endpoint loss fell from 0.03821 to 0.00482.

Off grid, doubling $M$ from 150 through 300, 600 and 1200 gave successive mean absolute total force differences of 0.000692, 0.000336 and 0.000168 at common endpoints. Peak differences remained near 0.008 and each material's peak difference stayed at $1/64$. The two resolutions can assign a whole cell to different materials near a crossing. Exact agreement with the discrete reference leaves the instantaneous seam force sensitive to pairing resolution.

#### 55. Does resolving partial overlaps smooth the seam force?

Repeat trial 54 with the same midpoint geometry and signed displacement $d$. Write $nx=i+f$ with $i=\lfloor nx\rfloor$. Split each slider cell between its partners at offsets $i$ and $i+1$ in proportions $1-f$ and $f$. The board stiffness stays sharp. Store a separate traction on each piece and retain the previous cut.

**Transfer.** Reconstruct $a=T/9$ in slider coordinates and $b=T/k$ in board coordinates, extending the board field by zero outside the old patch. On each new piece $I$, average each field separately in its own coordinates using weights $|I\cap J|/|I|$ for old pieces $J$. Skip empty pieces. Apply trial 54's clipped update to these means and integrate by piece length. This resolves the instantaneous overlap exactly but discards variation within each new piece.

With 10 cells and $M=24$, explicitly subdividing each cell into 48 equal parts and averaging over each new piece reproduced total force within $3.34\times10^{-16}$. With $(n,M)=(64,32)$ every midpoint aligned and both pairing methods gave identical force traces.

**First crossing.** For $(64,512)$ take the largest absolute difference between adjacent samples while the midpoint lies in $(-0.5,0.5)$ on the outward pass. This measures variation anywhere along the joint, including changes away from the center.

| Pairing | Total | Wood | Metal | Total over the entire path |
|---|---:|---:|---:|---:|
| Rounded | 0.005988 | 0.015625 | 0.013843 | 0.017172 |
| Overlap | 0.001138 | 0.001953 | 0.002977 | 0.014255 |

At $n=64$, doubling $M$ from 150 through 300, 600 and 1200 gave successive peak total force differences at common endpoints of 0.001624, 0.000825 and 0.000414 with overlap. Mean absolute differences were 0.000614, 0.000307 and 0.000154. The rounded peaks stayed near 0.008.

**Spatial check.** Hold $M$ fixed and solve trial 54's separate springs on $2M$ cells. Every midpoint shift and the material boundary then lie on cell edges. This isolates spatial error for the chosen steps. At $n=2M$ overlap matched all three reference traces within $1.56\times10^{-15}$.

| $M$ | Peak total error, rounded $n=64$ | Overlap $n=16$ | 32 | 64 | 128 | 256 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.016193 | 0.033593 | 0.022173 | 0.012832 | 0.006685 | 0.002630 |
| 600 | 0.016920 | 0.034037 | 0.022633 | 0.013296 | 0.007156 | 0.003089 |

**Losses.** Charge the outgoing board spring energy to release. On the retained area, averaging costs $\sum_I |I|(9\operatorname{Var}_I a+k\operatorname{Var}_I b)/2$. Rebalancing the two means then costs $\sum_I |I|(9\bar a-k\bar b)^2/[2(9+k)]$. Keep trial 54's heat, endpoint loss and storage.

At $(64,512)$ work 7.562622 paid for heat 7.088375, release 0.319330, variance 0.028819, mismatch 0.013121, endpoint loss 0.009626 and storage 0.103350. Peak cumulative imbalance was below $1.31\times10^{-13}$. Variance plus mismatch was 0.041940, close to the rounded mismatch of 0.041966. Smoother force shifted where energy was lost. The overlap update took 18.29 microseconds per panel in Python with NumPy, median of five runs after warmup excluding setup, path generation and audits.

#### 56. Does a fractional board shift remove the disk's grid frequency?

Repeat trial 53's straight slide through time 24. Here the disk keeps one traction per cell. For successive midpoint positions $x_{\rm old},x$ starting from zero, take $\delta=n(x-x_{\rm old})\in[0,1]$. Let $U$ read the next axial row of old traction $T$ with zero extension. On active cells use

$$
a=T/9,\qquad B=(1-\delta)T+\delta U,\qquad b=B/18.
$$

Set $B=0$ outside the disk. Keep the cap, mode solve and force sampling unchanged. For $M=256$ the final two units gave the following axial force amplitudes. The last column uses the rough slide over the same interval.

| $n$ | Smooth rounded at $2n$ | Smooth fractional at $2n$ | Rough fractional at $2n$ | Rough fractional at 3 | Peak $\lvert F_x-P\rvert$ |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.002346 | 0 | 0 | 0.002115 | $4.45\times10^{-16}$ or less |
| 16 | 0.001061 | $5.56\times10^{-17}$ or less | 0 | 0.002395 | $4.45\times10^{-16}$ or less |
| 32 | 0.000417 | 0 | 0 | 0.002472 | $4.45\times10^{-16}$ or less |

These tails are consistent with full forward sliding. Since $T'_x\le c$ in every cell, equality of the positive weighted sums puts the cells at the forward cap to numerical precision. The surviving profile line at 3 follows the prescribed normal load. It gives little evidence about history accuracy. At $n=64$ the rough force departed from load by up to $1.47\times10^{-6}$ and the grid amplitude was $2.52\times10^{-10}$ with the Nyquist bin counted once.

**Energy check.** Split the board loss $w\sum(|T|^2-|B|^2)/36$ into variance $w\delta(1-\delta)\sum_{\rm active}|T-U|^2/36$ and edge release. The latter counts the fraction $\delta$ of old board energy shifted outside the active mask, including the dropped first row.

For the rough $(16,256)$ run, drive work 48.072895 and negligible net geometric work supplied heat 47.273374, edge release 0.070466, variance 0.453358, mismatch 0.043177, endpoint loss 0.097134, damping 0.019630 and final shear and modal storage 0.095622 and 0.020133. Peak cumulative imbalance was below $3.05\times10^{-13}$. Variance fell from 0.691525 to 0.280949 as $n$ rose from 8 to 32 at $M=256$, yet rose from 0.384172 to 0.498350 as $M$ rose from 128 to 768 at $n=16$. Removing the grid line leaves appreciable numerical mixing.

At $(16,256)$ the rough slide took 34.74 microseconds per panel with fractional shift and 36.77 with rounding under trial 55's timing convention. This test covers positive axial motion only. It leaves general wipes, acoustic radiation and audibility open.

#### 57. Can the flat seam advance directly between reversals?

**Why test continuous transport?** On a periodic unit strip with stiffnesses 9 and 18, initialize $T=0.75\cos(18\pi u)$ at 135 cell centers. Advance a distance $1/8$ in $m$ steps $d=1/(8m)$ with cap 2. No clipping occurs. For a board shift multiplier $H$ the nonconstant mode retains a fraction $|(2+H)/3|^{2m}$ of its original energy. Trial 56's interpolation uses $H=1+135d(\exp(18\pi i/135)-1)$ and exact Fourier translation uses $H=\exp(18\pi i d)$. Increasing $m$ from 256 to 4096 changed retention from 0.38558 to 0.37856 for interpolation and from 0.95755 to 0.99729 for Fourier translation. Even an exact shift loses energy when the springs rebalance at finite steps. This smooth periodic control has neither a seam nor an edge.

**Continuous model.** Return to trial 54's flat slider, fixed scalar stiffnesses, unit cap, prescribed translation and unloaded start. Let $r$ be the center, $u\in[-1/2,1/2]$ the slider coordinate and $y=r+u$ the board coordinate. Write $\alpha(y)=9/k(y)$, equal to 1 on wood and $1/4$ on metal. Inside either material the unclipped update reads the slider traction at $u$ and the old board traction at $u+\Delta r$. Expanding to first order along a monotone leg gives

$$
T_{\rm trial}=\frac{T(u,r)+\alpha T(u+\Delta r,r)+9\Delta r}{1+\alpha},
\qquad
(1+\alpha)\partial_r T-\alpha\partial_u T=9.
$$

Thus $du/dr=-\alpha/(1+\alpha)$ and $dy/dr=1/(1+\alpha)$. Continue traction across the zero-width joint without an impulse. The label $z=u+\alpha(y)y$ stays constant because $\alpha(y)y$ is continuous at zero. Inverting gives $y=(z+r)/(1+\alpha(z+r))$. Along a characteristic the elastic increment is $9\Delta y$, where $\Delta y$ measures only the part in contact. The prescribed slider increment $\Delta r$ generally differs from $\Delta y$.

**Edges and reversals.** For a leg from $r$ to $q$ set $s=\operatorname{sign}(q-r)$, $e=s/2$ and $Z(u,r)=u+\alpha(r+u)(r+u)$. Process the entire interval swept by the active labels $[Z(-1/2,r),Z(1/2,r)]$.

- Entry occurs when $s[z-Z(e,r)]>0$. Start unloaded at $y_0=(z-e)/\alpha(z-e)$. Otherwise use the old traction and the inverse at $r$.
- Exit occurs when $s[z-Z(-e,q)]<0$. Stop at $y_1=(z+e)/\alpha(z+e)$. Otherwise use the inverse at $q$ and retain the new traction.
- Apply both tests independently. A label that enters and exits contributes work and losses even though it appears in neither endpoint state.

With $\Delta y=y_1-y_0$, set $T_1=\operatorname{clip}(T_0+9\Delta y,-1,1)$. Monotonicity permits one clip per leg. Split at every reversal.

**Work and storage.** At fixed $r$, $du=dz/(1+\alpha)$, so force is $\int T\,dz/(1+\alpha)$ and spring energy is $\int T^2\,dz/18$ over active labels. For work, $T\,du\,dr=T\,dz\,dy$. Integrate the elastic ramp and the remaining saturated travel separately. Per unit label length,

$$
L=\min(|\Delta y|,(1-sT_0)/9),\qquad
W=sL(T_0+T_1)/2+|\Delta y|-L,\qquad
Q=\left|\Delta y-(T_1-T_0)/9\right|.
$$

Then $W-Q=(T_1^2-T_0^2)/18$. Charge $T_1^2/18$ to release on exit. Using endpoint force times $\Delta r$ would approximate the ramp and miss the work of labels that already left.

**Force reference.** Use midpoint quadrature on $[-2.5,1]$ with $N$ labels per unit. At $M=512$, increasing $N$ from 2048 to 8192 changed total force by at most $3.66\times10^{-7}$ across all 4608 endpoints. Compare both discrete schemes with $N=8192$ at these endpoints. Their pairing uses midpoint geometry, so the discrepancies include that timing difference.

| $n$ | Rounded peak | Overlap peak | Rounded mean absolute | Overlap mean absolute |
|---:|---:|---:|---:|---:|
| 16 | 0.049447 | 0.038819 | 0.012735 | 0.012979 |
| 64 | 0.021792 | 0.018539 | 0.004910 | 0.004868 |
| 256 | 0.009120 | 0.008443 | 0.001699 | 0.001689 |
| 512 | 0.006219 | 0.005833 | 0.001107 | 0.001085 |

Overlap reduced peaks on these grids. Mean errors were similar and even favored rounding at $n=16$. Trial 55's fixed-step reference still has finite-step error.

**Four legs.** At $N=8192$, advancing once per leg gave the following cumulative results. Each of the first two legs contained 2048 labels that entered and exited within that leg. Neither shorter leg contained any.

| Center | Total force | Wood | Metal | Work | Heat | Release | Storage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 0.986111 | 0 | 0.986111 | 2.810314 | 2.625386 | 0.116770 | 0.068158 |
| -1.5 | -0.944444 | -0.944444 | 0 | 5.417438 | 5.117670 | 0.196888 | 0.102881 |
| 0 | 0.986111 | 0.500000 | 0.486111 | 6.448174 | 6.099537 | 0.259645 | 0.088992 |
| -1.5 | -0.944444 | -0.944444 | 0 | 7.513632 | 7.091821 | 0.318930 | 0.102881 |

Compared with 4608 characteristic panels on the same labels, the four terminal traction arrays differed by at most $2.23\times10^{-16}$. Terminal forces and storage agreed exactly and cumulative work, heat and release differed by less than $7.70\times10^{-13}$. Peak balance defect was below $1.53\times10^{-15}$ for the four legs and $4.61\times10^{-13}$ for the panel audit.

Python with NumPy took 137.90 microseconds per leg at $N=2048$ and 976.03 at $N=8192$, median of seven batches of 20 paths after warmup. Timing includes clearing traction between paths, edge handling, energy terms and endpoint forces, excluding grid setup. Four advances supply only four terminal states. They do not produce the intervening force trace needed for modal feedback or audio. The derivation assumes a fixed footprint and scalar monotone loading between turns. Its applicability to changing caps, curved paths and coupled motion remains untested.

#### 58. Can one characteristic cross an arbitrary sequence of panels?

Keep trial 57's prescribed motion, continuous traction and unit cap. Tile $[-2,2]$ with disjoint interiors and finite positive stiffness $k_i$ on each interval. Joining the local expressions $\alpha_i y$ at a seam $b$ would introduce a label jump $(\alpha_{i+1}-\alpha_i)b$. Instead accumulate each panel's width times $\alpha_i=9/k_i$ and interpolate linearly between boundaries.

$$
A(y)=\int_0^y\alpha(x)\,dx,\qquad B(y)=y+A(y),\qquad z=u+A(y).
$$

Both maps increase strictly. Along trial 57's characteristic $dz/dr=du/dr+\alpha\,dy/dr=0$, including continuity at each seam. At center $r$ use $y=B^{-1}(z+r)$. Replace the edge map by $Z(u,r)=u+A(r+u)$ and use $A^{-1}(z-e)$ at entry and $A^{-1}(z+e)$ at exit. Process all swept labels, including those absent at both ends. The same ramp, heat and release formulas apply since $y$ stays monotone. Integrate endpoint force over each panel with weight $dz/(1+\alpha_i)$ and storage with weight $dz/18$ on $T^2$.

**Reproduction.** Start unloaded and visit centers $-1.5,1.5,-1.5,0,-1.5$. Use midpoints $z=(j+1/2)/N$ for integer $j$, with left-closed, right-open intervals. In order of increasing panel count use interior boundaries and stiffnesses

- $0$ with $(9,36)$.
- $(-0.18,0.28)$ with $(9,36,6)$.
- $(-0.35,-0.11,0.27)$ with $(9,36,6,18)$.
- For 128 panels use NumPy's default generator seeded with 57. Draw 128 uniform widths on $[0.5,1.5)$, rescale their sum to 4 and accumulate from $-2$. Draw 128 uniform stiffnesses on $[5,40)$ from the same stream.

At $N=8192$ the first two legs each had the through counts below. Neither shorter leg had any. Force errors are maximum absolute differences over four endpoints against $N=262144$, with the panel column also maximized over panels.

| Panels | Through per long leg | Loaded at center 0 | Force at 0 | Total error | Panel error | Panel error at $N=32768$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2048 | 2 | 0.986111 | 3.39e-8 | 3.39e-8 | 5.27e-10 |
| 3 | 8315 | 3 | 0.919983 | 2.18e-5 | 3.66e-5 | 1.22e-5 |
| 4 | 5284 | 4 | 0.972185 | 3.73e-5 | 5.80e-5 | 1.53e-5 |
| 128 | 2516 | 33 | 0.969260 | 8.16e-5 | 7.94e-5 | 2.46e-5 |

**Subdivision checks.** At fixed $N=8192$, replacing four advances by 4608 equal-distance steps changed endpoint traction by less than $3.11\times10^{-15}$ and each cumulative energy term by less than $7.70\times10^{-13}$. Peak balance defect stayed below $4.61\times10^{-13}$. Splitting every panel at 43% of its width while preserving stiffness leaves both maps unchanged. After summing child forces, the maximum difference across forces, traction and energy terms was below $5.22\times10^{-14}$.

These checks preserve the label grid. A panel whose active image in $z$ is narrower than $1/N$ can miss every midpoint. In the 128-panel case the peak panel error at $N=2048$ was $3.39\times10^{-4}$. Refining the time step cannot recover that spatial detail. The dense comparison itself is a quadrature estimate.

#### 59. What loads appear at a T-junction or a four-way crossing?

Translate a unit square along the same axis without rotation or transverse motion. Cut the board into rows at every transverse boundary. Each row of height $h$ follows trial 58 independently with $A(-2)=0$, midpoints starting at $-1/2+1/(2N)$ and all integrals weighted by $h$. The constant shift in $A$ moves the label origin. Assign force by final position. Assign heat by intersecting the saturated path from $y_0+sL$ to $y_1$ with each panel and multiplying its overlap length by $h\,dz$. This counts sliding on panels already left.

Start from the two-panel seam. For the T, split the right side at transverse coordinate $0.125$ within $[-0.5,0.5]$, keeping stiffness 36 below and using 4.5 above. For the crossing also split the left side there, keeping 9 below and using 18 above. From rest with zero traction prescribe centers $-1.5,-0.375,0,0.375,0.1875,-0.125$. At $N=8192$ the first return to $0.1875$ gave the following signed loads. Columns follow lower left, lower right, upper right, upper left, with an unsplit side reported once.

| Geometry | Left | Right | Upper right | Upper left | Total | Cumulative heat |
|---|---:|---:|---:|---:|---:|---:|
| Seam | −0.029102 | −0.240625 | — | — | −0.269727 | 1.531636 |
| T | −0.015259 | −0.150391 | +0.104818 | — | −0.060832 | 1.480999 |
| Crossing | −0.018188 | −0.150391 | +0.104818 | −0.011556 | −0.075317 | 1.519799 |

At the crossing the upper right still pushes forward while three panels push backward. A single resultant loses these opposing loads. At the final center the four accumulated heats were $(0.772027,0.288930,0.083370,0.500832)$, totaling 1.645158 before rounding. On a fresh pass ending exactly at $-0.5$ both right forces were zero. Advancing the endpoint by $1/8192$ gave $6.03\times10^{-8}$ and $2.51\times10^{-8}$.

**Controls.** Quartering each rectangle at its midlines and regrouping by original owner changed reported forces and energy terms by less than $4.45\times10^{-16}$. Sixteen equal steps per leg changed them by less than $2.89\times10^{-15}$ at matched endpoints. Balance defects stayed below $4.67\times10^{-15}$ and panel heat sums agreed with total heat within $10^{-11}$.

For an independent first-leg check, trace physical midpoints $x$ at density 65536 backward from $q=-0.375$. Begin with remaining center travel $D=q+1.5$ and leading-edge gap $g=q+0.5-x$. From $y=x$ walk left through panels with left edge $b$, taking $d=\min(y-b,D/(1+\alpha),g/\alpha)$ and subtracting $d,(1+\alpha)d,\alpha d$ from $y,D,g$ respectively. Integrating $\min(1,9(x-y))$ gave panel forces within $1.37\times10^{-9}$ of the forward calculation. This check covers collinear passage with disjoint prescribed contact areas. It does not test transverse transport or feedback.

#### 60. Can separate contacts solve independently on a mobile slider?

**Separate experiment.** Hold two, three or four unit pads fixed in contact topology for four dimensionless time units. There is no moving seam or entry and exit here. Each pad $j$ (starting at zero) contacts a different mobile support. Give each body one translation $x$ and one mode $w$. The incidence matrix $G$ measures relative motion, with one slider $s$ shared by all rows.

$$
(Gq)_j=x_s-x_j+(0.8-0.5j)w_s-0.6w_j,\quad
C_{ij}=(0.10+0.01j)\delta_{ij}+\beta\exp[-((i-j)/2)^2],\quad
c_j=0.7+0.1j.
$$

Use $\beta=0.04$ for the shared compliance, diagonal mass $M$ and stiffness $K$. Translation masses are 0.55 and $0.8+0.2j$ with zero stiffness. Mode masses are 0.25 with stiffnesses 6 and $4+j$ respectively. Start at zero displacement, mode velocity and traction, with translation velocities $1.1$ and $0.55(-1)^j$.

**Coupled step.** For step $h$, $a=h/2$, set $D=(M+a^2K)^{-1}$ and $v_f=D(Mv-aKq)$. Let $d=0$ for free motion. Solve the box variational inequality for new traction $z$ from old traction $t$.

$$
H=C+haGDG^\top,\quad y=Ct+hGv_f+d,\qquad
|z|\le c,\quad (p-z)^\top(Hz-y)\ge0\quad\text{for all } |p|\le c.
$$

Starting at $t$, repeatedly project $z+(y-Hz)/\lambda_{\max}(H)$ onto the box until the largest component change is below $2\times10^{-14}$, allowing 150 iterations. Advance with

$$
v_m=v_f-aDG^\top z,\qquad v'=2v_m-v,\qquad q'=q+hv_m,\qquad
\ell=hGv_m+d-C(z-t)=y-Hz.
$$

Translation reactions cancel because each row has opposite translation coefficients. The transpose returns the same power, $z^\top Gv_m=v_m^\top G^\top z$. With $E=(v^\top Mv+q^\top Kq+t^\top Ct)/2$, the step satisfies

$$
E'-E=z^\top d-\underbrace{c^\top|\ell|}_{\text{sliding heat}}
-\underbrace{(z-t)^\top C(z-t)/2}_{\text{numerical loss}}.
$$

The inequality gives $z^\top\ell=c^\top|\ell|$. Evaluating shear work with the new traction produces the extra quadratic loss. Counting it as friction overstates heat.

**Checks.** At 32 steps per unit, enumerate lower, free and upper status for each pad, solve the free block and accept a unit-step projection residual below $10^{-12}$. Peak traction disagreement with this independent solve was below $1.98\times10^{-14}$. Across the free shared runs at 32, 64 and 128 steps per unit, maximum momentum drift was below $4.16\times10^{-14}$, power mismatch below $1.34\times10^{-15}$ and cumulative energy defect below $1.28\times10^{-12}$. No cap was exceeded.

The first two error columns compare altered models to the coupled solution at 32 steps per unit. The last two compare the coupled solution at matching times. All entries are maximum absolute traction differences across pads and time.

| Pads | Diagonal solve | Copied sliders | 32 to 64 | 64 to 128 |
|---:|---:|---:|---:|---:|
| 2 | 1.148871 | 0.885444 | 0.054943 | 0.037034 |
| 3 | 1.600000 | 1.600000 | 0.097959 | 0.073515 |
| 4 | 1.788951 | 1.631967 | 0.074142 | 0.050033 |

For four pads at rate 32, initial energy 0.998250 ended as body energy 0.201283, stored shear 0.063331, numerical loss 0.111487 and heat 0.622149. At rate 128 loss fell to 0.033946 and heat rose to 0.677195. Even a balanced step leaves measurable time discretization error.

**Counterexamples.** Using only the diagonal of $H$ in the solve while retaining the full history and body update already changed four-pad traction by 0.118574 on step one. Momentum still balanced within $1.74\times10^{-14}$ but the energy defect reached 15.3691. Giving each pad a separate slider mass and mode and replacing the Gaussian kernel by the identity balances a different system. It doubles the four-pad initial energy to 1.996500.

To isolate the coupling, set $\beta=0$. Slider copies still changed free four-pad traction by up to 1.844010. Now remove both slider columns from the contact response and prescribe $d_j=1.1h$, accounting for drive work $z^\top d$ and external impulse $h\sum_j z_j$. With local compliance the copied and shared traces agreed within $3.00\times10^{-15}$. Restoring $\beta=0.04$ under prescribed drive raised the difference to 0.394190. Disjoint areas permit independent solves here only when both compliance and motion response decouple. Combining shared mobile feedback with the moving footprint of trials 58–59 remains untested.

#### 61. What changes when a moving square drives several modes?

Translate a unit square without rotation along $r(t)=(-0.82\cos(\pi t/2),0.36\sin(\pi t))$ for $0\le t\le4$. Start unloaded at rest. Take $M$ steps per unit time, $h=1/M$, center each footprint halfway between successive prescribed positions and use their difference $d$ as drive. Intersect slider and board squares of pitch $1/n$ in both directions. The slider grid starts at $(-0.5,-0.5)$ in slider coordinates and the board grid passes through the origin. Use multiples of eight for $n$. Split at board coordinates $x=0,y=0.125$. In lower left, lower right, upper right, upper left order the board stiffnesses are $k=(9,36,4.5,18)$.

**History.** For each new rectangle of area $w$ average the previous vector traction twice by exact overlap, once in slider coordinates ($A$) and once in board coordinates ($B$). Divide by the full new area, counting uncovered board as zero. Put $s=A/9+B/k$ and $C=1/9+1/k$. Each rectangle has one board owner $j$.

**Response.** Use a common planar slider mode and one independent planar mode per owner. In that order use masses $m=(0.55,0.8,1,1.2,1.4)$, stiffnesses $K=(25,16,20,24,28)$ and unit damping. For $a=h/2$, $D=(m+a+a^2K)^{-1}$ componentwise, start at $v_f=D(mv-aKq)$ and iterate

$$
z=\operatorname{proj}_{\|\cdot\|\le c}[(s+d+h(\bar v_0-\bar v_j))/C],\quad
P_j=\sum_{i\in j}w_i z_i,\quad F=\sum_jP_j,\quad
\bar v=v_f-aD(F,-P_1,\ldots,-P_4).
$$

Here $i\in j$ indexes rectangles belonging to owner $j$. Use $c=1$ unless specified. Stop at maximum component change below $2\times10^{-14}$ within 100 iterations. Set $q'=q+h\bar v$, $v'=2\bar v-v$ and retain $z$ with its footprint. The slider and board reactions cancel. At $(n,M)=(16,64)$ local and modal reaction powers agreed within $5.0\times10^{-16}$. Substituting the free slider velocity only in the traction solve changed total force by up to 0.005128 and broke cumulative energy balance by 0.013714.

**Energy.** Write $\ell=s+d+h(\bar v_0-\bar v_j)-Cz$. Stored energy combines modal kinetic and potential energies with $\sum w C\|z\|^2/2$. Subtract board energy over departing area from old shear energy to obtain $R$. The step balance is

$$
F\cdot d=\Delta E+\sum w c\|\ell\|+h\sum_i\|\bar v_i\|^2+
E_{\rm exit}+V+J+L,
$$

$$
V=R-\tfrac12\sum w(\|A\|^2/9+\|B\|^2/k),\qquad
J=\tfrac12\sum w\|A-B\|^2/(9+k),\qquad
L=\tfrac12\sum w\|Cz-s\|^2/C.
$$

Averaging discards within-rectangle variance $V$. Equilibrating the two averages costs $J$. Endpoint traction introduces numerical loss $L$. Only the slip term counts as heat. Work 3.774209 supplied heat 2.914681, damping 0.223231, exit energy 0.274383, $V=0.057250$, $J=0.040125$, $L=0.052847$ and final energy 0.211692. Peak cumulative defect was below $3.14\times10^{-15}$.

**Controls.** At $t=1$ the four loads were $(0.27618,-0.12510)$, $(0.25838,-0.15314)$, $(0.14082,-0.07448)$ and $(0.17544,-0.08688)$. With all board stiffnesses 9, replacing one owner by four changed total force by up to 0.199082. Restoring mixed stiffness with four owners changed it by 0.169888. Separately, subgrouping the same rectangles by whether $|x|$ and $|y-0.125|$ exceed or equal 0.25 and summing back to each owner before every response update changed recorded quantities by less than $5.56\times10^{-15}$ across the single uniform and four mixed cases. This tests summation order only. It leaves the mesh and degrees of freedom intact.

For an independent check use $(8,32)$, round prescribed positions through time 2 to multiples of $1/32$ and retrace them. Store the two spring extensions separately on pitch $1/64$, clear departed board cells, average their sum by slider and board cell pair and solve the ten real modal equations with a root solver to residual below $10^{-13}$. Maximum force, displacement and velocity differences were below $2.26\times10^{-14},9.84\times10^{-16},4.40\times10^{-15}$ respectively. For the original path, doubling $(8,32)$ three times gave successive peak force differences 0.033733, 0.022245 and 0.014182 at matched times.

**Geometry remains prescribed.** Modal velocities affect slip while overlap follows $r$ alone. Peak relative displacement 0.11771 exceeded the 0.0625 cell pitch. Multiplying all modal masses, damping and stiffnesses by 100 reduced it to 0.001196. Against a factor of $10^{12}$ the respective peak force differences were 0.232093 and 0.002346. These runs leave the effect of moving the actual contact boundaries with the modes open.

#### 62. Can the square pause and restart at a crossing?

Use trial 61 with $n=16$ and prescribe a traction cap $c=1+0.1\cos(3\pi x-0.9)$ at each rectangle's board midpoint. This varies the friction limit directly. No surface height or normal response is solved. Move linearly from $(-1.25,-0.25)$ to $p=(0.125,0.0625)$ in one time unit, hold for two, then follow $p+(0.018\sin(3\pi t),0.012\sin(3\sqrt2\pi t))$ for two with time reset at restart.

At $M=128$ the first and last hold forces were $(0.910009,0.206820)$ and $(0.831372,0.188948)$. Freezing the first force throughout would miss a peak change of 0.110792. The modes continue to move. Copying the full state at the end of the hold reproduced all total and owner forces exactly at both rates. The table gives peak total force differences after one change at restart. Omitting one average affects only the first transfer directly.

| Omission | $M=64$ | $M=128$ | Last time unit at 128 |
|---|---:|---:|---:|
| Slider average | 0.506013 | 0.506932 | 0.368989 |
| Board average | 0.343998 | 0.344821 | 0.253407 |
| Previous traction | 0.850012 | 0.851753 | 0.645102 |
| Modal displacement | 0.283600 | 0.285122 | 0.195227 |
| Modal velocity | 0.005305 | 0.005753 | 0.005547 |

**Separate seam check.** Restore unit cap and move along $y=0$ from $-1.5$ to $1.5$ at unit speed. At $n=16$ and $M=50,100,200,400$, maximum successive total force changes during passage across the seam (step starts from $-0.5$ through $0.5$) were 0.002596, 0.001640, 0.000993 and 0.000531. Across the full path, successive rate doublings changed matched forces by at most 0.002354, 0.001226 and 0.000612. At rate 400 doubling $n$ from 8 to 16 and then 32 still changed forces by 0.014270 and 0.008533. With owners and modes retained, setting all stiffnesses to 9 changed the crossing force by up to 0.015475 at $n=16$ and 0.015905 at 32. Small time increments alone do not resolve this spatial error.

#### 63. Which force ripple follows the grid?

Use one owner of stiffness 9 at $r(t)=(2t-0.25,0)$, $M=256$. Take the last two time units of 24 with live modes. For each frequency report twice the magnitude of the unwindowed longitudinal force Fourier coefficient divided by sample count. Trial 62's cap passes at 3 cycles per time unit. Board grid lines pass at $2n$. Compare trial 61's intersected cells with fixed slider cells that still average board history in board coordinates but omit the extra cuts at board grid lines.

| $n$ | Unit cap, grid amplitude | Varying cap, amplitude at 3 | Fixed cells, amplitude at 3 with varying cap | Unit cap mean | Fixed cells, unit cap mean |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.003289 | 0.021416 | 0.022418 | 0.973625 | 1.000000 |
| 16 | 0.000840 | 0.019846 | 0.020616 | 0.960802 | 0.972656 |
| 32 | 0.000222 | 0.018994 | 0.019296 | 0.953844 | 0.958984 |

With unit cap the component at 3 stayed below $2.10\times10^{-10}$ and the fixed-cell grid component below $1.46\times10^{-11}$. The fixed-cell refinement collapses identical transverse rows. The full square at $n=16$ reproduced the displayed fixed-cell results.

**Isolate the cause.** Lock all modes, use unit cap and $n=16$, run for four time units and analyze the last two. The grid amplitude remained 0.00084028. Adding $1/(4n)$ to the longitudinal offset used only to locate board cuts advanced the Fourier phase from $-0.96167$ to $0.60913$ radians with unchanged amplitude. A half-cell shift gave $2.17992$. Fixed slider cells gave zero grid amplitude, yet raised the mean from 0.960802 to 0.972656. At board stiffness 18 the corresponding means were 0.991234 and 1. The changing subdivision can generate a line without vibration or cap variation. Removing the line changes the mean and leaves its continuum accuracy open. The fixed-cell control covers a uniform owner, so it does not establish how to transfer history across a material seam.

#### 64. Does endpoint traction enforce the local law on physical rings?

**Separate fixed disk.** Apply trial 60's endpoint work convention to trial 34's dense radial compliance, mapped quadrature and modal traces. No square or moving owners enter this test. Use trial 33's active set for fractions $z$ starting from $\alpha$. For time step $\delta$, $a=\delta/2$, unit modal masses, damping $c$, stiffness $k$, let $D=\operatorname{diag}(1/(1+ac+a^2 k))$ and $v_f=D(v-akq)$ with componentwise products. Solve the box problem and advance with

$$
L=K+\delta aGDG^T,\quad f=K\alpha+m\Delta X+\delta Gv_f,\quad
\bar v=v_f-aDG^Tz,\quad q'=q+\delta\bar v,\quad v'=2\bar v-v.
$$

Charge $(m^Tz)\Delta X$ as work, $\|p\|_1$ for $p=f-Lz$ as heat, $\delta\sum c_i\bar v_i^2$ as damping and $(z-\alpha)^TK(z-\alpha)/2$ as numerical loss. Replace $\alpha$ by $z$.

**Passive release.** Use trial 33's initial conditions and $G=-g$, $\Delta X=0$, $c=0.04$, $k=1$. Its foundation equation gives $s=0.16521306$ at time one. With $b=(1+s)^{-1/2}$, center fraction $2/b-1=1.158901$ exceeds the limit and heat $3\int_b^1(1-x^2)((1+s)x^2-1)\,dx=0.000861826$. Trial 36's moving-front reference instead gives $s=0.16702951$ and heat 0.030871525. At 512 rings, increasing steps from 4096 to 16384 moved $s$ from 0.16702339 to 0.16702799 and heat from 0.030870528 to 0.030871311. Numerical loss fell from $3.64\times10^{-6}$ to $9.11\times10^{-7}$. Both balances closed within $2.61\times10^{-13}$ of 0.4. The small foundation heat accompanies an inadmissible traction field.

**Local slip.** Separately drive trial 34's 64 modes from zero with $X=0.75\sin(4t)$ over $[0,2\pi]$. Compare the peak ring gap $(|p_j|-z_jp_j)/(m_j\delta)$ with $(|\ell|-z_j\ell)/\delta$ using trial 34's reconstructed slip at four squared-radius midpoints per ring. For release replace the imposed and modal motion in that reconstruction by $-\delta\bar v r^2$. With 4096 steps the following maxima show the effect of spatial averaging.

| Rings | Release ring | Release sampled | Driven ring | Driven sampled |
|---:|---:|---:|---:|---:|
| 64 | 1.66e-12 | 0.00886 | 3.89e-13 | 0.07967 |
| 512 | 4.28e-12 | 0.00303 | 7.34e-13 | 0.02680 |

At 64 rings increasing to 32768 driven steps reduced numerical loss from 0.021757 to 0.002724 while the sampled peak reached 0.08172. At 4096 steps doubling probe quadrature order from 12 to 24 preserved 0.07967, whereas 16 probes per ring found 0.08139. The ring residual certifies only the averaged solve. Samples give no bound between probes.

**Missed return history.** Repeat trial 44's prescribed reversal on 512 rings from $\alpha=1$ with signed increments totaling $0.16702951,-0.08,0.08$, each in 4096 steps. Set $L=K$, $f=K\alpha-g\Delta s$. After the first return step count transitions from $|\alpha_j|=1$ to $|z_j|<1-10^{-10}$. By return distance 0.06 there were 15 such transitions back into stick. One solve from the turn missed a peak fraction difference of 0.00209825 and gave heat 0.0000970725 against accumulated 0.0000972247, although the modal load differed by only $1.39\times10^{-9}$. With 1024 steps per leg the count was 16 and the fraction difference 0.00209816. At 0.08 the 4096-step field agreed with the direct solve within $1.59\times10^{-9}$. The count depends on sampling, and final agreement hides intermediate resticking. These radial checks leave nonlocal coupling across changing contact partners untested.

#### 65. Which cuts should carry traction history across a seam?

Repeat trial 61 with the same slider grid, four owners, unit cap and live modes. Keep only physical board boundaries. At each step let $b$ be the prescribed footprint center at midstep. Insert $-b_x$ and $0.125-b_y$ into the respective slider edge lists when inside $(-0.5,0.5)$ and farther than $10^{-13}$ from an existing edge. Store one traction per resulting rectangle. Translate both edge lists by $b$ for the board average and continue to compute both overlap averages on every step. This keeps each rectangle within one owner while removing the intermediate board grid lines.

**Cuts versus grouping.** At $(n,M)=(16,128)$ the peak Euclidean difference in total force from trial 61's full grid was 0.027738. Regrouping the same rectangles before summing each owner's load as in trial 61 changed total force by less than $10^{-15}$. To isolate subdivision, use a single board owner with stiffness 9 and the first board mode everywhere. Starting from uncut slider cells, insert the two seam lines as fictitious boundaries with identical properties and the same mode on both sides. Peak force difference was 0.004988 against less than $1.46\times10^{-15}$ for regrouping alone. A cut changes which tractions are averaged together on the next transfer.

**Refinement.** For the four physical owners on trial 61's curved path, compare each run with its successor at matching step ends. Entries give peak total force difference followed by the largest individual owner force difference over all owners and times.

| Refinement | First doubling | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| $n=8$ to 64, $M=128$ | 0.03417 / 0.03068 | 0.02514 / 0.02108 | 0.01619 / 0.01280 | — |
| $M=32$ to 512, $n=16$ | 0.01871 / 0.01859 | 0.00980 / 0.00971 | 0.00501 / 0.00497 | 0.00254 / 0.00252 |
| $n=8$ to 64, $M=4n$ | 0.04044 / 0.03616 | 0.02894 / 0.02031 | 0.01746 / 0.01241 | — |

At fixed $n=16$, doubling the rate four times reduced endpoint loss $L$ from 0.10139 to 0.00658 while mixing loss $V$ rose from 0.08340 to 0.14999. At fixed $M=128$, refining space reduced $V$ from 0.19670 to 0.03621.

**Sustained sliding.** Prescribe $r(t)=(2t-1.25,0)$ for 24 time units at $(16,256)$. The square crosses the vertical seam and continues to straddle the horizontal seam between board stiffnesses 36 and 4.5. Use trial 63's longitudinal spectrum and mean over the last two time units, with trial 62's midpoint sampling for the varying cap. Report $V$ over all 24 units.

| Board cuts | Cap | Amplitude at 32 | Amplitude at 3 | Mean force | $V$ |
|---|---|---:|---:|---:|---:|
| Full grid | Unit | 0.0008442 | 4.50e-9 | 0.962486 | 0.38715 |
| Physical seams only | Unit | 3.07e-10 | 3.99e-9 | 0.969238 | 0.82243 |
| Full grid | Varying | 0.0005941 | 0.016572 | 0.962221 | 0.40746 |
| Physical seams only | Varying | 1.69e-8 | 0.017182 | 0.969235 | 0.87661 |

The last two time units differed from the preceding two by at most $4.87\times10^{-7}$ pointwise. Removing the intermediate cuts suppressed the grid line while retaining the imposed cap response. With unit cap the mean rose by 0.006752 and mixing loss more than doubled. Peak cumulative energy defect stayed below $3.75\times10^{-14}$ across these runs with $V$ charged separately from slip heat. Balance accounts for discarded history variance but cannot establish which mean is more accurate. As in trial 61, modal motion changes slip while the prescribed path alone determines contact geometry.

#### 66. Can a moving square carry history without averaging it at each step?

Lock the modes on trial 61's polygonal approximation to the curved path. Use the unit cap and an unbounded board. Write $Y$ for board position, $u=Y-r$ for slider position, $T$ for traction, $\alpha=9/k$ and $m=1+\alpha$. In the sticking interior the slider extension $T/9$ changes following the slider and the board extension $T/k$ changes at fixed $Y$. Equating the sum of their rates to the imposed velocity gives

$$
m\partial_t T+\dot r\cdot\nabla_Y T=9\dot r,\qquad
\dot Y=\dot r/m,\qquad \dot u=-\alpha\dot r/m.
$$

The density $m$ has flux $m\dot Y=\dot r$ on both sides of every stationary seam. Carry continuous traction and constant mass $w=m\,dA$ along each characteristic. Split travel at the seams, using the new speed immediately. An increment $dY$ consumes $m\,dY$ of the drive and moves the slider coordinate by $-\alpha\,dY$. The current contributions to area, owner force and elastic energy are $w/m$, $wT/m$ and $w\|T\|^2/18$. Relative to the moving square the mass flux is $-\alpha\dot r$. Inject zero traction on leading faces with mass $\alpha$ times swept area. Stop at the first trailing face and charge the remaining elastic energy there as release. A stationary chord changes nothing.

**Vector slip.** Resolve the incoming traction as $(x,y)$ along and perpendicular to the chord. For board travel length $l$ set $p=\sqrt{1-y^2}$, $b=\min(9l,\max(0,p-x))$ and $H=9l-b$. The elastic part ends at $(x+b,y)$. When $H>0$, remove the outward normal component of the unit drive on the yield circle. The parallel component then obeys $dx/dH=1-x^2$ from $p$, so with $D=\cosh H+p\sinh H$ the endpoint, heat and work per unit mass are

$$
T'=\left(\frac{p+\tanh H}{1+p\tanh H},\frac yD\right),\qquad
Q=\frac{\log D}{9},\qquad W=\frac{(x+b/2)b}{9}+Q.
$$

For $H=0$ use the elastic endpoint and zero heat. For $(1,0)$ driven upward through $l=1/9$ the result in fixed axes was $(0.64805427,0.76159416)$ with heat 0.04819787. One endpoint projection missed the vector by 0.08035. Splitting the drive into 65,536 equal projections reduced this to $2.15\times10^{-6}$.

**Sampling.** Let $g(i)$ be the fractional part of $(i+1/2)(\sqrt5-1)/2$. Start with $n^2$ unloaded samples at $u=(i+g(j),j+g(i))/n-(1/2,1/2)$ with mass $m/n^2$, indices from 0 through $n-1$. Accumulate $n$ times the inward normal travel separately for each face, retaining the counter through reversals. On each half-open counter interval emit a sample whenever it contains $j+g(i)$ for integer $j$ and row $i$. Interpolate the entry time, use tangent coordinate $(i+g(j))/n-1/2$ along the positive axis rotated a quarter turn from the corresponding unsigned normal axis, and assign mass $\alpha(Y_{\rm entry})/n^2$. Restarting midpoint sampling on each chord with $n$ rows and $\lceil n|\Delta r_{\rm normal}|\rceil$ columns instead gave 58,874 peak live samples and 0.00436 peak area error at $n=M=128$.

The table uses persistent counters. Differences compare matched endpoints against the preceding row. Timings are local Python/NumPy medians over three paths after warmup.

| $n=M$ | Peak area error | Peak total / owner force difference | Peak live samples | µs per chord |
|---:|---:|---:|---:|---:|
| 16 | 0.025911 | – | 545 | 252 |
| 32 | 0.011743 | 0.029027 / 0.030963 | 2,157 | 400 |
| 64 | 0.002559 | 0.012342 / 0.011302 | 8,668 | 1,495 |
| 128 | 0.001270 | 0.002495 / 0.003125 | 34,678 | 4,471 |

At 128, work 3.896926 supplied heat 3.525842, exit energy 0.274270 and final storage 0.096814. Peak cumulative defect was below $9.65\times10^{-15}$. Trapezoidal integration of endpoint forces differed from accumulated work by up to 0.000173. Halving only $n$ changed total force by up to 0.002489, halving only $M$ by 0.000389. Against this same reference trial 65's remap with masses scaled by $10^{30}$ and $M=2n$ gave peak differences 0.12151, 0.07960, 0.04725 and 0.02855 for $n=8,16,32,64$. Merging the two left regions at stiffness 9 to form a T junction gave 0.12626, 0.07536, 0.04560 and 0.02860 against its own characteristic reference. These comparisons do not establish a common limit.

**Drift and capacity.** At $(64,16)$ splitting every existing chord into 16 equal pieces changed matched total and owner forces by less than $4.29\times10^{-15}$. At $n=M=32$ repeating the original loop 16 times increased peak area error from 0.01174 to 0.01641 and peak population from 2,157 to 2,262. At $n=32$ take 4,096 round trips from $(0.125,0.0625)$ by $\delta(1,0.75)$ and back. For $\delta=1/4096,1/65536$ peak populations were 1,026 and 1,025 with zero heat. Exact sample energy accounting leaves area drift possible. The test rejects chords with any component above 4 in magnitude and aborts above $4n^2$ survivors after a step. These guards give no bound on temporary storage or long-run drift.

#### 67. How much does moving the footprint with the modes change the force?

Return to trial 65's two overlap averages. Give all four materials **one shared board translation** so their seams stay joined. Use trial 61's first two modes for slider and board, unit cap and the curved drive. Clip the slider to the board rectangle $[-1,1]\times[-0.75,0.75]$ in board coordinates. Start with the actual initial footprint and zero traction. For each trial midpoint velocity rebuild the clipped mesh and both averages from the last accepted state using

$$
b=\tfrac12(r_0+r_1)+q_s-q_b+\tfrac h2(\bar v_s-\bar v_b),\qquad
d_{\rm rel}=r_1-r_0+h(\bar v_s-\bar v_b).
$$

Use $b$ for the center, project $(s+d_{\rm rel})/C$ and iterate trial 61's midpoint response with loads $(-F,F)$ and its original stopping rule. Commit geometry and traction only on convergence. The control drops the modal terms from $b$ alone. At $(64,256)$ peak force differences from the control were 0.06328 on a uniform board of stiffness 9 without edge crossings, 0.05458 with seams alone and 0.13848 with seams and finite edges. Even a uniform board changes which history enters the board average. The finite case changed area by up to 0.15046.

**Both surfaces can leave.** Integrate old $\|T\|^2/18$ over lost slider area and old $\|T\|^2/(2k)$ over lost board area separately in their respective coordinates. Deduct both from old shear energy before computing trial 61's $V$. At $(16,128)$ external work 3.377070 supplied slider and board exits 0.030653 and 0.191096, $V=0.126728$, $J=0.009976$, $L=0.020641$, heat 2.668332, damping 0.203990 and final storage 0.125654. Peak cumulative imbalance was below $8.47\times10^{-15}$. For $r=(-0.82+3\sin(\pi t/4),0.36\sin(\pi t))$ at $(16,64)$ all 112 empty steps gave zero force and the balance through reentry closed within $4.67\times10^{-15}$.

**Checks.** At $(8,32)$ a separate calculation formed every pairwise rectangle intersection and solved the two force components by root finding, rebuilding geometry from the mean of actual endpoint positions. Peak force, displacement and velocity discrepancies were below $2.34\times10^{-14},1.36\times10^{-15},4.47\times10^{-15}$. Doubling $(8,32)$ three times gave successive peak force differences 0.03441, 0.03131 and 0.01764 at matching step ends. At fixed $M=128$ the spatial doublings gave 0.02658, 0.02906 and 0.01525. At fixed $n=16$ doubling $M$ from 32 through 512 gave 0.01675, 0.00900, 0.00465 and 0.00236. Local mean time per step was 1.16 ms at $(16,64)$ and 3.28 ms at $(64,256)$.

Scaling both modal masses, damping and stiffnesses together by 1, 100 and $10^{12}$ at $(16,128)$ reduced peak force differences from prescribed geometry to 0.14527, 0.001956 and $1.97\times10^{-13}$. At scale 0.01 and $n=16$ the first step exhausted 100 iterations for $M=4,8,16$. Rates 32 and 64 completed with maxima of 52 and 17 iterations. The fixed point has no demonstrated uniform convergence guarantee. Independent material translations would require a new rule for gaps and overlaps.

#### 68. Does following characteristics remove force lines in steady sliding?

Use trial 65's straight 24-unit drive and trial 61's five modes. Geometry follows the prescribed motion alone. Collapse identical rows into lower and upper bands of heights $B=0.625,0.375$. For board abscissa $Y$, slider abscissa $u=Y-r_x$ and $\alpha=9/k$ the label

$$
z=u+\int_0^Y\alpha(\xi)\,d\xi=u+\alpha(Y)Y
$$

is continuous across the vertical seam and constant along trial 66's characteristics. At fixed time $dz=m\,dY$. Sample $z=(i+\phi)/N$ with $\phi=1/2$ in each band, mass $w=B/N$. Over each step enumerate labels from the initial trailing edge inclusive to the final leading edge exclusive. Invert $Y=(r_x+z)/m$ using the sign of $r_x+z$, clip to entry and exit at $u=\pm1/2$ and split at $Y=0$. Carry traction through the split, initialize new labels at zero and discard departing labels after their last contribution.

**Step forces.** For each segment of length $\Delta Y$ put $\tau=\Delta Y/2$. For owner $j$ project

$$
U=T+9\tau[(2,0)+\bar v_0-\bar v_j],\qquad T'=\operatorname{proj}_{\|\cdot\|\le c}U
$$

using unit cap or trial 62's cap at the segment endpoint. Accumulate $w(\tau/h)T'$ to the owner and its opposite to the slider. Iterate all segments from the old state at each midpoint velocity guess as in trial 61. Per segment charge heat $wc\|U-T'\|/9$ and endpoint loss $w\|T'-T\|^2/18$. Assign $w\|T'\|^2/18$ to storage or exit at the last segment. With live modes and unit cap at $(N,M)=(64,256)$ work 45.562668 supplied heat 42.903393, endpoint loss 0.073173, exit 2.401165, damping 0.059173 and final energy 0.125765. Peak cumulative defect was below $1.21\times10^{-13}$. The run processed up to 274 labels per step in 185 µs per step on average. At $(512,256)$ these rose to 2,185 and 617 µs.

**A moving line.** Use trial 63's spectrum, counting Nyquist once. With live modes at $(64,256)$ the unit-cap amplitude at 32 was 0.00233077. With varying cap it was 0.00239710 and the amplitude at 3 was 0.01596279. Locking the modes with unit cap retained 0.00233073 at 32. Changing $\phi$ from 0.5 to 0.75 shifted its phase from $-1.14422$ to $-2.71502$ radians with unchanged amplitude. The leading edge passes labels at $2\alpha N$ cycles per time unit. Downstream this gives $N/2$ and $4N$. At $M=256$, increasing $N$ to 128, 160 and 256 moved the dominant line to 64, 80 and 128 with amplitudes 0.001305, 0.000814 and 0.000482. At $N=512$ both rates alias to DC. The constant sampled signal still had mean 0.95109760.

**Hold the time rule fixed.** In steady downstream sliding with locked modes and unit cap, write $p=1/2+\alpha(r_x+1/2)$ for the leading label at step start, $q=p-m$, $s=2\alpha/M$ and $y=\alpha m/9$. Here $s<y$ in both bands. Over $[q,p+s]$ integrate

$$
\frac Bm\min\left(1,\frac{z-q}{s},\frac{p+s-z}{s}\right)
\min\left(1,\frac{p+s-z}{y}\right).
$$

The first factor after $B/m$ is the active fraction of the step and the second is endpoint traction. Split at label samples and at $q+s,p,p+s-y$. Two-point Gauss quadrature on each interval integrates the quadratic pieces exactly. The band integral is $B[1-(y/2-s/2+s^2/(6y))/m]$. At $(64,256)$ replacing point samples by this integral reduced the largest nonzero-frequency amplitude from 0.00233073 to $2.78\times10^{-17}$ and changed the mean from 0.95110397 to **0.95110084**. At $(61,251),(160,256),(129,256),(64,1024)$ maximum disagreement with the formula stayed below $2.11\times10^{-15}$. At rate 1024 the mean was 0.95001794. The remaining bias depends on the step.

**Continuous-time check.** At a step end let $X=r_x+1/2$ and measure distance $L=X-Y$ back from the front. The elastic ramp $9L/\alpha$ rises faster than either cap can change along the characteristic. With locked modes the downstream force per band is therefore

$$
B\left[\frac{9d^2}{2\alpha}+\int_d^1 c(X-L)\,dL\right],\qquad
9d/\alpha=c(X-d).
$$

Bisect on $[0,1]$ for 55 iterations. As a check, map label cuts to $L=(1/2+\alpha X-z)/m$, clip to $[0,1]$ and integrate the ramp and cosine separately on either side of $d$. Across the five pairs above the two integrals agreed within $7.78\times10^{-16}$. Unit cap gives **0.94965278** from $\sum B(1-\alpha/18)$. Varying cap gives mean 0.94940104 and amplitude 0.01589198 at 3 with all bins outside multiples of 3 below $1.59\times10^{-16}$.

With live modes, choosing lower and upper densities $2M$ and $M/4$ makes each downstream band advance one label per step. From $M=128$ to 1024 the varying-cap amplitude at 3 fell from 0.01599546 to 0.01593053 and the largest amplitude at or above 24 fell from $4.30\times10^{-6}$ to $6.58\times10^{-8}$. Synchronizing the sampling can conceal ripple. The integral controls isolate quadrature and time bias only for locked, steady, straight sliding. They give no such guarantee during seam passage or reversal.

#### 69. Can the same characteristic motion set both the footprint and the modal load?

Use trial 66's unbounded four-region board, unit cap, initial samples and persistent face counters. Follow trial 61's curved path for $4M$ chords of duration $h=1/M$. Start at rest with trial 67's slider and shared board modes. For each midpoint velocity guess use the actual starting center $R$ and relative chord $d$ for **both** transport and traction.

$$
R=r_0+q_s-q_b,\qquad d=r_1-r_0+h(\bar v_s-\bar v_b).
$$

**Average force.** For $L=\|d\|>0$ let $e=d/L$ and rotate it a quarter turn counterclockwise to get $e_\perp$. For each sample take trial 66's $(x,y),p,b,H$ over its active board travel $l$, including any seam crossings and stopping at exit. The mass density cancels from the time integral since $dt/h=m\,dl/L$ and instantaneous force is $wT/m$. With $s=y/(1+p)$ the two integrals of traction over board distance give

$$
\begin{aligned}
Q &= \big[H+\log(1+\tfrac12(1-p)(e^{-2H}-1))\big]/9,\\
I_\parallel &= (x+b/2)b/9+Q,\\
I_\perp &= \big[yb+2\operatorname{atan2}\big(s(1-e^{-H}),1+s^2e^{-H}\big)\big]/9,\\
\bar F &= L^{-1}\sum_i w_i(I_{\parallel,i}e+I_{\perp,i}e_\perp).
\end{aligned}
$$

The transverse slip term integrates the sine of the traction angle as its half-angle tangent falls from $s$ to $se^{-H}$. Evaluate the small exponential and logarithmic differences with `expm1` and `log1p`. For $L=0$ retain the cloud and use its instantaneous force.

**Trial state.** Start at trial 61's free midpoint velocity. Rebuild entries, travel, traction, exits and face counters from the same accepted snapshot for every guess. Count an exit when more than $10^{-13}$ of the step remains after travel. Apply $(-\bar F,\bar F)$ in the midpoint update. Accept the evaluated guess and its snapshot when the largest planar velocity correction across the two modes is below $2\times10^{-14}$. Commit positions, velocities, surviving samples, counters and energy charges together. Endpoint forces sum $wT'/m$ by current owner over survivors alone.

**Controls.** At $n=M=32$ scaling both masses, stiffnesses and damping by $10^{30}$ held the modes fixed. Total and owner endpoint forces matched trial 66 exactly, work differed by $4.44\times10^{-16}$ and heat and release matched. From that final snapshot independently integrate trial 66's pointwise traction by 24-point Gauss–Legendre quadrature on each elastic and sliding interval, retaining the same travel calculation. For $d=(0.17,-0.36)$ with 538 exits and $d=(10^{-16},10^{-16})$ with none, mean force discrepancies were $2.08\times10^{-17}$ and $1.24\times10^{-16}$. Zero travel reproduced the endpoint force exactly and $d=(0,10^{-16})$ differed from it by $1.24\times10^{-16}$. Restoring the original modes changed mean step loads by up to 0.34659 and endpoint totals by 0.34742. Relative modal displacement peaked at 0.15462.

**Refinement.** Compare each of the first four rows with the next doubling of both resolutions. Compare the last two directly with $(128,128)$. Average fine loads over each coarse step and match endpoint totals, individual owner forces and relative modal displacements at common times. Differences are peak vector norms. Timings are local Python/NumPy means over one path per row, excluding initialization.

| $(n,M)$ | Load difference | Endpoint total / owner difference | Displacement difference | Peak area error | Peak live samples | Peak iterations | ms per step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8, 8 | 0.040580 | 0.049614 / 0.056602 | 0.013524 | 0.041667 | 132 | 11 | 1.55 |
| 16, 16 | 0.021284 | 0.024590 / 0.024837 | 0.002946 | 0.022038 | 523 | 8 | 1.43 |
| 32, 32 | 0.005664 | 0.006855 / 0.009316 | 0.000569 | 0.005176 | 2,101 | 6 | 1.85 |
| 64, 64 | 0.002243 | 0.002915 / 0.003747 | 0.000230 | 0.002920 | 8,379 | 5 | 7.15 |
| 128, 128 | — | — | — | 0.001193 | 33,514 | 5 | 16.50 |
| 64, 128 | 0.002853 | 0.003103 / 0.003938 | 0.000223 | 0.003418 | 8,378 | 5 | 3.92 |
| 128, 64 | 0.000398 | 0.000457 / 0.000453 | 0.000139 | 0.000998 | 33,509 | 5 | 19.08 |

**Balance.** At $(128,128)$ accumulated prescribed work $\sum\bar F\cdot(r_1-r_0)=3.511584$ supplied slip heat 2.857561, exit energy 0.218900, midpoint damping 0.264295 and final modal plus sample energy 0.170828. Charge $wQ$ for each active sample and $w\|T'\|^2/18$ to release on exit or storage on survival. Across the table the peak cumulative defect stayed below $1.51\times10^{-13}$, owner sums matched total endpoint force within $1.78\times10^{-13}$ and no step had negative heat, release or damping. Halving spatial resolution alone changed loads more than halving the step rate. Balance leaves spatial sampling error unresolved.

**Stops and scope.** Reject $L>4$ before transport and more than $4n^2$ survivors before commit. At $(8,32)$ a reduced limit of $n^2$ with drive $(0.7,0.31)$ and the usual limit with drive $(0,5)$ triggered the respective capacity and length stops. Both left the initial counters and modal positions unchanged. At modal scale 0.01 and $n=16$, rates 4, 8 and 16 exhausted 100 iterations on the first step. Rates 32 and 64 completed in at most 33 and 15 iterations per step. These tests establish neither uniform convergence nor a bound on temporary storage. Finite board edges, independent board motions, varying caps and steady sliding spectra remain outside this check.

#### 70. Does cutting the footprint exactly also preserve traction?

Lock the modes as in trial 66. Start with $n^2$ unloaded squares. For each chord from $r$ by $d$, sweep each leading face in $n$ tangent rows and $\max(1,\operatorname{round}(n|d_{\rm normal}|))$ equal time slices. Cut initial and incoming polygons at the board seams. Each vertex carries board position $Y$, elapsed step fraction $s$ (zero for survivors from the previous chord) and traction $T$ (zero at entry).

**First event.** In one material advance by $(\Delta Y,\Delta s)=(\lambda d,m\lambda)$. For each moving axis $i$ consider the next forward seam at $C_i$ and the trailing slider face. The candidate values are

$$
\lambda_{\rm end}=(1-s)/m,\qquad
\lambda_{\rm seam}=(C_i-Y_i)/d_i,\qquad
\lambda_{\rm exit}=\big[(Y_i-r_i+\operatorname{sgn}(d_i)/2)/d_i-s\big]/\alpha.
$$

Cut on pairwise differences to retain the earliest event on each piece. The cuts are exact in real arithmetic because the times are affine in the polygon parameters. Interpolate all vertex data at each cut, discard exits and apply trial 66's vector law to each remaining vertex over $\lambda\|d\|$. Continue across seams and reset $s$ at chord end. Keep stationary polygons unchanged. At the endpoint fan each polygon from its first vertex and multiply each triangle's area by the mean of its three tractions. This integrates the linear interpolant. Nonlinear slip between vertices and changes in triangulation can alter the force.

**Subdivision control.** Go from $A=(-0.2,0.04)$ to $B=(0.38,0.24)$ and back on the four-region board. Compare the two endpoints with 16 equal subdivisions per leg. At $n=1$ peak total and individual owner force differences were 0.114922 and 0.066080. At $n=8$ they were 0.010289 and 0.004530. Peak area error stayed below $6.56\times10^{-15}$. At $n=1$ the subdivided path reached 713 pieces while 128 repetitions of the unsplit round trip peaked at 20.

**Independent sampling control.** Compare matched endpoints with trial 66's persistent samples at density 128 on the same chords. The reversal path visits $A,B,A,B,B,(0,-0.2),A$. The curved path uses trial 61 with $4M$ chords. Times are local Python means per chord.

| Path | $n$ | Peak total / owner difference | Peak polygons | ms |
|---|---:|---:|---:|---:|
| Reversal | 1 | 0.115418 / 0.066211 | 62 | 1.25 |
| Reversal | 8 | 0.010780 / 0.004656 | 287 | 7.85 |
| Reversal | 16 | 0.003330 / 0.002317 | 718 | 21.81 |
| Curve, $M=16$, T junction | 8 | 0.003095 / 0.003006 | 1,646 | 15.15 |
| Curve, $M=16$, four regions | 8 | 0.002734 / 0.002739 | 2,160 | 21.07 |
| Curve, $M=32$, four regions | 8 | 0.001484 / 0.001340 | 6,610 | 50.68 |

For the last path the reference took 4.55 ms per chord. Halving its density changed total and owner forces by up to 0.002036 and 0.003657. The reference itself has sampling error. These endpoint comparisons establish neither energy balance nor convergence.

**Limits.** Ignore axis motion up to $10^{-15}$, use $10^{-13}$ cut tolerance and omit pieces of area at most $10^{-18}$ from the next state. Stop above chord length 4, two seam crossings per branch, 64 vertices per retained polygon or 20,000 retained polygons. Reducing the polygon limit to two at $n=2$ for a chord from the origin by $(0.3,0.2)$ triggered the stop and left the input unchanged. The limits do not bound intermediate cuts.

#### 71. Which steady lines survive spatial integration with live feedback?

Use trial 69's two modes from rest in one dimension. Set $r_*= -1.25$, $r=r_*+2t+q_s-q_b$ and $d=h(2+\bar v_s-\bar v_b)$ with $h=1/M$. Require **positive advance** at every guess. Use trial 68's two bands with $(B,\alpha_L,\alpha_R)=(0.625,1,0.25),(0.375,0.5,2)$ and $c(Y)=1+b\cos(3\pi Y-0.9)$ for $b=0,0.1$.

**Spatial integral.** For $Y\in[r-1/2,r+1/2]$ put $z=mY-r$ and $z_* = 1/2+\alpha_L(r_*+1/2)$. Reconstruct the unloaded origin and current traction directly from the label.

$$
Y_0=\begin{cases}
(z+r_*)/(1+\alpha_L)&z<z_*,\\
(z-1/2)/\alpha_L&z_*\le z<1/2,\\
(z-1/2)/\alpha_R&z\ge1/2,
\end{cases}
\qquad T=\min(9(Y-Y_0),c(Y)).
$$

Along each forward characteristic the ramp rises faster than the cap. Split at $Y=0$, $z=z_*,1/2$ and ramp intersections with the cap. For flat ramps invert the cosine. For sloped ramps with opposite endpoint signs start at the secant estimate and take five Newton steps. Integrate the linear or cosine pieces and their squares analytically. Sum over bands with weight $B$. The force and storage integrands are $T$ and $mT^2/18$. Per unit advance the trailing edge releases $\alpha T^2/18$ and each saturated interval $[l,u]$ produces heat $\int_l^u c\,dY-[c(u)^2-c(l)^2]/18$. At 257 equally spaced centers from $r_*$ to 2.75 with $b=0.1$, midpoint sums with 65,536 points per band differed in force and storage by at most $7.80\times10^{-10}$ and $1.27\times10^{-10}$. The live runs reached ten intervals across both bands. This is an observed peak.

**Time integral.** Average force and integrate heat and release over the advance by three-point Gauss-Legendre quadrature. Bisect when the absolute difference between contact work and the sum of heat, release and storage change reaches $5\times10^{-14}$. At depth 42 accept the estimate regardless. This balance test alone cannot bound force error. Start each midpoint solve with zero load, recompute the advance and integrals for each guess and apply opposite mean loads as in trial 69. Reject nonpositive advance (tested at $-0.01$) or failure to reduce both velocity corrections below $2\times10^{-14}$ in 100 iterations.

At $M=256$, $b=0.1$ over 24 time units, speed stayed above 1.5889 and quadrature depth and iteration count peaked at 27 and 4. Prescribed work 45.485693 supplied heat 42.888119, release 2.409143, damping 0.046006 and final energy 0.142425. Peak cumulative defect was below $4.30\times10^{-13}$. Doubling $M$ changed matched mean loads by up to 0.00001652 and endpoints by 0.00000771. Locking the modes as in trial 69 instead changed them by 0.027335 and 0.027391. Local Python means at 256 were 132 µs per live step with varying cap and 83 µs with unit cap.

**Settling.** Use the final two units at $M=256$ and trial 68's spectrum. With unit cap the live mean load was 0.94965278 with zero AC. For varying cap the largest mean-load amplitude outside multiples of 3 fell from $2.17\times10^{-9}$ at duration 24 to $7.29\times10^{-16}$ at duration 48. At 48 the mean was 0.94940211, amplitudes at 3 and 32 were 0.01588826 and $9.55\times10^{-17}$, and the largest amplitude at or above 24 was $3.18\times10^{-9}$. Endpoint amplitude at 3 was 0.01589185.

**Matched replay.** Freeze the last 512 accepted $(r,d)$ pairs of each 48-unit run. In each downstream band take $z=(i+1/2)/N$ and clip $[(z+r)/m,(z+r+d)/m]$ to $[(z-1/2)/\alpha,(z+1/2)/\alpha]$. Sum $B\int T\,dY/(Nd)$ over nonempty intervals, splitting at yield. The table gives the dominant AC component of sampled minus integrated mean load. The sampled forces never fed back into the modes.

| $N$ | Frequency | Unit cap | Varying cap |
|---:|---:|---:|---:|
| 64 | 32 | 0.00219310 | 0.00226799 |
| 128 | 64 | 0.00097277 | 0.00098473 |
| 160 | 80 | 0.00084929 | 0.00083728 |
| 256 | 128 | 0.00004146 | 0.00004978 |

The moving line returns with label sampling even when the trajectory and within-step law agree. The reconstruction depends on straight forward motion and loses its justification at reversal.

#### 72. Can a fixed number of rectangles preserve the response to the next chord?

Use a uniform board with $\alpha=1$, unit cap and locked modes. In label coordinates $z=u+(1/2,1/2)+r/2$ the footprint is $q+[0,1]^2$ with $q=r/2$. Start unloaded at $q=0$. Set $D=B=1/16$, $a=D/(2N)$ and repeat the four increments of **$q$** given by $(a,0),(0,B),(a,0),(0,-B)$ for $N$ cycles. Total horizontal advance is fixed. Vertical travel grows as $2NB$.

**Exact elastic control.** Clip rectangles at the trailing edge and increase traction by nine times the active increment of $q$. New strips start unloaded and have traction gradient $-9$ along the moving axis. Integrate the affine field through exit. For area $A$, center traction $t$, diagonal slopes $g_i$ and widths $w_i$, force is $At$ and storage is $A(\|t\|^2+\sum_i(g_iw_i)^2/12)/9$. Work on each elastic portion equals its storage change up to survival or release.

After each complete cycle at horizontal advance $x$, the bottom strip of height $B$ has a vertical ramp. Above it a uniform core of width $1-x$ borders strips of width $a$ with a common horizontal ramp and alternating vertical tractions $0,-9B$ from left to right. Thus

$$
F=9(1-B)(x-x^2/2,-Bx/2)-(0,9B^2/2),\qquad
E=9(1-B)[x^2(1-2x/3)+B^2x/2]+3B^3.
$$

At $N=1024$ the explicit partition ended with **2,050 rectangles**. Work 0.0358897000 less release 0.0025416165 matched storage. Peak cycle-end force error and balance residual were zero in the run. A guard allowing 64 alternating strips rejected cycle 33 before changing the 66 rectangles. Local Python means were 101 µs per increment for the full run and 75 µs with eight strips retained.

**Merging.** After each cycle merge the adjacent strip pair of least combined width, breaking ties from the left, until within budget. Keep the common slopes and area-average the center tractions. Charge the drop in storage separately. Budgets of 2, 8, 32 and 128 all preserved cycle-end force at $N=1024$ and removed 0.0005149841 of storage. Accounting for this loss closed the balance.

Advance $q$ by $(9/64,0)$ to drive survivors into slip. Integrate trial 66's law over survivors, partial exits and new entries, splitting at yield. With 24-point Gauss-Legendre quadrature the unmerged endpoint was $(0.94161730,-0.01958359)$ with heat 0.15783701 and work 0.24066526. Changing to 12 points changed all four quantities by less than $2.23\times10^{-16}$. Independently integrating the strip slip components with the half-angle variable $k=y\exp(p-9S-t_x)/(1+p)$ for $S=9/64$, $p=\sqrt{1-y^2}$ and transverse traction $y$ gives primitives $t_x+\log(1+k^2),-2\arctan k$ in initial longitudinal traction $t_x$. With 40-point quadrature across the bottom ramp this reproduced force within $3.4\times10^{-16}$ per component. All four budgets changed force by $(0.00057166,-0.00072337)$, heat by $-0.00034292$ and work by $0.00017207$.

**Partial exits without merging.** From the same cycle endpoint reverse horizontally by $\ell\in[0,D]$ in $q$. The right edge first loses a strip with transverse traction $-9B$. Its cumulative exited width and remaining loaded width are

$$
P=a\lfloor\ell/(2a)\rfloor+\min(a,\ell\bmod 2a),\qquad p=D/2-P.
$$

With $h=D-\ell$ the periodic pattern gives force, remaining storage and release during reversal directly.

$$
\begin{aligned}
F_x/9&=(1-B)[(1-D)h+h^2/2]-B(1-\ell)\ell-\ell^2/2,\\
F_y/9&=-(1-B)Bp-B^2(1-\ell)/2,\\
E&=3\ell^3+9B(1-\ell)(\ell^2+B^2/3)
+9(1-B)[(1-D)h^2+h^3/3+B^2p],\\
X&=3B\ell^3+3\ell B^3+9(1-B)B^2P.
\end{aligned}
$$

At all 4,096 positive half-strip increments through $D$ these formulas matched the full partition exactly in force and release and within $3.47\times10^{-18}$ in storage. At $\ell=a$ the eight-strip merge changed $F_y$ by $-8.05\times10^{-6}$ and release by $-7.54\times10^{-7}$. At $2a$ the force matched again while release still differed.

**Scope.** With $B=D/N$ the path length stays fixed. The eight-strip force discrepancy after the positive slip probe fell from $2.53\times10^{-5}$ at $N=8$ to $6.45\times10^{-9}$ at 512. Separately, keep $a$ fixed at $N=1024$ and use sorted vertical excursions drawn with NumPy's default generator, seed 42, from integers in $[2^{20},2^{21})$ divided by $2^{25}$. The 2,050 rectangles then contained 1,024 distinct strip-center transverse tractions with absolute balance residual $8.33\times10^{-17}$. The periodic formula exploits equal excursions. These tests expose a failure of this averaging rule and give no general lower bound on history storage.

#### 73. Which information survives compression of the strips?

Repeat trial 72 with $D=1/16$, $a=D/(2N)$ and the seed 42 sorted excursions $h_i$ from its last test, regenerating them for each $N$. For shuffled cases use NumPy's default generator with seed 43 to permute all except the last. The last excursion $b$ stays maximal, so the final bottom ramp covers all previous bottom bands. Measured inward from the right edge, pair $i$ (zero-based insertion order) has center $Du_i$ with $u_i=(N-i-1/2)/N$. Its two halves carry transverse traction $-9h_i,0$ in that order. For both orders at $N=1024$ this construction matched the rectangle replay within $2.85\times10^{-14}$ in initial force and storage, forward force, heat and work at $S=9/64$, and force, storage, release and work after separate reversals of $L=0.37D$ and $1.5a$.

**Moment collision.** The histories $(2,4,3,4)/64$ and $(3,2,4,4)/64$ have identical sums of $1,u,h,u^2,u^3,h^2,uh$. Their initial forces and storage coincide. Subtracting the second response from the first gives $\Delta F=(1.2871\times10^{-5},-4.3392\times10^{-6})$ and $\Delta Q=-1.5482\times10^{-6}$ at $+S$. At $-D/2$, $\Delta F_y=-0.00102997$ and $\Delta X=-0.00011265$. These seven sums cannot predict both histories exactly.

Divide $[1/32,1/16]$ into equal height bins and retain those sums per bin. Use two nodes matching the first three moments of position, regress height on position and split the fitted height equally at plus and minus the residual standard deviation. Restore both halves at each node and integrate forward with eight Gauss points per half. At $N=1024$ with 32 bins (1,792 bytes of doubles), the largest absolute force component error at $+S$ was $5.10\times10^{-12}$ sorted and $2.17\times10^{-7}$ shuffled. At $-L$ it rose to $3.27\times10^{-5}$ and $1.63\times10^{-3}$. A cut can fall between the representative positions even where it crosses many real strips.

**Spatial averaging.** For dyadic $N$, the orthonormal Haar detail on each pair has squared coefficient $a(9h_i)^2/2$ in physical distance. Retaining the mean and even the best $K\le N$ individual details leaves at least $N-K$ pair details out. By orthogonality the transverse storage lost by projection is at least

$$
\frac{9(1-b)a}{2}\sum_{j=1}^{N-K} h_{(j)}^2,
$$

where the heights are in increasing order. Equal excursions attain the bound because the coarser details vanish. This concerns direct Haar projection only. In a separate scale truncation to 128 uniform cell means at $N=1024$ sorted, the storage deficit was 0.000301748 and the forward force error was $(0.00041444,-0.00038897)$.

#### 74. Can local quadrature preserve storage through a nonlinear continuation?

Keep up to $K$ spatial cells, initially one pair per cell. When full, sum adjacent rows and double the pair capacity per cell. Each pair contributes $(2,-h_i,h_i^2,-h_i^3)$, the sums of powers zero through three of $v=t_y/9$. For cell mean $m$, variance $V>0$ and third central moment $C$, put $d=C/(2V)$ and $p=\sqrt{d^2+V}$. Over the same interval use two transverse values $m+d\pm p$ with respective weights $(1\mp d/p)/2$. Both weights are positive. Keeping the common longitudinal ramp preserves force and storage on whole cells. Partial cuts still see the same mixture everywhere within a cell.

For sorted input, integrate elastic work and exiting storage separately on the four legs of each cycle. When the bottom grows from its old height to $h_i$, the newly swept band samples the old transverse field only through its first two integrals. After advance $x$ the storage is

$$
E=9(1-h_i)\left[x^2(1-2x/3)+a\sum_{j\le i}h_j^2\right]+3h_i^3.
$$

At $N=1024$, storage 0.0329215691, release 0.0024183909 and work 0.0353399600 each agreed with rectangle replay within $5\times10^{-17}$. Shuffled runs tested the final state and probes only.

**Continuation.** Sample each weighted interval at 12 Gauss points, use 12 lanes across the bottom and one core interval. Clip at each horizontal step, interpolate clipped profiles barycentrically, integrate departing material up to exit and split fresh material at yield. Advance both traction components with trial 66's law. Each chain uses its first step's resulting state. For $-L$ followed by $+S$, re-entered material exits first. The old core and bottom exit at travel $s\in[L,S]$ with elastic longitudinal trial traction $t_x+9s$ measured from the reversed state. Starting their exit integral at zero would include the wrong material.

For sorted $N=1024$, independent integration of that second step gave $(F_x,F_y,E,X,Q,W)=(0.94171415,-0.01752457,0.10288066,0.01072630,0.11634698,0.21618477)$. Across sorted $N=1024,1031,4096$ and shuffled 1024, the full strip calculation at order 20 agreed within $3.90\times10^{-14}$ with independent integration through this chain and the individual probes. The opposite chain used the full strip calculation as reference. Changing full resolution quadrature from 12 to 20 changed any reported component by at most $3.34\times10^{-16}$ across both chains.

At $K=32$, $N=1024$ sorted, the signed errors below compare the last step of each path with the full order 20 result. The control uses 64 cells with count and sum only, charging discarded variance separately.

| Horizontal increments | Mixture $\Delta F_y$ | Mean $\Delta F_y$ | Mixture $\Delta X$ | Mixture $\Delta Q$ |
|---|---:|---:|---:|---:|
| $+S$ | 1.08e-6 | -3.89e-4 | 0 | -3.83e-8 |
| $-L$ | -2.12e-6 | -1.75e-6 | -1.36e-7 | 0 |
| $-1.5a$ | -4.13e-6 | -4.08e-6 | -2.65e-7 | 0 |
| $-L,+S$ | -7.54e-7 | -1.75e-4 | 1.73e-18 | 8.18e-8 |
| $+S,-(S+L)$ | -6.17e-7 | -1.29e-4 | -1.02e-7 | -4.34e-19 |

Both balances closed within $5.56\times10^{-17}$. Reserving two exact newest pairs alongside 30 mixture cells brought the $1.5a$ reversal errors below $1.2\times10^{-16}$ for both orders at 1024 and 4096 cycles. At $-L$ the shuffled 4096 case still missed $F_y$ by $8.42\times10^{-6}$.

**Cost and failure.** The mixture, mean control and edge variant use 1,024 bytes of row data before continuation, plus 14 stream scalars including counters and configuration. The nonlinear state allows 81 intervals of 27 doubles (two endpoints, weight and two sampled components), or 17,496 bytes. These figures exclude runtime metadata, quadrature tables and scratch arrays. Starting with 77 intervals, four successive $+1/1024$ steps filled the available slots. The guard rejected the fifth before committing a new state.

Local Python cycle means for the 32-cell mixture including the sorted energy ledger were 3.93 and 3.85 µs at 1024 and 4096 cycles, against 388 and 1,437 µs for full rectangle replay in separate runs. The five nonlinear steps including initialization averaged 383 and 411 µs per step. The slot limit bounds retained profiles while it permits continuation. It provides no indefinite update rule.

#### 75. How much does retaining the alternating phase help?

Use trial 73's known pair spacing and loaded half first from the right. Apply trial 74's doubling schedule to 32 cells of pairs. For each loaded half accumulate $y=-9h_i$, $y^2$ and $iy$. A packed header of three 64-bit integers (capacity, pair count and cell width in pairs) and two doubles ($a,b$) brings the serialized state to **808 bytes**. At query time subtract the last pair from its cell and treat it separately using $b$. This makes the $1.5a$ cut exact even when the last cell spans many pairs.

Within a cell of $m$ pairs let $j$ count from the right starting at zero. Fit $f_j=\bar y+\beta(j-(m-1)/2)$ with $\beta=-\operatorname{cov}(i,y)/V_j$, $V_j=(m^2-1)/12$, using zero slope for a singleton. Set $r=\operatorname{var}(y)-\beta^2 V_j$. The loaded half uses $f_j$ and $f_j^2+r$ for its first two moments, the other half zero. For nonlinear probes use equal weights at $f_j\pm\sqrt r$ and check that both remain inside the initial traction cap. Integrate the cut pair separately, use six discrete Gaussian nodes over surviving whole pair indices and four Gauss points along each half.

**All elastic cuts.** Sum the two fitted moments over exited loaded halves, weighting a partial half by its exited fraction. Multiplication by $A=a(1-b)$ and $A/9$ gives the exited transverse force contribution and its release. Whole cells match exactly. For the single cut cell let $M=\max_j|f_j|$. The residual $e=y-f$ has zero sum and squared norm $mr$. Centering the prefix weights gives norm at most $\sqrt m/2$. For the squared response, expand $y^2-f^2-r=2fe+e^2-r$ and use $\sum fe=0$. Cauchy–Schwarz then gives

$$
|\Delta F_y|\le A m\sqrt r/2,\qquad
|\Delta X|\le A m(M\sqrt r+r)/9.
$$

Take the largest bound over cells. Scan every loaded half endpoint to check the continuous range $0\le\ell\le D$, since errors are affine within each half and constant across unloaded halves. The table gives measured absolute peaks and bounds for trial 73's inputs.

| $N$ | Order | Peak $F_y$ error | Bound | Peak release error | Bound |
|---:|---|---:|---:|---:|---:|
| 1024 | sorted | 1.546e-7 | 3.368e-7 | 1.466e-8 | 3.211e-8 |
| 1031 | sorted | 3.993e-7 | 9.119e-7 | 4.822e-8 | 1.106e-7 |
| 4096 | sorted | 8.887e-8 | 1.785e-7 | 8.160e-9 | 1.787e-8 |
| 16384 | sorted | 4.620e-8 | 9.536e-8 | 4.306e-9 | 9.521e-9 |
| 1024 | shuffled | 1.139e-5 | 4.364e-5 | 1.078e-6 | 5.236e-6 |
| 1031 | shuffled | 1.515e-5 | 7.702e-5 | 1.456e-6 | 8.982e-6 |
| 4096 | shuffled | 6.267e-6 | 3.900e-5 | 6.052e-7 | 4.677e-6 |
| 16384 | shuffled | 3.066e-6 | 3.804e-5 | 2.944e-7 | 4.332e-6 |

At the same 808 bytes, 96 unphased cell sums gave peak errors $8.39\times10^{-6}$ and $3.02\times10^{-4}$ at 1024 sorted. Keeping phase with 48 cells and dropping the mixed moment gave $1.33\times10^{-6}$ and $1.57\times10^{-7}$. The location term helped most when neighboring heights were correlated.

**Slip probes.** Compare surviving strip force components and heat at $+S$ after cuts $0,1.5a,L$ with full strips using trial 72's force primitives and 16-point heat quadrature. Across the table, largest absolute discrepancies were $4.47\times10^{-8}$ sorted and $3.66\times10^{-6}$ shuffled. Increasing the discrete order to ten changed results by less than $2.8\times10^{-17}$. Local Python times ranged from 529 to 578 ns per inserted pair and 361 to 604 µs per strip probe. The bounds cover elastic cuts only. These queries exploit known phase and a maximal last excursion. They neither update a general post-slip state nor recover the loading ledger for arbitrary paths.

#### 76. Can six evaluations resolve a moving slip front?

On a unit disk let $t=r^2$ so normalized area is $dt$. Use independent scalar springs of unit stiffness with Hertz cap $x=\sqrt{1-t}$. Reverse from $+x$ by $s=2(k+0.37)/257$ for $k=0,\ldots,256$. Then $T=\max(x-s,-x)$ slips for $x<s/2$. Changing variables reverses the limits and gives positive weight $2x\,dx$ on $[0,1]$. With $v=s^2/4$, the area averages are

$$
\begin{aligned}
F&=\langle T\rangle=2/3-s+sv/3, &
G&=\langle tT\rangle=4/15-s/2+sv/3-sv^2/10,\\
E&=\langle T^2/2\rangle=1/4-2s/3+s^2/2-s^2v/6, &
K&=-dF/ds=1-v,\\
Q&=\langle x(s-2x)_+\rangle=s^4/48, &
dQ/ds&=2v^{3/2}/3 .
\end{aligned}
$$

Integrate with three Gauss points per panel. Split at either the coordinate midpoint or the front ($v$ in $1-t$, $s/2$ in $x$), with equal panel counts on each side. In $x$ each weighted integrand has degree at most four on either side of the front. Check $E-1/4+Q$ against work $-2s/3+s^2/2-s^4/48$. Separately interpolate nodal traction linearly in the chosen coordinate and test 2,049 equally spaced values of $1-t$ plus the front. Entries are maximum absolute errors.

| Coordinate | Split | Evaluations | $F$ | $K$ | $dQ/ds$ | Balance | Local traction |
|---|---|---:|---:|---:|---:|---:|---:|
| $1-t$ | midpoint | 6 | 9.38e-3 | 0.111 | 0.0949 | 1.77e-3 | 0.373 |
| $x$ | midpoint | 6 | 0.0126 | 0.172 | 0.140 | 6.86e-4 | 0.250 |
| $1-t$ | front | 6 | 2.51e-3 | 1.11e-16 | 2.49e-3 | 4.98e-3 | 0.249 |
| $x$ | front | 6 | 2.22e-16 | 2.22e-16 | 2.22e-16 | 1.67e-16 | 1.67e-16 |
| $1-t$ | midpoint | 192 | 4.34e-5 | 3.45e-3 | 2.94e-3 | 9.80e-6 | 0.0660 |

With the front in $x$, all six averages or derivatives, balance and interpolation errors stayed below $4\times10^{-16}$ for 2, 4, 8, 16, 32 and 64 panels. Local NumPy integration took 0.303 microseconds per reversal sample for six evaluations versus 12.7 for 192 uniform-area evaluations (median of five batches of 20 sweeps). This assumes a known front and excludes local reconstruction.

**History transfer.** Start instead at $T_0=x^2$. Advance the front through $f=0.8731j/J$ for $j=1,\ldots,J$, reversing by total $d=f^2+f$. With half the panels uniform on each side, evaluating $\max(-x,x^2-d)$ directly at Gauss points matched integrated force and storage within $2\times10^{-15}$ for 16, 32 and 64 panels and $J=8,64,512$.

At 32 panels, linearly transferring the previous nodal profile to each new grid, subtracting the increment in $d$ and clipping at $-x$ raised peak force error from 0.00128 at eight steps to 0.00566 at 512. At 512 steps peak storage and local Gauss-point errors were 0.00196 and 0.0152. Interpolating the original uniform grid once per query and applying total $d$ gave errors $(0.000776,0.000348,0.00119)$ in force, storage and local traction. Even sampling the exact solution at moving nodes and interpolating to Gauss points gave $(0.000649,0.000323,0.000973)$. Following the front resolves the integration break. Repeated interpolation still changes the stored curvature.

#### 77. Where should the 32 spatial cells go?

Keep trial 75's 808 bytes, phase, fit, exact last pair and cap check. Vary only the cell edges in insertion order. If final travel $D$ is known, round $Dg(u)/(2a)$ to the nearest pair for $u=0,1/32,\ldots,1$. Test uniform $g=u$, clustering at both ends $g=\sin^2(\pi u/2)$ and clustering at the newest end $g=1-(1-u)^2$. A fourth grid uses $u/(18a)$ rounded to pairs, spanning longitudinal travel $1/9$ at unit cap. Transverse loading can exhaust the cap earlier.

For unknown final travel compare trial 75's doubling rule with a second online rule. Start with capacity $C=96$ pairs. Give eight equal cells to the first half and 24 to the second. On doubling $C$, the new first eight cells span the old grid exactly. Sum whole rows at their shared boundaries. Newer cells can remain unused when loading stops. Weight every occupied interval by its actual pair count.

Use trial 73's sorted and shuffled inputs at $N=1024,1031,1536,4096,16384$. Scan all elastic cuts as in trial 75. The table reports absolute peaks at 1024. The near-edge column restricts sorted force errors to the first eight loaded endpoints. The slip column takes the maximum over sorted surviving force components and heat at $+S$ after cuts at every multiple of $a$ through $D$ and at $1.5a,2.5a,7.5a,L$.

| Grid | Sorted $F_y$ | Sorted $X$ | Near-edge $F_y$ | Shuffled $F_y$ | Slip |
|---|---:|---:|---:|---:|---:|
| Doubling | 1.55e-7 | 1.47e-8 | 8.26e-8 | 1.14e-5 | 1.03e-7 |
| Online 8/24 | 8.21e-7 | 7.01e-8 | 8.26e-8 | 1.41e-5 | 5.31e-7 |
| Uniform over $D$ | 1.55e-7 | 1.47e-8 | 8.26e-8 | 1.14e-5 | 1.03e-7 |
| Both ends | 3.79e-7 | 3.22e-8 | 4.56e-9 | 1.35e-5 | 2.45e-7 |
| Newest end | 4.54e-7 | 3.47e-8 | 3.30e-9 | 1.19e-5 | 3.03e-7 |
| Uniform over $1/9$ | 4.14e-7 | 4.86e-8 | 2.25e-7 | 1.59e-5 | 2.26e-7 |

Clustering helped short cuts at the expense of the sorted global peak. At 1031 pairs doubling had just coarsened to 18 occupied intervals including the separate last pair. Uniform spacing over known $D$ gave 33 and reduced sorted peak force error from 3.99e-7 to 1.54e-7. All elastic peaks satisfied trial 75's bounds within 1e-15 and full exit matched within 1e-14. At other sizes the slip comparison sampled only $0,1.5a,L,2.5a,7.5a$. For sorted 1024, local Python insertion took 0.56 microseconds per pair for doubling, 16.44 for online 8/24 and 4.78 to 6.40 for fixed grids, including repeated edge construction. Probe means ranged from 596 to 746 microseconds.

#### 78. Can the exit error bound guide online merges?

Reserve the newest pair in a 40-byte header. On each insertion retire the previous pair into at most 24 rows of 32 bytes each, keeping 808 serialized bytes. Each row holds count $m$, mean $y$, slope $p$ in insertion order and residual sum of squares $E$ of the loaded transverse traction. A singleton has zero slope and residual. For adjacent rows $(m,y,p,E)$ and $(n,z,q,H)$ let $t=m+n$ and $I(m)=m(m^2-1)/12$. The joined mean is $(my+nz)/t$. Compute slope and residual by

$$
\begin{aligned}
P&=\frac{I(m)p+I(n)q+mn(z-y)/2}{I(t)},\\
E'&=E+H+\frac{mn}{t}(z-y-Pt/2)^2+I(m)(p-P)^2+I(n)(q-P)^2 .
\end{aligned}
$$

The added terms measure disagreement between the two old lines and their common fit. Adding squares avoids cancellation from subtracting the fitted energy from the total. Reverse the slope for right-edge queries and use $r=E/m$ in trial 75. For $A=a(1-b)$ and $M=|y|+|p|(m-1)/2$, a cut through this row satisfies

$$
|\Delta F_y|\le A\sqrt{mE}/2,\qquad
|\Delta X|\le A(M\sqrt{mE}+E)/9 .
$$

On overflow choose the smallest joined $tE'$, breaking ties by smaller count then earlier position. Compare all neighbors with a restricted search over equal lengths whose starting index is divisible by twice their length. The score targets the force bound alone. Neither release nor nonlinear slip is optimized.

Repeat trial 75 at all four sizes. For a localized burst set $h_i=3/64$, replace indices $[\lfloor3N/8floor,\lfloor7N/16floor)$ with trial 73's shuffled sequence generated for that length and set $h_{N-1}=1/16$. At $N=4096$ the table compares absolute elastic peaks, bounds and the largest force or heat error over trial 75's three slip probes.

| Order | Merge rule | $F_y$ | Bound | $X$ | Bound | Slip |
|---|---|---:|---:|---:|---:|---:|
| Sorted | Trial 75 | 8.89e-8 | 1.78e-7 | 8.16e-9 | 1.79e-8 | 8.78e-9 |
| Sorted | All neighbors | 7.94e-8 | 2.07e-7 | 9.55e-9 | 2.53e-8 | 4.96e-9 |
| Sorted | Aligned | 2.12e-7 | 4.62e-7 | 2.08e-8 | 5.07e-8 | 2.91e-8 |
| Shuffled | Trial 75 | 6.27e-6 | 3.90e-5 | 6.05e-7 | 4.68e-6 | 1.42e-6 |
| Shuffled | All neighbors | 7.75e-6 | 6.72e-5 | 7.49e-7 | 7.73e-6 | 1.19e-6 |
| Shuffled | Aligned | 7.31e-6 | 7.61e-5 | 7.33e-7 | 8.75e-6 | 2.49e-6 |
| Burst | Trial 75 | 3.25e-6 | 3.51e-5 | 3.46e-7 | 3.95e-6 | 1.42e-8 |
| Burst | All neighbors | 1.52e-6 | 3.90e-6 | 1.52e-7 | 4.65e-7 | 5.53e-9 |
| Burst | Aligned | 2.53e-6 | 8.72e-6 | 2.54e-7 | 1.01e-6 | 9.92e-9 |

The unrestricted search could combine 2,280 pairs in one quiet region of the burst. Its force bound improved for every burst size but worsened for shuffled 4096. Across all runs the elastic peaks stayed within bounds plus 1e-15, full exit and the $1.5a$ prefix agreed within 1e-15, and changing discrete order from six to ten moved probes by less than 1e-14. At 4096 local Python insertions took 20.7 to 22.8 microseconds per pair for all neighbors, 10.2 to 11.8 for aligned merges and 0.58 to 0.68 for trial 75. Probes took 382 to 600 microseconds. Packed sizes exclude search scratch space and runtime objects.

**Refusal and refinement.** Since $A\le a$, rejecting joins with $tE'>4(10^{-5}/a)^2$ conservatively limits the elastic force error. At 4096 the unrestricted search accepted all sorted pairs and refused shuffled pair 606 with prior bound 9.22e-6 and unchanged bytes. Aligned candidates can run out even without a tolerance. With two rows, $a=1/256$ and constant height $1/32$, insertion eight failed without changing state.

A row with exactly zero residual can be split by evaluating its line at the child centers. Splitting and rejoining $(4,0.25,0.125,0)$ recovered it exactly. With one row and $a=1/128$, trial 73's two colliding histories produced byte-identical states, including residual 0.0296630859375 on the first three pairs. The split guard rejected that row unchanged. Recovering arbitrary child histories after such a merge requires additional information or replay.

#### 79. Can sampled fields locate the slip fronts?

**Shared mapping rule for trials 79–81.** Request $n$ nodes on an interval. Supply signed residuals to locate transitions, fields to rank intervals and optionally physical knots and endpoint powers. Normalize physical position to $x\in[0,1]$ and use a chart coordinate $u$. The mapper stores no contact history.

1. Unless supplied, estimate each endpoint power from absolute field changes at inward distances $(1,2,4)/65536$. Take the mean of successive base-two log ratios after adding $10^{-30}$ to changes. Accept means in $[0.25-10^{-8},0.92)$ with spread below 0.035. Among fields within $10^{-7}$ of the smallest accepted spread choose the smallest mean, rounded to six decimals. Default to one. For a single nonunit power $p$ use $x=u^{1/p}$ or its right reflection. For two use $x=\sin^2(\pi u/2)$.
2. Probe $n$ uniform chart nodes plus supplied interior knots. The extra coverage option adds $n$ uniform physical nodes. Bisect each sign change or transition between zero and nonzero 32 times in the chart, keeping the original left sign on the left. Retain endpoints, knots and estimated transitions, merging distances within $10^{-10}$ in the chart. Flag overflow for excess knots, more than $2n$ brackets, too many retained nodes or nonincreasing physical nodes. The fallback may discard features. For $\cos(8\pi x)$ with field $x$, nine nodes flagged eight brackets plus two endpoints.
3. Scale each field by its sampled range floored at $10^{-12}$. At each chart midpoint take the maximum absolute deviation from the mean of the endpoint values across scaled fields. Add the maximum deviation from linear interpolation in physical position times normalized physical width, then $10^{-8}$ times chart width. Extra coverage adds the larger of the two child scores using quarter points and recomputed ranges. Split the highest scores first, ties leftmost, adding half the current node count rounded down or the remaining budget, whichever is smaller. Repeat to capacity. The local contrast is Haar-like only in comparing scales. It measures a midpoint prediction error, without Haar child averages, a wavelet transform or a reconstruction from retained coefficients.

**Unknown fronts.** In trial 76 set $z=1-t$, replace the cap by $c(z)$ and use residual $R=2c-s$ and fields $(c,T,c(-R)_+)$ with $T=\max(c-s,-c)$. Enable extra coverage. Repeat the Hertz sweep, then use 23 equally spaced reversals from 0.85 to 1.4 for each of

$$
c_{\rm wave}=z^{0.4}(1+0.36\sin(6\pi z)),\qquad
c_{\rm notch}=1-0.75(1-|z-0.4123|/0.0003)_+ .
$$

For these two references find strict sign changes on 131,072 equal intervals, refine with Brent's method and split at roots and notch corners as applicable. Use 64 Gauss points per piece in $z^{0.2}$. For each test grid integrate with three Gauss points per chart panel including the Jacobian. Test linear chart interpolation at 16,385 uniform physical points plus reference roots and corners. Errors are absolute peaks. Counts include mapping, quadrature and nodal sampling, excluding reference and validation. Times are local Python medians per reversal in microseconds.

| Cap | Grid | Panels | Peak probes | $F$ | $K$ | Local traction | Time |
|---|---|---:|---:|---:|---:|---:|---:|
| Hertz | Automatic | 8 | 131 | 3.33e-16 | 1.45e-11 | 2.88e-11 | 892 |
| Hertz | Uniform area | 32 | 129 | 1.35e-4 | 6.93e-3 | 0.0934 | 43 |
| Wave | Automatic | 32 | 565 | 3.58e-5 | 0.00278 | 0.0582 | 1162 |
| Wave | Uniform area | 141 | 565 | 2.18e-5 | 0.00225 | 0.0443 | 61 |
| Wave | Automatic | 64 | 1079 | 2.03e-8 | 5.51e-12 | 0.00792 | 1379 |
| Wave | Uniform area | 269 | 1077 | 2.92e-6 | 0.00157 | 0.0345 | 109 |
| Notch | Automatic | 64 | 1056 | 2.01e-4 | 3.60e-4 | 0.575 | 1267 |
| Notch | Three supplied corners | 8 | 142 | 4.44e-16 | 6.91e-14 | 1.75e-10 | 916 |

The inferred left powers were 0.5 and 0.40022. With 8, 16, 32 and 64 panels the wave bracket count disagreed with the three to five reference roots in 15, 4, 1 and 0 cases. Supplying 0.4 gave the same counts. Every unassisted notch run missed both roots. Supplying the pressure breakpoints $0.412,0.4123,0.4126$ exposed both crossings without supplying their positions.

**Independent exclusion test.** Given a valid Lipschitz bound $L$ for $R$, a same-sign interval of width $h$ cannot contain a zero if $|R_l|+|R_r|>Lh$. Starting with the endpoints, bisect all unexcluded intervals wider than $10^{-8}$ in rounds from left to right. With $L=5000.000001$ the notch still had no detected sign changes at 2,049 samples. For $s=0.85,1,1.4$ it took 4,128, 4,128 and 8,221 samples to leave only two suspect intervals of combined width $1.49\times10^{-8}$, each with a sign change. The bound excludes roots elsewhere. It does not count roots inside a suspect interval.

#### 80. Does remapping preserve a moving strip's history?

Move a unit window from $[a,a+1]$ to $[b,b+1]$ in fixed material coordinates. Start unloaded and visit $0,0.075,-0.1,0.2,-0.125,0.175,-0.05,0$ in half-displacement, using 8 or 32 equal steps per leg. Use either $c=1-0.81(1-|x-0.457821|/0.00037)_+$ or the smooth $c=0.88+0.27\cos(13x+1.25)$.

For each point in the union of the windows let $d_a,d_b$ be distances to the respective intervals. Clip old traction to the local cap to obtain $T_0$, taking zero on entry. With $\sigma=\operatorname{sign}(b-a)$ use

$$
J=9(|b-a|-d_a-d_b),\quad R=\sigma T_0+J-c,\quad
T=T_0+\sigma(J-R_+),\quad
\Delta H=2cR_+/9,\quad \Delta W=(T^2-T_0^2)/9+\Delta H .
$$

Accumulate heat and work over the union and exit energy $X$ from $T^2/9$ on the departing strip. Use three Gauss points per piece split by old and new edges on the retained window and old edges on exit. On each new cell of width $h$ set $q=(x-x_{\rm mid})/h$ and store the affine fit $A+Bq$ with $A=\int T\,dx/h$ and $B=12\int qT\,dx/h$. Feed that fit into the next step. Sum $hA$ for force and $h(A^2+B^2/12)/9$ for storage $E$. The projection preserves the two quadrature moments while discarding unresolved variation. Subsequent clipping can change both moments.

Compare uniform cells with trial 79's default mapper on $R$ and fields $(T,\Delta H)$ using the old edge separating incoming material from retained material as a knot. The hinted version adds all three notch corners. The guarded version also ranks $c$, fixes both endpoint powers to one and retains up to a quarter of the cell count in old interior edges ranked by absolute traction jump plus absolute derivative jump times the smaller adjacent width, above $10^{-6}$. For the smooth cap substitute $\lfloor N/3\rfloor$ equally spaced window points for notch corners. After projection clip both ends of each line to the endpoint limits, reduced for the smooth cap by $0.27(13h)^2/8$ with a floor of zero to allow for curvature. Refit through those ends.

Use a separate integer shift and clip on 163,840 midpoint samples per unit as reference. Halving the density changed the five outputs by at most 5.51e-8. Test $N=16,32,64,128$. Below are absolute peaks at 64 cells and 32 steps per leg. Audit excess over the cap at 4,097 uniform points plus the notch corners after each transfer. Counts and local Python microseconds are means per step excluding that audit.

| Cap | Grid | Force | Heat | Exit | $\lvert W-E-H-X\rvert$ | Excess | Traces | Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Notch | Uniform | 0.00773 | 0.00460 | 2.10e-4 | 0.00908 | 0.810 | 387 | 204 |
| Notch | Automatic | 0.00250 | 0.00152 | 4.43e-5 | 0.00322 | 0.810 | 822 | 1818 |
| Notch | Hinted | 0.00143 | 5.16e-4 | 1.31e-4 | 9.32e-4 | 0.269 | 820 | 2129 |
| Notch | Guarded | 6.42e-6 | 6.00e-6 | 3.45e-6 | 3.79e-6 | 2.43e-13 | 765 | 2826 |
| Smooth | Uniform | 0.00324 | 0.00227 | 1.02e-5 | 0.00392 | 0.150 | 387 | 218 |
| Smooth | Automatic | 0.00240 | 0.00133 | 1.15e-5 | 0.00160 | 0.0569 | 846 | 2480 |
| Smooth | Guarded | 0.00410 | 0.0165 | 1.39e-4 | 0.0206 | 0 | 688 | 1476 |

At the first turn the automatic notch run gave heat 4.52e-6 against 8.40e-6 with supplied corners and in the reference. At eight steps per leg it gave zero. No run flagged overflow. On the smooth cap the guarded 64-cell peak deficit rose from 0.00525 to 0.0206 when steps per leg rose from 8 to 32. Work and heat use pre-transfer values, so energy removed by repeated projection and limiting leaks from the balance. Enforcing the cap alone leaves this loss unexplained by physical heat or exit.

#### 81. Does a coarse release predict where the nonlocal solve needs rings?

Repeat trial 33's dense physical-ring release against trial 36 at time one. Use trial 34's mapped quadrature with 20 points for $K$. Advance the oscillator by implicit midpoint with load $g^T\bar\alpha$, where bars average old and new states. Simultaneously enforce the box constraint on new fractions with residual $p=-g\Delta s-K\Delta\alpha$ in the outward normal cone. Sum $\bar\alpha^Tp$ for heat.

Run a pilot with 24 equal rings in squared radius $t$ and 32 steps. At steps 8, 16 and 32 interpolate $\alpha$ and $P=p/(\delta m)$ linearly between ring centers with constant endpoint extension, using step $\delta$ and ring mass $m=-\Delta(1-t)^{3/2}$. Pass $1\pm(\alpha+P)$ and fields $(\alpha\sqrt{1-t},P)$ from all three snapshots to trial 79's default mapper. It inferred right power 0.5 and found five brackets for each of 16, 32, 64 and 128 rings with 246, 305, 499 and 925 interpolation probes. Restart from full preload on the resulting fixed grid for 256 or 1,024 steps. This uses advance knowledge of the release window. There is no state transfer during the final solve.

For a control use only the inferred edge grading $t=1-(1-u)^2$ with uniform $u$. Compare absolute final errors in displacement, load, heat and both fronts at 1,024 steps. Take the first left edges with $\alpha<1-10^{-8}$ and $\alpha<-1+10^{-8}$. For local slip increment $l=-t\Delta s-D(t)\Delta\alpha$ use trial 34's displacement reconstruction with 12 points per mapped piece. Report peak $(|l|-\alpha l)/\delta$ over time, 1,024 uniform area midpoints and points 0.0001 cell widths inside both ends of each ring. The integral sums the area midpoint means of $|l|-\alpha l$ over steps.

| Rings | Grid | $s$ | $G$ | Heat | Inner | Outer | Peak | Integral |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | Uniform | 1.62e-6 | 4.20e-5 | 4.57e-6 | 0.0109 | 0.00873 | 0.0107 | 5.35e-5 |
| 64 | Pilot | 4.74e-7 | 1.99e-5 | 2.40e-6 | 0.00900 | 0.00643 | 0.00721 | 3.17e-5 |
| 64 | Edge only | 1.04e-7 | 1.51e-6 | 4.06e-7 | 0.00470 | 0.00458 | 0.00762 | 2.24e-5 |
| 128 | Uniform | 2.54e-7 | 7.79e-6 | 1.68e-7 | 0.00470 | 9.22e-4 | 0.00632 | 1.83e-5 |
| 128 | Pilot | 6.60e-8 | 3.06e-6 | 9.37e-7 | 0.00900 | 0.00125 | 0.00508 | 6.78e-6 |
| 128 | Edge only | 2.12e-8 | 4.34e-7 | 1.47e-7 | 0.00470 | 0.00109 | 0.00520 | 7.23e-6 |

Across these rows final energy closure stayed within 2.34e-15 and peak ring slack $(|p|-\alpha p)/(\delta m)$ within 7.4e-13. Local violations survived both checks. Raising assembly and reconstruction orders to 32 and 24 at 64 rings changed the uniform and pilot peak gaps by at most 1e-7 at printed precision. The pilot reduced peak gap slightly against edge grading, but its inner front error persisted and edge grading gave smaller load and heat errors at both sizes. In a single-threaded OpenBLAS repeat, 64-ring runs took 28.5 ms uniform, 29.2 ms plus 3.75 ms pilot and mapping, and 30.5 ms edge only (local Python medians of five after warmup, excluding probe audits).

#### 82. What can be reused across static reversals?

For trial 79's fixed cap, a reversal changes only the threshold $q=s/2$. The sticking measure $K=\int_0^1\mathbf1_{c>q}\,dz$ is the magnitude of the force slope away from ties. It differs from the heat rate $\int_{c<q}c\,dz$. Split at crossings and evaluate the six integrals of $T,(1-z)T,T^2/2,c\mathbf1_{c<q},\mathbf1_{c>q},c(s-2c)_+$ from primitives of $1,z,c,zc,c^2$. A cheaper control sorts three-point uniform-panel Gauss samples by cap once and uses prefix sums of the same five quantities. It needs one binary search per reversal.

Repeat the Hertz sweep $s=2(j+0.37)/257$ for $j=0,\ldots,256$, the notch and the 23-reversal wave sweep with $c=z^{m/d}(1+a\sin(w\pi z))$. Use $(m,d,a,w)=(2,5,0.36,6),(1,2,0.27,9.5),(3,4,0.4,8.25)$ in order. Use the analytic Hertz reference and trial 79's numerical reference and traction audit elsewhere. Give both caches at most the peak cap evaluations of one trial 79 mapping with supplied power and corners, eight panels for Hertz and notch and 64 for waves. Count uniform panel endpoints as well as quadrature samples.

**Crossing test.** Use $z=u^d$ and exact lines in $u$ for Hertz and the notch with all three corners. For waves interpolate $C(u)=c(u^d)$ by cubics on successive groups of three uniform intervals sharing endpoints. Bound $M_4\ge\max|C^{(4)}|$ by differentiating the product and composition with absolute terms, bounding powers of $u$, sine and cosine by one. The four-node remainder bounds cap and clipped traction error by $M_4h^4/24$ for spacing $h$. This does not bound $K$ near tangencies.

Estimate $C''$ by centered second differences, extrapolating linearly at the ends. Add $M_4h^2/12$ to the absolute estimates internally and $5M_4h^2/4$ at the ends. Take the larger adjacent estimate plus $M_4h^2/8$ as the interval curvature bound $L$. A secant change larger in magnitude than $Lh^2/2$ establishes monotonicity. Require the cubic's Bernstein coefficients to step strictly in that direction too. Otherwise reject thresholds in the combined range of those coefficients and the endpoint range expanded by $Lh^2/8$. Reject nodal ties and missing regularity information. Search monotone runs by cap, then take four Newton steps from the secant root, checking interval membership and residual below $10^{-12}$.

| Cap | Uniform probes | Primitive nodes | Uniform $F$ error | Primitive $F$ error | Uniform $K$ error | Primitive $K$ error | Uniform µs | Primitive µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hertz | 121 | 2 | 1.53e-4 | 3.33e-16 | 0.00725 | 0 | 2.14 | 7.66 |
| Notch | 133 | 5 | 2.01e-4 | 5.55e-16 | 3.60e-4 | 1.33e-15 | 4.84 | 15.5 |
| Wave 1 | 1069 | 1069 | 4.15e-6 | 2.05e-8 | 0.00154 | 2.51e-7 | 6.47 | 39.7 |
| Wave 2 | 1129 | 1129 | 6.38e-6 | 2.38e-9 | 0.00178 | 3.60e-8 | 6.50 | 37.5 |
| Wave 3 | 1285 | 1285 | 2.76e-6 | 1.85e-8 | 0.00189 | 1.39e-7 | 6.31 | 45.2 |

Errors are absolute peaks. Uniform errors use direct summation of the same rule. Times are local Python medians of 11 sweeps including construction divided by query count, excluding audits. Queries alone took 1.91–2.13 µs uniform and 6.81–13.8 µs with primitives. Peak traction errors on the three wave interpolants were 7.53e-7, 8.61e-8 and 5.38e-7. All listed primitive queries passed and matched reference crossing counts. At 127 nodes the guard declined 20, 4 and 19 wave queries out of 23. Even the 64-panel hinted mapper missed the count once on wave 2.

For slope accuracy reserve 16 cap calls per wave query from the build budget. At 703, 763 and 916 nodes take two further Newton updates per crossing using the true cap and interpolated derivative. This used 174, 182 and 230 extra evaluations across the respective sweeps. Peak $K$ errors fell below 5.2e-13 at 59.4, 55.1 and 68.1 µs amortized. The primitives still integrate the coarser interpolant. Peak force errors rose to 8.80e-8, 1.08e-8 and 7.55e-8. The corrections lack a separate convergence guard. Neither corrections nor a sampled power establish coverage for an unknown cap.

#### 83. Can a moving window retain the material law?

In trial 80 the cap stays fixed in material coordinates, each step is monotone with overlapping windows and the free increment is piecewise affine. Store $T=A c(x)+Bx+D$ on each material interval. Entry starts at zero. Adding $\sigma J$ changes only the affine part and clipping replaces the triple by $(\sigma,0,0)$. This closure permits direct reuse across reversals. It requires admissible old traction and a nonnegative cap. A changing cap or a nonlocal displacement update would need a new argument.

Split the window union at old law boundaries, new window edges, supplied cap corners and $N/2$ equal panels. Write the trial 80 residual as $R=A_R c+B_R x+D_R$. Given a piecewise bound $M\ge\max|c''|$, set $e=|A_R|Mh^2/8$ on width $h$. Accept a common sign if both endpoint residuals are at least $e-10^{-11}$ or at most $10^{-11}-e$. A difference of magnitude at least $4e$ admits a monotone residual. Bisect uncertain intervals and allow 24 inspection rounds with at most $4N$ panels before root insertion. Bisect strict crossings beyond $\pm10^{-11}$ 40 times. This test allows near-zero ambiguity. Omitting the bound and corners leaves same-sign intervals unverified.

Select each branch at its midpoint, use six Gauss points per piece for trial 80's integrals, discard departing laws after counting exit energy and merge adjacent triples differing by at most $10^{-13}$ per coefficient. Limit retained pieces to $N$. For $k$ pieces the edges and triples need $4k+1$ doubles, or 2,056 bytes at capacity 64, excluding accumulators, cap data, array overhead and temporary partitions.

Repeat both drives of trial 80 with $M=0$ between notch corners or $M=0.27(13)^2$ for the smooth case. Also repeat the turns $(0,0.0625,-0.15,0.15,-0.075,0.1,-0.175,0)$ three times with $c=0.91+0.2\sin(21x)-0.6(1-|x-0.65597|/0.00015)_+$, all three corners and $M=0.2(21)^2$. Use trial 80's reference and audit. At $N=64$ and 32 steps per leg the errors and counts below are peaks except for mean cap samples per step and local Python microseconds per step (median of five runs after warmup, excluding audit).

| Cap | Force error | Heat error | Exit error | Laws | Panels before roots | Samples | µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Notch | 2.24e-8 | 1.16e-8 | 8.60e-12 | 8 | 44 | 400 | 395 |
| Smooth | 4.97e-11 | 1.27e-11 | 1.28e-11 | 11 | 44 | 370 | 286 |
| Combined | 5.33e-8 | 1.46e-8 | 2.04e-11 | 27 | 63 | 500 | 370 |

The audit found zero excess and closure error at most 2.22e-15. Halving reference density changed outputs by up to 4.24e-7. Comparing all five outputs at aligned endpoints for 1, 8 and 16 steps per leg against 32 gave differences below 3.6e-15. This checks subdivision within legs that preserve every turn.

Without coverage information the smooth run found 309 brackets against 311, with force error 2.61e-5 despite zero sampled excess and closure within 4.45e-16. The notch and combined runs exceeded the cap by 1.582 and 1.172. At eight steps per leg both missed all first-turn heat. With coverage information $N=32$ sufficed on these paths. At $N=16$ the combined run overflowed on step 157 at 32 steps per leg. The window position, stored laws, heat, exit and work stayed unchanged. Such a step needs more storage or an explicit failure.

#### 84. Does choosing a nonlocal grid justify the pilot cost?

Keep trial 81's release at time one as the development case. Test seven held-out end times $0.19,0.32,0.47,0.58,0.72,0.81,0.93$ with 1,024 steps each and assembly order 32. These are prefixes of one release. Use trial 81's final audit and trial 36's reference. Changing the reference approximation and quadrature orders from $(16,96)$ to $(8,24)$ changed the compared outputs by less than 4.4e-10.

Compare uniform area, edge grading, trial 81's snapshot pilot and a slip-based pilot. For the last, run 24 edge-graded rings for 32 steps. On each ring take the peak local gap rate over time and both near-edge probes of trial 81. In the uniform chart coordinate $u$ average the identity map with the normalized cumulative sum of square roots of those peaks at ring edges. Invert by linear interpolation at equal quantiles and apply $t=1-(1-u)^2$. This assumes nonzero total weight and a known horizon. Restart on the chosen fixed grid.

Use illustrative scales $(2\times10^{-5},3\times10^{-6},0.008,3\times10^{-5})$ for absolute final load and heat errors, peak gap rate and integrated gap. Score by the largest ratio to its scale. These scales test sensitivity and carry no production requirement. Below are medians across horizons at 64 rings. The last column counts scores at most one out of seven at 32, 64 and 128 rings respectively.

| Grid | Load error | Heat error | Peak | Integral | Grid ms | Solve ms | Counts |
|---|---:|---:|---:|---:|---:|---:|---|
| Uniform | 2.84e-5 | 2.26e-6 | 0.0106 | 2.23e-5 | — | 30.0 | 0 / 1 / 7 |
| Edge | 7.10e-6 | 6.55e-7 | 0.00525 | 5.26e-6 | 0.047 | 32.5 | 2 / 7 / 7 |
| Snapshot | 4.26e-6 | 1.83e-6 | 0.00558 | 9.86e-6 | 3.40 | 29.9 | 0 / 5 / 7 |
| Slip | 1.29e-6 | 2.67e-7 | 0.00268 | 3.47e-6 | 7.86 | 30.4 | 6 / 7 / 7 |

Grid times include the corresponding pilot. Uniform setup was untimed. Solve times include assembly and exclude the final audit. Use single-threaded OpenBLAS and local Python medians of three after warmup. Edge grading sufficed at 64 rings on this scale. The slip pilot lowered median gap and load error but increased median inner front error from 0.00434 to 0.00826. Worst heat error also rose from 9.93e-7 to 1.43e-6.

**Four-way estimate.** For each grid family run 16 and 32 rings for 128 steps. Divide absolute load and heat differences by three. Estimate both gap metrics on 32 rings using only the two near-edge probes per ring, averaging their increments with ring widths for the integral. Multiply the four estimates by $(32/N)^p$ with respective heuristic powers $2,2,0.5,1.5$. Choose the smallest tested size with predicted score at most one, then the lowest score there. Flag exhaustion if none qualifies.

In horizon order the choices were edge 32 twice, then slip 32, 64, 128, 64 and 64. Worst measured score was 0.807 or less. At fixed size 32 the selector succeeded only three times against six for slip alone. At 64 it predicted success for edge on four horizons despite seven measured successes. At a quarter of the scales three horizons exhausted the sizes and no tested grid met those scales there. At an eighth six exhausted, although slip 128 met the scales on one of those six. Selection alone took a median 98.1 ms before final grid generation and a median 30.2 ms selected solve. This expense and the missed choices limit the value of the extrapolation.

Across trials 82–84 the useful distinction is what survives a change in load. Reuse a threshold integral for a fixed profile, retain material branches when the update preserves their form, and test spatial grading against local slip when rings interact. In each case the observable matters. A force check can hide a slope error, and energy closure can hide a missed crossing or a local slip defect.

#### 85. Can two complex coefficients carry a sliding vector patch?

Take a uniform patch $-1/2\le z\le1/2$, unit traction cap and stiffness nine. Start with $c=a+bz$, $(a,b)=(1,i)$ and $T=c/\bar c$. During outward sliding in a constant unit direction $d$, measure travel in units of $1/9$. The projected equation $T'=d-T\Re(T\bar d)$ follows from

$$
c'=d\bar c/2,\qquad 2(\log c)'=d\bar T.
$$

Thus each coefficient $v$ advances to $v^+=v\cosh(h/2)+d\bar v\sinh(h/2)$ over travel $h/9$. Write $(A,B)=(a^+,b^+)$. Compute the outputs before dividing both coefficients by $|A|$. Two complex doubles take 32 bytes excluding accumulators.

Check $|b/a|\le1.1$ and $\Re(T\bar d)\ge0$ at both ends of the patch before and after the step. The ratio bound keeps $c/a$ in a disk of radius 0.55 about one. The traction angle spans at most $4\arcsin(0.55)<\pi$ and has derivative $2\Im(\bar a b)/|c|^2$ in $z$. Hence the entire arc faces outward. Along the step the outward component $x$ satisfies $x'=1-x^2$. These are sufficient guards for this chart.

For $L(r)=\tfrac12\int_{-1}^1\log(1+rs)\,ds$, integrate the log derivative to obtain

$$
J=2[\log(A/a)+L(B/(2A))-L(b/(2a))],\qquad
F_{\rm mean}=d\bar J/h,\qquad \Delta H=\Re J/9.
$$

Storage stays at $1/18$. For the endpoint use $r=\overline{B/A}/2$, $K=\operatorname{atanh}(r)/r$ and $F=(A/\bar A)[K+(\bar r/r)(1-K)]$. Evaluate $L$ by the primitive $u\log u-u$ at $1\pm r$. For $|r|<0.001$ use $L\simeq-r^2/6-r^4/20-r^6/42$ and replace the bracket in $F$ by $1+(r-\bar r)r(1/3+r^2/5+r^4/7)$. At zero travel return the initial force for both outputs and zero heat.

Use $h=1/8$ and $d_j=\exp(0.6i\sin(2\pi j/13))$ from $j=0$. Over 260 steps compare with classical RK4 including the traction integral. Increasing Gauss points and substeps together from $(32,16)$ to $(64,64)$ reduced peak endpoint force error from 3.69e-11 to 1.42e-13. Fine mean force and cumulative heat errors peaked at 1.58e-13 and 3.24e-14. Local Python took 3.43 µs per step including drive and outputs, median of five batches of five 1,300-step runs after warmup, excluding audits.

For 65,536 steps use 48 Gauss points and advance $x+iy=T\bar d$ directly to $(v+iy)/u$ with $v=x\cosh h+\sinh h$, $u=\cosh h+x\sinh h$. The rotated integral is $\log u+i[\arg(x+iy)-\arg(v+iy)]$. Peak endpoint, mean and cumulative heat differences stayed below 1.2e-15, 6.1e-14 and 4.6e-13. Yet the computed $\Im(b/a)$ first became negative on step 364 at −8.65e-19. The real-linear update has determinant one, so normalization alone scales $\Im(\bar a b)$ by $|A|^{-2}$. Summing log factors gave −41.73 there and −7511.14 at the end. Exact ordering survives in real arithmetic. Force agreement hid its loss in double precision.

**Reversal.** From the initial patch take $d=-1$, $h=2.5$. The guard rejects inward motion. With $p=(1-z^2)/(1+z^2)$ the point crosses the disk freely for $2p$, then slides for the remaining distance. The new traction is $-(1-ik)/(1+ik)$ with $k=z\exp(2p-2.5)$. This odd function of $z$ cannot be Möbius since an odd Möbius map regular at zero is linear. Therefore the two-coefficient form fails even after every point returns to the circle.

At 96 Gauss points the force was −0.976264 and heat was 0.080561, using local heat $[2.5-2p+\log((1+p+(1-p)e^{4p-5})/2)]/9$. Matching the center and ends with $k=z\exp(-1.3)$ missed force by 0.01149 and traction at $z=1/4$ by 0.1024. Projecting equal free increments onto the disk and integrating work by trapezoids reduced force and work errors from 4.69e-5 and 4.98e-6 at 1,024 increments to 7.33e-7 and 7.71e-8 at 65,536. Initial and final storage coincide.

#### 86. Can affine cap changes require unbounded history?

Use a unit strip $0\le x\le1$ with measure $dx$, initially zero traction, force $\int T\,dx$ and storage density $T^2/9$. Alternate two operations. At fixed nonnegative cap $c$, apply a uniform signed free traction increment $d$ (displacement $2d/9$). At fixed displacement ramp the cap linearly in time to a new affine profile $c$ with $d=0$. In both cases $U=\operatorname{clip}(T+d,-c,c)$. On a displacement leg heat density is $2c|T+d-U|/9$. On a cap ramp work vanishes and heat density is $(T^2-U^2)/9$. Accumulate work as storage change plus heat. Simultaneous changes would require a separate path calculation.

Split each affine piece at strict interior crossings of $T+d$ with either cap face. Choose the branch at the midpoint, integrate with two Gauss points and merge neighbors with identical slopes and offsets. For sign $s=1$ load to $3s$ at cap three. Apply $n$ successive held-displacement ramps to

$$
c_j(x)=1+x+t_j^2-2t_jx=1+x-x^2+(x-t_j)^2,\quad
t_j=(j+1/2+\epsilon\sin(7j))/n,\quad 0\le j<n.
$$

Each tangent wins nearest its own $t_j$. The magnitude retains every tangent in the lower envelope, one more piece per ramp. A final ramp to 1.5 preserves the envelope. Reverse by $-2.625s$, ramp to $1+0.375x$ at fixed displacement, then apply $(0.75,-4,1.5)s$ there. The second cap change after the tangent sequence erases the remaining distinctions.

| Ramps at $\epsilon=0$ | Pieces after partial reversal | Bytes before reversal | Reversal µs |
|---:|---:|---:|---:|
| 16 | 14 | 384 | 88.4 |
| 64 | 48 | 1,536 | 82.5 |
| 256 | 184 | 6,144 | 128.3 |
| 1,024 | 728 | 24,576 | 127.1 |

Each piece stores a right edge, slope and offset in doubles. Counts exclude accumulators, array overhead and temporary partitions. Times cover one update from the same saved state, median of seven local Python batches of 100 after warmup, excluding measurement of outputs. With 128 ramps and capacity 64, the 65th tangent raised overflow and left the prior piece array unchanged.

Repeat 256 ramps with $s=-1$ and separately with $s=1,\epsilon=0.35$. Across all six paths, maximum absolute differences in force, cumulative heat, storage and cumulative work against 163,840 independently clipped midpoints stayed below 3.0e-12. Halving midpoint density changed results by up to 2.10e-11. Endpoint cap excess was zero and balance residual at most 1.37e-15. Balance follows from the work construction. The growing envelope rules out a fixed exact piece budget for these inputs.

#### 87. How much future error can a removed knot cause?

Switch to unit stiffness, measure $d\mu=2x\,dx$ on $[0,1]$, fixed cap $x$ and zero initial traction. For a prescribed affine increment $d=a+bx$, split the linear interpolant at strict crossings with both cap faces. Set $U=\operatorname{clip}(T+d,-x,x)$ and $r=T+d-U$. Integrate force, storage and incremental heat from densities $U,U^2/2,x|r|$. Charge work for storage change and heat before replacing $U$ by a smaller interpolant $V$. Report force and storage on $V$. Track the signed cumulative replacement energy $P=\sum[E(U)-E(V)]$ separately so that $W=E+H+P$.

Removing the middle knot of a triple $l<m<u$ changes the interpolant by a triangular tent. Its height $D$ is the absolute difference at $m$ from the chord joining the neighbors. Its integral under $d\mu$ is $D(u-l)(l+m+u)/3$. Delete the least costly interior knot, breaking ties from the left, and recompute until at most $n$ knots remain. Chords preserve admissibility because both cap faces are straight. This greedy choice minimizes the immediate integrated change for one deletion.

**Error accounting.** Accumulate the actual replacement errors

$$
B=\sum\int |U-V|\,d\mu,\qquad C=\sum\int x|U-V|\,d\mu.
$$

Use two Gauss points per interval throughout, including the union of both partitions split at zeros of the difference for these norms. Summing individual tent costs would also bound the first norm but could miss cancellation.

Compare compressed minus uncompressed trajectories under identical prescribed increments. At each point clipping and its residual are both nondecreasing in the trial traction, so $|\delta U|+|\delta r|=|\delta T|$. Replacement adds at most $|U-V|$ to the next traction discrepancy. Telescoping gives $\int|\delta T|\,d\mu\le B$ and $\int x|\delta T|\,d\mu+|\delta H|\le C$ since heat differences per step cost at most $x|\delta r|$ locally. Admissibility makes storage density Lipschitz with constant $x$. Hence in real arithmetic

$$
|\delta F|\le B,\qquad |\delta E|+|\delta H|\le C,\qquad
|\delta W-P|\le C.
$$

These bounds use the retained calculation alone. A feedback law that changes the increments breaks the common-input argument. The numerical audit checked both telescoping inequalities and knot admissibility with absolute slack 1e-12. The work identity had residual below 2.1e-14. Neither check provides directed rounding bounds.

**Equal storage.** Draw three consecutive arrays of 192 uniforms using NumPy's default generator seeded with 87, on $[0.01,1.1]$, $[-0.8,0.8]$ and $[0.02,0.98]$. Multiply the first two arrays by $(-1)^j$ from $j=0$ to obtain random $(a,b)$. For the nested path sort the third array in descending order $q_j$. Use $b=0$ and increments $-1$, then $2(-1)^j q_j$, then $2$. Compare $n=8,16,32,64$ adaptive knots with interpolation onto $2n$ equally spaced points including endpoints. Each pair needs $16n$ retained bytes assuming implicit uniform coordinates, excluding accumulators and scratch. The experiment materialized both grids. At $n=64$ the adaptive update reached 68 knots before deletion on the random path.

Retaining every split took up to 221 and 194 knots respectively. Compare those controls with independent midpoint clipping and work from the elastic and sliding portions of each increment. Across both paths and all four outputs, peak differences fell from 1.44e-9 or less at 65,536 midpoints to below 2.78e-10 at 131,072. The table gives selected peak absolute errors against the unsimplified controls. Times are local Python µs per step, median of five full runs after warmup including replacement norms and outputs, excluding control comparisons.

| Path and knots | Force | Storage | Heat | Work | $B$ | $C$ | µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random adaptive 16 | 3.33e-16 | 8.33e-17 | 0 | 4.44e-16 | 5.40e-17 | 2.59e-17 | 94.9 |
| Random uniform 32 | 5.37e-4 | 4.04e-4 | 0.00394 | 0.00543 | 0.0199 | 0.00960 | 89.8 |
| Nested adaptive 16 | 8.95e-4 | 3.67e-4 | 1.87e-4 | 0.00385 | 0.0111 | 0.00532 | 89.8 |
| Nested uniform 32 | 4.56e-4 | 3.62e-4 | 0.00478 | 0.0185 | 0.0229 | 0.0139 | 84.1 |
| Nested adaptive 64 | 1.82e-4 | 4.09e-5 | 7.73e-5 | 6.66e-5 | 0.00117 | 5.04e-4 | 93.3 |
| Nested uniform 128 | 5.55e-5 | 3.08e-5 | 1.65e-4 | 0.00115 | 0.00158 | 9.88e-4 | 95.1 |

Uniform spacing gave smaller nested force errors at both listed budgets. Even adaptive heat error rose from 5.89e-5 at 32 knots to 7.73e-5 at 64. The final increment forces every point onto $+x$. At eight adaptive knots final force agreed within 1.12e-16 while cumulative heat still differed by 0.00335.

Branch immediately before that last increment and apply the first 64 random steps to both states without further compression. Reset heat counters for this comparison. At 64 adaptive knots peak force, storage and additional heat differences were 2.04e-5, 1.74e-5 and 7.68e-5. The weighted traction discrepancy plus absolute additional heat error peaked at 1.39e-4 against the frozen $C$ of 5.04e-4. All four branches passed the two norm checks. This continuation tests what the final saturation would hide.

Trials 85–87 isolate prescribed local histories. The reference trajectories, order checks and continuation runs are diagnostics. The trials select no production solver, tolerance or memory budget.

#### 88. Does the scalar heat bound survive rotation?

Use Trial 87's measure and a vector traction $T$ in the disk of radius $x$. At each $x>0$ normalize traction by $x$, displacement by $x$ and local heat by $x^2$. Write the two opening states as $A,B$. Under a common normalized increment $D$, project onto the unit disk to get $A',B'$ with $A+D=(1+a)A'$ and $B+D=(1+b)B'$. The nonnegative residual lengths $a,b$ equal the normalized step heats. The normalized work charged to $A$ is $D\cdot A'-|A'-A|^2/2$, i.e. storage change plus heat.

Set $q=|\delta T/x|^2$ and $\lambda=|a-b|$. If $a>b$, then $|A'|=1$ and $2A'\cdot(A'-B')\ge q_{\rm new}$. Expand the squared length of $(1+b)(A'-B')+\lambda A'$ and exchange labels for $b>a$. This gives

$$
q_{j-1}\ge(1+\lambda_j)q_j+\lambda_j^2,\qquad
P_j=\prod_{k=1}^j(1+\lambda_k),\quad P_0=1.
$$

Multiplication by $P_{j-1}$ and summation give $q_0\ge\sum P_{j-1}\lambda_j^2\ge4(\sqrt{P_N}-1)^2/N$ since $2\Delta\sqrt P\le\sqrt{P_{j-1}}\lambda_j$. Also $\sum\lambda_j\le\log P_N+q_0/2$ by $\lambda-\log(1+\lambda)\le\lambda^2/2$. Thus for $e=\sqrt{q_0}$ the cumulative absolute heat discrepancy at a point is bounded in normalized units by

$$
\min\{\sqrt N e,\ 2\log(1+\sqrt N e/2)+e^2/2\}.
$$

Multiply by $x^2$ and integrate to bound the total. Force error stays below $\int xe\,d\mu$ by contraction. The heat bound counts projections. To see the dependence on count, start two unit vectors a chord $e$ apart and choose a constant $\lambda$ equal to 0.999999 times the positive root of $(\lambda+e^2)(1+\lambda)^{-N}=\lambda$. Choose the common translation so the trial vectors have lengths $1+\lambda,1$ with their original difference, using the same side of the difference axis each time. At $e=0.001$ the heat gap divided by $e$ reached 4.00, 15.94 and 62.99 for 16, 256 and 4096 projections. The last gap was 0.062995 against a bound of 0.062998.

Continuous sliding also allows unbounded heat discrepancy over unrestricted travel. Take $A=e^{-it}$, $B=e^{-it+i\theta}$ with $0<\theta(0)<\pi/2$ and $\dot\theta=1-\sec\theta$. The common drive velocity $\dot B=\dot A+\tan\theta\,A$ is tangential at $B$ and sheds normal speed $\tan\theta$ at $A$. Since $q=2(1-\cos\theta)$, the heat gap is $\int\tan\theta\,dt=\log(q_0/q)$, which diverges as $\theta$ approaches zero.

**Prescribed path.** At 256 spatial midpoints use $A=(1+iz)/(1-iz)$, $z=x-1/2$, and its linear interpolant through nine equally spaced knots including endpoints for $B$. With NumPy's default generator seeded at 88 draw 192 angles uniformly in $[-0.9,0.9]$, then amplitudes uniformly in $[0.03,0.8]$. Apply $D_j=(-1)^j c_j e^{i\phi_j}/x$ from $j=0$. For the continuous comparison rotate each increment onto the positive real axis and move freely until the first forward exit. From exit point $(u,v)$ with travel $l$ left, the closing point is $(u\cosh l+\sinh l,v)/s$ with $s=\cosh l+u\sinh l$. Sliding heat is $\log s$. Integrate elastic work along the free part.

| Update | Peak force gap | Peak storage gap | Peak cumulative heat gap | Peak work gap | µs per step |
|---|---:|---:|---:|---:|---:|
| Projection | 0.001137 | 0.000311 | 0.002109 | 0.000677 | 15.2 |
| Continuous segment | 0.000397 | 0.000102 | 0.001994 | 0.000348 | 28.4 |

The initial force and weighted traction budgets were 0.003031 and 0.002222. Projection exceeded Trial 87's combined traction and heat budget by 0.000277 at peak. Its integrated absolute step heat discrepancies summed to 0.002341 against the new bound of 0.03023. Both balances closed within 1.1e-14. Independent Cartesian projection and half-angle sliding ($\tan(\alpha/2)$ decays by $e^{-l}$) agreed within 9e-16 in physical traction and 4.1e-15 in cumulative local heat on this grid. Times are local Python medians of five batches of five interpolated-start runs after warmup, including outputs. The grid omits $x=0$ and the hyperbolic evaluation can overflow for larger normalized travel.

#### 89. Can replacement errors be bounded through feedback?

Couple Trial 87's scalar strip to a unit mass starting at rest. Use step $h=1/8$, frequency parameter $\omega=1$, damping $\gamma=1/4$ and coupling $g=2$. Bars denote endpoint averages. For imposed displacement $a$ solve

$$
\Delta q=h\bar v,\qquad
\Delta v=-h(\omega^2\bar q+\gamma\bar v+gF),\qquad
d=a+gh\bar v,\qquad F=\int U\,d\mu,\quad U=\operatorname{clip}(T+d,-x,x).
$$

Eliminate motion with $K=2+\gamma h+(\omega h)^2/2$. Solve $d+(gh)^2F/K=a+gh(2v-h\omega^2q)/K$ by Newton iteration from the right side, using the measure of the free region for $F'$ and absolute residual below 2e-15. Split and integrate as in Trial 87. Replace $U$ by $V$ interpolated on a uniform grid including endpoints after solving. The control retains all splits except redundant points on straight saturated faces.

With norms in $L^2(d\mu)$, the endpoint force charges an additional numerical loss $N=\sum\|U-T\|^2/2$. Multiplying the oscillator equation by $\bar v$ cancels the internal work. Thus $\sum aF=E+H+N+P+\gamma h\sum\bar v^2$, including oscillator storage in $E$ and signed replacement energy in $P$.

**Two runs with the same drive.** Define $S=(\delta v)^2+\omega^2(\delta q)^2+\|\delta T\|^2$. The residual $r=T+d-U$ lies in the normal cone at $U$, so $\langle\delta U,\delta r\rangle\ge0$. Hence the change in half the squared traction discrepancy before replacement is at most $\delta F\,\delta d$. This cancels the oscillator term $-gh\,\delta F\,\delta\bar v$. Each replacement increases the combined norm by at most $\|U-V\|$. From equal starts,

$$
\sqrt{S_n+2\gamma h\sum_{j=1}^n(\delta\bar v_j)^2}\le B_n=\sum_{j=1}^n\|U_j-V_j\|,\qquad
|\delta H_n|\le\frac{B_n}{\sqrt2}\left(1+|g|\sqrt{\frac{nh}{2\gamma}}\right).
$$

For heat, telescope the scalar clipping inequality $|\delta U|+|\delta r|\le|\delta T|+|\delta d|$ with weight $x$. Use $\|x\|=1/\sqrt2$ on replacements and Cauchy–Schwarz on $\sum|\delta d|$. This estimate needs positive damping and can be loose over long runs.

Drive first by $-1$, then by $2(-1)^j z_j$ for 192 equally spaced $z_j$ from 0.98 to 0.02, then by $h[0.75\sin(1.3kh)+0.25\cos(0.39kh)]$ for 4096 steps. Both indices start at zero. The table compares peak absolute errors to the control and gives terminal bounds. Times are median Python µs per step over three warmed histories including state records and excluding comparisons.

| Retained knots | Solved force | Combined norm with damping | Heat | Final B | Heat bound | µs |
|---|---:|---:|---:|---:|---:|---:|
| Control, peak 154 | 0 | 0 | 0 | 0 | 0 | 148.8 |
| 16 | 0.00276 | 0.01236 | 0.03529 | 2.494 | 117.28 | 126.5 |
| 64 | 0.000139 | 0.00130 | 0.00159 | 0.542 | 25.50 | 140.1 |
| 256 | 0.0000128 | 0.000524 | 0.000208 | 0.0753 | 3.54 | 189.8 |
| 64 for first 193 steps only | 0.000139 | 0.00130 | 0.00127 | 0.0563 | 2.65 | 143.8 |

Both bounds passed at every step with 1e-11 absolute slack. Replacement energy had both signs. Independent midpoint particles with fixed-point iteration reduced peak force discrepancy from 8.26e-7 at 1024 particles to 3.63e-8 at 4096. Although the control balance closed within 9.5e-13, numerical loss consumed 90.13 of 116.12 work units. Dividing each displacement and duration into 16 equal parts reduced those totals to 6.40 and 32.81. The replacement bound compares like time steps and cannot detect this bias.

#### 90. What can a fixed air pocket precompute?

The physics models impose different assumptions on the input between samples. These determine which work integrals can be reused.

| Physics source | Interval model |
|---|---|
| `linear_response` | Fixed modal bank with held port force and timed motion readout |
| `continuous_string/propagation` and `continuous_string/coupled` | Frozen modal propagation with Duhamel integrals of interpolated loads and private contact iterations to resolve motion |
| `cavity_modes` | Rigid-wall modes including static compliance, held patch speeds and mean pressure reaction |
| `shared_air` | Moving pressure and velocity mesh with a CFL check and staged RK4 fluxes |
| `exterior_fit` | Positive-real impedance fit with midpoint reaction, storage and energy export |
| `air_pumping` | Sealed or singly vented pocket with constant compression rate and midpoint work |

For the vented case take density $\rho=1.2$ kg/m³, sound speed $c=340$ m/s, reference volume $V=10^{-6}$ m³, groove length 0.005 m, area $10^{-6}$ m², radius $r=0.001$ m and drag $D=10^7$ Pa s/m³. Use $C=V/(\rho c^2)$, $L=\rho\,\mathrm{length}/\mathrm{area}$, $M=\rho/(4\pi r)$ and $R=cM/r$. Start at pressure 10 Pa with zero plug and reactive flows $q,u$. Let $s$ be opening minus closing volume over duration $h$. Mouth pressure $b$ couples the flows.

$$
C\dot p=s/h-q,\qquad L\dot q=p-Dq-b,\qquad M\dot u=b=R(q-u).
$$

Use $y=(\sqrt C p,\sqrt L q,\sqrt M u,s/\sqrt C)$ and hold the last component fixed. Write $dy/d(t/h)=Ky$. Cache the first three rows of $\exp K$. To integrate work, drag loss and radiation, evolve $y\otimes y$ with $K\otimes I+I\otimes K$ and append three initially zero accumulators with rates $ps,hDq^2,hb^2/R$ in normalized time. The last three rows restricted to the first 16 columns of this 19-dimensional exponential give three quadratic forms. Recover mean mouth pressure from $M\Delta u/h$. Squaring that mean discards within-step variance. The cache uses 480 bytes for 60 doubles per fixed parameter set and duration, excluding setup scratch.

Set $h=1/48000$ s and prescribe 192 closing volumes $V-10^{-10}\sin(2\pi\,760jh)$ m³ from $j=1$. Compare to DOP853 restarted each interval in physical variables with independent work, loss, radiation and pressure integrals, relative tolerance 2e-13 and absolute tolerance 1e-28. Errors are relative time-series Euclidean norms. Local Python timings use medians of seven warmed batches of 50 setups or histories. Cached runs use precomputed strokes and array outputs. Production constructs validated state and pulse objects.

| Method | Pressure error | Radiated energy error per interval, relative norm | Mean mouth pressure error | Setup µs | µs per step |
|---|---:|---:|---:|---:|---:|
| Production midpoint | 0.00318 | 0.00592 | 0.00625 | — | 4.58 |
| Cached midpoint | 0.00318 | 0.00592 | 0.00625 | 38.9 | 2.57 |
| Exponential | 5.14e-15 | 7.84e-13 | 4.41e-14 | 47.1 | 2.64 |

For cached midpoint use $J=(I-K/2)^{-1}$, advance with $2J-I$ and evaluate the three rates at $Jy$. All seven output histories agreed with production to within 4.17e-13 in relative norm. Both production and exponential balanced each step within 6.1e-24 J. The exponential gave total work 3.044e-8 J, drag loss 2.427e-8 J and radiation 1.611e-11 J.

Replace each stroke by two half-duration strokes $s/2\pm10^{-10}$ m³, positive perturbation first. All sampled volumes still match. Against the split DOP853 run the coarse pressure error at original endpoints rose to 26.8% and coarse radiation was 89.44% of the split total. The split exponential matched all seven histories within 8.52e-13 in relative norm. Using $h\bar b^2/R$ with the respective step duration recovered 99.91% of coarse radiation and 99.01% of split radiation. Exact integration for a held rate leaves the unresolved drive history as a separate source of error.

#### 91. Can mean traction remove the endpoint loss?

Repeat Trial 89 with a straight local displacement path over normalized time $s\in[0,1]$. Keep the same endpoint $U$ for a given $d$. Use the mean of $t(s)=\operatorname{clip}(T+sd,-x,x)$ for both oscillator reaction and drive work. For $d\ne0$ the free fraction $p=(U-T)/d$ gives

$$
\bar t=U-dp^2/2,\qquad \partial_d\bar t=p^2/2,\qquad
d\bar t=(U^2-T^2)/2+x|T+d-U|.
$$

At zero displacement use $T$ and a zero solver slope at that evaluation. Integrate $\bar t$ and its slope on the same split intervals with two Gauss nodes. The force in the scalar solve is now $\int\bar t\,d\mu$. The reported closing force still integrates the retained endpoint. Work has no separate $N$ term.

For two paths, $n_i=d_i-t_i'$ belongs to the normal cone at $t_i$ almost everywhere. Monotonicity gives $(|\delta t|^2/2)'\le\delta t\,\delta d$. Integration in time and space bounds the incremental storage change by $\delta F\,\delta d$ with the mean force. Thus Trial 89's cancellation and state bound survive. Its heat estimate uses only endpoint clipping and damping. With 64 uniform knots the peak combined norm was 0.00150 against final $B=0.549$, and peak heat error was 0.00174 against 25.81. Peak mean and retained closing force errors were 0.000131 and 0.000134 respectively.

**Time refinement.** Compare uncompressed histories at original endpoints to an explicit RK4 diagnostic with 32 subdivisions per step and 4096 spatial midpoint particles. At each stage clip from the opening traction using the elapsed fraction of the imposed increment plus $g$ times the stage displacement change. Use RK weights for work and damping, then clip once for closing state and heat. The table gives peak absolute differences. Times include history recording, with a median of three warmed runs for the single-step mean and one run otherwise.

| Reaction and subdivisions | Velocity | Closing force | Work | Heat | Python µs per substep |
|---|---:|---:|---:|---:|---:|
| Endpoint 1 | 0.07135 | 0.06421 | 89.69 | 0.21095 | 152.2 |
| Mean 1 | 0.01318 | 0.01196 | 0.20964 | 0.20444 | 159.2 |
| Mean 2 | 0.00329 | 0.00300 | 0.05255 | 0.05041 | 159.2 |
| Mean 4 | 0.000819 | 0.000745 | 0.01313 | 0.01256 | 158.2 |
| Mean 8 | 0.000205 | 0.000187 | 0.00326 | 0.00314 | 149.2 |
| Mean 16 | 0.0000513 | 0.0000463 | 0.000793 | 0.000784 | 128.3 |

Mean work rose from 26.3209 to 26.4366 against 26.4370 for RK4. Mean balances closed within 7e-13. The roughly fourfold error reduction per halving is empirical. Changing the diagnostic from 16 subdivisions and 2048 particles to 32 and 4096 gave peak differences of 9.18e-5 in work and 1.87e-6 in heat. Both runs counted 969 substeps with opposite endpoint signs of local drive velocity. A single clip can miss reversal history, and the finer diagnostic still had a 3.03e-5 peak energy defect. Joint refinement does not isolate time and spatial errors or certify a convergence order.

Trials 88–91 test local laws and prescribed histories. They make no production solver change.

#### 92. Which projection cancels power between unlike time bases?

Trials 92–96 are numerical experiments. They leave the production solvers unchanged. Timings refer to local Python runs. Relative history errors use the Euclidean norm over all reported samples and components.

Start two dimensionless oscillators at rest and integrate to time 48. For $i=1,2$ use $\dot q_i=\omega_i v_i$, $\dot v_i=-\omega_i q_i-0.2v_i+f_i$ with $\omega=(2,3.5)$ and add $\cos(2t)$ to the first acceleration. The reference coupling $(f_1,f_2)=3(-v_2,v_1)$ cancels internal power pointwise. DOP853 at relative and absolute tolerances $10^{-12},10^{-14}$ agreed with the coupled exponential within 4.15e-12 per component, including the cosine and sine drive states.

On $s\in[0,1]$ within each step use columns $P=(1,s,s^2,s^3)$ and $Q=(1,\cos\alpha s,\sin\alpha s)$ with $\alpha=\pi$. Sample at 16 Gauss nodes with diagonal weights $W$. Define $G_P=P^TWP$, $G_Q=Q^TWQ$, $C=P^TWQ$ and velocity coefficients $a=G_P^{-1}P^TWv_1$, $b=G_Q^{-1}Q^TWv_2$. Set

$$
X=G_P^{-1}C,\qquad Y=G_Q^{-1}C^T,\qquad
f_1=-3PXb,\qquad f_2=3QYa.
$$

Propagate each oscillator with its prescribed basis loads by augmenting the exponential with polynomial and harmonic generators. Since sampled velocities depend linearly on opening state and load coefficients, solve the seven simultaneous load equations by substitution. The quadrature work is $3h(-a^TCb+b^TC^Ta)=0$. This identity uses the weighted adjoint $Y$, and only covers the chosen quadrature.

| Method at $h=0.5$ | Mechanical state error | Peak absolute internal work per step | Mechanical spectral radius |
|---|---:|---:|---:|
| Weighted adjoint | 0.001996 | 2.50e-16 | 0.9718 |
| Replace $Y$ by $X^T$ | 1.09e76 | 2.70e153 | 6.3544 |
| Project each opposite velocity directly into the receiving basis | 0.001010 | 1.97e-4 | 0.9718 |

Independent DOP853 integration of each solved load at tolerances $10^{-13},10^{-15}$ gave peak internal work 5.12e-15 for the adjoint and confirmed the direct projection defect. At $h=1$ the adjoint error rose to 0.01756 and the second velocity's steady phase lag relative to the exact response was 0.291°. Reducing the polynomial space to two terms raised the error to 0.746 despite work cancellation. At $h=0.5$, $\alpha=0.001$ raised the trigonometric Gram condition number to 2.46e15 and the adjoint work defect to 8.45e-5. Trial 96 separates basis conditioning from lost motion.

At $h=0.5$, $\alpha=\pi$ the two cached six-by-six double matrices for evolution and work used 576 bytes. Setup took 302 µs and replay with history recording took 1.71 µs per step, medians of seven warmed batches of 30 setups or 100 histories.

#### 93. How much error remains after exact evolution of a radiation fit?

Use the exterior test pair of independent planar triangular ports. Split the square $[5,7]\times[0,2]$ cm at $z=0$ along the diagonal from $(7,0)$ to $(5,2)$ with upward normals and no side wall. Fit the boundary element method (BEM) force impedance at 16 equally spaced frequencies from 100 to 1000 Hz with lossless source declarations. The production fit gave 118 terms. For each term with frequency $w$, damping $d$ and symmetric residue $B$, evolve

$$
\dot q=wv,\qquad \dot v=u-wq-dv,\qquad
F=Bv,\qquad E=(q^TBq+v^TBv)/2,\qquad
\dot E=u^TF-dv^TBv.
$$

Sum force, storage and radiation over terms. From rest prescribe $u=(\cos\Omega t,\sin\Omega t)$ m/s for 5 ms at $\Omega=2\pi\,900$ rad/s. Append $u/\Omega,\dot u/\Omega^2$ to each term and rotate that pair at $\Omega$. Cache the first two rows of its four-dimensional exponential and two four-by-four quadratic forms for integrated work and radiation using Trial 90's product evolution, contracting port indices with $B$. Mean force follows from $B\Delta q/(wh)$. The 40 doubles per term cost 37,760 bytes per duration and drive frequency, excluding fit and state. Setup took 5.85–6.52 ms after a separate warm BEM and fit run of 62.2 ms.

DOP853 at tolerances $10^{-11},10^{-16}$ gave work 5.396e-6 J, radiation 4.487e-6 J and final storage 9.089e-7 J. Difference successive cumulative impulses $\sum Bq/w$ to obtain interval means. Loosening both tolerances by 100 changed the impulse history by 1.53e-8 relatively and the energy totals by at most 3.20e-10 relatively. Differencing can magnify reference error.

| From rest at 48 kHz | Mean force error | Relative work error | Relative radiation error | ms per 5 ms history |
|---|---:|---:|---:|---:|
| Harmonic exponential | 1.37e-9 | 6.98e-14 | 8.73e-12 | 9.00 |
| Production midpoint with midpoint speed | 1.230 | 0.00239 | 0.00252 | 41.9 |
| Same midpoint in arrays | 1.230 | 0.00239 | 0.00252 | 2.85 |

Times are medians of seven warmed histories with precomputed inputs and include copying the production state for midpoint. All three balanced within 5.52e-14 of work. With the steady harmonic initial state, compare to analytic interval means of the fitted phasor $Z(900)(1,-i)^T$. Force errors fell to 2.03e-14 and 0.00307 for exponential and midpoint respectively. Startup from rest imposes an abrupt change in speed. Even the 2 kHz exponential gave 2.18e-12 force error from rest because it knew the entire prescribed sinusoid inside each interval.

**Fit error survives.** Take the larger peak relative Frobenius error for complex impedance and its real part, flooring each denominator at one millionth of its respective maximum. Training error was 0.00845 and error at integer frequencies from 101 to 999 Hz was 0.00801. Yet for opposed speeds $a=(1,-1)^T$ m/s at 101 Hz, mean power $a^T\Re(Z)a/2$ rose from 4.56e-10 W for BEM to 1.14e-7 W for the fit, a factor of 250.55. The matrix norm masks cancellation in a weakly radiating direction. The time reference tests only the fitted dynamics.

#### 94. Can one tension history represent the string?

Take a fixed-end string of length $L=0.65$ m, linear density $\mu=0.005$ kg/m, tension 80 N, axial stiffness $EA=20000$ N and bending stiffness $10^{-4}$ N m² without damping. Use $n=12$ sine modes each for longitudinal displacement $u$ and transverse displacement $y$. Start at rest with only $y_1=4$ mm and $y_3=0.7$ mm displaced. Apply 0.25 N to transverse mode 1 for 8 ms. Write $k_j=j\pi/L$ and define

$$
D_j[f]=-\frac{2}{\mu L}\int_0^L k_j\cos(k_j x)f(x)\,dx,\qquad
A=EA\,y_x^2/2,\qquad S=A+EA\,u_x.
$$

Use the linear modal frequencies squared $EA\,k_j^2/\mu$ and $(80+10^{-4}k_j^2)k_j^2/\mu$. Add axial acceleration $D_j[A]$, transverse acceleration $D_j[(\Pi_p S)y_x]$ and the external force divided by modal mass $\mu L/2$ in its driven mode. Here $\Pi_p$ retains cosine orders zero through $p$ on $2n+1$ uniform spatial midpoints. Squaring the slope creates sums and differences of mode indices up to $2n$.

Start each block with free motion at six Gauss times. Interpolate axial loads and apply the string propagator's Duhamel integrals to recover longitudinal motion, then update stress and transverse motion. Repeat until the largest transverse coefficient change is at most $10^{-15}$ m, allowing 32 iterations. At 160 blocks the runs needed at most four. The stress expansion uses $6(p+1)$ doubles per block, 1,200 bytes at $p=24$, excluding modal arrays and operators.

Compare with DOP853 using the full modal bank forces at tolerances $2\times10^{-12},2\times10^{-18}$. Errors are peaks at block boundaries. Velocity uses spatial RMS over both directions and balance uses the bank energy change minus external work. Times are medians of three warmed histories excluding setup. The frozen comparison omits axial forcing and holds the opening mean excess tension $EA\sum_j(k_j y_j)^2/4$ during analytic propagation. The $p=0$ run still evolves axial motion and updates mean stress within each block.

| 160 blocks | Velocity error (m/s) | Work error (J) | Balance defect (J) | ms |
|---|---:|---:|---:|---:|
| Frozen | 0.290 | 4.23e-7 | 1.50e-4 | 2.15 |
| $p=0$ | 0.00685 | 1.42e-7 | 1.57e-5 | 9.26 |
| $p=2$ | 0.00257 | 1.73e-8 | 2.78e-6 | 9.04 |
| $p=6$ | 1.30e-6 | 9.15e-14 | 4.47e-12 | 9.29 |
| $p=24$ | 7.27e-11 | 2.06e-18 | 1.98e-15 | 9.85 |

Move the third-mode displacement to mode 5 at 0.42 mm, preserving its peak slope. At 160 blocks velocity errors for $p=6,10,24$ became 0.00101, 3.10e-5 and 1.26e-8 m/s. Doubling the block count left the first two errors nearly unchanged and reduced the last to 5.86e-12 m/s. Loosening reference tolerances by 100 changed this case by 8.66e-10 m/s on the 321-point grid. Even the original six- and twelve-mode references differed by up to 0.00118 m/s in individual shared axial velocity coefficients. Agreement at fixed mode count leaves continuum accuracy open.

#### 95. What does a zero endpoint increment hide?

Repeat 32 dimensionless steps of duration $h=0.125$ from rest with zero traction. Use 512 midpoint thresholds $x$ on $[0,1]$ weighted by $2x/512$. For normalized time $s$ prescribe $P_8(s)$ with $P_b(s)=bs-24s^2+16s^3$. Both endpoints vanish. For a trial oscillator increment $B=g\Delta q$ approximate total motion by $P_{8+B}$, freezing the feedback velocity throughout the step.

Split at interior roots of $b-48s(1-s)=0$. On each monotone piece of increment $d$, set $U=\operatorname{clip}(T+d,-x,x)$ and $R=T+d-U$. Per threshold add heat $x|R|$ and work $(U^2-T^2)/2+UR$. For the time integral of traction, integrate $T+P_b(s)-P_b(s_{\mathrm{start}})$ until saturation and $U$ thereafter. Locate saturation by 48 bisections for slipping thresholds. Carry $U$ into the next piece. Let $I$ denote the weighted traction integral over the full normalized step and $W$ the weighted total work.

At $B=0$ one step gave closing force 0.114044, $I=-0.018159$, work 0.197531 and heat 0.182899. A separate chain of 65,536 clips with trapezoidal force integration agreed within 9.66e-10 for all four. A straight path between the same endpoints gives zero for every quantity.

For $\dot q=v$, $\dot v=-q-\gamma v-gF$ with weighted traction $F$, $g=2$ and $\gamma=0.25$, iterate from the zero-force estimate to successive differences below 2e-15 in $B$ using

$$
B=\frac{gh(2v-hq)-(gh)^2 I}{2+\gamma h+h^2/2},\qquad
\bar v=B/(gh),\qquad q^+=q+h\bar v,\qquad v^+=2\bar v-v.
$$

Charge the drive $W-BI$ and damping $\gamma h\bar v^2$. Compare to RK4 with 1,024 subdivisions per step, clipping from each subdivision's opening traction at each stage using the actual stage displacement and prescribed path. Integrate drive power and damping with RK weights and accumulate slip heat at subdivision endpoints.

| Feedback model | Final drive work | Final heat | Final velocity | Peak balance defect |
|---|---:|---:|---:|---:|
| Straight path | 0 | 0 | 0 | 0 |
| Cubic with frozen feedback velocity | 7.45553 | 7.44080 | 0.001389 | 1.51e-15 |
| Subdivided RK4 | 7.49540 | 7.48003 | 0.014054 | 3.98e-7 |

Balance includes oscillator energy and weighted $T^2/2$. Event splitting recovered most heat but left a peak velocity error of 0.0477. Changing RK4 from 256 to 1,024 subdivisions changed velocity by at most 1.76e-7 and heat by 4.72e-5. Changing from 128 to 512 thresholds at the finer time resolution changed heat by up to 4.74e-4. For 512 thresholds the straight and event runs took 8.66 and 6,140 µs per step respectively over three warmed histories (median). Peak traced allocations in separate histories were 22,376 and 54,560 bytes. The event cost includes repeated bisection inside the feedback solve.

#### 96. Can a stable basis still miss a direction?

Repeat Trial 92 at $h=0.5$. With $\operatorname{sinc}(z)=\sin(z)/z$ continued at zero, replace the trigonometric columns by

$$
1,\qquad s\operatorname{sinc}(\alpha s),\qquad
\tfrac12 s^2\operatorname{sinc}^2(\alpha s/2).
$$

For nonzero $\alpha$ these span the same functions. At zero they retain the quadratic limit. Propagate the three load coefficients with derivative $(c_1,c_2,-\alpha^2 c_1)$ for opening coefficients $(c_0,c_1,c_2)$ and read the first component. Use thin QR on both sample matrices scaled by $\sqrt W$. Write the orthonormal columns as $U,V$ and couple with $C=U^TV$ and $C^T$, converting solved coefficients back through the triangular factors. At $\alpha=0.001$ the coupling system condition number fell from 1.07e13 to 2.18 and peak discrete work fell to 2.40e-16.

The four-by-three $C$ has a left null direction $r$ even when its three reported singular values are all close to one. Append $Ur$ to the weighted second space and repeat QR. For the first velocity moments $a=U^T\sqrt W v_1$ measure the relative loss $\|(I-CC^T)a\|/\|a\|$ over the history, recomputing $C$ after enrichment.

| $\alpha$ | State error before | State error after | Moment loss before | Moment loss after |
|---|---:|---:|---:|---:|
| 0.001 | 0.00115 | 2.74e-5 | 0.00404 | 7.70e-16 |
| $\pi$ | 0.00200 | 6.77e-5 | 0.0296 | 0.000120 |
| $40\pi$ | 0.171 | 0.146 | 0.241 | 0.213 |

At $\pi$ the smallest reported singular value stayed at 0.99843 while enrichment reduced the second velocity phase error from 0.00563° to 0.0000441°. In this timing run the original, QR and enriched setups took 1.35, 1.70 and 1.75 ms using Trial 92's protocol. Both QR variants retained the 576-byte cache and took 1.70–1.75 µs per step.

**Quadrature aliasing.** At $40\pi$ the enriched basis oscillates through 20 cycles per step. With 16 nodes the peak discrete work was 2.31e-16, yet independent DOP853 integration of the first four solved steps found peak internal work 4.94e-4. Raising quadrature to 64 and 128 nodes reduced the audited peaks to 7.60e-10 and 3.07e-16. The corresponding full history state errors were still 0.08183 and 0.08180. Resolving the work integral leaves a separate error from the limited overlap of the two motion spaces.

#### 97. Can the solved velocities reveal a missing harmonic?

Trials 97–100 describe experimental prototypes. Production solvers are unchanged. Timings are local Python measurements.

Repeat Trial 92 for 96 steps at $h=0.5$ with drive $\cos(\Omega t)$. Use 96 Gauss nodes per step and predeclare a dictionary of shifted Legendre degrees 0–10 plus sine and cosine at phase $\beta s$, $\beta=40\pi+1$. Begin with cubics on the first port and the weighted least-squares polynomial approximations to $1,\cos(\pi s),\sin(\pi s)$ on the second. Use Trial 96's QR coupling and exponential responses to the dictionary loads.

Stack both solved velocity histories side by side in $H$, one column per port per step, with rows weighted by the square roots of the quadrature weights. For each weighted orthonormal basis $U$ form

$$
R_U=H-U(U^TH),\qquad e_U=\|R_U\|_F/\|H\|_F.
$$

Take the larger residual ratio, fit its leading left singular vector by least squares in the weighted dictionary, append to that port and repeat QR. Solve the whole history again. Stop below $10^{-5}$, at dictionary capacity on the selected side or after 12 passes. Compare second velocity histories against the coupled exponential by relative Euclidean error at step boundaries and separately at weighted interior nodes.

| Drive $\Omega$ | Basis | Ranks | Larger residual ratio | Boundary error | Interior error |
|---|---|---|---:|---:|---:|
| 2 | Initial | 4, 3 | 0.0302 | 0.00183 | 0.00694 |
| 2 | Adapted | 6, 6 | 4.99e-6 | 4.38e-9 | 4.26e-7 |
| 7 | Adapted | 7, 7 | 7.14e-6 | 4.67e-10 | 8.78e-7 |
| $\beta/h$ | Frozen from 2 | 6, 6 | 0.998 | 2.81e-5 | 0.993 |
| $\beta/h$ | Shared degree 6 | 7, 7 | 0.997 | 1.74e-5 | 0.992 |
| $\beta/h$ | Polynomial additions only | 10, 9 | 0.992 | 4.40e-7 | 0.971 |
| $\beta/h$ | Adapted | 7, 7 | 7.56e-6 | 1.27e-5 | 4.27e-5 |

The high drive adds 20 full cycles to the phase advance of the drive at 2. Boundary samples hide those cycles. Restricting additions to polynomials gave the smallest boundary error among the high-drive cases shown while missing almost all the interior motion. The successful search had the high harmonic available from the start. Its residual is a refinement signal, with no guarantee that it bounds output error.

For the high drive, increasing the node count to 160 reproduced the adapted interior error to three significant figures. Independent DOP853 integration of the first four adapted steps with solved loads gave peak absolute internal work 2.71e-19. Across drives, preparing responses took 3.07–3.18 ms, learning took 14.2–18.9 ms, solving with the learned bases took 44–45 µs and applying the cached map for all 96 steps took 62–63 µs (median of seven warmed batches per operation). Learning uses the full trajectory offline.

#### 98. Which feedback velocity preserves friction work?

Repeat Trial 95 with $m$ equal pieces per step. On each piece of duration $d=0.125/m$, let $r$ run from zero to one, $Jf(r)=\int_0^r f(z)\,dz$ and $\Pi$ project onto the first $n$ shifted Legendre polynomials. Solve for the velocity derivative $a$ with respect to $r$ using

$$
V=v+Ja,\qquad U=\Pi V\ \text{or}\ V,\qquad Q=q+dJU,\qquad
a=-d\Pi(Q+0.25U+2F).
$$

Use the restriction of $P_8$ to the piece plus $2(Q-q)$ for the contact path. Split at its stationary points and integrate the traction moments by polynomial primitives with Trial 95's saturation search. Iterate from zero force until the largest coefficient change falls below $10^{-15}$, allowing 32 iterations. Advance with $Q(1),V(1)$. Charge drive work $\int F\,dP_8$ and damping $0.25d\int_0^1 U^2\,dr$.

For projected feedback, $\int Va=\int Ua$ and $U$ belongs to the test space, so testing the acceleration equation with $U$ recovers the kinetic energy increment and the same contact work used by the friction law. Continuous feedback carries one extra degree outside that space. Measure the endpoint gap between $U$ and $V$ at both ends of every piece. Measure peak absolute errors and Trial 95's cumulative balance defect at the 32 step boundaries.

| Feedback | $n$ | $m$ | Velocity error | Heat error | Balance defect | Endpoint gap | ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Projected | 1 | 1 | 0.0477 | 0.0393 | 5.33e-15 | 0.00221 | 12.4 |
| Projected | 4 | 1 | 9.66e-6 | 0.00175 | 1.78e-15 | 0.0120 | 15.8 |
| Continuous | 4 | 1 | 3.33e-6 | 5.54e-5 | 2.92e-4 | 1.82e-17 | 17.5 |
| Projected | 4 | 4 | 4.65e-8 | 2.09e-6 | 4.44e-15 | 1.80e-4 | 22.2 |
| Continuous | 4 | 4 | 4.06e-8 | 5.58e-7 | 2.57e-7 | 6.94e-18 | 24.7 |

Times are medians of three warmed histories. Trial 95's RK4 reference with 32,768 subdivisions per step took 26.8 s for the history and ended at heat 7.48009520. Refining from 8,192 subdivisions changed velocity by up to 6.63e-9 and heat by 6.68e-7. The smallest heat discrepancy falls within that observed variation. All runs used the same 512 thresholds, so this comparison isolates time discretization at fixed threshold resolution.

#### 99. Can a passive fit resolve weak radiation?

Use Trial 93's 16 training frequencies and test at every integer Hz from 101 through 999 except training points. Repeat with the corner $(7,2)$ moved to $(8,2)$ cm, then translate that entire enlarged triangle another 20 cm along positive $x$. Fit the inverse of force impedance with $s=if/1000$ for $f$ in Hz and area vector $b$ normalized by the first area.

$$
\widehat Z=Y^{-1},\qquad
Y=M/s+d^2(Mb)(Mb)^T+sK+\frac{sH}{1+s\tau^2}.
$$

Use real lower triangular factors times their transposes for $M,K,H$. With $M$ positive definite, the Hermitian part of $Y$ is positive definite for $\Re s>0$ since each scalar multiplier has nonnegative real part and $1/s$ has positive real part. Inversion preserves this property by congruence with $Y^{-1}$. The rank-one damping term makes the leading low-frequency resistance proportional to $bb^T$, so opposite volume flows cancel at leading order.

For BEM target $Z$, set $R=\Re Z$, $W=R^{-1/2}$ and $\Delta=\widehat Z-Z$. These samples have positive definite $R$. Minimize the sum over training frequencies of

$$
\|W\Re(\Delta)W\|_F^2+\|\Im(\Delta)\|_F^2/\|Z\|_F^2.
$$

Initialize $M=-0.1\Im Z(100)^{-1}$ and $d=\sqrt{(\Re Z(100)^{-1})_{11}}/(Mb)_1$, taking the inverse before the real or imaginary part. Start the lower triangles in row order at $(0.2,0.01,0.2)$ and $(0.6,-0.3,0.5)$ with $\tau=0.4$. Use SciPy least squares with 500 evaluations allowed, gradient and cost tolerances $10^{-11}$ and step tolerance $10^{-10}$.

Report the larger peak relative Frobenius error for impedance and resistance, flooring each denominator at $10^{-6}$ of its band maximum. The all-direction error is the peak absolute eigenvalue of $W\Re(\Delta)W$, the worst relative power error over nonzero velocities. For strong $v=(1,1)$ and weak $v=(1,-b_1/b_2)$ in m/s, compare $v^TRv/2$ against the fit. Each power column gives independent peak absolute error in watts and peak relative error as a fraction.

| Pair | Fit | Matrix error | All directions | Strong W / relative | Weak W / relative | Fit ms |
|---|---|---:|---:|---:|---:|---:|
| Equal | Production | 0.00801 | 250 | 2.82e-7 / 0.00491 | 6.84e-6 / 250 | 55.5 |
| Equal | Inverse | 0.000465 | 0.000215 | 3.75e-7 / 0.000215 | 1.99e-11 / 4.58e-6 | 55.4 |
| Unequal | Production | 0.0133 | 206 | 5.90e-7 / 0.00585 | 4.20e-6 / 206 | 56.2 |
| Unequal | Inverse | 0.000521 | 0.000275 | 6.44e-7 / 0.000236 | 6.98e-11 / 9.91e-6 | 27.7 |
| Separated | Inverse | 0.394 | 0.428 | 4.91e-4 / 0.408 | 4.81e-5 / 0.0471 | 191 |

At 101 Hz the unequal weak target was 7.416e-10 W. Production predicted 1.533e-7 W and the inverse fit predicted 7.416e-10 W. The strong absolute peak increased slightly for both touching pairs. Production rejected the separated fit. The inverse fit retained positive sampled resistance there but missed strong power by up to 41%. Fit times are medians of five warmed fits excluding BEM assembly. This experiment tests frequency response only.

#### 100. Does convolution close on a small string basis?

Use Trial 94's full stress with $N=12,24$ modes per displacement. Keep $y_1=4$ mm and replace the other initial displacement by $y_j=2.1/j$ mm for $j=3,5,4$. Define $A\star B=\{|a\pm b|:a\in A,b\in B\}$ and $I=\{1,\ldots,N\}$. Starting from transverse support $B=\{1,j\}$, repeat until $B$ stops changing.

$$
C=B\star B,\qquad A=C\cap I,\qquad B\leftarrow(C\star B)\cap I.
$$

Here $A$ contains longitudinal modes. Keep the entire stress support $C$ including zero and orders above $N$, since their differences with transverse orders can return to the bank. With signed Fourier coefficients $p_{\pm l}=k_l y_l/2$ and $r_{\pm l}=k_l u_l/2$ and ordinary linear convolution $*$, compute

$$
S=EA(r+p*p/2),\qquad
\ddot u_l=-2k_l S_l/\mu,\qquad
\ddot y_l=-\frac{k_l}{\mu}\left[2(S*p)_l+(80+10^{-4}k_l^2)k_l y_l\right]
+\frac{0.25\,\delta_{l1}}{\mu L/2}.
$$

Store equally spaced signed orders using the greatest common divisor of the stress orders as stride. Compare with direct products on $2N+1$ spatial midpoints. Use DOP853 at relative and absolute tolerances $2\times10^{-12},2\times10^{-18}$ over 8 ms, sampling 321 equally spaced times. Zero-fill omitted modes and measure peak velocity difference by the Euclidean norm across both fields divided by $\sqrt2$. For refinement compare only the first 12 modes of each field.

| $j$ | Active axial / transverse at 24 | Velocity difference at 24 (m/s) | Change from 12 to 24 (m/s) | Acceleration µs, convolution / grid | History ms, convolution / grid |
|---|---|---:|---:|---:|---:|
| 3 | Even / odd | 8.58e-14 | 1.29e-7 | 13.8 / 5.96 | 720 / 383 |
| 5 | Even / odd | 1.41e-13 | 4.01e-4 | 13.5 / 5.86 | 1,176 / 613 |
| 4 | All / all | 5.82e-14 | 4.03e-5 | 14.6 / 6.00 | 961 / 496 |

Across both sizes, peak acceleration discrepancy divided by peak grid acceleration on the same states stayed below 1.43e-14. Peak work differences stayed below 3.69e-18 J and convolution energy balance defects below 8.89e-17 J. Agreement at fixed size leaves much larger changes visible under refinement.

Without the cap the largest transverse order triples each pass. For $j=3$ it grew from 3 to 243 after four passes, with 122 possible transverse orders and 244 stress orders. At 24 modes the odd seeds halved the double-precision state from 768 to 384 bytes but required 1,128 bytes for the three signed slope, stress and flux arrays alone. The mixed seed saved no state and used 2,328 bytes for those arrays. Convolution was slower in every tested case. Times at 24 modes are medians of three warmed runs, with 3,000 calls per acceleration batch at sample index 157 and one solve per history run.

#### 101. When is one temporal elliptic function exact?

Use Trial 94's string without forcing. Write $H=EA$, $T=80$ N, $B=10^{-4}$ N m$^2$ and $k=\pi/L$. Start at rest with $y=a\sin(kx)$, $a=4$ mm and $u=0$. If excess tension is prescribed by the spatial mean $H\langle y_x^2\rangle/2$ and axial inertia is omitted, the transverse force preserves this sine. Its amplitude satisfies

$$
\ddot Q+\omega_0^2Q+bQ^3=0,\qquad
\omega_0^2=(T+Bk^2)k^2/\mu,\qquad b=Hk^4/(4\mu).
$$

Use elliptic parameter $m$ throughout, so the modulus in [DLMF 22.13.14](https://dlmf.nist.gov/22.13#E14) and [DLMF 22.11.2](https://dlmf.nist.gov/22.11#E2) is $\sqrt m$. The identity $\mathrm{cn}''=(2m-1)\mathrm{cn}-2m\,\mathrm{cn}^3$ gives

$$
Q=a\,\mathrm{cn}(\Omega t\mid m),\quad
\Omega^2=\omega_0^2+ba^2,\quad m=\frac{ba^2}{2\Omega^2},\quad
f=\frac{\Omega}{4K(m)}.
$$

With $K$ the complete first integral and nome $q=\exp[-\pi K(1-m)/K(m)]$, the coefficient of $\cos(2\pi jft)$ for each positive odd $j$ is

$$
C_j=\frac{2\pi a}{K(m)\sqrt m}\frac{q^{j/2}}{1+q^j}.
$$

Here $m=0.0114131$, $q=0.000717418$ and $f=98.150308$ Hz versus 97.302272 Hz in the linear limit. The first two coefficients are 3.997128 mm and 2.869668 micrometres. Over 65 periods at 128 intervals per period, DOP853 with relative and absolute tolerances $2\times10^{-12},2\times10^{-18}$ agreed within 2.89e-13 m and 1.69e-10 m/s. Downward zero crossings differed from quarter-period offsets by at most 6.62e-11 rad.

| Odd terms retained | Peak displacement error against cn (m) | Peak velocity error (m/s) | Evaluation (µs) |
|---:|---:|---:|---:|
| 1 | 2.87e-6 | 0.00531 | 6.21 |
| 2 | 2.06e-9 | 6.34e-6 | 8.31 |
| 3 | 1.48e-12 | 6.37e-9 | 11.0 |
| 4 | 1.37e-15 | 6.08e-12 | 13.8 |

Local Python timings use 321 equally spaced outputs over 8 ms, with precomputed series coefficients. Direct elliptic evaluation took 38.4 µs and scalar integration 2.88 ms (medians of five warmed batches of 100 evaluations or one solve).

Restoring Trial 94's full local stress immediately gives $\ddot u_2=-3612.93$ and $\ddot y_3=-52.3862$ m/s$^2$. Over the same 8 ms, 24 modes per field gave peak $|u_2|=19.08$ micrometres and $|y_3|=0.289$ micrometres. On the first 12 modes per field, the peak spatial RMS velocity difference from the uniform model was 0.13566 m/s including axial motion and 0.002193 m/s for transverse motion alone. Refinement from 12 to 24 changed the combined velocity by only 1.04e-13 m/s or less. Adding temporal terms to the scalar solution cannot supply these spatial modes.

#### 102. Does local stress admit an exact traveling wave?

Keep axial inertia and bending. On a periodic domain of length $P=1.3$ m, let both displacements depend on $\xi=x-ct$, with slopes $r=u_x$, $p=y_x$, excess tension $S=H(r+p^2/2)$ and $D=\mu c^2$. Integrate the two equations once in $\xi$.

$$
\begin{aligned}
\mu u_{tt}=S_x &\quad\Rightarrow\quad S-Dr=H\langle p^2\rangle/2,\\
\mu y_{tt}=[(T+S)p-By_{xxx}]_x
&\quad\Rightarrow\quad Bp''=(T+S-D)p .
\end{aligned}
$$

Periodicity sets $\langle r\rangle=0$. Choose $p$ antisymmetric under a half-period shift, so $S$ repeats after half a period and the transverse integration constant vanishes. Thus

$$
r=\frac{H(\langle p^2\rangle-p^2)}{2(H-D)},\qquad
S=\frac{H^2\langle p^2\rangle-HD p^2}{2(H-D)}.
$$

Set $p=a\,\mathrm{cn}(\kappa\xi\mid m)$, $\kappa=4K(m)/P$, $b=B\kappa^2$. Here $a$ is a dimensionless slope. With $E$ the complete second integral, $M=\langle p^2\rangle/a^2=(E(m)/K(m)-1+m)/m$. Matching the cubic and linear coefficients in Trial 101's identity requires

$$
a^2=\frac{4mb(H-D)}{HD},\qquad
D^2-[T+b(1-2m)]D-2mbHM=0 .
$$

At $m=0.95$ the positive root $D=81.23345$ N satisfies $0<D<H$. This fixes $a=0.0193153$ and $c=127.4625$ m/s. The sampled $S$ ranged from 1.22544 to 1.24066 N. Trial 101's coefficients through order 33 with phase $2\pi j\xi/P$ reproduced the slope within 4.53e-15. At $x=0$, $y_t=-cp$ reached 2.462 m/s in magnitude, excluding fixed ends.

Initialize $(r,p,-cr,-cp)$ by Fourier projection from 1,024 uniform points. Retain orders $\pm1,\ldots,\pm N$, evaluate products on $4N+1$ points and integrate the slopes and velocities by DOP853 at tolerances $2\times10^{-12},2\times10^{-17}$. Compare with the translated profile on 256 points at Trial 101's 321 output times. Report peak spatial RMS velocity error across both fields and maximum absolute tension error. Times cover one integration and error check per row.

| $N$ | Velocity (m/s) | Initial tension error (N) | Peak tension error (N) | Seconds |
|---:|---:|---:|---:|---:|
| 4 | 0.0539 | 0.128 | 0.168 | 0.384 |
| 12 | 5.75e-5 | 3.22e-4 | 4.35e-4 | 0.944 |
| 24 | 2.78e-9 | 2.12e-8 | 2.75e-8 | 0.703 |
| 32 | 3.85e-12 | 3.01e-11 | 3.71e-11 | 0.872 |

At 24 orders, loosening both tolerances by a factor of 100 left both peak errors unchanged to three significant figures. Much of the tension error was already present in the projected initial data.

#### 103. Can a residual reveal frequencies outside a dictionary?

Repeat Trial 92 with 96 steps of $h=0.5$, shared shifted Legendre degrees 0–6 and 96 Gauss nodes. Use a drive $\sum_j A_j\cos(\beta_j t/h)$ on the first oscillator. Supply the exact drive response to the solver but withhold its phases from the frequency search. Compute polynomial load responses by 12-point Gauss integration of the exponential convolution. For a harmonic acting through column $b$ of a free system with generator $F$, use

$$
(e^{i\beta s}I-e^{Fhs})(i\beta I/h-F)^{-1}b .
$$

For every step sample the first velocity at $s=l/M$, $0\le l\le M$. Remove its degree-six least-squares fit by QR. Apply seven forward differences to each residual column, then apply $(E-z_+)(E-z_-)$ with forward shift $E$ and $z_\pm=\exp(\lambda_\pm h/M)$ from the first free oscillator's eigenvalues. These operations annihilate polynomial and free responses in exact arithmetic.

Stack all sliding windows of width $\lfloor(M-8)/2\rfloor$ as rows. Keep the right singular vectors $U$ with singular values above $\max(10^{-9},10^{-8}\sigma_1)$. Fit $U_{1:}=U_{:-1}R$ by least squares, dropping the first and last rows respectively. For each upper half-plane eigenvalue $z$ of $R$, add sine and cosine at phase $M\arg z$ to both load bases. Rebuild and replay all steps. This search uses the entire trajectory offline.

Set $\beta=40\pi+1$, $M=64$ and amplitudes 1 for one tone or $(1,0.4,0.8)$ for three. Compare the second velocity to the coupled exponential by relative Euclidean error at boundaries and by relative weighted norm over 192 interior Gauss nodes per step.

| Drive phases | Rank | Recovered phases | Interior before / after | Boundary after | Learn / build / replay (ms) |
|---|---:|---|---:|---:|---:|
| 1 | 0 | None | 4.94e-8 / 4.94e-8 | 6.19e-11 | 3.85 / 1.24 / 0.133 |
| $\beta$ | 2 | $\beta$ | 0.992 / 1.01e-7 | 1.42e-10 | 4.05 / 1.13 / 0.134 |
| $1,69.71,\beta$ | 4 | $69.71,\beta$ | 2.20e-4 / 4.90e-8 | 6.14e-11 | 3.96 / 1.52 / 0.137 |
| 93.13, 93.97, 151.1 | 6 | All three | 0.941 / 1.45e-7 | 1.87e-10 | 3.94 / 1.65 / 0.137 |

The close pair case reduced the phase error of the last tone's complex projection from −33.1 degrees to below 5e-12 degrees. Raising solve and audit quadrature to 160 and 256 reproduced the displayed interior errors. Times are medians of five warmed batches of five searches, five builds or 100 cached replays.

Three failures limit interpretation.

- At $M=32,16$ the high tone aliased to 74.3982 and 26.1327 radians per step. Interior errors remained 0.989 and 0.991 despite peak absolute internal work below 4e-21 per step. Increasing quadrature cannot restore missing search samples.
- Add Gaussian noise from NumPy's default generator seeded with 103 to the high-tone residual before differencing, scaling one draw by relative Frobenius norm. At levels $10^{-11},10^{-9},10^{-7},10^{-5}$ the ranks were 2, 2, 14 and 22. The last case returned eleven candidates even though one was within 8.01e-7 radians per step of the target.
- With one unit tone per step advancing continuously in phase and step increments equally spaced from 60 to 150, $M=64,96,128$ returned 14, 16 and 17 candidates. A shared small set of stationary frequencies did not emerge.

#### 104. Can a fixed-end string sustain a periodic standing wave?

Return to Trial 101's unforced local equations. Use sine modes through $N$ for fixed displacements and zero bending moment at the ends. Seek a time-reversible orbit with odd spatial and temporal orders for $y$ and even orders for $u$. With $\theta=\omega t$, expand

$$
y_j=\sum_{\ell=1,3,\ldots,h}Y_{j\ell}\cos(\ell\theta),\qquad
u_j=\sum_{\ell=0,2,\ldots,2h}U_{j\ell}\cos(\ell\theta).
$$

Let $[\,]_\ell$ extract the temporal cosine coefficient, using the mean at zero. With $A=Hy_x^2/2$, Trial 94's projection $D_j$ and $\omega_j^2=(T+Bk_j^2)k_j^2/\mu$, eliminate axial coefficients wherever the denominator is nonzero and solve

$$
U_{j\ell}=\frac{[D_j[A]]_\ell}{Hk_j^2/\mu-(\ell\omega)^2},\qquad
(\omega_j^2-(\ell\omega)^2)Y_{j\ell}=[D_j[(Hu_x+A)y_x]]_\ell,\qquad
\sum_\ell Y_{1\ell}=a .
$$

Use $2N+1$ spatial and $2h+1$ phase midpoints over $[0,L]$ and $[0,\pi]$. Start SciPy's hybrid root solver at $\omega/\omega_1=1.0087$, $Y_{11}/a=1$ with all other transverse coefficients zero. Normalize the amplitude equation by $a$ and transverse residuals by $a\max(|\omega_j^2-(\ell\omega_1)^2|,0.01\omega_j^2)$. Use step tolerance $10^{-12}$ and finite-difference option $\mathrm{eps}=10^{-14}$.

The largest retained transverse coefficient residual was below 1.85e-13 m/s$^2$ in every solve. To expose omitted harmonics, evaluate the full acceleration mismatch at 513 equally spaced times including both ends of a period. Project on $4N+1$ spatial midpoints through order $3N$. Take peak spatial RMS across both fields separately inside orders 1 through $N$ and outside through $3N$. Compare velocities with DOP853 at the same $N$ from the fitted turning point, using Trial 101's tolerances.

| $N,h$ | Inside (m/s$^2$) | Outside (m/s$^2$) | Peak RMS velocity difference (m/s) | Solve / evaluate (ms) |
|---|---:|---:|---:|---:|
| 4, 3 | 0.0400 | 0.0329 | 3.05e-5 | 0.305 / 0.0424 |
| 8, 3 | 0.0400 | 6.15e-9 | 3.05e-5 | 0.397 / 0.0460 |
| 8, 7 | 6.87e-6 | 9.70e-6 | 4.89e-9 | 0.604 / 0.101 |
| 12, 7 | 6.87e-6 | 3.77e-10 | 4.89e-9 | 0.737 / 0.109 |
| 12, 11 | 3.11e-9 | 4.22e-9 | 2.19e-12 | 1.14 / 0.172 |
| 16, 15 | 3.68e-11 | 2.71e-10 | 1.31e-14 | 1.93 / 0.240 |
| 24, 23 | 1.13e-10 | 6.16e-10 | 1.41e-14 | 6.56 / 0.388 |

At fixed $h=3$, doubling $N$ removed most of the exterior defect while leaving the interior defect unchanged. At $(12,11)$ the frequency was 98.14973918 Hz and energy varied by at most 1.74e-17 J from 0.004915797 J. Tightening integration tolerances tenfold left the displayed velocity difference unchanged. Integration took 658 ms. Times are medians of three warmed batches of five solves, 100 evaluations of displacement, velocity and acceleration, or one integration.

The fitted release included $u_2=-9.64633$ and $y_3=-2.72829$ micrometres alongside $y_1=4$ mm, with zero velocities. Integrating a plain first-mode pluck instead changed peak RMS displacement and velocity relative to the prepared trajectory by 7.09 micrometres and 0.13244 m/s over one period. This is evidence for a carefully prepared numerical orbit. The finite projections and one-period checks establish neither an exact continuum solution nor long-term stability.

#### 105. Does amplitude identify a standing wave?

At $(N,h)=(12,11)$, reuse Trial 104's normalized solution as the next initial guess. Increasing $a$ from 0.740 to 0.820 mm in 0.002 mm steps gave $y_3(0)=75.125$ micrometres. Decreasing from 0.860 mm in the same steps or from 4 mm in 0.020 mm steps gave $-7.732$ micrometres. Seeding the third harmonic directly exposed a third solution.

| Seed $Y_{33}$ (µm) at 0.820 mm | $y_3(0)$ (µm) | Frequency (Hz) | One-period peak RMS velocity error (m/s) | Largest remaining multiplier modulus minus one |
|---:|---:|---:|---:|---:|
| 75 | 75.12517 | 97.33982050 | 7.79e-13 | 4.80e-10 |
| -70 | -68.98713 | 97.33957937 | 3.57e-13 | 1.03147e-4 |
| 0 | -7.73169 | 97.33808062 | 1.01e-15 | 5.24e-10 |

The table uses $(16,15)$ with the remaining seed and velocity check from Trial 104. For the Floquet test, integrate the full $4N$-dimensional linearization in phase from the identity through $2\pi$, including perturbations outside the fitted symmetry. With $p=y_x$ and $s=H(u_x+p^2/2)$, vary the stresses as $\delta s=H(\delta u_x+p\,\delta p)$ and $\delta(sp)=p\,\delta s+s\,\delta p$. Remove the two eigenvalues nearest one. For $N=8,12,16$, use $h=N-1$ and DOP853 relative tolerances $2\times10^{-10},2\times10^{-11},2\times10^{-12}$ with absolute tolerances 100 times smaller. The solution with $y_3(0)=-68.98713$ micrometres retained a real multiplier near 1.00010315 at every resolution, evidence of weak linear instability. On the other two solutions and the 4 mm orbit the largest remaining modulus differed from one by less than $6\times10^{-10}$ at $N=16$. This does not establish nonlinear stability.

Descending from 0.860 mm, the maximum normalized equation error through 0.804 mm was 6.95e-12 or less. The next step to 0.802 mm gave 9.83e-7. Fix $r=Y_{33}/a$ instead, solve for $a$ starting at 0.820 mm and minimize $a(r)$ on $[-0.06,-0.01]$ by bounded scalar search with tolerance $10^{-8}$. All three resolutions placed the fold at 0.8025114 mm near $r=-0.033454$. The turn explains why decreasing amplitude ceases to follow this branch.

For interpolation at $(12,11)$, solve independently from Trial 104's seed, take one Newton correction with a complex-step Jacobian (step $10^{-25}$), then fit default SciPy cubic splines to the frequency and all dimensional coefficients. Test every interval midpoint against a fresh solve. Compare velocities first at the reference frequency for one period, then at each model's own frequency over reference period 64, with 513 samples per window. Entries are maxima over midpoints.

| Uniform knots over 3–6 mm | Frequency error (Hz) | Shape error (m/s) | Period 64 error (m/s) | Interior defect (m/s$^2$) | Build (ms) | Query (µs) |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1.85e-7 | 3.49e-8 | 1.56e-6 | 1.86e-4 | 42.6 | 5.11 |
| 17 | 1.17e-8 | 3.59e-9 | 9.64e-8 | 1.29e-5 | 77.3 | 5.60 |
| 33 | 7.37e-10 | 7.18e-9 | 8.09e-9 | 9.43e-7 | 136 | 7.11 |

Fresh corrected solves took 4.88–5.84 ms. Times are medians of three warmed batches of one build, ten solves or 500 coefficient queries. The late comparison tests interpolation against a periodic representation. Independent one-period integrations at 3.09375 and 5.90625 mm gave peak RMS velocity differences below 4e-11 m/s. Across the fold, knots at 0.70, 0.75, 0.89 and 0.94 mm predicted $y_3(0)=1.337$ micrometres at 0.82 mm, missing all three roots. Even with the reference frequency, velocity error reached 0.0118 m/s. A table needs branch selection as well as amplitude.

#### 106. How much of a simulated pluck do independent waves capture?

Use the production continuous string solver with the pluck fixture from `tests/sensors/pbr_engine/test_continuous_string.py`, one string, 12 modes per field and pick normal $(0,1)$ to excite only one polarization while the bridge stays still. This is a simulated mechanical release, independent of the A05 wet signal. Use the fixture's 22-point footprint quadrature, 577 samples at 48 kHz, two subdivisions, order six, tolerance $10^{-15}$ and refresh interval 48. Contact changes occurred at 0.25638, 2.41193, 6.55441 and 9.73418 ms. Start separate free runs at samples 116 and 468, the first zero-force samples after each separation. The earlier forecast deliberately excludes subsequent contact.

For modal state $z=(q,v)$ including axial and excited transverse motion, let $Wz=(\nu q,v)$ with each displacement weighted by its linear angular frequency. The quadratic proxy $\mu L\|Wz\|^2/4$ omits nonlinear strain terms. At sample 468 it gave 0.014152187 J against physical energy 0.014152290 J. At sample 116 it gave 0.014131902 J against the same physical energy. Doubling subdivisions changed either release by less than 6e-12 m/s in weighted norm.

Rank transverse orders by $\nu_j a_j$, with $a_j=\sqrt{q_j^2+(v_j/\nu_j)^2}$ and phase $\operatorname{atan2}(-v_j,\nu_j q_j)$. Compare the linear sum with a sum of independent harmonic balance waves. For each order $m$, use Trial 104 with odd transverse and even axial multiples of $m$ through 12, $h=7$ and initial frequency ratio $1+0.0087(ma_m/0.004\,\mathrm m)^2$. Fit log amplitudes and phases jointly by least squares on the weighted release error, solving each wave anew. Forecast against the coupled DOP853 solution from the original release with relative and absolute tolerances $2\times10^{-12}$ and $2\times10^{-18}$.

Report release error as $100\|W(\hat z-z)\|^2/\|Wz\|^2$. Forecast errors use **unsquared** relative Frobenius norms over the next 512 samples, equally spaced through one linear fundamental period, weighting the state by $W$ or comparing velocities alone. Each pair gives linear / independent harmonic balance results.

| Sample | Ranked orders used | Squared release (%) | State forecast (%) | Velocity forecast (%) |
|---:|---|---:|---:|---:|
| 468 | 1 | 56.71 / 56.57 | 76.04 / 75.82 | 75.53 / 75.32 |
| 468 | 1, 3 | 26.71 / 26.72 | 54.07 / 53.12 | 52.93 / 52.07 |
| 468 | 1, 3, 2, 4 | 1.213 / 1.244 | 21.52 / 18.17 | 17.69 / 14.27 |
| 116 | 1, 2, 4, 3 | 1.776 / 2.103 | 21.69 / 18.51 | 17.30 / 14.68 |

Raising $h$ to 11 left these errors unchanged at displayed precision. Tightening DOP853 tolerances tenfold changed the state forecast reference by less than 7e-12%. For samples 468 and 116 respectively, four-wave fits took 120 and 646 ms, evaluation took 0.485 and 0.427 ms and integration took 395 and 467 ms. These are medians of three warmed batches of one fit, 100 evaluations or one integration. The earlier fit alone cost more than its reference trajectory.

#### 107. Can coupled frequencies keep two waves in phase?

Prepare two transverse modes $j_1,j_2$ at rest with amplitudes $a_i=4\,\mathrm{mm}/j_i$. On an $8\times8$ uniform phase grid over the two-torus take $y_{j_i}=a_i\cos\theta_i$. Use Trial 104's axial elimination for $A=Hy_x^2/2$ at harmonic vectors $(0,0),(2,0),(0,2),(1,1),(1,-1)$, replacing $\ell\omega$ by the dot product with $\Omega$. Keep only the transverse fundamentals. Starting from the linear rates, iterate

$$
\Omega_i^2\ \leftarrow\ \omega_{j_i}^2-
\frac{2}{a_i}\left\langle D_{j_i}[(Hu_x+A)y_x]\cos\theta_i\right\rangle_{\theta_1,\theta_2}.
$$

Take positive roots for 60 iterations, checking the last rate change below $10^{-8}$ rad/s. For the independent rates sum projections computed with each slope alone. Keep the coupled axial coefficients for both predictions so both start from the same prepared state at zero phases.

| Orders | Independent frequencies (Hz) | Coupled frequencies (Hz) |
|---|---|---|
| 1, 2 | 98.15034, 196.30913 | 98.69883, 197.40606 |
| 7, 8 | 687.52539, 785.91216 | 675.94516, 772.68050 |

Integrate the full projected equations on $2N+1$ spatial midpoints for 100 linear fundamental periods. Per output interval use 128 steps for the low pair and 256 for the high pair, with 128 intervals per period. Each step composes exact linear half flows around nonlinear velocity kicks at fractional step sizes $c,1-2c,c$ with $c=1/(2-\sqrt[3]2)$. Compare peak weighted error through each horizon divided by $\sqrt{\sum_i(\omega_{j_i}a_i)^2}$. For a diagnostic unavailable to a predictor, replace the predicted phases by the reference arguments of $y_{j_i}-\mathrm i\dot y_{j_i}/\Omega_i$ while keeping fixed amplitudes and rates. Leakage measures reference motion in all other transverse orders using the same scale.

| Orders, $N$ | Independent at 100 (%) | Coupled at 1 / 10 / 100 (%) | Phase aligned at 100 (%) | Leakage at 100 (%) |
|---|---:|---:|---:|---:|
| 1, 2, 8 | 178.31 | 0.687 / 1.038 / 2.808 | 1.754 | 1.653 |
| 1, 2, 16 | 178.31 | 0.687 / 1.038 / 2.806 | 1.755 | 1.655 |
| 7, 8, 16 | 200.86 | 19.07 / 69.19 / 198.37 | 19.43 | 18.16 |
| 7, 8, 24 | 202.66 | 19.32 / 70.28 / 196.79 | 19.80 | 19.03 |
| 7, 8, 32 | 202.66 | 19.32 / 70.28 / 196.79 | 19.80 | 19.03 |

At the largest respective resolutions, final unwrapped reference phases minus coupled predictions were $(-0.0209,0.0183)$ and $(3.80,-8.31)$ radians. For the high pair even perfect phase observations leave substantial motion outside the two transverse orders. Peak physical energy drift of the coupled prediction was 0.317% and 3.34% respectively. Across the table, halving the step from twice the stated size changed the reference by less than 0.0063%. First-period checks against DOP853 at $N=8$ for the low pair and $N=16$ for the high pair differed by less than 0.000004%.

At $N=16$ the low and high pair evaluations took 3.97 and 4.01 ms for 12,801 states (median of five batches of five, rates already computed). Single compiled reference integrations took 2.22 and 4.44 s. The reference resolves far more motion and the prediction timing excludes the rate solve.

#### 108. Which errors survive coupling on the same release?

Return to Trial 106's sample 468 and extend the forecast to eight periods at the same spacing. First integrate the full equations from the four-wave fitted state. Call this replay $r$, the original reference $z$ and the independent prediction $x$. The total error is $(r-z)+(x-r)$. In Trial 106's forecast norm, propagated release error and evolution error were 11.29% and 13.85% through one period, then 11.36% and 64.94% through eight. Their squared contributions and cross term accounted for 2.89%, 94.47% and 2.64% of the eight-period squared error. Independent evolution explains most of the later discrepancy.

Retain the first $K$ transverse orders in the ranking $1,3,2,4,6,9,7,8,11,12,10,5$. Order 6 alone carries 1.097% of the initial squared weighted norm. Integrate the retained transverse coordinates together under the common stress, starting from their actual release values. Compare two axial treatments with the same DOP853 tolerances.

- **Dynamic** retains axial displacement and velocity from the release through order $\min(12,2\max j)$ for retained transverse orders $j$, then integrates their equations.
- **Static** reconstructs all 12 axial coordinates as $u_j=D_j[A]/(Hk_j^2/\mu)$ and their velocities by differentiating that expression. This removes independent axial motion.

Fill absent coordinates with zero. Split the eight-period weighted error into retained transverse, omitted transverse and axial components using the same full reference denominator. Their squares add to the total squared state error. Each column reports a norm in percent except elapsed time, measured once for the complete forecast including fitting where applicable.

| Model, $K$ | Release | State at 1 / 8 periods | Retained / omitted / axial at 8 | Velocity at 8 | ms |
|---|---:|---:|---:|---:|---:|
| Linear, 4 | 11.02 | 21.52 / 97.10 | 95.72 / 11.06 / 12.04 | 96.19 | 1.37 |
| Independent waves, 4 | 11.15 | 18.17 / 66.82 | 64.84 / 11.08 / 11.73 | 66.01 | 97.0 |
| Static, 4 | 10.98 | 11.14 / 11.37 | 1.721 / 11.06 / 2.050 | 11.24 | 146 |
| Dynamic, 4 | 10.98 | 11.13 / 11.28 | 1.105 / 11.06 / 1.935 | 11.16 | 3370 |
| Static, 5 | 3.309 | 3.348 / 4.383 | 2.790 / 3.275 / 0.842 | 4.335 | 216 |
| Dynamic, 5 | 3.288 | 3.312 / 3.320 | 0.130 / 3.275 / 0.533 | 3.297 | 4684 |
| Static, 8 | 1.089 | 1.197 / 3.304 | 2.950 / 1.302 / 0.720 | 3.259 | 307 |
| Dynamic, 8 | 1.031 | 1.071 / 1.322 | 0.134 / 1.302 / 0.191 | 1.319 | 4698 |
| Static, 12 | 0.350 | 0.540 / 3.075 | 2.991 / 0 / 0.715 | 3.023 | 408 |
| Dynamic, 12 | 0 | 0 / 0 | 0 / 0 / 0 | 0 | 2888 |

Here the four-wave release norm of 11.15% corresponds to Trial 106's squared error of 1.244%. Evaluate physical energy on every reconstruction using

$$
E=\frac{\mu L}{4}\sum_j(\dot u_j^2+\dot y_j^2+\omega_j^2y_j^2)
+\frac{HL}{2}\left\langle (u_x+y_x^2/2)^2\right\rangle_x .
$$

Initial bias compares the model's starting energy to the reference. Drift measures peak absolute change relative to the model's own starting energy. The four independent waves began 1.216% low and drifted 4.364%. Dynamic runs with four, five and eight orders began 1.205%, 0.1081% and 0.01066% low despite drift below 2e-12%. Static runs drifted 0.0446–0.0465% under this full energy measure. Even retaining every transverse order left about 3% state error with static axial response.

The reordered full dynamic control agreed within 2e-12% over eight periods. The original reference took 2842 ms, less than every reduced dynamic integration here. Coupling reduced the retained-mode error substantially on this release. These finite runs establish neither a uniform residual bound nor an end-to-end speedup.

#### 109. How much does the frequency of axial forcing matter after release?

Repeat Trial 108 at sample 468. Retain the first $m$ axial orders dynamically with their actual release values. For each other axial order $r$, approximate the particular solution by treating the current transverse displacements $y_i$ and velocities $v_i$ as points on linear oscillations. Their products drive the axial oscillator at both difference and sum frequencies. With $g_i=k_i\cos(k_ix)$ and $\alpha_r^2=Hk_r^2/\mu$, define

$$
P^\pm_{rij}=\frac{D_r[H g_i g_j/4]}{\alpha_r^2-(\omega_i\pm\omega_j)^2},
\qquad B_r=P^-_r+P^+_r,\qquad
(C_r)_{ij}=\frac{P^-_{rij}-P^+_{rij}}{\omega_i\omega_j}.
$$

Use all ordered pairs of retained transverse modes. At every force evaluation substitute $u_r=y^\top B_r y+v^\top C_r v$ into the common stress. The transverse motion still evolves nonlinearly. At output use $\dot u_r=2(v^\top B_r y+\dot v^\top C_r v)$ with the actual acceleration from that stress. The approximation discards the independent free oscillation of each reconstructed order and requires nonzero denominators.

Keep all 12 transverse orders to isolate axial error. Use Trial 108's DOP853 settings, unsquared weighted norms and physical energy measures. Times are medians of three warmed eight-period forecasts including reconstruction.

| Axial treatment | Release (%) | State through 1 / 8 periods (%) | Axial part through 8 (%) | Energy bias / drift (%) | ms |
|---|---:|---:|---:|---:|---:|
| Static | 0.350 | 0.540 / 3.075 | 0.715 | −0.00306 / 0.0460 | 409 |
| $m=0$ | 0.01497 | 0.02916 / 0.1318 | 0.03837 | +0.0000487 / 0.00316 | 659 |
| $m=1$ | 0.01007 | 0.01160 / 0.04589 | 0.01430 | +0.00000860 / 0.00497 | 655 |
| $m=2$ | 0.001877 | 0.004639 / 0.03358 | 0.008030 | −0.00000204 / 0.00494 | 996 |
| $m=3$ | 0.000405 | 0.002878 / 0.02205 | 0.005128 | −0.000000640 / 0.00132 | 1464 |

Full integration took 2763 ms. Tightening both tolerances tenfold changed every forecast including the reference by less than $1.2\times10^{-9}$% in weighted norm. With only four, five or eight ranked transverse orders, $m=0$ gave 11.27%, 3.316% and 1.327% eight-period error. The corresponding distances to dynamic solutions with the same transverse truncation were only 0.163%, 0.179% and 0.134%. At those truncations the omitted transverse motion limits the benefit of improving the axial response.

#### 110. Which axial orders need independent dynamics near resonance?

Start from Trial 107's coupled turning points and retain all $N$ transverse orders. Compare Trial 109's particular solution with static reconstruction above the same dynamic cutoff $m$. Here the output derivative uses the linear acceleration $\dot v_i=-\omega_i^2 y_i$ for reconstructed orders. Evaluate products by cosine sums and differences, retaining strain through order $2N$. Use classical RK4 with 16 steps per output interval for orders 1, 2 and 32 for orders 7, 8. Use Trial 107's split reference, output grid and peak weighted norm. Each time covers one compiled integration including output for 100 fundamental periods.

| Pair, $N$ | Reconstruction, $m$ | Initial (%) | Peak through 1 / 10 / 100 periods (%) | Energy drift (%) | ms |
|---|---|---:|---:|---:|---:|
| 1, 2, 16 | Static, 0 | 0.232 | 0.287 / 1.616 / 14.40 | 0.0172 | 407 |
| | Particular, 0 | 0.00674 | 0.01598 / 0.07387 / 0.5532 | 0.00403 | 409 |
| | Particular, 2 | 0.000767 | 0.00212 / 0.01295 / 0.07709 | 0.000655 | 410 |
| | Particular, 3 | 0.000315 | 0.000754 / 0.00507 / 0.02555 | 0.000109 | 412 |
| 7, 8, 24 | Static, 0 | 42.24 | 115.3 / 204.0 / 207.0 | 0.303 | 1972 |
| | Particular, 0 | 7.192 | 12.08 / 82.89 / 195.6 | 3.146 | 1985 |
| | Particular, 1 | 0.000442 | 1.123 / 1.414 / 3.195 | 0.0239 | 1962 |
| | Particular, 2 | 0.000442 | 0.02415 / 0.05636 / 0.5592 | 0.000444 | 1965 |
| | Particular, 3 | 0.000442 | 0.00896 / 0.05253 / 0.5272 | 0.000319 | 1964 |
| | Static, 3 | 0.02624 | 0.118 / 0.857 / 8.820 | 0.00168 | 1972 |
| 7, 8, 32 | Particular, 4 | 0.000442 | 0.01252 / 0.05286 / 0.5286 | 0.000317 | 3768 |

For the high pair at $N=24$, static and particular reconstruction at $m=0$ began with physical energy biases of −14.85% and +5.49%. At $m=1$ the particular bias fell below $2\times10^{-7}$%, yet the peak state error still reached 3.195%. The other transverse orders reached 19.13% of the pair scale against 19.03% in the reference.

A **post hoc** screen for small sum-frequency denominators is

$$
\delta_r=\min_{i+j=r\ \mathrm{or}\ |i-j|=r}
\left|1-\frac{(\omega_i+\omega_j)^2}{\alpha_r^2}\right|,\qquad 1\le i,j\le N.
$$

Among the first five axial orders, $\delta_r<0.1$ selected orders 1 through 2, 3 and 4 at $N=16,24,32$ respectively. At $N=24$ the first three gaps were 0.09850, 0.03174 and 0.08652 for pairs (7, 8), (15, 17) and (21, 24). At $N=32$ the third gap fell to 0.00220 for (22, 25). The screen ignores amplitudes and nonlinear frequency shifts. It gives no error guarantee and misses the improvement from retaining order 3 for the low pair.

Doubling the step changed the listed predictions by at most 0.00875% and the $N=16,24$ references by at most 0.00625%. With every axial order dynamic and 512 RK4 steps per output interval, first-period errors against those references were below 0.000004%. The three reference runs took 2.20, 10.02 and 18.51 s. They used finer steps and a different spatial evaluation, so the timings include more than the effect of axial elimination.

#### 111. Can a step preserve the axial motion inherited at release?

Keep all 12 modes of each field at both free starts of Trial 106. For a step of length $h$, write $s$ for the fraction of the step elapsed. Interpolate transverse displacement by the cubic Hermite polynomial with endpoint displacements and derivatives in $s$ equal to $h$ times endpoint velocities. The resulting axial drive $D_r[A(s)]=\sum_{k=0}^6 f_{rk}s^k$ is a polynomial of degree at most six. Recover its coefficients from values at $(1+\cos(j\pi/6))/2$ for $j=0,\ldots,6$.

For $Z_r=\dot u_r+\mathrm i\alpha_r u_r$ the Green function gives

$$
Z_r(s)=e^{\mathrm i\alpha_r hs}Z_r(0)+\sum_{k=0}^6 f_{rk}M_{rk}(s),\qquad
M_{rk}(s)=h\int_0^s e^{\mathrm i\alpha_r h(s-t)}t^k\,dt
=\frac{h s^{k+1}}{k+1}\,{}_1F_1(1;k+2;\mathrm i\alpha_r hs).
$$

The first term carries the axial state across steps. The integral is exact for the interpolated drive and has no pair-frequency denominator. At quarter steps through the endpoint, $M/h$ agreed with 64-point Gauss integration within $2.74\times10^{-11}$ in absolute value for 32 through 512 steps per period in powers of two.

**Prescribed replay** takes transverse endpoints from DOP853. **Coupled prediction** starts each step with the free rotation of $Y_j=\dot y_j+\mathrm i\omega_j y_j$ as its endpoint guess. Rebuild the cubic, evaluate $Z$ and update the endpoint by four-point Gauss–Legendre quadrature of

$$
Y_j(1)=e^{\mathrm i\omega_j h}Y_j(0)+h\int_0^1 e^{\mathrm i\omega_j h(1-s)}D_j[(Hu_x+A)y_x](s)\,ds .
$$

Perform four Picard updates and recompute the axial endpoint from the last cubic. Compare with Trial 108's reference and eight-period weighted norm. Replay uses step endpoints only. For prediction also evaluate the cubic, its derivative and the axial integral at 512 intervals per period. Each pair gives sample 468 / sample 116. Times are single Python runs for prediction plus separate dense evaluation.

| Steps per period | Replay at endpoints (%) | Prediction at endpoints (%) | Dense prediction (%) | Dense energy drift (%) | Prediction + dense (ms) |
|---:|---:|---:|---:|---:|---|
| 64 | 0.001866 / 0.002236 | 0.02588 / 0.03387 | 0.03040 / 0.03885 | 0.01010 / 0.01241 | 39 + 5 / 37 + 4 |
| 128 | 0.000520 / 0.000618 | 0.001766 / 0.002319 | 0.002610 / 0.003256 | 0.001147 / 0.001380 | 75 + 5 / 72 + 8 |
| 256 | 7.58e-6 / 8.10e-6 | 0.0001061 / 0.0001401 | 0.0001069 / 0.0001413 | 1.04e-5 / 1.33e-5 | 151 + 8 / 146 + 7 |
| 512 | 5.86e-7 / 5.79e-7 | 6.65e-6 / 8.78e-6 | 6.65e-6 / 8.78e-6 | 1.49e-8 / 2.92e-8 | 299 + 0 / 307 + 0 |

At 512 steps the endpoints already cover the dense grid. DOP853 took 2803 / 2731 ms. At 64 steps the endpoint energy drift was only 0.0000621 / 0.0000871%. Increasing to eight quadrature points and six updates left dense prediction errors at 0.03074 / 0.03960%. The intermediate trajectory matters even when the endpoint iteration has nearly settled.

Replace only the initial axial state at 512 steps per period. Zeroing it gave 0.9027 / 8.201% replay error and 0.9019 / 8.198% prediction error. Trial 108's static displacement and velocity gave 0.3490 / 0.09138% and 0.3485 / 0.09129% respectively. With zero initialization the physical energy began −0.00464 / +0.659% away from the reference, then drifted by less than 0.0000004% in prediction. Accurate integration can perpetuate an incorrect release.

#### 112. How costly is comparable accuracy for the near-resonant pair?

Apply Trial 111's coupled update with four quadrature points and four iterations to Trial 110's pair (7, 8) at $N=24$ for ten periods. Compare with a Python implementation of Trial 107's fourth-order split using the same spatial grid. For the reference use compiled split trajectories $R_b$ at $b$ substeps per output interval and extrapolate $R_{512}+(R_{512}-R_{256})/15$. Its peak weighted difference from DOP853 was $2.59\times10^{-8}$% or less over all ten periods.

Sample 128 intervals per period. Match runs approximately by Trial 107's peak state error through ten periods. Phase error is the largest absolute difference in unwrapped $\arg(\dot y_j+\mathrm i\omega_j y_j)$ across both driven orders and all outputs. Times are medians of three Python runs with OpenBLAS set to one thread, including step setup and output conversion.

| Method | Steps per period | Peak state through 1 / 10 periods (%) | Energy drift (%) | Phase error (rad) | ms |
|---|---:|---:|---:|---:|---:|
| Green | 128 | 0.005244 / 0.05942 | 0.0003624 | 0.000554 | 108 |
| Split | 5376 | 0.005063 / 0.05567 | 0.0001433 | 0.000503 | 1016 |
| Green | 256 | 0.001109 / 0.004592 | 0.00002362 | 0.0000337 | 216 |
| Split | 10112 | 0.000405 / 0.004449 | 0.00001145 | 0.0000402 | 1904 |
| Green | 512 | 0.00003945 / 0.0004168 | 1.46e-6 | 2.13e-6 | 431 |
| Split | 18304 | 0.00003770 / 0.0004145 | 1.07e-6 | 3.75e-6 | 3452 |

The split runs took 8.0–9.4 times as long and had smaller energy drift in all three comparisons. With only one Picard update at 128 steps per period, Green prediction reached 1.549% state error and 0.512% energy drift. Two updates gave 0.05992% and 0.000934%. On a common coarser grid of 32 outputs per period, four updates at 32, 64 and 128 steps per period gave 7.129%, 0.777% and 0.05839% state error. Analytic axial propagation still needs sufficient resolution of the coupled transverse path. These timings compare two Python implementations on one prepared release and do not establish a production speedup or long-term stability.

#### 113. Does symplecticity resolve the fast axial response?

Repeat Trial 112's prepared pair, grid and error measures. Trials 113–115 use double precision, 128 output intervals per fundamental period $T_0$ and the extrapolated split reference unless specified. Python timings include operator construction, marching and output conversion, with OpenBLAS requested to use one thread. They are medians of three runs unless marked single. Compare times within each run group because repeated controls varied between groups.

For one modal component let $z=v+\mathrm i\Omega q$, $\theta=h\Omega$ and $F$ be the nonlinear acceleration after removing the linear oscillator. Use $s$ Gauss nodes on $[0,1]$ with weights $b_i$ and cardinal polynomials $\ell_i$. Starting with free stages, evaluate $F_i=F(Q_i)$ on the common spatial grid, update all stages together and use the last evaluated forces at the endpoint.

$$
Q_i=\frac{\Im(e_i z)+h\sum_j K_{ij}F_j}{\Omega},
\qquad z^+=e^{\mathrm i\theta}\left(z+h\sum_i b_i\bar e_i F_i\right).
$$

Interaction-picture Gauss uses $e_i=e^{\mathrm i\theta c_i}$ at node $c_i$ and $K_{ij}=\Im(e_i\bar e_j)\int_0^{c_i}\ell_j(t)\,dt$. Projected Green instead averages both the free wave and the causal response against the same tests.

$$
P_i f=b_i^{-1}\int_0^1\ell_i(x)f(x)\,dx,\qquad
e_i=P_i e^{\mathrm i\theta x},\qquad
K_{ij}=P_i\int_0^x\sin(\theta(x-t))\ell_j(t)\,dt .
$$

For potential forces, cancellation of the pairwise terms in the canonical two-form requires the following skew identity for the implicit construction. For projection it follows by exchanging the two integration triangles. For Gauss it follows from the weighted sum of the two transposed integration coefficients being $b_i b_j$.

$$
b_i K_{ij}-b_j K_{ji}=b_i b_j\Im(e_i\bar e_j).
$$

At $h=T_0/128$, $s=8$, maximum residuals were $5.21\times10^{-17}$ and $2.01\times10^{-16}$ or less respectively. Increasing the nested projection rules from 48 to 80 Gauss points changed $e,K$ by at most $1.06\times10^{-13},1.87\times10^{-14}$. For axial orders 15, 16 and 24, the absolute error of $\sum b_i e_i$ against $(e^{\mathrm i\theta}-1)/(\mathrm i\theta)$ was 1.20e-6, 3.16e-6 and 1.03e-3 for interaction Gauss and below 1e-15 for projection. The skew check alone cannot detect this forcing error.

| Method, steps per period / stages / updates | Peak state through 1 / 10 / 100 periods (%) | Energy drift (%) | Phase (rad) | 100 periods (ms) |
|---|---:|---:|---:|---:|
| Trial 112 Green, 128 / 4 / 4 | 0.005244 / 0.05942 / 0.6280 | 0.0003972 | 0.005669 | 2062 |
| Interaction, 128 / 8 / 10 | 0.3776 / 4.303 / 43.33 | 0.008741 | 0.4198 | 2608 |
| Projected, 128 / 8 / 6 | 3.38e-5 / 1.09e-4 / 0.001882 | 9.48e-5 | 2.01e-5 | 1765 |
| Projected, 128 / 8 / 10 | 5.89e-6 / 6.26e-5 / 0.0006192 | 1.51e-11 | 4.00e-8 | 2718 |
| Projected, 256 / 6 / 8 | 2.08e-7 / 2.22e-6 / 2.22e-5 | 1.01e-11 | 3.06e-8 | 3807 |

Finite Picard iteration need not preserve the implicit map's symplecticity. At 128 steps and eight stages, increasing from ten to fourteen updates left both ten-period state errors unchanged to the displayed precision. With six updates and three or four stages, interaction Gauss produced nonfinite results at that step size. The projected kernel stores $2Ns^2$ real entries (24 KiB at eight stages), independent of duration. The 100-period split reference itself drifted by 9.16e-8%. Against projection at 256 / 8 / 10, the last row's phase difference fell to 1.28e-9 rad. Refining that comparison trajectory to 512 / 8 / 10 changed the state by 5.38e-8% and phase by 2.18e-11 rad.

#### 114. Which part of the transverse path needs more resolution?

Represent transverse displacement over a step by $y_j(x)=\Re[e^{\mathrm i\omega_j hx}A_j(x)]$. First fit a complex linear $A_j$ so that displacement and physical velocity match both ends, iterating the right endpoint as in Trial 111. Then test a different construction that integrates the rotating amplitude at interior stages. For transverse nonlinear acceleration $F_j$ use

$$
A_j(x)=\frac{-\mathrm i}{\omega_j}
\left[Y_j(0)+h\sum_i e^{-\mathrm i\omega_j h c_i}F_j(c_i)
\int_0^x\ell_i(t)\,dt\right],
\qquad Y_j(1)=\mathrm i\omega_j e^{\mathrm i\omega_j h} A_j(1).
$$

Start with constant amplitudes, recompute the axial response and transverse forces each iteration, then refresh the axial endpoint. Compare two integrations of the axial drive.

- **Pair expansion.** Multiply the envelopes and their conjugates for $r=i+j$ or $r=|i-j|$ in $1,\ldots,N$. Each signed frequency $\nu=\pm\omega_i\pm\omega_j$ and power $x^d$ contributes Trial 111's moment with $\alpha_r$ replaced by $\alpha_r-\nu$, multiplied by $e^{\mathrm i\nu hx}$. This integrates the assumed trajectory analytically.
- **Sampled drive.** Evaluate $D_r[H y_x^2/2]$ at $q$ shifted Chebyshev extrema, interpolate this force and preintegrate the cardinal functions against the axial propagator with 48 Gauss points. Evaluate the integrated transverse basis in shifted Legendre polynomials. This avoids storing a separate response for every pair.

For four stages the degree-eight pair products use two complex moment arrays totaling $2(s+1)N\,2(N-1)(2s+1)$ complex entries including padding, or 1,589,760 bytes. The sampled kernel uses $(s+1)qN$ complex entries, or 30,720 bytes at $q=16$. Both counts exclude indices, other operators and workspace. With four updates at 128, 256 and 512 steps per period, sampled trajectories at $q=16$ differed from pair integration by at most 2.40e-11% through ten periods.

At 128 steps per period with four stages and updates the linear endpoint fit gave 0.05638% ten-period state error and 0.0001145% energy drift in 688 ms. Trial 112's cubic gave 0.05942% and 0.0003624% in 169 ms in that group. Eight stages and six updates still gave 0.05670% for the linear fit. Integrating the amplitude at four stages with pair expansion gave 0.003357% and 2.87e-5% in a single 2533 ms run. Six updates gave the same state error.

The following separate comparison holds 128 steps, four updates and $q=16$ fixed. The ten-period group used the split reference and timed the cubic control at 207 ms. The 100-period group used Trial 113's projected 256 / 8 / 10 trajectory and timed projected 128 / 8 / 10 at 2508 ms with 0.0006192% state error.

| Stages | State at peak through 10 / 100 periods (%) | Energy drift through 100 (%) | Phase through 100 (rad) | 10 / 100 periods (ms) |
|---:|---:|---:|---:|---:|
| 8 | 2.54e-4 / 0.002355 | 3.48e-9 | 1.39e-7 | 291 / 2562 |
| 12 | 9.33e-8 / 9.63e-7 | 2.72e-9 | 1.42e-9 | 304 / 2524 |
| 16 | 2.48e-8 / 1.42e-7 | 2.72e-9 | 1.42e-9 | 323 / 2298 |

At 16 stages, six updates and $q=32$, the 100-period difference was 5.45e-8% with 1.30e-10% drift in one 4047 ms run. That difference is comparable to the refinement change in Trial 113. Over ten periods the two 16-stage settings differed by only 3.69e-9%, below Trial 112's split versus DOP853 discrepancy. These comparisons limit how finely the errors can be ranked. The cheaper sampled drive retained the improvement from resolving the envelope on this release.

#### 115. What happens when the forcing and axial frequencies coincide?

Freeze the transverse motion to its free rotation within the step. For each retained spatial pair $i\le j$ from Trial 114, multiply the four signed products of $-\mathrm iY_i/(2\omega_i)$ and $-\mathrm iY_j/(2\omega_j)$ or their conjugates by $-H k_r k_i k_j(2-\delta_{ij})/(4\mu)$. For a unit complex drive at signed frequency $\nu$, the contribution at elapsed time $t$ is

$$
G(t)=\int_0^t e^{\mathrm i\alpha_r(t-u)}e^{\mathrm i\nu u}\,du
=t e^{\mathrm i(\alpha_r+\nu)t/2}\operatorname{sinc}((\nu-\alpha_r)t/2),
\quad \operatorname{sinc}(x)=\sin(x)/x,\quad\operatorname{sinc}(0)=1.
$$

At equality the response grows linearly in magnitude. The finite-time integral stays defined even where Trial 109's steady particular solution is singular. For $\alpha_1$, compare with a 60-decimal-digit exponential difference evaluated using expm1 at $t/T_0=1/128,1,10$. Across relative offsets $0,\pm10^{-14},\pm10^{-8},\pm0.1$, peak absolute error divided by $t$ was below 8.25e-14. Direct subtraction of exponentials reached 0.01621 at offset $-10^{-14}$ and gave an undefined quotient at zero. For random initial data (seed 123, unit normal velocities and frequency-scaled displacements), the frozen axial solution differed from DOP853 by less than 8.75e-13 in peak norm divided by peak reference norm over 33 samples through $T_0/32$, both before and after tuning.

Carry $e^{\mathrm i\alpha_r t}Z_r(0)$ separately. For feedback add a cubic Hermite correction to the free transverse path with zero initial displacement and velocity and the current endpoint increments. If the free slope is $p_0$ and its correction is $\delta p$, interpolate only $D_r[H(p_0+\delta p/2)\delta p]$ at Trial 111's seven extrema. Use four Gauss stages and four updates. The frozen kernel stores 420 spatial triples times four signs and five evaluation times, or 134,400 bytes in complex double precision.

| Steps per period | Ten-period state, corrected / cubic (%) | Energy drift, corrected / cubic (%) | Corrected / cubic (ms) |
|---:|---:|---:|---:|
| 128 | 0.08202 / 0.05942 | 0.0001522 / 0.0003624 | 150 / 117 |
| 256 | 0.005870 / 0.004592 | 9.64e-6 / 2.36e-5 | 328 / 260 |
| 512 | 0.0004837 / 0.0004168 | 5.84e-7 / 1.46e-6 | 606 / 451 |

The correction reduced drift but cost more and increased state error. One update at 128 steps gave 1.551% error and 0.5115% drift.

For an exact linear resonance set $H=\mu[(\omega_7+\omega_8)/k_1]^2=18029.959$ N, retaining the original initial displacements and velocities. Compare one period with DOP853 (relative tolerance 2e-12, absolute 2e-18). Corrected errors at 128, 256, 512 and 1024 steps were 0.01227%, 0.002155%, 5.17e-5% and 3.28e-6%. At 512 steps, varying $\alpha_1$ by $\pm10^{-8}$ relative to the sum changed neither the corrected nor the cubic error at three significant figures. At equality the two errors were 5.17e-5% and 4.47e-5%, with drift 9.12e-7% and 6.42e-6% in 102 and 77 ms in the offset sweep. Zeroing the initial axial displacement alone gave 138.4% error and 11.39% peak energy discrepancy relative to the correct start at all three offsets. Regularizing the integral preserves the need for the initial axial state.

#### 116. Can projected waves reproduce the A05 saddle transient?

Take the existing A05 reference soundbox at 48 cells and 1800 Hz cutoff. Use its 42 elastic modes (166.34–1753.80 Hz), zero-frequency vent velocity and one uniform cavity pressure coordinate $p$. Start from rest and drive the vertical saddle trace $a$ with $f(t)=\sin^2(\pi t/\tau)$ N through $\tau=1$ ms, then zero through 16 ms. With dry modal state $z=v+\mathrm i\Omega q$, damping $d$ twice the modal decay rate, and each row $g_j$ equal to port area times pressure mode value times velocity trace, let $c=g_\mathrm{wall}+g_\mathrm{vent}$.

$$
\dot z=\mathrm i\Omega z+af-dv-c^\top p,\qquad
\dot p=cv,\qquad
E=(\|z\|^2+p^2)/2 .
$$

Use Trial 113's projected free wave and endpoint formula. For velocity stages replace the sine kernel by cosine, including the zero-frequency limit for pressure. With $K_m$ now including $h$, eliminate each dry mode using $R_m=(I+d_mK_m)^{-1}K_m$. If $V_m^0$ is the damped stage velocity with external forcing alone, solve for the pressure stages $P$ and recover the coupled velocities.

$$
\left(I+K_p\sum_m c_m^2R_m\right)P
=p(0)\mathbf 1+K_p\sum_m c_m V_m^0,\qquad
V_m=V_m^0-c_mR_mP .
$$

Here $p(0)$ denotes the step's initial pressure coordinate. Increasing the projection quadrature from 24 to 48 points changed the dimensionless moments by at most 6.80e-15 at four stages and 3 kHz. Integrate external work $W$, loss $Q$ and signed port work $W_j$ with the same stage weights using powers $fa^\top v$, $\sum_m d_mv_m^2$ and $p g_j v$. Check $E-W+Q$ and $p^2/2-\sum_j W_j$ against final reference work.

Use DOP853 split at pulse end, with relative tolerance 2e-13 and absolute tolerance 2e-20. Sample at 48 kHz and compare only matching endpoints. The reference peaked at 0.03430 m/s and 16.79 Pa. Final work, loss, wall and vent work were 12.598, 8.846, 1.761 and −1.741 microjoules. Relaxing both tolerances by 100 changed the state by 7.84e-12 in relative norm. Entries below are relative Euclidean errors over time and components, **as fractions**. Ports combine both cumulative work traces.

| Stages | Rate (kHz) | State | Saddle velocity | Pressure | Ports |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0.169 | 0.2213 | 0.1972 | 0.07912 |
| 2 | 12 | 2.51e-5 | 2.81e-5 | 1.31e-5 | 5.67e-6 |
| 3 | 6 | 7.17e-6 | 1.04e-5 | 5.79e-7 | 3.76e-7 |
| 3 | 12 | 1.12e-7 | 1.59e-7 | 8.87e-9 | 5.67e-9 |
| 3 | 24 | 1.75e-9 | 2.49e-9 | 1.38e-10 | 8.79e-11 |
| 3 | 48 | 2.74e-11 | 3.89e-11 | 2.16e-12 | 1.39e-12 |
| 4 | 12 | 2.73e-10 | 3.81e-10 | 6.35e-12 | 2.72e-12 |

Across one to four stages and rates doubling from 3 to 48 kHz, peak total and cavity balance residuals were below 1.85e-14 and 9e-16 respectively. Yet at one stage and 3 kHz peak external work error was 7.08% of final reference work. At three stages and 12 kHz it was 5.33e-8 as a fraction. At that setting precomputed gains occupied 11,680 bytes excluding histories and workspace. Two batches of eleven Python runs gave median preparation / loop times of 0.598 / 4.02 and 0.587 / 4.76 ms for the 16 ms transient. The loop stored stages and endpoints. Drive generation, soundbox construction and subsequent work accounting were outside these timings.

Move pulse end to 1.077 ms. At three stages, splitting only the crossing step at the actual end and recomputing both substep operators restored the rapid decrease in state error.

| Rate (kHz) | Unsplit | Split |
|---:|---:|---:|
| 6 | 1.05e-4 | 4.32e-6 |
| 12 | 1.70e-6 | 6.45e-8 |
| 24 | 1.07e-6 | 1.02e-9 |
| 48 | 1.44e-7 | 1.59e-11 |

This test uses production soundbox data in an isolated linear calculation. It checks the integration of that reduced model with a known force transition. It leaves string contact, exterior radiation, measured instrument accuracy and real-time performance untested.

#### 117. Does a hybrid wave step need two different kernels?

Use Trial 112's prepared pair, state and phase measures and 128 intervals per period. Start with free transverse stages. At each update compute the axial force from the current transverse slope, solve the axial stages with Trial 113's projected Green kernel, then use **those new stages** in the transverse force. Advance the transverse stages with interaction-picture Gauss. Refresh the axial force once more before applying the two endpoint formulas. As a control use projection in both directions with the same update order.

The kernels satisfy Trial 113's skew identity separately. For 8, 12, 14 and 16 stages the maximum residual was below 2.01e-16. The finite iteration has its own defect. At release differentiate the 14-stage hybrid map in real and imaginary directions of $z/\sqrt{\Omega}$ with centered differences at $\epsilon$ and $2\epsilon$, extrapolated with weights $4/3,-1/3$. For $\epsilon=10^{-4}$ and two halvings, the largest absolute entry of $J^\top\mathcal J J-\mathcal J$ for map derivative $J$ and canonical form $\mathcal J$ was about 0.00173, 1.82e-7, 6.78e-10 and at most 1.70e-12 after one, three, four and five updates respectively. The coefficient test concerns the implicit equations. It cannot certify the truncated map.

Compare 100 periods against simultaneous projection at 512 steps per period, eight stages and ten updates. Times are Python medians of three including setup and output conversion.

| Kernels and update order | Stages / updates | Peak state (%) | Energy drift (%) | ms |
|---|---:|---:|---:|---:|
| Both projected, simultaneous | 12 / 10 | 1.0764e-7 | 1.00e-11 | 2604 |
| Both projected, axial first | 12 / 4 | 1.6350e-7 | 2.59e-9 | 1252 |
| Both projected, axial first | 12 / 5 | 1.0768e-7 | 1.10e-12 | 1420 |
| Hybrid, axial first | 14 / 5 | 2.0109e-8 | 1.15e-12 | 1511 |

Against DOP853 over ten periods the hybrid with five updates gave 1.61e-7% at 12 stages and 1.87e-9% at 14. Over 100 periods changing the projected reference from 256 to 512 steps changed the state by 5.38e-8%. The control recovered most of the time saving with one kernel family. The smallest differences depend on reference resolution.

#### 118. What does a local refinement test control?

Keep each output interval at $T_0/128$. For levels $i=1,\ldots,8$ take $2^{\lfloor(i-1)/2\rfloor}$ equal substeps with six stages for odd levels and eight for even levels. Use simultaneous projection with two more updates than stages. From the same input $z$ compare adjacent level maps $M_i$ using

$$
\delta_i=\|M_{i+1}(z)-M_i(z)\|_2/S,\qquad
\lambda=\|M_6(z)-z^+\|_2/S .
$$

Use Trial 112's amplitude scale $S$ for the pair and the initial complex state norm for Trial 109's 12-order pluck. Start at level one. Accept the finer result when $\delta_i\le\tau/2$, otherwise reuse it as the next coarse candidate. Stop with failure if the last pair fails. A test at $\tau=10^{-18}$ rejected all seven pairs with final gap 2.58e-16. Resume at the accepted pair next interval, dropping one level after eight consecutive gaps below $0.05\tau$ and resetting the streak. Audit $\lambda$ separately at each accepted input. It estimates local error against a finer numerical solution.

Use the extrapolated split reference for ten pair periods and every fourth reference sample for eight pluck periods. Python times are medians of three including construction of the operators used, excluding the audit.

| Release | $\tau$ (fraction) | Accepted counts by level | Rejected pairs | Peak $\lambda/\tau$ | Peak state (%) | ms |
|---|---:|---|---:|---:|---:|---:|
| Pair | 1e-7 | 1280 at 2 | 0 | 0.0307 | 6.260e-5 | 409 |
| Pair | 4e-8 | 124 at 2, 1156 at 3 | 135 | 0.0408 | 7.950e-6 | 566 |
| Pair | 1e-9 | 75 at 3, 1205 at 4 | 94 | 0.0363 | 6.853e-8 | 905 |
| Pluck | 8e-11 | 764 at 2, 260 at 3 | 33 | 0.00303 | 5.370e-9 | 273 |

At $\tau=10^{-7}$ the pair accumulated 6.26 times the tolerance in state error despite peak energy drift of only 6.24e-12%. Fixed level two gave the identical trajectory in 203 ms. At $4\times10^{-8}$ fixed level three gave 2.22e-6% in 317 ms. On the tight pluck test $\lambda/\delta_i$ reached 1.26. The gap gave useful local guidance without bounding either local or accumulated error.

#### 119. Can the nonlinear string exchange work with the A05 soundbox?

Join Trial 116's dry modes, vent and pressure to a string with the A05 material constants, length 0.337009 m and tension 34.3007 N for 440 Hz. Use 12 mass-normalized sine modes per direction and 25 midpoint samples for strain. Manufacture a release from rest with transverse sine amplitudes 2 mm and 0.25 mm in orders one and three, all other displacements and pressure zero. Integrate 8 ms. This initial condition bypasses contact.

Let $q$ collect string modes, $y$ the dry coordinates and $s=Ay$ the axial and vertical saddle displacements from the first port in the zero-angle node frame. Add the linear lift $xs/L$ to the string. With $m=\mu L$, the lift contributes both a cross term and its own kinetic energy. Use one copy of the column below in each diagonal block of $U$.

$$
U_j=\sqrt{2m}\frac{(-1)^{j+1}}{j\pi},\qquad
K_s=\tfrac12\|\dot q\|^2+\dot q^\top U\dot s+\tfrac m6\|\dot s\|^2,\qquad
D=\tfrac m3 I-U^\top U .
$$

For lifted slopes $a,b$ use axial strain $a+b^2/2$, tension energy $TL\langle b^2\rangle/2$ and the usual bending energy. Let $r,e$ be the negative gradients of string potential with respect to $q,s$ independently, and $f=-\Omega^2 y-d\dot y-c^\top p$ the dry acceleration before saddle loading. Eliminate acceleration from the saddle reaction $F$ at every stage.

$$
(I+DAA^\top)F=e-U^\top r-DAf,\qquad
\ddot y=f+A^\top F,\quad
\ddot q=r-UA\ddot y,\quad \dot p=c\dot y .
$$

Use projected complex waves for displacement and velocity with 32-point nested Gauss integration, subtracting the free oscillator acceleration from each full acceleration to obtain its forcing. At the last force evaluation integrate saddle power $F^\top A\dot y$, loss and both port powers as in Trial 116. Denote cumulative values by $W,Q,W_w,W_v$. Check the three balances $E_s+W=E_0$, $E_b+Q+W_w+W_v=W$ and $p^2/2=W_w+W_v$.

Independently integrate the full mass matrix with off-diagonal block $UA$ and dry block $I+(m/3)A^\top A$ using DOP853 at relative and absolute tolerances 2e-13 and 2e-21. Relaxing both by 100 changed the sampled state by 1.06e-13 in relative norm. Initial energy was 1.14946 mJ. Final saddle work, loss, wall work and vent work were 48.7345, 14.9467, 0.68362 and -0.67553 microjoules. Peak vertical speed and pressure were 0.03036 m/s and 19.91 Pa.

Compare matching endpoints of the 48 kHz reference with eight updates. Errors are relative Euclidean **fractions** over components and time. Balance is peak absolute total energy plus loss discrepancy divided by $E_0$. Python loop medians of three include work sampling and exclude preparation.

| Rate (kHz) / stages | State | Saddle velocity | Pressure | Balance | ms |
|---|---:|---:|---:|---:|---:|
| 6 / 4 | 2.28e-4 | 2.90e-5 | 3.29e-7 | 7.95e-6 | 17.7 |
| 6 / 8 | 5.58e-6 | 4.90e-7 | 1.25e-8 | 8.73e-9 | 21.0 |
| 12 / 8 | 3.00e-9 | 1.58e-10 | 4.68e-11 | 7.00e-13 | 42.8 |
| 24 / 8 | 2.90e-13 | 5.33e-14 | 1.81e-13 | 9.33e-15 | 81.8 |

At 24 kHz and eight stages the three balance residuals divided by $E_0$ peaked at 9.43e-15, 1.24e-16 and 6.89e-17. Two updates left 0.00837 relative pressure error. Driving the saddle from a fixed-end string while suppressing return motion gave 0.0435 total imbalance. Keeping pressure evolution but removing pressure reaction gave 1.006 relative pressure error and 0.000917 total imbalance. These controls isolate numerical convergence and reciprocal work in a reduced model. Exterior radiation and measured instrument response remain untested.

#### 120. How fast are the isolated string steps at comparable state error?

Return to Trial 112's ten-period pair and extrapolated reference. Time double-precision C++ loops with the same 128 outputs per period, storing displacement and velocity. Use one step per output for Trial 114's sampled envelope with 16 extrema and Trial 113's simultaneous projection. For each select a fourth-order split substep count $b$ giving similar peak state error. Compare a split implementation sharing the new kernels' spatial products (49 samples padded to 52) and the earlier compiled split. Exclude coefficient preparation, warm each method once and report the median of seven runs per method in shuffled rounds (seed 120) for the shared implementation and separate consecutive runs for the earlier split.

| Method, stages / updates | $b$ | Peak state, method / shared split (%) | Energy drift, method / shared split (%) | Loop ms, method / shared split / earlier split |
|---|---:|---:|---:|---:|
| Envelope 4 / 4 | 85 | 0.003357 / 0.003320 | 2.87e-5 / 8.55e-6 | 106.8 / 533.1 / 380.4 |
| Envelope 8 / 4 | 161 | 0.0002540 / 0.0002580 | 9.63e-10 / 6.64e-7 | 137.5 / 999.3 / 712.4 |
| Projected 8 / 6 | 200 | 0.0001089 / 0.0001083 | 9.55e-6 / 2.79e-7 | 96.7 / 1218.8 / 777.2 |
| Projected 8 / 10 | 230 | 6.260e-5 / 6.194e-5 | 5.42e-12 / 1.62e-7 | 176.3 / 1436.1 / 905.5 |

The earlier split was faster in all four groups. Relative to it the measured speedups ranged from 3.56 to 8.03. Matching state alone allows very different drift. For projected 8 / 10 the peak phase error was 3.66e-9 rad versus 5.60e-7 rad with the shared split. Packed coefficients occupied 57,984 bytes versus 23,440, with median preparation over nine builds of 1.73 versus 0.043 ms. All four wave kernels agreed with their Python counterparts within 8.73e-11% in state. These loops omit Trial 119's soundbox and work measurements.

#### 121. Can refinement checks be skipped safely?

Probe Trial 118's adjacent levels on the first interval and every 16 intervals thereafter. Accept at gap $\delta_i\le m\tau$, hold that finer level between probes and start the next probe at the same coarse level. Drop the starting level by one, down to one, if the gap is below $0.1m\tau$. After timing, repeat the comparison against the preceding level and level six at every actual input. Count a missed trigger when an unprobed interval exceeds the original half-tolerance gap, even for $m=0.25$.

| Pair tolerance | Margin $m$ | Missed triggers | Peak $\lambda/\tau$ | Peak state (%) | Python ms |
|---|---:|---:|---:|---:|---:|
| 4e-8 | 0.50 | 260 | 0.0648 | 2.598e-5 | 223 |
| 4e-8 | 0.25 | 37 | 0.0581 | 5.389e-6 | 259 |
| 1e-9 | 0.50 | 260 | 0.1074 | 8.996e-7 | 309 |
| 1e-9 | 0.25 | 68 | 0.1074 | 2.563e-7 | 326 |

In this group checking every interval at $\tau=10^{-9}$ took 568 ms for 6.85e-8% state error. Fixed level four took 309 ms for 2.62e-8%. At half margin the sparse run's peak gap reached $2.63\tau$ despite only 1.15e-12% drift. The pluck at $8\times10^{-11}$ missed 64 triggers at half margin with peak $\lambda/\tau=0.00321$. Across 17 logarithmically spaced pair tolerances from 1e-7 to 1e-11 at half margin, peak $\lambda/\tau$ reached 0.340 for stride 16 and 0.175 for stride 128. Neither sweep exceeded one. The sampled checks still missed decisions and the accumulated error depended on where probes fell.

#### 122. How much of the native speedup comes from updating axial motion first?

Run Trial 117's fully projected control in C++ for 100 pair periods against the same 512 / 8 / 10 reference. Keep 128 steps per period and 12 stages. Compare the simultaneous implementation with a layout separating axial and transverse stage operators. In that layout first delay the axial force by one update in the transverse evaluation and omit the final refresh, reproducing simultaneous iteration. Then use the current force and restore the final refresh. Each variant used 94,848 coefficient bytes. In five shuffled rounds after warmup the median times were as follows.

| Layout and order | Updates | Loop ms |
|---|---:|---:|
| Combined, simultaneous | 10 | 2391.4 |
| Separate, delayed | 10 | 1800.8 |
| Separate, axial first | 5 | 1020.8 |

The delayed and combined runs had zero measured state difference. The layout change alone gave a factor of 1.33. Using five axial-first updates with the refresh gave a further factor of 1.76 against the delayed control.

In a separate seven-round sweep the combined ten-update and axial-first five-update runs gave peak state errors of 1.0751e-7% and 1.0756e-7%, energy drifts of 2.29e-12% and 6.42e-12%, and phase errors of 1.74e-10 and 1.77e-10 rad respectively. Four axial-first updates raised state error to 1.639e-7% and drift to 2.57e-9%. At eight stages both ten simultaneous and five axial-first updates gave 0.0006192% state error. The four eight- and twelve-stage comparisons at those update counts agreed with Python within 9.18e-10%. These results concern one prepared string release and the tested loop layouts. They give no end-to-end audio timing guarantee.

#### 123. What does Trial 119 cost in C++?

Repeat the 8 ms release with the same 68 complex coordinates and four cumulative work channels. Time initialization, stepping and output writes after warmup in 31 shuffled rounds (seed 123). Unless specified otherwise, Trials 123–129 use Trial 119's relative Euclidean errors over matching endpoints as **fractions**. State covers string, soundbox and cavity. Balance is the peak absolute total energy discrepancy including losses, normalized by initial energy for releases and final tip work for picks.

| Rate (kHz) | Stages / updates | State | Pressure | Balance | Median loop ms |
|---|---:|---:|---:|---:|---:|
| 6 | 8 / 8 | 5.58e-6 | 1.25e-8 | 8.73e-9 | 0.615 |
| 12 | 8 / 8 | 3.00e-9 | 4.68e-11 | 6.98e-13 | 1.229 |
| 24 | 4 / 8 | 1.17e-7 | 3.15e-11 | 1.54e-10 | 0.982 |
| 24 | 8 / 2 | 5.26e-4 | 8.37e-3 | 1.32e-5 | 0.609 |
| 24 | 8 / 8 | 2.90e-13 | 1.81e-13 | 8.88e-15 | 2.454 |
| 48 | 8 / 8 | 8.84e-15 | 1.14e-14 | 1.97e-14 | 5.206 |

Across all twelve cases the state and combined work histories agreed with Python within 2.74e-15. At 24 kHz and eight stages, model and coefficients occupied 94,992 bytes. Median coefficient preparation over nine builds took another 4.20 ms. This loop includes neither contact nor exterior radiation.

#### 124. Can a prescribed pick drive the lifted string?

Start Trial 119's model at zero without exterior radiation. Linearly interpolate zero-based tip samples 1128 through 1136 from the seed42 fixture at 240 Hz, giving 33.33 ms. Evaluate the lifted axial and vertical displacement at $9L/13$ with zero lateral displacement. Compute contact in three dimensions and return the two active force components through the transpose of that displacement map, including the saddle lift. The tip trajectory stays prescribed.

Use a 1.33 mm contact radius. For positive penetration $\delta$, elastic force is $360\delta^2/(2h)$ up to $h=40$ micrometres and $360(\delta-h/2)$ thereafter in SI units. Multiply by $\max(0,1+c v_n)$ with closing speed $v_n$ and $c=1$ s/m. Oppose tangential relative velocity $v_t$ with 0.14 times this normal load times $v_t/\sqrt{0.05^2+\|v_t\|^2}$ in SI units. Include the integral of the elastic law as stored energy and track damping and slip separately.

Restart Trial 119's full-mass DOP853 reference at each tip velocity change. Contact began at 2.981325 ms and ended at 22.935919 ms. Relaxing both tolerances by 100 changed state by 5.89e-13. Peak sampled penetration and pressure were 0.381 mm and 0.399 Pa. Of 26.32047 microjoules supplied by the tip, damping and slip consumed 1.94229 and 24.34411 respectively. Only 0.01207 microjoules crossed the saddle.

| Rate (kHz) / updates at eight stages | State | Pressure | Balance | Exit time error (microseconds) | Median Python ms, three runs |
|---|---:|---:|---:|---:|---:|
| 6 / 8 | 5.76e-4 | 4.19e-3 | 1.48e-4 | -1.347 | 141 |
| 24 / 2 | 2.87e-2 | 5.68e-2 | 0.142 | +0.0286 | 157 |
| 24 / 8 | 1.35e-8 | 9.29e-8 | 2.98e-9 | -0.0906 | 572 |
| 48 / 8 | 1.19e-9 | 1.96e-9 | 1.01e-10 | -0.00634 | 1133 |

Linear interpolation of endpoint gaps alone gave a -0.00634 microsecond exit error on the 48 kHz reference itself. A close exit time also survived the large energy error with two updates.

#### 125. How does the exterior load feed back into a free release?

Return to Trial 119's manufactured release without contact. Use a Delaunay triangulation of the planar A05 outline, interior points and a 26 mm radius vent centred at $(0,-0.072)$ m. Assign triangles by centroid to two uniform ports. Outline / rim counts of 64 / 12 and 128 / 24 with interior pitches 24 and 16 mm gave 180 and 400 panels. Sample the planar boundary element model (BEM) every 30 Hz from 100 through 1000 Hz. Fit the existing passive oscillator model on alternate samples starting at 100 Hz, reserving 130 through 970 Hz at 60 Hz spacing. The 400-panel solve took 1.69 s and fitting 118 oscillator terms took 55 ms.

Assume dry damping is internal. Replace the lumped vent length $2.2+1.7(26)$ mm by $2.2+0.85(26)$ mm, rescaling its cavity coupling by the square root of the old to new length ratio. The exterior supplies the other end correction. Its vent reactance at 130 Hz corresponds to 21.98 mm at 1.204 kg/m³. Convert outward volume flows to mean velocities $u=P\dot y$ using mesh areas. Return $-P^\top F_e$ to the dry coordinates. Add exterior work $\int u^\top F_e\,dt$ to the soundbox outflow and check it against exterior storage plus cumulative radiation loss.

At each update eliminate the linear Gauss stages. Write $F_e=F_0+Zu$ for the stacked stage forces and $u=u_0-TF_e$ for the velocity response including saddle inertia. Precompute the solve with $I+ZT$, of dimension twice the stage count. Reconstruct the exterior stages for energy accounting. Compare with a full-mass DOP853 integration including all oscillator states at Trial 119's tolerances. Use common 24 kHz endpoints and median Python loop times from three runs after warmup.

| Rate (kHz), eight stages / ten updates | State | Wall force | Vent force | Balance | ms |
|---|---:|---:|---:|---:|---:|
| 24 | 2.97e-9 | 1.45e-4 | 2.33e-4 | 1.13e-14 | 177 |
| 48 | 1.20e-9 | 1.23e-5 | 2.51e-5 | 1.81e-14 | 329 |
| 96 | 9.30e-12 | 1.07e-7 | 1.34e-6 | 4.81e-14 | 655 |

At 24 kHz direct iteration took 550 ms with 48 updates for the same rounded force errors. Ten direct updates left 0.389 vent force error. The fine reference delivered 2.74259 microjoules to the exterior, split into 2.61309 lost and 0.12950 stored. Removing feedback while still charging the exterior raised peak pressure from 15.55 to 20.51 Pa and left 0.00679 imbalance. Changing to 180 panels shifted pressure by 0.0151 in relative norm. Integration accuracy alone cannot establish physical accuracy.

#### 126. Can inexpensive indicators detect bad individual steps?

Restart each eight-stage interval from the reference in Trials 123 and 124. Measure endpoint state and pressure errors against their respective peak reference norms. Monitor the norm of the degree-seven Legendre contribution to the forcing increment, the norm of the change in that increment between the last two updates using all degrees, and the corresponding absolute pressure change. Scale by the same peaks and flag when the maximum exceeds tolerance. A second test multiplies the maximum by ten and also flags endpoint crossings of zero penetration or the 40 micrometre transition.

| Case, eight updates | Tolerance | Intervals | Actual state failures | Flags / missed state failures | Second test flags / misses |
|---|---:|---:|---:|---:|---:|
| Release 12 kHz | 1e-9 | 96 | 11 | 93 / 1 | 96 / 0 |
| Pick 6 kHz | 1e-7 | 200 | 113 | 110 / 3 | 146 / 0 |
| Pick 24 kHz | 1e-9 | 800 | 143 | 253 / 3 | 327 / 0 |
| Pick 48 kHz | 1e-9 | 1600 | 1 | 0 / 1 | 267 / 0 |

The second test missed no state or pressure failures in the sampled sweep from 6 to 48 kHz at tolerances $10^{-5},10^{-7},10^{-9},10^{-11}$, including two-update controls at 24 kHz. At 12 kHz on the pick it flagged 111 of 400 intervals at 1e-5 despite zero failures. Computing the three indicators increased median Python time from 572 to 587 ms at 24 kHz with eight updates. The offline audit excludes retries and accumulated error.

#### 127. What does the prescribed pick cost in C++?

Use Trial 124's full trajectory without radiation, including tip interpolation and seven cumulative work channels. Repeat Trial 123's native timing procedure with seed 127, four rates, four or eight stages and 2, 4, 6, 8 or 12 updates.

| Rate (kHz) | Stages / updates | State | Pressure | Balance | Median loop ms |
|---|---:|---:|---:|---:|---:|
| 24 | 4 / 8 | 4.28e-6 | 1.21e-7 | 5.47e-9 | 4.64 |
| 24 | 8 / 8 | 1.35e-8 | 9.29e-8 | 2.98e-9 | 11.06 |
| 48 | 4 / 8 | 3.37e-8 | 8.96e-9 | 5.66e-10 | 8.97 |
| 48 | 8 / 8 | 1.19e-9 | 1.96e-9 | 1.01e-10 | 22.15 |
| 48 | 8 / 12 | 1.19e-9 | 1.95e-9 | 1.01e-10 | 33.31 |

All ten 48 kHz cases agreed with Python within 3.09e-15 in state and combined work. With eight stages, setup took 4.46 ms and the output buffer occupied 1,831,544 bytes. Twelve updates reached 34.31 ms in the slowest round, exceeding the simulated duration before setup. These timings cover one prescribed interaction.

#### 128. Can a passive fit preserve power when wall and vent flows cancel?

On Trial 125's 400-panel holdout, the 118-term fit had maximum relative Frobenius errors of 0.000816 in force impedance and 0.00170 in its real part. Yet equal and opposite volume flows gave relative power error **14.13**. The dominant radiation direction masks errors in the weak direction.

Scale velocities by $S=\operatorname{diag}(100A_w,100A_v)$ with areas in square metres and forces by $S^{-1}$ to preserve work. Write $Z=S^{-1}Z_{\rm force}S^{-1}$ and $R=\Re Z$. At each frequency the largest absolute eigenvalue of $R^{-1/2}\Re(\widehat Z-Z)R^{-1/2}$ gives the worst relative power error over nonzero port directions for positive definite $R$. Fit this entire whitened residual matrix jointly with $\Im(\widehat Z-Z)/\|Z\|_F$ by nonlinear least squares on the original training grid.

Fit an admittance and invert it. With $s=i f/(1000\,{\rm Hz})$, real lower triangular $M,H$, $g=\alpha MM^\top(1,1)^\top$ and $\tau>0$, use

$$
\widehat Z=\left[
\frac{MM^\top}{s}+gg^\top+\frac{sHH^\top}{1+s\tau}
+\sum_j\frac{s v_jv_j^\top}{s^2+d_j^2s+w_j^2}
\right]^{-1}.
$$

The rank-one conductance ties leading low-frequency loss to net flow. Initialize $MM^\top=-0.1\Im[Z(100\,{\rm Hz})^{-1}]$, matching the first diagonal conductance to the real admittance there. Start $H$ with lower entries $(0.35,-0.1,0.2)$, $\sqrt\tau=0.4$, $v_j=(0.5,-0.2)^\top$, $w_j=0.8+0.4j$ from $j=0$ and $d_j=1$. Use a squared relaxation parameter and cap the solve at 800 evaluations with gradient, cost and step tolerances of 1e-11, 1e-11 and 1e-10.

| Added oscillators | Fit ms | Max scaled impedance error | Worst power error | Opposing flow power error |
|---|---:|---:|---:|---:|
| 0 | 6 | 0.00611 | 0.0107 | 0.00264 |
| 1 | 40 | 0.00260 | 0.00226 | 0.000303 |
| 2 | 98 | 0.000168 | 0.0000872 | 0.0000863 |
| 3 | 1007 | 0.00164 | 0.000698 | 0.000301 |

Three oscillators hit the evaluation limit. With two, resampling from 107 through 992 Hz every 15 Hz gave worst power error 9.86e-5. At 25, 50 and 75 Hz the maximum was 8.69e-5. From 1100 through 1600 Hz every 100 Hz it rose to 0.0266. Against 868 panels (256 outline points, 48 rim points, 11 mm pitch) the original holdout gave 0.0282 scaled impedance error and 0.00300 worst power error. The meshes alone differed by 0.0281 and 0.00300 respectively.

Realize the two integrators, two relaxation states and two oscillator pairs in energy coordinates. Eliminate the admittance input using the inverse of $gg^\top+HH^\top/\tau$, restore physical port scaling and convert rates by $2\pi\,1000$ per second. For $\dot x=Ax+Bu$, $F_e=Cx+Du$, require

$$
u^\top F_e=\frac{d}{dt}\frac{x^\top x}{2}+\|Lx+Ju\|^2 .
$$

On the 400-panel fit, maximum absolute entries of $A+A^\top+2L^\top L$, $B-C^\top+2L^\top J$ and $D-J^\top J$ were 7.28e-12, 1.66e-13 and 3.56e-15. The largest pole real part was -4804 per second. Reconstructed force impedance agreed with the inverse formula within 1.07e-14 in maximum absolute entry across the sampled grid.

#### 129. Does the eight-state load close the time-domain energy balance?

Repeat Trial 125's 8 ms free release with Trial 128's eight states initially zero. Include $D$ in the condensed stage impedance and in the endpoint force. The direct term alone had 1.198 times the full force norm in the fine reference. Accumulate the squared loss output at Gauss stages and track endpoint storage independently. The full-mass DOP853 reference took 2.05 s. Relaxing tolerances by 100 changed state by 1.10e-13. Peak cavity pressure was 15.58 Pa and peak wall and vent forces were 0.1204 and 0.01732 N.

| Rate (kHz) / stages, ten updates | State | Wall force | Vent force | Radiation loss | Balance | Python loop ms |
|---|---:|---:|---:|---:|---:|---:|
| 24 / 3 | 2.66e-6 | 3.71e-8 | 5.09e-8 | 1.15e-9 | 1.01e-8 | 109 |
| 24 / 4 | 1.17e-7 | 1.54e-9 | 4.90e-10 | 2.64e-11 | 1.54e-10 | 111 |
| 24 / 6 | 1.28e-10 | 1.29e-12 | 2.21e-13 | 9.80e-15 | 1.03e-13 | 126 |
| 24 / 8 | 2.90e-13 | 3.69e-15 | 4.58e-15 | 3.62e-15 | 9.43e-15 | 137 |
| 48 / 8 | 9.80e-15 | 1.19e-14 | 1.31e-14 | 1.82e-14 | 1.91e-14 | 268 |
| 96 / 8 | 1.94e-14 | 1.29e-14 | 1.32e-14 | 1.68e-14 | 4.64e-14 | 542 |

Compare on common 24 kHz endpoints. Lower stage counts used single timings. Eight-stage timings are medians of three after warmup, excluding 4.52–5.09 ms preparation. At 24 kHz and eight stages the exterior balance residual peaked at 2.58e-18 of initial energy. Disabling feedback raised pressure error to 1.261 and total imbalance to 0.00671. Refitting on 180 panels changed pressure by 0.0154 and vent force by 0.0247.

| Fine reference | Exterior work (microjoules) | Radiation loss (microjoules) | Stored (microjoules) |
|---|---:|---:|---:|
| Trial 125 | 2.74259 | 2.61309 | 0.12950 |
| Trial 129 | 2.75276 | 2.72160 | 0.03117 |

Relative to Trial 129, the two reference histories differed by 0.00357 in exterior work, 0.0553 in cumulative loss and 0.309 in storage. Each passive realization balances its own energy. Agreement in work leaves room for different transient partitions.

To isolate the transfer functions, apply both impedances to the same 384-sample, 48 kHz port velocity spectrum from Trial 129, weighting interior one-sided bins by $\sqrt2$. With a rectangular window the relative force difference was 0.00335 over 100–1000 Hz and 0.0311 overall. Frequencies above 1 kHz accounted for 98.86% of squared force difference but only 0.0605% of squared velocity. A Hann window changed the in-band and overall differences to 0.00325 and 0.00377, with 26.04% of squared force difference above 1 kHz. This short periodic-spectrum comparison is sensitive to endpoint leakage. It cannot assign the transient discrepancy uniquely to out-of-band response. Neither radiation test includes pick contact, and neither validates the load against a measured instrument.

#### 130. When do monopole, dipole and quadrupole moments predict the far field?

Use the planar baffled BEM of Trial 128 as the numerical comparator. Take $\rho=1.204$ kg/m³, $c=343$ m/s, $\omega=2\pi f$, $k=\omega/c$ and time dependence $e^{i\omega t}$. On each of 400 triangles put three equal area weights halfway from centroid to vertices. Normalize each port's weights to sum to one. Measure positions $x_j$ from the centre of the quadrature bounding box (maximum radius 142.31 mm). For port volume flows $q$, node flows $u_j=(wq)_j$ and unit observation direction $n$, the leading far pressure at range $r$ is $i\rho\omega e^{-ikr}F(n)q/(2\pi r)$, with

$$
F(n)q=\sum_j u_j e^{ikn\cdot x_j}
= Q+ikn^\top D-\tfrac12 k^2 n^\top T n+\cdots,\qquad
(Q,D,T)=\sum_j u_j(1,x_j,x_jx_j^\top).
$$

Net flow gives the monopole. Unit opposite wall and vent flows cancel it and leave a dipole with first moment along $y$ of −64.35 mm per unit flow. The second Cartesian moment contains both an isotropic trace and a traceless quadrupole. Taylor degree two also approximates the radial dependence of the lower orders.

To isolate a four-lobed quadrupole, solve for minimum Euclidean norm wall panel velocities with weighted moments against $(1,x,y,x^2,y^2,xy)$ equal to $(0,0,0,0,0,1)$. Rescale to $\sum_j|u_j|=1$. Only $T_{xy}=T_{yx}=0.003542$ m² survives to working precision. At 25 Hz the direct sum gave opposite real amplitudes of magnitude 0.0003713 on the two in-plane diagonals and magnitudes below 5.7e-7 on the axes. The prediction $-k^2 T_{xy}n_x n_y$ gives hemisphere mean square $k^4 T_{xy}^2/15$. Including the pressure prefactor, power scales as $k^6$ at low frequency. Direct power divided by that prediction fell from 0.99964 at 25 Hz to 0.688 at 800 Hz and 0.227 at 1600 Hz.

Average over the upper hemisphere with the positive half of 20-point Gauss–Legendre in polar cosine and 40 uniform azimuths. The direct Gram matrix $G=\langle F^*F\rangle$ agreed with $2\pi\,10^4 R/(\rho c k^2)$ from Trial 128's scaled BEM to 2.73e-12 in worst relative power. For each Taylor degree report maxima over frequency and port mixtures of relative angular RMS complex amplitude error and relative power error. For amplitude use $\sqrt{\lambda_{\max}(G^{-1/2}\langle\Delta F^*\Delta F\rangle G^{-1/2})}$. For power use Trial 128's metric with the Gram matrix of the approximation.

| Frequency grid (Hz) | Degree | Amplitude | Power | Opposite-flow power error |
|---|---:|---:|---:|---:|
| 25, 50, 75 | 2 | 0.00103 | 0.00197 | 0.00197 |
| 107–992 every 15 | 1 | 0.822 | 1.54 | 0.166 |
| Same | 2 | 0.316 | 0.536 | 0.471 |
| Same | 6 | 0.00410 | 0.00557 | 0.00450 |
| Same | 10 | 1.17e-5 | 1.58e-5 | 1.20e-5 |
| 1100–1600 every 100 | 2 | 1.66 | 4.23 | 1.91 |
| Same | 10 | 0.00272 | 0.00318 | 0.00165 |

Forming the Gram matrix retains nonnegative power. Truncating the pairwise sinc kernel itself at degree two gave minimum eigenvalue −0.0959 at 1100 Hz, versus +0.232 for the degree-two amplitude Gram matrix. For 15 frequencies from 130 through 970 Hz every 60 Hz and 400 directions, direct summation took 128 ms. Degree ten took 16.7 ms to prepare and 0.0323 ms to evaluate (Python medians of 15 after warmup). These timings cover far amplitudes only.

#### 131. What changes at finite range and between nearby ports?

Centre three right isosceles triangular panels of leg 1 mm at $x=(-h,0,h)$ with $h=5$ mm. Drive with volume flows $(0,1,0)$, $(-1/2,0,1/2)$ and $(1,-2,1)$. Along $n=(0.8,0,0.6)$ put $\mu=n_x$, $s=ik$ and $p_0=\rho c s e^{-sr}/(2\pi r)$. Differentiating the outgoing Green function gives the leading compact-source pressures

$$
(p_M,p_D,p_Q)=p_0\left(1,\ h\mu(s+1/r),\
h^2[\mu^2s^2+(3\mu^2-1)(s/r+1/r^2)]\right).
$$

At 100 Hz and 0.2 m, absolute relative complex errors against BEM were 1.16e-7, 4.92e-5 and 0.000343. Dropping inverse-range terms inside the parentheses raised dipole and quadrupole errors to 0.939 and 1.09. Even at 5 m the latter errors were 0.109 and 0.159. At 20 kHz and 5 m the full expressions missed by 0.477 and 0.203 because $kh=1.83$. Large $kr$ addresses receiver distance while small $kh$ controls this source expansion.

For a separate load test take triangles with vertices in centimetres $[(5,0),(7,0),(5,2)]$ and $[(7,0),(8,2),(5,2)]$. Translate the second by $g$ along $x$. Write $d$ for centroid separation, $A_i$ for areas and $b=\rho c/(2\pi)$. Infer $a_i=b A_i^2 k/\Im Z_{{\rm force},ii}$ from BEM at 1 Hz. With $D_i=1+sa_i+(sa_i)^2/3$, compare two reciprocal delay models indexed by $m=0,1$.

$$
\widehat Z_{ii}=\frac{b A_i^2s}{a_iD_i},\qquad
\widehat Z_{12}=\frac{b A_1 A_2s\,e^{-s[d-m(a_1+a_2)]}}{d(D_1D_2)^m}.
$$

For $g=0$, $d=12.02$ mm and the corrected path was 2.83 mm. Across integer Hz from 101 to 999 excluding $100+60j$ Hz, the correction reduced worst power error from 0.295 to 0.00729. Mutual impedance still had 0.0731 maximum relative error. For $g=0.2$ m corrected worst power error was 0.00465. The 885-frequency batch took 0.0734 ms with radii supplied versus 371 ms for BEM including one receiver (warm medians of 51 and three). With 441 subtriangles per port and recalibrated radii at this gap, corrected worst power error grew from 0.00355 at 1 kHz to 0.314 at 20 kHz. Changing from 324 to 441 subtriangles changed worst power by at most 1.17e-6 over the nine test frequencies. Shrinking the original triangles about their centroids by 18 instead gave 0.00495 maximum error over 20–20000 Hz every 20 Hz.

At gaps 0, 5 and 200 mm the uncorrected resistance first became indefinite at 32372, 34869 and 87702 Hz on an integer scan through 100 kHz. The corrected pairs passed this scan. Pairwise tests cannot establish multiport passivity. For six touching effective radii $x_i=ka_i=(0.2,0.2,0.05,1,0.5,0.5)$ put $t_i=2\sum_{j\le i}x_j-x_i$, $d_{ij}'=|t_i-t_j|$ and $\delta_i=\arg D_i-x_i$. The corrected resistance normalized to unit diagonal has off-diagonal entries $\sin(d_{ij}'+\delta_i+\delta_j)/d_{ij}'$. Its minimum eigenvalue was **−3.34e-6**.

#### 132. How much do exact radial factors buy at fixed angular order?

Keep Trial 130's panel rule and rebuild the 400-panel mesh with the vent centre moved from $(0,-72)$ to $(15,-150)$ mm. Use the total area centroid $(0,-132.627)$ mm for both expansions. At 970 Hz the maximum $kr_j$ is 2.715. Use real spherical harmonics orthonormal under spherical **mean** and retain angular degrees $\ell=0,\ldots,L$. These begin with monopole, dipole and quadrupole. Each keeps its full spherical Bessel factor $j_\ell(kr_j)$, including higher powers of $k$ omitted by a Cartesian Taylor cutoff.

For node weights $w_j$ from Trial 130 divided by 100 to match Trial 128, set $a_{jm}=Y_{\ell m}(\hat x_j)w_j$ at each degree. The far row contributed by that degree is $i^\ell\sum_m Y_{\ell m}(n)\sum_j j_\ell(kr_j)a_{jm}$. For impedance sum the following pair kernel against $a_{im}^\top a_{jm}$ over nodes, harmonic indices and retained degrees. Use $r_<,r_>$ for the smaller and larger radii and $y_\ell$ for the spherical Neumann function.

$$
\frac{\rho\omega k}{2\pi}j_\ell(kr_<)
\left[j_\ell(kr_>)-i y_\ell(kr_>)\right].
$$

Sorting by radius permits prefix sums for the two radial factors. The real part sums positive semidefinite contributions from orthogonal angular channels. With 16 polar cosine nodes and 36 azimuths at 970 Hz, the retained and omitted far-field Gram matrices summed to the direct matrix within 2.1e-19 per entry. Consequently the worst relative power deficit equals the **square** of the worst relative angular RMS amplitude error for this projection. A Taylor truncation lacks that orthogonality.

For the reactive remainder, subtract the retained coefficients of $\Im Z/\omega$ through $k^2$ from the full panel estimates to obtain residual mass $M$ and coefficient $C$. Use the static BEM operator for the constant term. For the $k^2$ term integrate $-\rho |x_i-x_j|/(4\pi)$ with the scaled area weights, symmetrizing centroid-to-three-point averages and using 16-point Gauss–Legendre edge integration after radial integration on self panels. For each retained kernel the corresponding coefficients after removing $\rho/(2\pi)$ are

$$
B_\ell=\frac{r_<^\ell}{(2\ell+1)r_>^{\ell+1}},\qquad
\frac{B_\ell}{2}\left(\frac{r_>^2}{2\ell-1}-\frac{r_<^2}{2\ell+3}\right).
$$

Compare adding $i\omega M$ with solving $C V=M V\Lambda$, $V^\top M V=I$ and adding $i\omega M V(I-k^2\Lambda)^{-1}V^\top M$. Neither correction changes the resistance. Report amplitude at 970 Hz and maxima of Trial 128's scaled relative Frobenius impedance and worst power errors over 130–970 Hz every 60 Hz.

| Vent | $L$ | Amplitude | Power | Impedance with mass | With dispersion |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 0.307 | 0.0944 | 0.0560 | 0.0171 |
| Original | 2 | 0.0362 | 0.00131 | 0.0190 | 0.00101 |
| Original | 4 | 0.00235 | 5.50e-6 | 0.00583 | 0.000464 |
| Moved | 1 | 0.794 | 0.630 | 0.0218 | 0.0112 |
| Moved | 2 | 0.0910 | 0.00828 | 0.00415 | 0.000474 |
| Moved | 4 | 0.00518 | 2.68e-5 | 0.00188 | 0.000491 |

Reusing Trial 128's unchanged fitted load after moving the vent gave 0.0391 impedance and 5.86 worst power error. The geometry calculation recomputed both residual coefficients. Origin also matters. At the midpoint of the two port centroids on the original geometry, raw $L=2$ impedance error was 0.283, falling to 0.00634 with mass and 0.000791 with dispersion. Worst power error there was 0.0109. On the moved geometry that origin gave an indefinite residual mass at $L=6$ (minimum eigenvalue −3.40e-6), so the correction stopped.

At the area centroid the first lossless correction poles for $L=2$ were 3726 and 3722 Hz for original and moved vents respectively. Even over 1100–1600 Hz every 100 Hz worst power errors rose to 0.0329 and 0.0613. The poles arise from matching two coefficients. Their locations have no independent resonance validation. The test establishes neither broadband accuracy nor a stable time-stepping implementation.

Across 24 frequencies (the 15 above plus Trial 130's lowest three and highest six), corrected Python evaluation including distance moments took 17–18 ms at $L=2$ and about 36 ms at $L=4$ (warm medians of seven). Static BEM preparation separately took 47–54 ms. Full BEM with one receiver took 1.36–1.38 s in single runs. These comparisons share the panel discretization and leave its spatial error unresolved.

#### 133. Can the source moments select their own degree under cancellation?

Use Trial 130's normalized node weights for the two ports and separately for the signed quadrupole. Bisect the longest coordinate span at its midpoint recursively into one, two, four or eight boxes. In each box retain the exact phase of its bounding-box centre and Taylor-expand only the offset. With local radii $r_j$, degree $p$ and $m=p+1$, the integral remainder for real phase bounds the directional row error for unit-norm inputs by

$$
b=\left\|\sum_j |w_j|\frac{(kr_j)^m}{m!}\right\|_2.
$$

This absolute bound remains meaningful at a directional null. On the positive half of 24 Gauss–Legendre nodes with 48 uniform azimuths, the sampled angular RMS bound is $b/\sqrt{2m+1}$ from averaging the even projected power of each offset. The rule integrates planar directional polynomials through degree 47, sufficient for the tested $p\le22$. For the direct field's Gram matrix bound the quadrature error by expanding the pair phase through degree 47. Both the integral and the positive quadrature contribute a remainder, giving $\epsilon=2\|\sum_j|w_j|\|_2^2(kD)^{48}/48!$ for diameter bound $D=2\max_j\|x_j\|$ about Trial 130's global origin.

Let $\lambda$ be the smallest eigenvalue of the sampled approximate Gram matrix. For $\lambda>0$ put $t=b/\sqrt{(2m+1)\lambda}$. The triangle inequality bounds the exact continuous power divided by sampled approximate power between $\max(1-t,0)^2-\epsilon/\lambda$ and $(1+t)^2+\epsilon/\lambda$. If the lower endpoint $H$ is positive, $1/H-1$ bounds worst relative power error. Otherwise decline certification, as for identical ports with a zero eigenvalue. Select the first degree meeting both targets, or refine if none passes.

Across Trial 130's 69 frequencies the direct angular sum matched scaled BEM power within 2.08e-12 for the two ports. For the signed panel control use the direct angular sum itself as comparator. The table gives independent maxima for directional row error on the grid and relative power error, with targets 0.001 and 0.01 respectively.

| Source | Boxes | Degree | Direction bound | Observed | Power bound | Observed |
|---|---:|---:|---:|---:|---:|---:|
| Wall and vent | 1 | 13 | 0.000986 | 0.000677 | 0.00804 | 0.00197 |
| Wall and vent | 4 | 7 | 0.000994 | 0.000421 | 0.00698 | 0.000863 |
| Wall and vent | 8 | 6 | 0.000935 | 0.000379 | 0.00903 | 0.00133 |
| Quadrupole | 1 | 13 | 0.000903 | 0.000337 | 0.00921 | 0.00337 |
| Quadrupole | 8 | 5 | 0.000982 | 0.000249 | 0.00952 | 0.000959 |

With only the 0.01 power target, one box reached degree 11 and still allowed observed directional error 0.00385 for the two ports. Tightening both targets to 1e-5 and 0.001 required at most degree eight with eight boxes for either source. For the original targets, two-port preparation through degree 22 took 55.3 ms for one box and 15.4 ms for eight. Median selection per frequency rose from 0.147 to 0.235 ms. Direct fields and Gram matrices for all frequencies took 850 ms. Smaller boxes reduced degree while adding phase evaluations. These bounds cover far radiation from the discrete sources. They exclude panel integration error, near pressure, reactive loading and floating-point roundoff.

#### 134. Can one radiation field make every shell pair passive together?

Replace each effective source in Trial 131 by a uniform spherical shell. Use the same distribution for emission and force averaging. Write $S(x)=\sin(x)/x$ with $S(0)=1$. For radii $a_i,a_j$ and centre separation $d$, sort the three lengths as $u\le v\le w$ and set $e=\max(u+v-w,0)$. Averaging the outgoing kernel over both shells gives

$$
K_{ij}=\frac{1}{w}\left[e^{-ikw}S(ku)S(kv)-\frac{e^2}{4uv}S(ke/2)^2\right].
$$

Take the correction as zero for $u=0$. This includes self interaction $e^{-ika}S(ka)/a$ and overlapping shells. Multiply by $ik\rho c A_i A_j/(2\pi)$ for force impedance. The correction is real and contributes only to reactance. After removing the common factor $\rho c k^2/(2\pi)$, resistance is the spherical mean Gram matrix of $A_i S(ka_i)e^{ikn\cdot x_i}$ at shell centres $x_i$. Thus every combination of flows radiates nonnegative power. The retarded wave field with identical source and test distributions supplies the continuous energy balance. This argument does not certify a sampled feedback implementation.

For Trial 131's six touching shells, removing area factors gave minimum eigenvalue 1.094e-7. Normalizing to unit diagonal gave 1.108e-7 and power 1.828e-5 on the old unit eigenvector with negative power. On the 885-frequency two-triangle test with one calibrated shell per port, worst relative power errors were 0.00724 at zero gap and 0.00466 at 200 mm. At 200 mm the batch took 0.0872 ms with radii supplied versus 382 ms for BEM with one receiver (warm medians of 51 and three).

For wider bandwidth split each triangle into $n^2$ equal subtriangles and centre equal shares of its area at their centroids. Choose one radius per port by solving for the mean of $K_{ij}(0)$ over all ordered within-port pairs to equal the reciprocal effective radius from the 1 Hz BEM diagonal. The 441-panel-per-port reference gave effective radii 4.985 and 6.031 mm. Combine identical radius and distance triples before evaluation. The table reports maxima at 100, 500, 1000, 2000, 4000, 8000, 12000, 16000 and 20000 Hz. Power covers all input directions. Mutual error is relative to the complex off-diagonal entry. Times are warm medians of seven preparations and 21 nine-frequency evaluations, excluding reference calibration.

| Gap (mm) | $n$ | Power error | Mutual error | Prepare (ms) | Evaluate (ms) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.456 | 2.45 | 0.183 | 0.032 |
| 0 | 8 | 0.00878 | 0.0871 | 4.23 | 0.746 |
| 0 | 12 | 0.00406 | 0.0397 | 24.8 | 7.48 |
| 200 | 1 | 0.351 | 8.42 | 0.279 | 0.033 |
| 200 | 8 | 0.00496 | 0.0502 | 4.25 | 1.08 |
| 200 | 12 | 0.00232 | 0.0215 | 25.1 | 6.28 |

BEM including 1 Hz and one receiver took 2.84–2.85 s (warm medians of three). Matching self inertia leaves mutual inertia free. At zero gap the 1 Hz mutual reactance ratio fell from 0.99959 for $n=1$ to 0.97540 for $n=2$ before recovering to 0.99786 for $n=12$.

#### 135. Does a finite radial impulse response preserve the first arrival?

For concentric source and test radii $a,r>0$ and one spherical harmonic of degree $\ell$, change the angular integral to path length $s$. With common physical factors suppressed, the received signal and the range-scaled far signal in retarded time are

$$
p_\ell(r,t)=\int_{|r-a|}^{r+a}
P_\ell\left(\frac{r^2+a^2-s^2}{2ra}\right)
\dot q(t-s/c)\frac{ds}{2ar},\qquad
F_\ell(t)=\frac12\int_{-1}^1 P_\ell(u)\dot q(t+au/c)\,du .
$$

Use a causal cardinal cubic B-spline on sample knots 0 through 4 at 48 kHz with $c=343$ m/s. Sum integer translates with eight pairs of standard normal coefficients from NumPy's default generator seeded with 135, one column per radius (53 and 127 mm). Split at spline knots and use $\ell+2$ Gauss points per piece. Integrate products with 20 Gauss points per interval split at all shifted endpoints. For degrees 0, 1, 2, 4, 8 and 14 separately, total work $\int\sum_i q_i p_\ell(r_i,t)\,dt$ including both cross terms agreed with $\int(\sum_i F_{\ell,i})^2dt/c$ within 4.45e-16 relative. This checks continuous work for reconstructed signals.

For Trial 130's nodes and listener $rn$ with $n=(0,0.8,0.6)$, multiply each radial term by $(2\ell+1)P_\ell(n\cdot\hat x_j)w_j$, take $a=|x_j|$ and sum through $L$. Sample the response to one spline with 24 Gauss points per piece. Compare against direct delayed spline derivatives divided by node distance. Drive opposite port flows with an impulse or a 384-sample sine at 6000 Hz tapered by $\sin^2(\pi m/383)$ for sample $m=0,\ldots,383$. Early peak is the largest absolute sample before the shortest node delay divided by the direct peak.

| Range (m) | $L$ | Impulse relative norm error | Impulse early peak | Burst relative norm error | Burst early peak |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 4 | 0.847 | 0.0290 | 0.869 | 3.81e-6 |
| 0.2 | 22 | 0.161 | 0.0314 | 0.000916 | 1.11e-6 |
| 5 | 22 | 0.124 | 0.00480 | 0.000998 | 2.41e-9 |

At 0.2 m the enclosing shell permits arrival at 8.073 samples and the closest node at 17.008. At 5 m these delays were 679.794 and 684.052. Truncation leaves incomplete angular cancellation in the intervening interval. Streaming the degree-four finite impulse response through a two-channel ring for 48000 random inputs agreed with batch convolution within 1.96e-16 relative at both ranges. That agreement tests indexing only.

#### 136. Can one tree of Cartesian moments serve near and far listeners?

Use Trial 133's subdivisions, two ports and separate signed quadrupole. For planar multi-index $\alpha$ through total degree $p$, store $M_\alpha(C)=\sum_{j\in C}w_j(x_j-c_C)^\alpha$ about each box midpoint. Translate children $B$ to their parent without dropping any terms of retained degree,

$$
M_\alpha(C)=\sum_{B\subset C}\sum_{\beta\le\alpha}
\binom{\alpha}{\beta}(c_B-c_C)^{\alpha-\beta}M_\beta(B).
$$

At degree 18 and depths one, three and five, the largest difference from direct root moments after dividing by the root radius to the corresponding power was 5.56e-16 or less. Contract the root with $(ikn)^\alpha/\alpha!$ for far pressure. On Trial 130's 69 frequencies and Trial 133's 576 directions, degree 14 gave maximum absolute two-port row error 2.20e-5 and signed quadrupole error 2.69e-5.

For a receiver $y$ at global range $r$, put $R=|y-c_C|$ and $D(z)=|y-c_C-z|$. Contract local moments with the Taylor coefficients at $z=0$ of $(R/D(z))\exp[ik(R-D(z))]$. Multiply by $(r/R)\exp[ik(r-R)]$ before summing. Compare with direct $(r/D)\exp[ik(r-D)]$ at each actual node distance $D$. At 0.1 m the receiver lies inside the 0.14231 m root sphere. The maximum two-port row error over 25, 130, 970 and 1600 Hz grew from 1.06 at degree six to 3.89 at degree 14.

Accept a box when its maximum node radius is at most $0.55R$, otherwise visit its children or sum rejected depth-five leaves directly. At degree 14 the following maxima use the same frequencies and directions. Times are warm medians of 15 Python evaluations at 1600 Hz with traversal, moments and direct distances prepared.

| Range (m) | Boxes per ray | Direct nodes per ray | Two-port row error | Quadrupole error | Hybrid (ms) | Direct (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 8.33 | 17.17 | 2.59e-6 | 3.33e-7 | 68.0 | 20.3 |
| 0.15 | 4.08 | 2.69 | 3.16e-7 | 2.25e-7 | 41.3 | 19.8 |
| 0.20 | 2.45 | 0 | 4.10e-7 | 5.06e-7 | 18.5 | 20.0 |

The depth-five leaf and translation matrices occupied 8.29 MB versus 1.15 MB for flat monomials. Updating moments took 0.659 versus 0.070 ms. With a fixed far receiver grid the cached root contraction took 0.052 ms versus 0.522 ms for cached direct phases. The tree helps separate nearby sources, while flat moments cost less when only the root is needed. Finite-range pressure errors here say nothing about power flux through the receiver sphere.

#### 137. Which degree and subdivision minimize work under both error limits?

For Trial 130's two ports, search depths $d=0,\ldots,4$ and degrees $p=0,\ldots,22$ in increasing order of $2^d(p+1+\mathbf{1}_{d>0})$, breaking ties by depth then degree. This counts projected polynomial terms and one phase per displaced box. Precompute factorial-scaled Cartesian moments and Trial 133's absolute radial sums at each depth. Reject directional bounds at or above 0.001, then take the first surviving choice with relative power bound below 0.01. For $N$ positive ordinates from a $2N$-point Gauss rule and $4N$ azimuths use remainder order $4N$ in Trial 133's quadrature bound.

Check independently against direct rows at 257 directions with vertical cosine $j/257$ and azimuth $j\pi(3-\sqrt5)$ for $j=0,\ldots,256$. Compare estimated power with the exact angular Gram matrix for these nodes, $W^\top[S(k|x_i-x_j|)]_{ij}W$, where $W$ stacks the weight rows. Use $N=12$ for Trial 130's 69 frequencies. For $N=24$ test 31, 49, 86, 192, 333, 686, 983, 1213, 1511, 1745, 1921, 2137, 2400, 2735, 3127, 3200, 3739, 4201 and 4800 Hz.

To reduce batch overhead, group frequencies by selected depth and raise each degree to its group maximum. Recompute both bounds at every frequency with the new approximate Gram matrix. The table gives independent maxima and warm median evaluation times over nine runs on the 257 directions after projection.

| Frequencies | Selection | Work count | Direction bound | Observed | Power bound | Observed | Time (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 69 | Individual | 493 | 0.000986 | 0.000677 | 0.00804 | 0.00197 | 0.242 |
| 69 | Grouped | 966 | 0.000382 | 0.000218 | 0.000375 | 0.0000580 | 0.125 |
| 19 | Individual | 343 | 0.000816 | 0.000456 | 0.00457 | 0.000956 | 0.372 |
| 19 | Grouped | 524 | 0.000816 | 0.000193 | 0.00157 | 0.0000472 | 0.172 |

All 69 frequencies used the root, reaching degree 13. In the wider test the last five frequencies used two boxes, reaching degree 21. A single root even at degree 22 gave observed directional error 7.75 there. For the two sets respectively, preparation took 4.15 and 3.80 ms, search 2.87 and 10.90 ms, projection 0.210 and 0.444 ms and direct evaluation 379 and 115 ms (single preparation and direct runs). The work count misses batching costs. The smaller grid failed certification at 3200 and 4800 Hz even after subdivision because its quadrature allowance alone was too large. Identical ports also failed at 1600 Hz because their weakest power vanishes.

#### 138. Can a fixed listener preserve the discrete wavefront exactly?

Return to Trial 135's listeners and spline. For distance $D_j=|rn-x_j|$, write the delay in samples as $f_sD_j/c=b_j+u_j$ with integer floor $b_j$ and $0\le u_j<1$. Within each occupied bin $b$, accumulate three rows

$$
(A,B,C)=\sum_{j:b_j=b}\frac{w_j}{D_j}(1,u_j,u_j^2).
$$

The spline derivative is piecewise quadratic. Add the following four rows, scaled by $f_s/2$, at lags $b+1$ through $b+4$ respectively,

$$
A-2B+C,\qquad 4B-3C,\qquad -A-2B+3C,\qquad -C .
$$

No contribution precedes its node delay. Compare the earliest continuous triangle distance (minimum over closed planar triangles including receiver height) with the earliest quadrature node for each port. Delays are in samples, wall first. Storage covers two double-precision tap columns. Construction times exclude distance and weight preparation and are warm medians of 15 runs.

| Range (m) | Triangle delays | Node delays | Stored lags | Bytes | Bins (ms) | Direct spline (ms) |
|---:|---|---|---|---:|---:|---:|
| 0.2 | 16.969, 20.613 | 17.008, 20.983 | 18–49 | 512 | 0.0277 | 0.290 |
| 5 | 683.850, 691.387 | 684.052, 691.885 | 685–719 | 560 | 0.0278 | 0.297 |

For equal and opposite drives and equal in-phase drives, the impulse and Trial 135's bursts at 750, 1600 and 6000 Hz had zero early output and at most 1.12e-15 relative norm error against direct node samples. Shifting delays by $-j/32$ samples for $j=0,\ldots,31$ gave at most 1.14e-15 relative tap error. Streaming used 800 and 11520 additional bytes for history and matched batch convolution within 1.65e-16 relative.

On a 25 Hz grid through 6000 Hz, maximum relative complex error against the direct sampled response was 1.19e-12 or less. Against continuous delayed derivatives including the spline factor $e^{-2i\omega/f_s}S(\pi f/f_s)^4$, it reached 0.00158. Keeping only the two-sample phase delay raised it to 0.0988. The compression preserves sampled node signals for fixed geometry. It retains spline smoothing, sampling error and the gap between panel and node arrival. Moving a listener changes the bins and weights. These receiver taps provide no test of feedback passivity.

#### 139. Can the same surface velocity predict pressure and reaction?

Use Trial 130's coordinates and conventions. On the 400 counterclockwise triangles let the real row $V(x)$ contain uniform wall and vent densities (respectively 29.2116262 and 476.2947861 per square metre on their supports, each integrating to one) and Trial 130's signed wall quadrupole. For the last column divide each panel's signed flow by its area after normalizing total absolute flow to one. For each edge from $a$ to $a+e$ in lexicographic vertex order, sum incident rows with positive sign for matching traversal and negative for reverse. After rounding reconstructed vertices to 14 decimal places in metres, 643 edges had nonzero jump $J$. Internal edges cancel wherever adjoining velocities agree.

Put $x=a+te$, $0\le t\le1$, $N=(e_y,-e_x)$, $S(u)=\sin(u)/u$. For listener projection $y$ and height $z\ge0$, let $D=\sqrt{|x-y|^2+z^2}$. With $s$ the in-plane part of a unit far direction, the planar divergence theorem gives the near pressure row without $i\rho\omega/(2\pi)$ and the far row of Trial 130,

$$
P=\sum J\int_0^1\frac{(x-y)\cdot N}{D+z}e^{-ikz}
\frac{\exp[-ik(D-z)]-1}{-ik(D-z)}\,dt,\qquad
F=\sum J\frac{s\cdot N}{ik|s|^2}e^{iks\cdot(a+e/2)}S(ks\cdot e/2).
$$

Use the unit limit for the exponential quotient, evaluating the numerator with expm1. At $k|s|=0$ use the integrated row. For reaction $Z=i\rho\omega H/(2\pi)$, integrate by parts once on each surface variable. With $d=|x-x'|$ and primes denoting the second edge,

$$
H=\iint V(x)^\top V(x')\frac{e^{-ikd}}{d}\,dA\,dA'
=-\sum_{e,e'}J^\top J'(e\cdot e')\int_0^1\int_0^1\Phi(d)\,dt\,dt',
\qquad
\Phi(d)=\sum_{m=1}^\infty\frac{(-ik)^{m-1}d^m}{m\,m!}.
$$

Indeed $\Delta\Phi=e^{-ikd}/d$ in the plane. Independently, the hemisphere average of the phase difference is $S(kd)$ by reflection symmetry. Thus $G=\langle F^*F\rangle=-\operatorname{Im}H/k$ for the continuous surface, and $\operatorname{Re}Z=\rho\omega kG/(2\pi)$ is positive semidefinite. Test an approximate power matrix $B$ with $\|G^{-1/2}(B-G)G^{-1/2}\|_2$ where $G$ is positive definite.

Cache 44 matrices by integrating each power $d^m$ with the dot product and jumps. A self pair including its dot product contributes $2|e|^{m+2}/[(m+1)(m+2)]$ before jumps. For edges pointing away from a shared endpoint with vectors $u,v$, integrate $(|u-tv|^m+|v-tu|^m)/(m+2)$ over the unit interval, retaining the original oriented dot product. Use tensor Gauss quadrature for disjoint pairs. Orders 3, 6 and 10 took 0.496, 0.730 and 1.41 s to prepare. Raising order 6 to 10 changed individual $H$ entries by at most 9.11e-7 per metre across the following sweep. The static wall, mutual and vent entries of $H(0)$ were 15.09097, 13.62370 and 65.66816 per metre. Integrating the static source edges analytically with inverse hyperbolic sines and the receiving triangles by area quadrature reduced maximum discrepancy for those source columns from 0.00285 to 0.0000143 per metre as order rose from 6 to 24.

Test 25, 50, 75 Hz, 130 through 970 Hz in 60 Hz steps and 1100 through 1600 Hz in 100 Hz steps. Use 12 positive ordinates of a 24-point Gauss rule and 48 uniform azimuths for $G$. The smallest Gram eigenvalue was 3.68e-8. Maximum relative power error was 1.21e-8 across all modes (maximum absolute entry error 2.31e-15) and 1.54e-12 for the uniform pair alone. Trial 130's nodes gave 4.88e-5 relative power error across all modes. The earlier BEM's maximum relative complex impedance differences against the surface were 0.058%, 1.95% and 0.565% for wall, mutual and vent respectively.

At $r(0,0.8,0.6)$ for $r=0.1,0.2,1$ m compare against order-12 tensor Gauss integration on each triangle mapped from the unit square. Maximum $r$ times pressure-row error norm was 1.64e-15 with order-8 edge integration and 6.50e-5 with the nodes. At 0.1 m a unit drive proportional to $(P_{\rm vent},-P_{\rm wall})$ from the reference leaked 5.33e-16 and 1.41e-5 respectively after the same scaling. Warm medians of five evaluations across the sweep were 0.0661 ms for cached reaction, 3.60 ms for one 0.1 m listener and 358 ms for all 576 far directions.

Doubling both angular counts exposed a frequency limit for the cached series. At 1600, 2400, 3200 and 4800 Hz its relative power errors were 1.99e-14, 8.33e-11, 3.88e-5 and 3977 respectively. At 4800 Hz the minimum eigenvalue fell to -95.85 against a Gram minimum of 0.0241. Evaluate the same primitive directly for $kd>0$ using the sine and cosine integrals,

$$
\Phi(d)=\{\operatorname{Si}(kd)-i[\gamma+\log(kd)-\operatorname{Ci}(kd)]\}/k,\qquad \Phi(0)=0.
$$

Use order 20 for the self separation and shared-endpoint radial integrals. Remaining orders 6, 10 and 16 took 0.496, 1.31 and 3.13 s for this single frequency and all recovered relative power error below 1.61e-13. At order 10, extending the series to 60, 70 and 80 terms gave errors 0.0111, 4.51e-7 and 5.55e-9. The 80-term maximum complex entry difference from direct order 16 was 2.03e-8 per metre. The power identity checks only the dissipative part. Neither a fixed truncation nor a finite frequency sweep guarantees a passive time update.

#### 140. Which sample first hears the triangle?

Use Trial 138's two uniform ports and listeners. Write $h=c/f_s$ at 48 kHz, $s=D/h$ and express all geometric lengths in units of $h$ inside the angular calculation. Let $\Omega_T(s)$ be the angle within triangle $T$ on the circle centred at the listener projection with radius $\sqrt{s^2-z^2}$ for height $z$ in these units. In polar coordinates the physical area measure divided by distance becomes $h\,ds\,d\theta$. The tap at lag $\ell$ for physical port area $A$ and causal cardinal cubic spline $B_3$ is therefore

$$
p_\ell=\frac{f_sh}{A}\sum_{T}\int\Omega_T(s)B_3'(\ell+\delta-s)\,ds
$$

without the common pressure scale $\rho/(2\pi)$. Here $\delta$ advances sampling by a fraction of one sample. For each directed triangle edge with start $a$ relative to the projection and unit tangent $e$, set $d=\det(a,e)$ and take the endpoint coordinates along $e$. Remove the open interval centred at zero of half-width $\sqrt{\max(0,s^2-z^2-d^2)}$. Each surviving interval $[u,v]$ contributes

$$
\operatorname{sign}(d)\operatorname{atan2}(|d|(v-u),d^2+uv).
$$

Sum over edges and clamp negative roundoff to zero. Split each triangle's delay range at its first arrival, vertex distances, tangencies with feet inside edges and spline knots $j+\delta$. The first arrival is $z$ for a projection inside the triangle, otherwise the least vertex or valid tangency distance. On each piece $[L,U]$ substitute $s=L+(U-L)t^2$ to resolve the square-root onset. Integrate Trial 138's four quadratic weights with Gauss points on $0<t<1$ using fractional delay $s-\delta-\lfloor s-\delta\rfloor$.

At zero advance the following values use order 64. The order-12 construction costs are warm medians over 15 runs and peak traced allocations from a separate run. Storage counts the two double-precision columns from first through last lag.

| Range (m) | Wall and vent fronts (samples) | First nonzero lags | First values | Last lag | Tap bytes | Build (ms) | Peak (MB) |
|---:|---|---|---|---:|---:|---:|---:|
| 0.2 | 16.96899, 20.61273 | 17, 21 | 0.00801133, 202.885 | 49 | 528 | 2.01 | 3.47 |
| 5 | 683.85040, 691.38679 | 684, 692 | 0.00476092, 21.9877 | 719 | 576 | 1.86 | 3.42 |

The node rule missed the first wall sample at both ranges. At 0.2 m that sample is only 7.19e-7 of the wall peak. For $\delta=j/32$, $j=0,\ldots,31$, every first lag matched the ceiling of the independently measured point-to-polygon path delay minus advance. These tested fronts were fractional. At an exact integer front the derivative vanishes at onset. Order 12 versus 48 gave maximum relative tap norm error 5.91e-13 and first-value relative error 3.63e-12 across phases. Streaming versus batch differed by at most 1.56e-16 relative.

Independently map the unit square to barycentric coordinates $(1-u,u(1-v),uv)$ with area factor $2uA_T$ for triangle area $A_T$. Integrate the delayed derivative divided by distance directly. At zero advance, raising this Duffy rule from 16 to 128 points per axis reduced relative tap error against order-64 angular integration from 9.46e-5 to 1.44e-8 at 0.2 m and 5.40e-5 to 5.31e-8 at 5 m. For Trial 138's two drive signs, maximum node errors reached 0.221 for impulses and 0.00462 for bursts. The corresponding order-128 area errors stayed below 5.90e-8 and 1.85e-9.

At the origin the first wall tap matched $\pi f_sh/(3A)$ to 4.45e-16 relative at order 96. At 1 mm range the order-12 versus 48 error rose to 1.66e-8. After removing the integer travel time and multiplying by range, order-12 taps approached the projected plane-wave delays $-0.8y/h$ for physical source coordinate $y$. Relative error against order-128 area integration fell from 0.0229 at 700 travel samples to 2.28e-5 at 700000. These comparisons test propagation from prescribed histories. They retain the cubic reconstruction and sampling.

#### 141. Does matching transient work fix the reaction phase?

Use a uniform baffled disk of radius 53 mm with a listener 20 mm above its centre. Measure time in samples and distance in $343/48000$ m, giving $a=7.41691$ and $z=2.79883$. Normalize pressure by $\rho c$ for unit velocity and work by the corresponding pressure times disk area and sample period. For one cubic basis pulse, radial integration gives axial pressure $B_3(t-z)-B_3(t-\sqrt{z^2+a^2})$. The rim delay is 7.92742. On a 1/32-sample grid over $[0,14)$, order-1024 radial integration gave 6.64e-8 relative error and zero before the front and after the rim pulse. Half the squared pressure sum followed the direct pulse. The far approximation $a^2B_3'(t-z)/(2z)$ gave relative error 8.26.

For disk-average reaction to a velocity $b$, integrate the normalized overlap $2(\arccos u-u\sqrt{1-u^2})/\pi$ against $2a b'(t-2au)$ on $[0,1]$. Integration by parts gives

$$
R[b](t)=b(t)-\frac4\pi\int_0^{\pi/2}\cos^2\theta\,b(t-2a\sin\theta)\,d\theta.
$$

Split at spline knots and use order 14 per interval. For $B_3$ on $[0,19)$ at eighth-sample spacing the discrepancy against order-4096 direct overlap integration was 1.25e-8 relative. Take $b(t)=\sum_{j=0}^7 v_j B_3(t-j)$ with the first column of an eight-by-two standard normal draw from NumPy default_rng seeded with 135. Order 20 per sample interval on $[0,26]$ gave $W=\int bR[b]\,dt=8.486539703646$, including a negative contribution of -0.003530.

For vertical cosine $\mu$ set $w=a\sqrt{1-\mu^2}$. The projected disk gives a second expression for continuous outgoing work in retarded time,

$$
Y_\mu(t)=\frac2\pi\int_{-\pi/2}^{\pi/2}\cos^2\theta\,b'(t-w\sin\theta)\,d\theta,\qquad
W_{\rm far}=\frac{a^2}{2}\int_0^1\int_{\mathbb R}Y_\mu(t)^2\,dt\,d\mu.
$$

Split time at $j\pm w$ for $j=0,\ldots,11$ and at 0 and 11. Gauss orders (time, cosine) of (8, 48), (16, 96), (24, 192) and (32, 384) gave relative differences from $W$ of -4.56e-7, -3.69e-9, -2.82e-11 and -5.96e-13. In this centre-referenced time 4.49% preceded zero and 8.99% followed 11. Summing samples on $[-8,19)$ with 192 cosine points gave work and flux errors of +4.26% and -2.61% at one sample per interval, falling to +3.77e-6 and -5.47e-8 relative at eight. Continuous equality concerns the full histories.

Testing reaction against the same cubic basis gives coefficient lags $h_j=R[B_7](4+j)$ by spline autocorrelation, $j=-3,\ldots,18$. The three negative lags were 0.000196284, 0.0232817 and 0.226648. Folding them onto matching positive lags preserves the real quadratic work because the drive autocorrelation is even. The folded convolution gave 8.486539703646, dropping those lags gave 8.411656 and delaying the entire sequence by three samples gave **-0.345349**.

Across 4097 equally spaced frequencies on $[0,\pi]$ radians per sample the folded real part differed by at most 4.45e-16 and had minimum -1.14e-16. The imaginary part changed by as much as 0.4621. The delayed minimum real part was -0.6792. Negative coefficient lags arise from overlapping test and trial functions. Folding preserves total work while changing phase. Simple delay can even reverse the work sign. A coupled time step still needs its own force timing and energy check.

#### 142. Can a causal disk reaction retain the phase and balance work at each step?

Use Trial 141's units, disk and pulse train $b$ as the applied force. From rest solve $\dot x=u$ and $m\dot u+du+kx+R[u]=b$ with $(m,d,k)=(1.25,0.1,0.36)$. On each interval of length $h$ expand velocity in $L_j(y)=P_j(2y-1)$ for local time $0\le y\le1$ and Legendre degrees 0 through 3. Integrate velocity to obtain continuous displacement. Test the equation with the same four functions, including the incoming momentum jump $mL_j(0)[u(0^+)-u_{\rm previous}(1^-)]$ in local coordinates.

Extend $L$ by zero outside its interval. The reaction block at lag $\ell\ge0$ is

$$
Z_\ell=h\left[\delta_{\ell0}\operatorname{diag}\left(\frac1{2j+1}\right)
-\frac4\pi\int_0^{\pi/2}\cos^2\theta\int_0^1
L(y)L(y+\ell-2a\sin\theta/h)^\top\,dy\,d\theta\right].
$$

Split the angle at integer multiples of $h$ in delay, using 14 Gauss points per piece and four on each polynomial overlap. Solve for all four current coefficients together with $Z_0$ on the left. At $h=1$, projecting the trial and test splines into four consecutive intervals recovered Trial 141's two-sided taps to 9.84e-17 in absolute norm and work 8.486539703646. The minimum Hermitian eigenvalue on 4097 frequencies from zero to Nyquist was -1.11e-16. This checks the same disk kernel and samples its symbol.

Testing with the computed velocity makes the kinetic term telescope, since $u^+(u^+-u^-)=[(u^+)^2-(u^-)^2+(u^+-u^-)^2]/2$. For every prefix ending at $T=Nh$ the discrete identity is

$$
\int_0^T bu\,dt=\int_0^T uR[u]\,dt+d\int_0^T u^2\,dt+
\frac m2\sum_{n=0}^{N-1}[u(nh^+)-u(nh^-)]^2+
\frac{mu(T^-)^2+kx(T)^2}{2}.
$$

The jump term is numerical loss. The logged balance checks covered $T=128$ with absolute residual at most 6.22e-15. At $h=1$ the input 5.1255664 supplied 4.6576164 to the disk, 0.4677945 to damping, 0.00015547 to jumps and 4.88e-11 to final storage.

Independently use the Fourier impedance with Bessel $J_1$ and Struve $\mathbf H_1$,

$$
Z=1+\frac{2}{q}[-J_1(q)+i\mathbf H_1(q)],\quad q=2a\omega,\qquad
U=\frac{[\sin(\omega/2)/(\omega/2)]^4\sum_jv_je^{-i\omega(j+2)}}{d+i(m\omega-k/\omega)+Z}.
$$

Sum $2\operatorname{Re}(Z)|U|^2/P$ over positive frequencies $2\pi j/P$ through $128\pi$ for period $P=512$. This gave 4.657624904913 versus 4.657624904948 with both period and cutoff halved. Invert $U,ZU$ at 512 midpoints per sample over the first 128 samples. Compare velocity and the reaction reconstructed by inverting the local mass matrix in relative Euclidean norm. Times are separate medians of 15 warm runs with the load prepared before marching.

| $h$ | Velocity error | Reaction error | Relative work error | Jump loss | Block bytes | Build / march (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.83e-3 | 1.78e-3 | -1.82e-6 | 1.55e-4 | 2048 | 2.42 / 1.94 |
| 1/2 | 1.22e-4 | 1.20e-4 | -4.05e-8 | 1.38e-6 | 3968 | 6.15 / 4.64 |
| 1/4 | 7.83e-6 | 7.67e-6 | -3.88e-10 | 1.13e-8 | 7808 | 13.39 / 7.34 |
| 1/8 | 4.94e-7 | 4.83e-7 | -1.04e-11 | 9.02e-11 | 15360 | 23.78 / 11.55 |

The spectral work includes the decay beyond 128. The fine spectral time integral through 128 gave 4.657624904879, so the smallest work difference is comparable to the omitted tail.

#### 143. How does a moving triangle change arrival and amplitude?

Set wave speed to one and put the receiver at the origin. Translate the reference vertices $(-2,-1),(6,-1),(-2,6)$ by either $(0,0)$ or $(4,2)$. Interpolate the respective strengths $1,0.25,1.5$ affinely as $Q(p)$. At emission time $s$ place material point $p$ at $X=(Kp,3-0.23s)$ with $K=1+0.035s$, $V=\partial_sX$. Prescribe $Q(p)B_3(s)$ per moving area. This is a subsonic scalar source with no scattering or reaction.

Write $R=|X|$, $A=X\cdot V$, $D=R+A$. The unique retarded time solves $t=s+R$, with $dt/ds=D/R$. Integrating the delay impulse over emission time gives potential $QK^2B_3/D$ per reference area, omitting a common acoustic factor. With $f=K^2B_3$, its time derivative is

$$
Q\left[\frac{f'R}{D^2}-\frac{f(A+R|V|^2)}{D^3}\right].
$$

Alternatively integrate over reference radius at fixed $t$. Put $R=t-s>0$, $r^2=[R^2-(3-0.23s)^2]/K^2$. Since $r\,dr=-D\,ds/K^2$, integrate the following over $0<s<4$ wherever the circle intersects the triangle,

$$
\left(\int_{p=r(\cos\phi,\sin\phi)\ \mathrm{inside}} Q(p)\,d\phi\right)
\left[\left(B_3'+\frac{2K'}K B_3\right)\frac R D-B_3\frac{A+R|V|^2}{D^2}\right]ds.
$$

Use arc lengths in radians and endpoint differences of $(\sin\phi,-\cos\phi)$ for the affine moments. Split at spline knots and retarded times for vertex radii, perpendicular feet on edges and radius zero when contained. Map unit Gauss nodes $x$ to $(1-\cos\pi x)/2$ on each piece.

The support limits from minimum radius at $s=0$ and maximum at $s=4$ were $(3,11.504026)$ and $(3.741657,15.644140)$. On the 1/32 grid through the next full sample beyond each support, order 80 gave zero outside and the first strictly later sample for all 32 phases. The first values were 8.03587e-5 at 3.03125 and 6.77199e-10 at 3.75. Direct triangle quadrature through order 16 missed the second arrival.

Against order 80, order 12 gave relative norm errors 5.97e-9 and 1.12e-8. Differentiating the arc potential with a fourth-order centred stencil of step at most 0.0005 gave discrepancies below 1.65e-12 using order 40. Both checks share the arc geometry. Independently integrate the pointwise pressure formula over the triangle with Trial 140's area rule on a quarter-sample time grid. At order 256 the discrepancies were 3.84e-8 and 1.68e-7. At order 128 omitting the retarded Jacobian gave errors 0.186 and 0.149, freezing the geometry gave 0.620 and 0.302. On this coarser grid median times over seven warm runs were 1.02 and 0.853 ms for order-12 arcs versus 46.5 and 54.9 ms for order-128 area integration.

#### 144. When can merged surface moments replace edge integration?

Use Trial 139's three continuous densities, frequency sweep and 12 by 48 hemisphere rule. Bisect triangles by median centroid along the longest box axis for four levels. In each bounding rectangle use local coordinates $(\xi,\eta)=(x-c)/h$ with centre $c$ and componentwise half-widths $h$. For each density $V$ form moments $M_{ij}=\int V T_i(\xi)T_j(\eta)\,dA$ for Chebyshev degrees below $n$ in both axes. At leaves integrate $h_x J(\int T_i\,d\xi)T_j(\eta)\,dy$ along oriented edges with $n$ Gauss points. The polynomial degree along an edge is at most $2n-1$.

At nodes $g_l=\cos[\pi(l+1/2)/n]$ solve $C^\top W C=M$ with $C_{li}=T_i(g_l)$. To merge, evaluate the parent polynomials at each child's physical nodes in parent coordinates and sum $C_x^\top W_{\rm child} C_y$. Affine coordinate changes preserve the polynomial space. At $n=12$ the merged and directly integrated root weights differed by at most 3.26e-16. Building the tree, root alone and edge list took 7.41, 3.70 and 0.964 ms respectively, as medians of five warm runs.

Applying separable plane waves to the root took 13.5 ms versus 386 ms for Trial 139's edge formula. Maximum absolute row error was 5.00e-6 and relative power error 6.52e-7 using the same angular grid. At 4800 Hz alone the root error grew to 0.230. Summing eight boxes at depth three reduced it to 1.32e-7 while increasing time from 0.320 to 2.78 ms. Increasing the root order to 28 gave 4.31e-9. Padding each rectangle to a square with unchanged centre raised the order-12 root error to 0.518.

For a finite listener, sum $W e^{-ikD}/D$ over nodes if the box half-diagonal is at most 0.75 times listener distance from its centre. Otherwise descend, using order-8 edge integration at unresolved leaves. On the ray $(0,0.8,0.6)$ compare $rP$ with order-64 edges. Of edge orders 1 through 20, order two was the first to give maximum absolute row error below 1e-5 at each range.

| Range (m) | Accepted boxes / fallback edges | Tree error | Tree / order-2 edges (ms) |
|---:|---:|---:|---:|
| 0.001 | 5 / 274 | 2.53e-8 | 2.81 / 1.45 |
| 0.1 | 6 / 0 | 1.77e-9 | 0.602 / 1.43 |
| 0.2 | 2 / 0 | 1.09e-9 | 0.138 / 1.54 |
| 1 | 1 / 0 | 5.64e-7 | 0.0745 / 1.42 |
| 5 | 1 / 0 | 3.98e-7 | 0.0822 / 1.64 |

At 1 mm forcing the root gave 0.00293 error against order-128 edges. Lowering fallback order to two gave 5.58e-6 in 1.45 ms. For 24 directions with vertical cosine $(j+1/2)/24$ and azimuth $j\pi(3-\sqrt5)$ starting at $j=0$, the worst error against order-20 edges over the last four ranges was 4.59e-6. Square padding with the original acceptance decisions raised this to 1.21e-5. Raising the acceptance factor to 1.25 on the original rectangles gave 4.67e-5 at 0.1 m. These comparisons measure compression against the same surface model. Separation alone supplies no frequency-independent accuracy guarantee.

#### 145. What happens when the earliest path comes from a whole ring?

Take a uniform axisymmetric surface at signed height $b-r^2/(2a)$ relative to the receiver with $a=3$, $b=9$ and $0\le q=r^2/(2a)\le16$. With unit wave speed and the azimuth factor removed, integrate $B_3'(t-s)r\sqrt{1+(r/a)^2}\,dr/s$ for distance $s$. Completing the square gives

$$
s^2=45+(q-6)^2,\qquad s_0=\sqrt{45},\qquad x=\sqrt{s^2-s_0^2},\qquad q=6\pm x.
$$

The first arrival is stationary at $r=6$. Both branches start at 6.708204 and end respectively at 9 for the inner branch and 12.041595 for the outer. Each contributes positive measure

$
\frac{\sqrt{a^2+2aq}}{x}\,ds=\frac{\sqrt{a^2+2aq}}{s}\,dx.
$$

The inverse square root at the front is integrable. Splitting at the front leaves that singularity in the distance variable. For $t=j+l/32$, $0\le j<18$, $0\le l<32$, split each branch at the translated spline knots for each phase. This gave 308 intervals. Scatter each quadrature contribution to the four derivative taps following its delay minus phase. Independently integrate in radius using adaptive vector quadrature with a spline derivative and maximum norm. Tightening relative tolerance from 1e-7 to 1e-10 changed the output by 2.86e-11 in relative Euclidean norm.

| Gauss variable | Points per interval | Relative norm error | Worst relative first-tap error | Median of 11 warm runs (ms) |
|---|---:|---:|---:|---:|
| Unsplit radius | 256 | 9.91e-6 | 0.00360 | 0.212 |
| Split distance | 2048 | 1.99e-4 | 4.02e-4 | 83.5 |
| Split radius | 6 | 3.10e-9 | 6.15e-9 | 0.121 |
| Split $x$ | 6 | 5.82e-10 | 1.23e-9 | 0.117 |

The first value at 6.71875 was 2.2310e-5 against peak 4.076. Unsplit orders 8 and 16 each missed one onset. All split rules found every onset and gave zero outside support. Both smooth coordinates worked here because the two monotone branches are known analytically.

#### 146. How much of the moving triangle accuracy comes from the interval map?

Keep Trial 143's motion, splits, moments and pressure calculation fixed. Precompute Gauss nodes and weights for the identity map, four equal panels with a quarter of the total nodes each, the cosine map and the quadratic map $x(2-x)$ with weight multiplier $2(1-x)$. The quadratic clusters points at the upper emission endpoint where the reference radius decreases toward a tangency. At order 16 the substituted cosine calculation reproduced the original samples bit for bit.

For each offset sample $[0,\lceil t_{\rm end}+1\rceil)$ at 1/32 spacing. Use a composite cosine reference with 32 Gauss nodes on each of 12 equal panels in the map input. Eight panels changed the full vector including front probes by at most 2.20e-12 relative. This is a same-kernel convergence check. Trial 143's independent area check covered only the first two offsets.

Compare the smallest tested total points per interval giving relative grid norm error below 1e-6. Entries give points and median milliseconds for one full grid. A dash means the target was missed through 128 points. Test 4, 8, 12, 16, 24, 32, 48, 64, 96 and 128 points in seven shuffled rounds per offset with NumPy default_rng seed 146. Times exclude rule construction and extra probes, using Python 3.12.14, NumPy 2.5.5 and SciPy 1.18.1.

| Offset | Samples | Plain | Four panels | Cosine | Quadratic |
|---|---:|---:|---:|---:|---:|
| $(0,0)$ | 416 | 32 / 20.79 | 64 / 47.15 | 8 / 4.85 | 8 / 4.61 |
| $(4,2)$ | 544 | 48 / 38.33 | 96 / 87.18 | 8 / 5.03 | 8 / 4.57 |
| $(0,1.01)$ | 448 | — | — | 24 / 14.53 | 24 / 13.45 |
| $(1.999,2)$ | 480 | 48 / 34.39 | 96 / 72.52 | 12 / 6.56 | 8 / 4.45 |

Moving the lower edge to 0.01 from the origin raised the order-8 quadratic error to 1.62e-5. At order 24 cosine and quadratic timing interquartile ranges overlapped at 12.84–15.03 and 12.98–14.64 ms. In the last case the perpendicular foot lies 0.001 from a vertex. The order-8 quadratic grid error was 2.08e-7, yet the larger relative error at 1e-5 and 0.001 samples after onset was 3.52e-6. All rules matched the grid support, gave zero 1e-5 before onset and positive values at both later probes. At the exact last-case front some evaluations left residuals up to 4.65e-55. A grid norm target alone cannot certify the first amplitude or an exact zero at the continuous front.

#### 147. Can stationary rings be found without a sign change?

For an axisymmetric polynomial height $z(q)$ set $q=r^2/6$ on $[0,16]$, $s^2=6q+z^2$ and use the causal cubic B-spline $B$ with knots 0 through 4. With unit wave speed and the azimuthal constant removed, evaluate

$$
p(t)=\int_0^{16}\frac{\sqrt{9+6qz'(q)^2}}{s(q)}B'(t-s(q))\,dq.
$$

A root of multiplicity $m$ in $(s^2)'$ gives a local distance density proportional to $|s-s_*|^{-m/(m+1)}$ for positive stationary distance $s_*$. A double root keeps the same slope sign on both sides. Isolate all real roots with rational coefficients (SymPy 1.14, interval width at most 1e-18), then invert the translated spline knots on each monotone piece by Brent's method. Integrating in $q$ avoids the singular density. For each phase $l/32$ with $0\le l<32$, scatter to the four affected derivative taps among 20 integer shifts.

Compare eight Gauss points per resulting interval against 256 per phase without cuts. The reference integrates in radius with adaptive vector quadrature and a library spline derivative. Tightening relative tolerance from 1e-7 to 1e-10 changed the vectors by at most 8.05e-11 in relative Euclidean norm. Reintegrating the first positive taps after scaling each to unit size on 128 initial panels at tolerance 1e-11 changed individual values by up to 3.05e-9. Use those refined taps below. Times are medians of 11 warm runs for the whole grid.

| Height | Stationary $q$ (multiplicity) | Intervals | Unsplit / split relative norm error | Worst split relative first-tap error | Setup / split evaluation (ms) |
|---|---|---:|---:|---:|---:|
| $9-4q+q^2/4$ | 2.32306, 8.88162, 12.79532 (each 1) | 664 | 4.16e-5 / 1.19e-8 | 3.05e-12 | 10.34 / 0.187 |
| $33/4-q/4-q^2/48$ | 6 (2) | 115 | 1.02e-7 / 7.39e-12 | 7.99e-12 | 1.73 / 0.053 |
| $69/8-7q/16+q^2/96-q^3/576$ | 6 (3) | 123 | 2.59e-7 / 1.28e-9 | 1.97e-9 | 1.88 / 0.067 |

All three split grids preserved onset and support. Subtracting 1e-12 from the second height removed its stationary ring. Adding 1e-12 produced two simple roots near $6\pm0.000004$ with identical double-precision distances. Exact polynomial isolation distinguishes those roots even when sorting by rounded arrival time cannot. This sensitivity limits what the experiment establishes for measured surfaces.

#### 148. Which terms matter when the triangle spins or changes area?

Take vertices $(-2,-1,3),(6,-1,3),(-2,6,3)$ with material strengths $(1,0.25,1.5)$ interpolated linearly. For emission time $s\in[0,4]$ rotate about the line parallel to $y$ through $(0,0,3)$ by $0.09s$ radians, then translate by $s(0.1,-0.15,-0.23)$. In the separate deformation test shift the original vertices by $(4,2,0)$ and give them constant velocities $(0.1,-0.15,-0.23),(-0.2,0.2,0.15),(0.15,0.1,-0.35)$.

At the origin intersect the current triangle with the sphere of radius $R=t-s$. For material position $X$, velocity $V$, acceleration $A$, interpolated strength $q$, area ratio $J$ and $D=R+X\cdot V$, integrate the following pressure over the retained azimuths and emission times in unit-speed coordinates.

$$
p(t)=\int ds\int d\phi\,q\left[
\frac{R}{D}\left(B'(s)+B(s)\frac{J'}{J}\right)
-B(s)\frac{X\cdot V+R(V\cdot V+X\cdot A)}{D^2}
\right].
$$

Bisect $s+\operatorname{dist}(0,F(s))=t$ for each vertex, closed edge and face, then split at those events and spline knots. Map Gauss nodes by $(1-\cos\pi u)/2$ in each emission interval and integrate in angle between consecutive circle intersections inside the triangle. Subsonic motion makes the arrival time monotone at each material point. The calculation assumes a nondegenerate face and positive $D$.

Compare 16 emission and 24 angular nodes with 32 and 40 using the same kernel on grids starting at zero with spacing 1/32. Times are warm medians of five full grids. The omission tests remove only $X\cdot A$ for rotation or $J'/J$ for deformation.

| Motion | Support | Samples / intervals | Relative norm error | Without cosine map | With term omitted | Cuts / integration (ms) |
|---|---|---:|---:|---:|---:|---:|
| Rotation | 3 to 10.251391 | 384 / 1174 | 2.54e-9 | 5.22e-6 | 0.00855 | 45.4 / 206.9 |
| Deformation | $\sqrt{14}$ to 14.041912 | 512 / 1253 | 1.83e-10 | 1.06e-5 | 0.00367 | 52.8 / 171.0 |

Independently solve $s+|X(s)|=t$ at initial area nodes by seven clipped Newton iterations. Integrate $qJB(s)/D$ over initial area and differentiate in reception time with a centered five-point stencil of spacing 0.00025. Sampling every 32nd active grid point gave eight and eleven checks. Increasing tensor Gauss order from 96 to 384 reduced relative discrepancies against the fine arc calculation from 5.03e-6 to 4.30e-8 and 5.44e-6 to 4.07e-8 respectively. These sparse checks do not resolve the smaller full-grid refinement errors.

Both arc grids matched support. For delays $\delta=10^{-5},10^{-3}$ past onset, restrict the independent area check to a box enclosing the emerging patch through $1.02\delta$, use order 192 and stencil spacing $\delta/100$. Relative differences from the 16 by 24 rule stayed below 1.10e-8 even for the deforming vertex's 1.65e-21 first probe. Both arc probes at onset and 1e-5 earlier gave zero.

#### 149. Can two mechanical ports share one outgoing field?

Use three uniformly driven spherical shells with radii $(1,1.25,1.5)$ and collinear centers at $(0,3.125,7.0625)$ in unit-speed coordinates. Map two velocities to shell strengths with the rows $(1,0),(0.5,1),(0,-1)$ of $W$ and return forces through $W^T$. This preserves the work pairing. A negative contribution from one port can reduce total radiation through interference.

For shell radius $a$ use the self reaction $(\delta_0-\delta_{2a})/(2a^2)$. For distinct shells of radii $a,b$ at separation $d>a+b$, use density $1/(4abd)$ on $[d-a-b,d-|a-b|]$ and its negative on $[d+|a-b|,d+a+b]$, zero elsewhere. Project the symmetric kernel through $W^T$ and $W$. Apply Trial 142's discontinuous cubic Galerkin method to both ports together. Split delays at slab boundaries and use four Gauss nodes each for delay and overlapping time. Solve all eight current velocity coefficients together, retaining history through delay 9.5625.

Start from rest with mass 1.25, stiffness 0.36 and damping 0.1 per port. Drive with $(1,\pm1)\sum_{j=0}^7 v_j B(t-j)$ using the first column of NumPy default_rng(135).normal(size=(8,2)). Independently solve the continuous frequency equations with $S_i=\sin(\omega a_i)/(\omega a_i)$ and center distances $d_{ij}$.

$$
K_{ii}=S_i e^{-i\omega a_i}/a_i,\qquad
K_{ij}=S_iS_j e^{-i\omega d_{ij}}/d_{ij}\quad(i\ne j),\qquad
Z=i\omega W^T K W.
$$

Add $0.1+i(1.25\omega-0.36/\omega)$ to both diagonal entries of $Z$ before inversion. Reconstruct velocity and radiation reaction by inverse Fourier transform at 512 midpoints per time unit through time 128. Doubling period 1024 and angular cutoff $128\pi$ together changed the joint reference by at most 3.12e-12 relative. Compare the larger relative norm error across the two drives after projecting reaction loads back to functions with the inverse slab mass matrix. Build and march times are separate medians of 15 warm runs with the positive drive prepared in advance.

| Step | Velocity | Reaction | Relative work error through 128 | Build / march (ms) |
|---:|---:|---:|---:|---:|
| 1 | 1.36e-3 | 1.28e-3 | 2.67e-6 | 1.53 / 1.18 |
| 0.5 | 8.83e-5 | 8.53e-5 | 3.85e-8 | 1.57 / 2.26 |
| 0.25 | 5.59e-6 | 5.45e-6 | 3.37e-10 | 1.73 / 4.13 |
| 0.125 | 3.50e-7 | 3.43e-7 | 2.67e-12 | 2.07 / 8.73 |

For a separate work calculation use the angular Gram matrix $G_{ij}=\operatorname{sinc}(\omega d_{ij})$ with unnormalized sinc and $F=\omega\operatorname{diag}(S)W$. The identity $\operatorname{Re} Z=F^T G F$ gives nonnegative continuous radiation work. Integrating this quadratic form over the reference spectrum gave $5.7237815+2.6151969=8.3389784$ for equal drives and $19.3649903-11.9756039=7.3893864$ for opposite drives, grouping the port diagonals and cross terms. These full-period totals agreed with spectral reaction work within 3e-13 before rounding. Work through 128 was 8.338966 and 7.389363.

At every slab end, cumulative input equaled radiation, damping, velocity jump loss and stored energy combined within 7.23e-14. Cumulative radiation stayed positive. Minimum Hermitian eigenvalues of the discrete radiation symbol on an 8192-point Fourier grid were at least -1.39e-16 and the four unforced state spectral radii ranged from 0.9557 to 0.9944. Those discrete tests cover the specified steps and geometry. The shell model prescribes spatial profiles and omits scattering by solid obstacles.

#### 150. What reaches a receiver in the shadow of a half-plane?

Test an ideal stationary half-plane with an infinite straight edge in three dimensions. Use unit speed, omit the common $1/(4\pi)$ and place source and receiver at radii $r=3,R=5$ from the edge with axial separation $z=2$. Measure angles in multiples of $\pi$ from one face. For receiver angle $\theta$ add the Sommerfeld branches at $u=\theta-0.2$ and $\theta+0.2$ with respective weights 1 and $\sigma$. Use $\sigma=+1$ for a rigid face and $-1$ for pressure release. [A Polyakov Formula for Sectors, Section 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC6294191/) gives background on the sector heat kernel. The wave response and numerical checks below concern this experiment.

Set $E=\sqrt{(r+R)^2+z^2}$, $a=2\sqrt{rR}\cos(\pi u/2)$, $d=\sqrt{E^2-a^2}$ and $s=\sqrt{E^2+x^2}$. Each branch has a geometric arrival and a continuum starting at $E=8.246211$.

$$
p_u(t)=\frac{H(a)}{d}B'(t-d)
-\int_0^\infty\frac{a B'(t-s)}{\pi s(a^2+x^2)}\,dx.
$$

At $a=0$ take half the atom and zero integral. Combine signed amplitudes before squaring. At pressure release the ratio of squared norm to the sum of separate squared norms was zero on the face and 0.000454 at angle 0.001.

Check the underlying delay measure independently by replacing $B'(t-s)$ with $s\exp(-s^2/(4\tau))$ at every delay including the atom. Use 256 Gauss points with $x=|a|\tan\psi$ for $0\le\psi<\pi/2$. Compare with the angular mode expansion

$$
e^{-((r-R)^2+z^2)/(4\tau)}
\sum_{n=0}^{160}{}' e^{-b} I_{n/2}(b)\cos(n\pi u/2),
\qquad b=rR/(2\tau),
$$

where the prime halves the constant mode. Maximum absolute discrepancy was 2.11e-15 over $u=0.15,0.55,1,1.4,1.8$ and $\tau=0.5,2,8,32,128$. This tests transformed values. For the time samples compare directly against adaptive integration of the same branch formula in $x$ at relative tolerance 1e-10.

Build 64 taps for each of 32 phases spaced by 1/32. Split at translated spline knots in $y=\log(1+x/|a|)$ and scatter the derivative weights. Times are medians of 11 warm builds. The last three columns use eight Gauss points per interval.

| Receiver / sign | Atom-only relative norm error | Full relative norm error | Worst relative first-tap error | Build (ms) |
|---|---:|---:|---:|---:|
| 0.35 / + | 0.103 | 4.59e-13 | 2.13e-16 | 1.10 |
| 1.6 / + | 1 | 1.54e-11 | 2.97e-9 | 1.08 |
| 1.2001 / − | 1 | 0.00167 | 0.00277 | 1.09 |

Both shadow cases lost all 32 onsets with atoms alone. The full calculation recovered every onset. Near the shadow boundary small $|a|$ stretches the first transformed interval. Dividing each interval into equal panels of width at most one reduced the last case's order-eight norm and first-tap discrepancies to 1.76e-9 and 3.09e-9 in 1.20 ms against a single-panel order-64 calculation. This comparison measures quadrature refinement only.

Diffraction extends to arbitrarily late times. For angle 1.6, positive sign and phase zero, truncate an order-16 response of length 1024. Retaining 16, 64 and 256 taps left relative coefficient norm differences of 0.0253, 7.42e-5 and 5.11e-7 against that finite reference. Streaming 16,384 standard normal samples (NumPy seed 150) in 128 equal blocks with filter state carried forward took 1.44, 1.49 and 1.76 ms respectively as warm medians of 11 runs. Agreement within 2.2e-16 relative to direct convolution with the same taps verifies block continuity. A bounded FIR still approximates the infinite tail, and these coefficient comparisons give no bound on the omitted response beyond tap 1023.

#### 151. Can a finite state carry the infinite diffraction tail?

Keep Trial 150's first $N=32$ taps by composite order-16 integration. Beyond them the spline support lies wholly past the edge arrival. In delay coordinates the continuum density is $-a f(s)/\pi$ with $f(s)=[\sqrt{s^2-E^2}(s^2-d^2)]^{-1}$. Transfer the derivative to this density and convolve with the unit-integral cubic spline $B$ on $[0,4]$. For a direct reference integrate $-a f'(t-v)B(v)/\pi$ with 12 Gauss points per knot span. Halving the order changed phase-zero tails through tap 16383 by at most 5.60e-14 in relative norm over the three cases of Trial 150 and $(0.001,-1)$.

Represent $f(s)=\int_0^\infty e^{-s\lambda}D_d(\lambda)\,d\lambda$ by convolving the inverse transforms of its two factors. The resulting series also covers $d=0$ by continuity.

$$
D_d(\lambda)=\int_0^\lambda I_0(Eu)\frac{\sinh(d(\lambda-u))}{d}\,du
=\lambda^2\sum_{j\ge0}\frac{(E\lambda)^{2j}}{(2j+2)!}
\sum_{m=0}^j\frac{\binom{2m}{m}}{4^m}(d/E)^{2(j-m)}.
$$

Keep $j<80$. Apply the trapezoid rule in log rate with $\lambda_i=\exp(ih)$ for integer indices from $\lfloor\log(\epsilon)/h\rfloor$ through $\lfloor\log(4)/h\rfloor$. At phase $\phi$ use branch weights $c_u$ from Trial 150. The spline transform contributes the fourth power below.

$$
w_i=h\lambda_i^2 e^{-(N-4+\phi)\lambda_i}
\left(\frac{1-e^{-\lambda_i}}{\lambda_i}\right)^4
\sum_u c_u\frac{a_u}{\pi}D_{d_u}(\lambda_i),
\qquad
p(N+n+\phi)\approx\sum_i w_i e^{-n\lambda_i}.
$$

For input $x$ from rest each state obeys $q_i[m]=e^{-\lambda_i}q_i[m-1]+x[m-N]$. Add $\sum_i w_i q_i[m]$ to the head convolution. The benchmark expands this recurrence into matrices for blocks of 128 samples.

**Absolute error over all tail lags.** Set $M=\sum_u|a_u|/\pi$, $L=N-4-E>0$, $C=3/L^4+1/L^3$ and $b=1.35$. Along $z=\lambda e^{\pm ib}$, integrate on the straight segment to $z$. The angular average for $I_0$ and $\sinh(dw)/d=w\int_0^1\cosh(dvw)\,dv$ give $|D_d(z)|\le\lambda^2 e^{E\lambda\cos b}/2$. The spline factor has modulus at most one. At lag $N+n$ the log integrand is bounded by $M\lambda^4 e^{-(L+n)\lambda\cos b}/2$. Integrating against $d\lambda/\lambda$ and summing over $n\ge0$ gives at most $MC\sec^4 b$ per strip edge by integral comparison. Shift the Fourier contour to either edge and sum the nonzero Poisson harmonics. The infinite grid error is at most $MA$ with $A=2C\sec^4 b/(\exp(2\pi b/h)-1)$.

Let $l$ be the first retained rate and $U$ the first omitted upper rate. Sum the omitted terms using $(1-e^{-\lambda})^{-1}\le1+1/\lambda$ and a geometric majorant above $U$. Bounding each inner series coefficient by $j+1$ gives the last term in this per-phase $\ell^1$ error bound for the tested grids.

$$
M\left[A+\frac h2\sum_{p=3,4}\frac{l^p}{e^{ph}-1}
+\frac{h(U^4+U^3)e^{-LU}}{2(1-e^{4h-LU(e^h-1)})}
+(C+A)\frac{2(4E)^{160}}{160!(1-4E/161)}\right].
$$

For $(1.6,+1)$ compare phase zero through tap 16383 and stream Trial 150's noise against FFT convolution with the same head and direct tail. Times are warm medians of 11 runs.

| $h$ / $\epsilon$ | States | Relative tail norm error | Measured $\ell^1$ | Infinite bound | Relative stream error | March (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 0.6 / 1e-4 | 19 | 9.58e-5 | 1.57e-8 | 3.57e-7 | 1.00e-7 | 0.949 |
| 0.4 / 1e-5 | 33 | 4.81e-8 | 9.61e-12 | 3.04e-10 | 5.02e-11 | 0.828 |
| 0.3 / 1e-6 | 52 | 1.43e-11 | 3.53e-15 | 2.59e-13 | 1.50e-14 | 0.860 |
| 0.24 / 1e-7 | 74 | 4.21e-15 | 1.17e-18 | 2.21e-16 | 4.21e-16 | 0.914 |

The 52-state case took 0.899 ms for the head, 0.176 ms for weights across 32 phases and 0.083 ms for one phase's block matrices (270752 bytes). A 256-tap FIR ran in 1.85 ms. Across four cases and 32 phases through tap 1023 the largest per-phase absolute error sum was 3.98e-15. The bound times peak input controls tail output error in exact arithmetic. It excludes head quadrature and roundoff. Relative accuracy eventually fails because a finite sum decays exponentially while the continuum generally decays as $t^{-4}$. At $10^7$ the 52-state shadow response retained only 10.9% of the direct amplitude of magnitude 1.14e-27.

#### 152. Should a moving triangle cache events or pressure?

Reuse Trial 148's two trajectories, grids and arc rule. For each of the seven features fit the inverse of $t_F(s)=s+\operatorname{dist}(0,F(s))$ by a degree-13 Chebyshev polynomial in reception time scaled to $[-1,1]$. Use pairs from $s=2+2\cos(j\pi/13)$ for $j=0,\ldots,13$ and clamp outside the arrival range to the corresponding emission endpoint. Sort these roots with the five spline knots and retain intervals by the same midpoint test. Over 65536 equal increments per arrival range, forward differences drifted from polynomial evaluation by at most 1.02e-13 and the polynomial's arrival residual stayed below 2.31e-14.

For a fixed source, receiver and trajectory, cache the signed pressure itself between consecutive distinct $t_F(j)$ for $j=0,\ldots,4$. Sample the 16 by 24 rule at 18 Chebyshev roots per interval. Divide out $(t-t_{\min})^p$ on the first interval and $(t_{\max}-t)^4$ on the last before fitting, restore the factors at evaluation and return zero outside the open support. Use $p=3$ for rotation and 4 for deformation. These powers depend on the emerging patch geometry.

| Motion | Event setup (ms) | Bisection / fitted cuts (ms) | Integration (ms) | Pressure build / apply (ms) | Relative pressure error |
|---|---:|---:|---:|---:|---:|
| Rotation | 0.248 | 70.4 / 1.50 | 209 | 650 / 0.0465 | 6.28e-10 |
| Deformation | 0.206 | 50.6 / 0.945 | 170 | 202 / 0.0605 | 5.62e-10 |

Times are warm medians of five grids. Fitted cuts changed the standard rule by at most 5.12e-15 in relative norm. Pressure errors use the 32 by 40 rule with bisection. Both caches matched sampled support. With six pressure nodes the deformation error was 1.41e-5 overall and 1.53e-4 at $10^{-5}$ after onset. At 18 nodes the latter fell to 4.74e-10 against the standard rule. On 512 samples spaced by 1/32, rotation minus 0.75 times deformation differed from direct standard integration by 2.52e-9 in relative norm. Caching pressure pays for repeated evaluation of the same field, while event reuse leaves integration available for changed strengths.

Shift the deforming vertices by another $-0.65$ along $y$. Unchecked event and field fits gave relative errors 5.86e-8 and 1.82e-7 against bisection and standard integration. At 65 equally spaced emission times check whether each edge projection falls before or after its endpoints and whether the face projection lies inside. A change triggered bisection and direct integration, reproducing the reference exactly. This sampled guard can miss a brief transition between checks.

#### 153. Which part of the half-plane response is passive?

Distribute the two port velocities over three stationary, disjoint uniform spherical shells clear of the screen. Use unit speed, Trial 150's normalization and cylindrical centres $(r,\theta/\pi,z)=(3,0.2,0),(4,0.7,1),(5,1.45,2)$ with radii $R=(0.5,0.625,0.75)$. Let $Qv$ distribute the entries of $Wv$ over unit-mass shell measures with $W$ having rows $(1,0),(0.5,1),(0,-1)$. Read pressure back with the adjoint $Q^*$.

For the nonnegative self-adjoint exterior Laplacian $L=-\Delta$ with finite energy at the edge and homogeneous Neumann or Dirichlet faces, the complete impedance is analytic for $\operatorname{Re}s>0$ and satisfies

$$
Z(s)=4\pi Q^*s(s^2+L)^{-1}Q,\qquad
\operatorname{Re}\frac{s}{s^2+\lambda}
=\frac{(\operatorname{Re}s)(|s|^2+\lambda)}{|s^2+\lambda|^2}\ge0
\quad(\lambda\ge0).
$$

Integrating against the nonnegative spectral measure of each smoothed drive proves nonnegative real work. Shell averaging is a bounded trace on the energy space with the inhomogeneous $H^1$ norm, so the same inequality passes to the shell limit by duality. This positive-real property covers the complete continuous response. The shells prescribe sources and introduce no additional solid boundaries.

At $s=ik+0^+$ evaluate Trial 150's delay measure with $e^{-ik t}$ at each delay. Multiply each regular centre pair by $S_i S_j$ with $S_j=\sin(kR_j)/(kR_j)$ from spherical averaging. Replace the singular direct self term by $S_j e^{-ikR_j}/R_j$, retain the reflected and edge terms and project the resulting matrix $G$ as $ikW^T G W$. Integrate the edge on $x=|a|e^{-i\pi/4}(e^y-1)$ with 24 Gauss points on each of 12 unit intervals from zero. Check against real delays $t=E+u^2$ for $0\le u\le1$ and adaptive sine and cosine integration in $t-E$ beyond one, with absolute tolerance 1e-13.

Independently construct rows indexed by $n=0,\ldots,88$ and 64 Gauss nodes $\alpha$ on $[0,\pi]$ with weights $w_\alpha$. For $\nu=n/2$ use $T_\nu(\theta)=\cos(\nu\theta)$ for rigid faces and $\sin(\nu\theta)$ for pressure release. Divide the constant mode by $\sqrt2$. Form the outgoing amplitudes

$$
F_{n,\alpha}=\sqrt{w_\alpha\sin\alpha}
\left[k S_j J_\nu(kr_j\sin\alpha)T_\nu(\theta_j)
e^{ikz_j\cos\alpha}\right]_{j=1}^3 W.
$$

For $k=0.05,0.1,0.25,0.5,1,2,3,4$ and both signs, maximum entry discrepancies were 5.85e-15 or less in impedance, 8.39e-15 radians in phase and 7.11e-15 between $\operatorname{Re}Z$ and $\operatorname{Re}(F^*F)$. The minimum full resistance eigenvalue was 1.09e-4. Warm medians of 11 rigid sweeps were 0.135 ms for atoms, 0.913 ms including the edge and 25.7 ms for the modal Gram calculation.

At $k=0.1$ with rigid faces, compare $\operatorname{Re}(v^*Zv)$ with $\|Fv\|^2$. They agreed within 1e-13. The signed contributions to reaction work show why neither geometric arrivals nor diffraction alone have a passivity guarantee.

| Drive $v$ | Atoms | Edge correction | Complete work | Port diagonals alone |
|---|---:|---:|---:|---:|
| $(1,1)$ | 0.08194 | -0.04040 | 0.04154 | 0.03161 |
| $(1,i)$ | 0.04329 | -0.01169 | 0.03161 | 0.03161 |
| $(1,-1)$ | 0.00464 | 0.01703 | 0.02167 | 0.03161 |
| $(1,-2)$ | -0.02723 | 0.05586 | 0.02863 | 0.04850 |

The same diagonal estimate misses both constructive and destructive interference. The continuous proof gives no passivity guarantee for truncated time filters or moving boundaries.

#### 154. How many exchanges recover mutual influence on A04 and A05 geometry?

At 440 Hz use $c=343$ m/s and $\rho=1.204$ kg/m³. Compare simultaneous local pressure updates with a dense LU solve of the same exterior collocation equations. Let $S,D$ be single and source-normal double layers of $e^{-ik r}/(4\pi r)$, $k=\omega/c$, with boundary and microphone rows labelled $b,m$. For prescribed normal velocity columns $V$ and panel areas $a$, form

$$
A=\tfrac12 I-D_b,\quad B=i\omega\rho SV,\quad AP=B_b,\quad
Z=V^T\operatorname{diag}(a)P,\quad H=B_m+D_mP.
$$

Factor the two diagonal blocks once. Start each block with its own sources only, $P_i^0=A_{ii}^{-1}i\omega\rho S_{ii}V_i$. Each exchange uses $P_i^{q+1}=A_{ii}^{-1}(B_i-A_{ij}P_j^q)$ for the other block $j$. Always include both direct source fields at each microphone. Exchanges count algebraic iterations at one frequency.

**A04.** Split an axisymmetric plate and disc into separate blocks with one axial translation per body projected onto the outward normals. Place microphones on axis at $z=\pm0.3$ m. In millimetres the plate profile follows $(r,z)=(0,0),(86,0),(90,4.5),(102.5,21.5),(102.5,22.3),(101.6,23),(100,22.4),(91,8.5)$ then 186 equally spaced radii from 87.5 to zero at

$$
z=5+0.18\min(1,r/5,(87.5-r)/4)\sin(34\pi r/103).
$$

Raise the disc profile $(0,0),(7.5,0),(8.5,1),(8.5,5.2),(18.5,5.2),(22,6.1),(22,7.4),(21.2,8.2),(0,8.2)$ by 5.3 mm. Subdivide each segment of length $l$ in mm into $m\lceil l/1.5\rceil$ pieces for $m=2,4$. Integrate the static ring kernel analytically in azimuth by complete elliptic integrals and with ten Gauss points per half segment using squared distance parameter from the midpoint. Correct the static double-layer diagonal to row sum $-1/2$. Maximum pre-correction residual fell from 1.24e-5 to 2.74e-7. Use midpoint meridional sampling and 20 Gauss points over half a revolution for the dynamic remainder.

**A05.** Split the driven top from rigid sides and back. Use the A05 soundbox outline and full thickness, with uniform top and vent velocity columns and microphones at $z=\pm0.3$ m through the vent centre from a top at zero. The vent is a driven patch closing the exterior mesh. For $m=1,2$ use $64m$ outline and $12m$ vent vertices plus the vent centre. Delaunay triangulate with interior pitch $h=24/m$ mm from $(-90,-260)$ mm, keeping grid points more than $0.32h$ inside the outline and outside the vent by the same margin. Classify triangles by centroid, reverse the top for the back and connect with $3m$ wall layers. Use the existing exterior triangle operators without a reflecting wall. Maximum edge lengths were 42.9 and 26.0 mm.

On the finer meshes the following relative errors use Frobenius norms against direct solves, except for the single cross entry and the second microphone response column $H_{:,2}$. Residuals are relative to $\|B_b\|$.

| Geometry / exchanges | Residual | $Z$ | $Z_{12}$ | $H$ | $H_{:,2}$ |
|---|---:|---:|---:|---:|---:|
| A04 / 0 | 11.9 | 0.0238 | 1 | 0.00844 | 8.08 |
| A04 / 16 | 0.146 | 0.00158 | 0.0592 | 1.16e-4 | 0.113 |
| A04 / 64 | 0.00327 | 3.49e-5 | 0.00131 | 2.55e-6 | 0.00248 |
| A05 / 0 | 0.316 | 0.310 | 0.333 | 0.235 | 0.208 |
| A05 / 16 | 3.50e-5 | 3.96e-5 | 4.26e-5 | 3.76e-5 | 3.29e-5 |
| A05 / 32 | 4.39e-9 | 4.98e-9 | 5.36e-9 | 4.73e-9 | 4.15e-9 |

The A04 disc column error rose from 0.275 after one exchange to 2.27 after two. Even after 64 exchanges the smallest Hermitian resistance eigenvalue was 2.11e-7 against 1.38e-7 directly. On A05 the first exchange changes the passive block while both drives and load projections occupy the top, so impedance first changes at exchange two.

| Geometry / block sizes | Assembly (s) | Direct (ms) | Local setup (ms) | 16 / 64 exchanges (ms) |
|---|---:|---:|---:|---:|
| A04 / 566 + 72 | 1.52 | 14.4 | 10.3 | 7.45 / 27.9 |
| A04 / 1132 + 144 | 6.21 | 94.1 | 68.2 | 39.0 / 145 |
| A05 / 180 + 564 | 0.186 | 21.2 | 10.4 | 10.0 / 37.4 |
| A05 / 604 + 2140 | 2.31 | 864 | 423 | 164 / 674 |

These single-run times exclude diagnostics from exchange costs. Both methods assembled the full dense operators. On fine A05, setup plus 16 exchanges took 587 ms. On fine A04, setup plus 64 took 213 ms, over twice the direct solve time.

Direct residuals stayed below 1.36e-14. Comparing coarse with fine direct solutions gave relative changes in $Z,Z_{12},H,H_{:,2}$ of 0.000447, 0.0108, 0.000221, 0.0124 for A04 and 0.0173, 0.0239, 0.00965, 0.0311 for A05. Fine-mesh reciprocity defects $\|Z-Z^T\|/\|Z\|$ were 7.01e-6 and 6.49e-4 respectively. A small aggregate iteration error can conceal a weak channel, and two meshes only measure sensitivity to refinement. These prescribed drives omit contact, elastic response and cavity dynamics. The results establish neither broadband convergence nor accuracy against the physical objects.

#### 155. Can a reduced solve recover weak channels faster?

Repeat Trial 154 on the fine meshes. Eliminate the larger block $i$ and solve for the smaller block $j$ (A04 disc or A05 top). With the same diagonal LU factors, define

$$
f(y)=A_{ii}^{-1}(B_i-A_{ij}y),\qquad
g(x)=A_{jj}^{-1}(B_j-A_{ji}x),\qquad
c=g(f(0)).
$$

Apply GMRES to the Schur complement in the form $y-g(f(y))+c=c$. Adding $c$ on the left removes the constant part of the affine round trip so the operator is linear. Divide each column of the unknown and right side by the norm of its full boundary forcing, flatten both drives into one vector and start from the scaled independent solution. Undo scaling before each round trip and rescale its output. Recover $x=f(y)$ at the end. Each operator application uses both local solves. Allow one cycle of 32 steps at relative tolerance 1e-8.

Times below are single runs including factorization and local initialization where applicable. Exclude the common dense assembly (6.16 s for A04 and 2.34 s for A05) and diagnostics. Compare with full LU using Trial 154's relative errors, the largest relative boundary residual across drives and the relative error in the smallest Hermitian resistance eigenvalue.

| Geometry / method | Solve (ms) | Worst residual | $Z_{12}$ | $H_{:,2}$ | Minimum eigenvalue error |
|---|---:|---:|---:|---:|---:|
| A04 independent | 67.7 | 12.8 | 1 | 8.08 | 399 |
| A04 Jacobi 64 | 212 | 0.00702 | 0.00131 | 0.00248 | 0.522 |
| A04 GMRES 12 | 106 | 7.90e-9 | 2.16e-10 | 1.84e-10 | 3.08e-6 |
| A04 direct | 93.6 | 1.42e-14 | 0 | 0 | 0 |
| A05 independent | 426 | 0.316 | 0.333 | 0.208 | 0.765 |
| A05 Jacobi 32 | 760 | 4.40e-9 | 5.36e-9 | 4.15e-9 | 7.79e-11 |
| A05 GMRES 7 | 543 | 2.96e-10 | 1.24e-10 | 5.29e-11 | 4.14e-9 |
| A05 direct | 841 | 3.05e-16 | 0 | 0 | 0 |

GMRES recovered the impedance matrices to relative errors 6.83e-12 and 2.60e-11. Full LU was fastest among the accurate A04 solves. A05 saved about 298 ms against full LU. The reduced residual tolerance alone cannot certify a weak observable. Tightening to 1e-10 took 14 and eight steps and reduced the respective minimum eigenvalue errors to 7.51e-9 and 5.00e-10. All comparisons share the same mesh and assembly errors.

#### 156. How many frequencies pay for a shared boundary pressure fit?

On Trial 154's fine A05 mesh (2744 panels), add six incident plane waves to the two drives. With $x=if/440$, $K=2\pi\,440/c$, append $\exp[-Kx(c_i-\bar c)\cdot u]$ to the boundary forcing at centroid $c_i$ for the six signed Cartesian unit vectors $u$. Use the mean centroid $\bar c$. Evaluate only the scattered microphone pressure $D_mP$ for incidence. Keep both terms of $H$ for the drives.

Expand in powers of $x$ at zero. Multiply static single-layer quadrature terms by $(-Kr)^j/j!$ and double-layer terms by $(1-j)(-Kr)^j/j!$. Include the radial integral factor $1/(j+1)$ on single-layer self terms. The drive forcing is $Kx\rho c S_bV$. Reuse one real factorization for all $M$ coefficients and fit one real denominator across panels and inputs $h$.

$$
P_j=A_0^{-1}\left(B_{b,j}+\sum_{\ell=1}^jD_{b,\ell}P_{j-\ell}\right),\qquad
q_0=1,\quad \deg q=\lfloor d/2\rfloor,\quad
\min_q\sum_{j=d}^{M-1}\sum_h
\frac{\|(q*P)_{j,:,h}\|_2^2}{\|P_{j,:,h}\|_2^2},\qquad
\widehat P(x)=\frac{\sum_{j=0}^{d-1}(q*P)_jx^j}{q(x)}.
$$

Here $*$ convolves coefficients. Compare with fresh complex LU at 110, 220, 330, 440, 550, 660 and 880 Hz. Errors below are relative at 440 Hz. Use the worst column for boundary residual and scattered microphone error, the Frobenius norm for $Z$ and Trial 155's minimum resistance eigenvalue.

| $M,d$ | Moments + fit (s) | Residual | $Z$ | $Z_{12}$ | Vent $H$ | Scattered $H$ | Minimum eigenvalue |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6, 4 | 3.020 + 0.003 | 0.0647 | 0.0363 | 0.0503 | 0.0318 | 0.0659 | 0.184 |
| 8, 6 | 3.715 + 0.004 | 0.0114 | 0.00953 | 0.0121 | 0.00756 | 0.0130 | 0.0816 |
| 12, 8 | 5.061 + 0.012 | 0.000880 | 0.000691 | 0.000929 | 0.000580 | 0.00100 | 0.0120 |
| 20, 14 | 8.191 + 0.032 | 9.08e-7 | 1.20e-7 | 2.77e-7 | 2.79e-7 | 4.13e-7 | 2.79e-5 |

With one OpenBLAS thread, direct assembly, receiver kernels, factorization and eight solves took 3.08–3.28 s per frequency. Exclude imports, geometry and accuracy diagnostics. The longest fit includes reporting roots. At 440 Hz its pressure evaluation averaged 165 µs over 50 calls and receiver kernels plus $H,Z$ and the eigenvalue took another 605 µs using cached geometry. Cold cost thus breaks even around three frequencies for this fit. Its 2,458,624-byte numerator hides a construction cost of 19 dense history matrices alone occupying 1.14 GB.

At 880 Hz the longest fit's residual reached 0.00292, scattered error 0.00537 and eigenvalue error 0.00905. The shortest fit missed the minimum eigenvalue by 93% even at 110 Hz. These checks cover only the eight inputs on the same mesh. Moving receivers requires new geometry factors and outgoing kernels. The longest fit is improper and has an unstable pole at $x=+8.4794$. Even fitting a degree-six denominator with six numerator coefficients and 16 moments on the coarse mesh gave poles at $3.917\pm1.125i$. Use these fits only for frequency queries. Sampled positive resistance gives no stability or passivity guarantee for feedback.

#### 157. When can axial multipoles replace direct exchange?

Use Trial 154's fine A04 at 440 Hz. Shift the disc up by 0.30 m for a separated control and also test its original position. Keep both microphones fixed. Choose axial centres at 7.5 mm and 9.4 mm plus the disc shift respectively. The enclosing radii are 103.56 and 22.25 mm. Replace both directions of cross-body $S,D$ while retaining the original self blocks and microphone rows.

For degree $L$ use modes $F_n(r)P_n(\cos\theta)$ through $n=L$ with Legendre polynomial $P_n$. Use regular $j_n(kr)$ and outgoing $-k[y_n(kr)+ij_n(kr)]$ radial functions. For the static correction use $r^n/(2n+1)!!$ and $(2n-1)!!/r^{n+1}$ respectively. Integrate source modes for $S$ and their outward normal derivatives for $D$ with ring area weight. Combine midpoint wave moments with six-point Gauss static moments minus midpoint static moments to match the reference quadrature split.

For centre separation $R$ couple regular plate mode $\ell$ to regular disc mode $m$ using outgoing radial function $F_p$ and transpose for reverse exchange.

$$
T_{\ell m}=\frac{(2\ell+1)(2m+1)}{4\pi}
\sum_{p=|\ell-m|}^{\ell+m} i^{m-\ell+p}(2p+1)F_p(R)
\frac12\int_{-1}^1 P_\ell(u)P_m(u)P_p(u)\,du .
$$

Keep even $\ell+m+p$ only, use $2L+1$ Gauss points and retain only $p=\ell+m$ for the static part. At the original separation of 1.9 mm the enclosing spheres overlap. Whole-body translation already gave relative double-layer errors above 1e12 at degree four. Instead expand around the disc alone. Pair regular disc modes with outgoing plate modes weighted by $(2n+1)/(4\pi)$ when both plate segment endpoints lie farther than the disc radius divided by 0.55 from its centre. This selects 685 segments and leaves 447 for direct exchange with all 144 disc segments.

| Geometry / degree | Factor setup (ms) | Direct / factored (µs) | Stored entries | Relative $Z_{12}$ | Relative $H_{:,2}$ | Relative minimum eigenvalue |
|---|---:|---:|---:|---:|---:|---:|
| Separated / 8 | 13.4 | 185 / 56.2 | 45936 | 5.74e-5 | 5.97e-8 | 1.86e-7 |
| Separated / 16 | 31.8 | 194 / 86.5 | 86768 | 3.20e-9 | 3.56e-12 | 5.88e-11 |
| Original / 4 | 6.11 | 192 / 102 | 145316 | 0.00406 | 0.0527 | 0.470 |
| Original / 16 | 18.8 | 192 / 129 | 185108 | 2.08e-6 | 2.73e-5 | 1.46e-6 |
| Original / 24 | 32.5 | 191 / 147 | 211636 | 2.74e-9 | 3.48e-8 | 8.39e-7 |

**Application time and storage cover only the two cross-body $D$ products** on two pressure columns, including direct near terms. Dense storage is 326016 entries. Times are medians of 21 calls after warmup. Factor setup excludes direct near assembly. With dense blocks already available, the original degree-16 case would need roughly 300 applications to recover setup. Accuracy checks reconstructed dense blocks and solved the full system. No complete solve speedup was measured.

At original degree 16, imposing the reference first-microphone null with drive $(-H_{12}/H_{11},1)$ left leakage of 2.27e-5 relative to $|H_{12}|$. The minimum eigenvalue error rose to 1.22e-5 at degree 20 despite lower $H_{:,2}$ error. Check weak combinations separately. The cutoff was tested only on this axisymmetric geometry at one frequency.

#### 158. What must a moving reflection carry back to the source?

Use a dimensionless scalar wave with unit speed, zero history and length $L(t)=1+vt$ through $T=28$. Drive the left end with $d(t)=\sin^2(\pi t/6)[\sin(6\pi t)+0.4\sin(14.5\pi t)]$ on $[0,6]$ and zero elsewhere. For a return at time $t$, solve $s+L(s)=t$ for the reflection time. The launch time $\tau$ and gain $g$ determine the returning wave $b$ and outgoing wave $a$.

$$
\tau(t)=s-L(s)=gt-\frac{2}{1+v},\quad
g=\frac{1-v}{1+v},\qquad
b(t)=-g\,a(\tau(t)),\qquad a(t)=d(t)-b(t).
$$

Measure force $a-b$ and microphone signal $a(t-0.2)+b(t+0.2)$. At rate $N$ samples per unit time, read the four stored samples from one before through two after the floor of the fractional index using cubic Lagrange interpolation. Push the current outgoing sample after all reads. Reserve $\lceil2N\max L\rceil+5$ slots. Compare against the image sum $a(t)=\sum_{m\ge0}g^m d(g^mt+(g^m-1)/v)$ until launch times become negative, using $t-2m$ at rest.

$$
W_s=\int_0^T(a^2-b^2)\,dt,\qquad
W_m=\int_0^T-2vg\,a(t-L(t))^2\,dt,\qquad
E(T)=\int_0^{L(T)}[a(T-x)^2+b(T+x)^2]\,dx .
$$

The approaching wall adds energy. Reference $(W_s,W_m,E)$ was $(0.575766,0.705651,1.281417)$ at $v=-0.02$ and $(0.736163,-0.247818,0.488345)$ at $+0.02$. Doubling spatial intervals from 32768 to 65536 changed image energy by less than 1e-9. Reference work at rate 2048 closed within 1e-8 relative. Below, use relative trace norms and signed $(W_s+W_m-E_{\rm ref})/E_{\rm ref}$ with trapezoidal integration.

| $v$ | Rate | Slots | Force | Microphone | Balance |
|---|---:|---:|---:|---:|---:|
| −0.02 | 64 | 133 | 0.0744 | 0.0711 | −0.0329 |
| −0.02 | 256 | 517 | 0.000374 | 0.000360 | −0.000178 |
| −0.02 | 512 | 1029 | 2.37e-5 | 2.38e-5 | −1.08e-5 |
| +0.02 | 64 | 205 | 0.00574 | 0.00841 | 0.00316 |
| +0.02 | 256 | 804 | 2.35e-5 | 3.43e-5 | 1.67e-5 |
| +0.02 | 512 | 1603 | 1.48e-6 | 2.25e-6 | 9.28e-7 |

At rate 256 both runs reproduced the shorter run through time seven bit for bit. First nonzero returns at 1.96094 and 2.04297 followed $2/(1-v)$ by at most one sample. Linear interpolation raised microphone errors to 0.0282 and 0.00708 respectively. Using the current length in $\tau=t-2L(t)$ while retaining gain raised them to 1.14 and 1.15. Keeping exact delay with unit gain gave 0.360 and 0.258. Both reflection time and gain matter. The approaching run at rate 256 took 16.9 ms median over seven runs after warmup, excluding reference and diagnostics. This tests one prescribed scalar reflection path.

#### 159. Does repeated reversal accumulate interpolation error?

Manufacture a clock $F(q)=q+0.18\sin(2\pi q/5)$ with $J=F'$. Define the wall parametrically by $s=[F(q)+F(q-2)]/2$ and $L(s)=[F(q)-F(q-2)]/2$. The length ranges from 0.82881 to 1.17119 and peak speed is about 0.216. With Trial 158's drive, the return at $t=F(q)$ comes from $F(q-2)$. For $A(q)=J(q)a(F(q))$ this gives

$$
g(t)=\frac{1-L'(s)}{1+L'(s)}=\frac{J(q-2)}{J(q)},\qquad
A(q)=J(q)d(F(q))+A(q-2).
$$

Compare two recurrences through time 400. On a uniform physical grid solve for reflection time by Newton iteration and interpolate each delayed return. On a uniform clock grid shift $A$ by exactly $2N$ samples, then interpolate $A$ at $F^{-1}(t)$ and divide by $J$ for physical observations. For an independent reference sum $J(u)d(F(u))$ at $u=q\bmod 2+2i$ for $i=0,1,2,3$ with $u\le q$, then divide by $J(q)$. Over 50001 clock points the computed launch times and gains matched the clock identities within 3e-13 and the reference recurrence closed within 1e-10. Native clock samples agreed within 3.65e-12 across rates 64 to 512.

Use Trial 158's work integrals with instantaneous wall speed and gain at integration time. Reference energy at times 10 and 400 agreed within 1e-10 at 1.245381195. Doubling 16384 spatial intervals changed final energy by less than 1e-9. **Drift** compares equal phases via $E_{\rm num}(400)/E_{\rm num}(10)-1$. **Closure** measures $(W_s+W_m-E_{\rm num}(400))/E_{\rm ref}(400)$. Microphone columns give relative errors over the first and last ten time units.

| Grid / interpolation | Rate | Relative force | First mic | Last mic | Drift | Closure |
|---|---:|---:|---:|---:|---:|---:|
| Physical / linear | 256 | 0.0990 | 0.00338 | 0.172 | −0.208 | 0.271 |
| Physical / cubic | 256 | 0.000788 | 2.06e-5 | 0.00148 | −0.000992 | 0.00135 |
| Clock / cubic | 256 | 5.79e-6 | 6.12e-6 | 6.42e-6 | 6.22e-15 | −2.28e-5 |
| Physical / cubic | 512 | 4.87e-5 | 1.52e-6 | 9.19e-5 | −5.84e-5 | 7.99e-5 |
| Clock / cubic | 512 | 3.63e-7 | 3.95e-7 | 4.11e-7 | 6.22e-15 | 5.25e-9 |

The clock avoids repeated interpolation inside the recurrence. At rate 64 it repeated with drift below 6.1e-15 while closure was −0.00192. Reconstruction and work quadrature still matter. The experiment supplies the clock by construction and evaluates traces offline with two extra time units for observation. It establishes neither a clock for arbitrary motion nor real-time cost.

#### 160. Can the trajectory generate its own clock?

Keep Trial 158's drive and observables. Starting at launch time $u$, solve $s-L(s)=u$ by five Newton steps from $u+1$. For positive length and $|L'|<1$, the return map $F$ preserves order in exact arithmetic.

$$
F(u)=s+L(s),\qquad g=1/F'(u)=\frac{1-L'(s)}{1+L'(s)},\qquad
a(F(u))=d(F(u))+g\,a(u).
$$

Place $\lceil NF(0)\rceil$ uniform nodes on $[0,F(0))$ with $a=d$. Advance whole blocks by $F$, retaining adjacent blocks for four-point cubic Lagrange reads on the nonuniform times. Only observations use interpolation. Check against backward rays by iterating $s=t-L(s)$ twenty times from $t-1$ at each bounce and summing the drive weighted by cumulative gain back to zero history. Both flight equations had absolute residuals below 2e-13.

For $L(s)=1+0.09\sin(1.2s)+0.06\sin(\sqrt2s)$ through time 400, compare relative trace norms on 32769 uniform samples. Use Trial 159's closure with trapezoidal work at rate $N$ and 16384 spatial intervals. Reference energy was 0.9925633623 and halving the spatial resolution changed it by 2.32e-11 relative.

| Rate | Nodes per block | Force | Microphone | Last ten mic | Closure |
|---:|---:|---:|---:|---:|---:|
| 64 | 147 | 0.00107 | 0.00126 | 0.00133 | 1.82e-4 |
| 128 | 294 | 6.89e-5 | 8.09e-5 | 8.66e-5 | 9.19e-6 |
| 256 | 588 | 4.32e-6 | 5.12e-6 | 5.46e-6 | 2.02e-6 |
| 512 | 1176 | 2.72e-7 | 3.19e-7 | 3.48e-7 | 6.29e-9 |

At rate 512, doubling work resolution changed closure to -9.62e-9. At rate 256 the node gaps ranged from 0.00260 to 0.00470. Switching to $L(s)=1+0.04\sin(\pi s)$ spread gaps from 9.08e-6 to 0.7684 by the time-48 diagnostic. Over 49153 samples on $[47.7,48.3]$ the reference outgoing peak was 515.98 and relative trace error was 0.000372. Extending queries from time 24 to 48 preserved the prefix exactly. Yet wall work through 48 rose from 129.46 to 279.62782 when only the physical integration rate increased from 256 to 32768. The three-block ordering check detected a floating-point collision at block start 194. Prescribed motion and offline reads allow lookahead here. The construction gives no general sampling guarantee.

#### 161. Can a reciprocal passive model retain the weak A05 channel?

Use Trial 154's 2744-panel A05 system with two drives. Train on nine dense solves from 55 through 935 Hz spaced by 110 Hz. Reserve the eight midpoints for testing. Separate the raw collocation impedance $Z$, its reciprocal part $Z_r=(Z+Z^T)/2$ and its power matrix $R(Z)=(Z+Z^*)/2$, where $*$ denotes conjugate transpose. Let $S$ be diagonal with entries 100 times the integrated drive columns (3.42329452 and 0.20995401). Fit $Y^{-1}$ to $T=S^{-1}Z_rS^{-1}$ with $s=if/1000$.

$$
Y=\frac{MM^T}{s}+gg^T+\frac{sHH^T}{1+s\tau}
+sV_o^T(s^2I+sD_o^TD_o+\Omega^2)^{-1}V_o,\qquad
\widehat Z=SY^{-1}S.
$$

Use real lower triangular $M,H,D_o$, diagonal $\Omega$, $g=\alpha MM^T\mathbf1$ and square the relaxation parameter to obtain $\tau$. For each frequency whiten the real residual on both sides by $(\Re T)^{-1/2}$ and divide the imaginary residual by $\|T\|_F$. Minimize the stacked entries by Levenberg–Marquardt. For $Q=T(55)^{-1}$ start with $MM^T=-0.055\Im Q$ by Cholesky and choose $\alpha$ so $g_1=\sqrt{\Re Q_{11}}$. Initialize the lower triangle of $H$ by $(0.35,-0.1,0.2)$, $\tau=0.4^2$, each oscillator row by $(0.5,-0.2)$, frequencies by $0.8+0.4j$ starting at $j=0$, and $D_o=I$.

Five coupled oscillators reached the 800-evaluation cap at half squared residual 1.48e-8. The 14-state realization had a slow pole at -0.0004403 per second. Set the smallest absolute oscillator frequency (0.0002365) to zero and drop its decoupled position, keeping the velocity. The rightmost remaining pole had real part -2645 per second. The maximum absolute transfer discrepancy between this 13-state realization and the zeroed formula was 1.58e-14. Maximum midpoint relative Frobenius error against $Z_r$ was 0.0465 with two oscillators, 0.00012441 with five and 0.00012444 after projection.

For a passivity certificate use $\dot x=Ax+Bu$, $y=Cx+Du$ in energy coordinates. With $r=2\pi\,1000$, split the unprojected state as $(p,h,q,v)$ and solve for internal effort $e$.

$$
Su=(gg^T+HH^T/\tau)e+\sqrt r(Mp-Hh/\tau+V_o^Tv),\qquad y=Se,
$$
$$
\dot p=\sqrt r M^Te,\quad \dot h=(\sqrt r H^Te-rh)/\tau,\quad
\dot q=r\Omega v,\quad \dot v=\sqrt r V_oe-r\Omega q-rD_o^TD_ov.
$$

Taking the state inner product gives $d(\|x\|^2/2)/dt=u^Ty-\|Lx+Ju\|^2$ with loss components $g^Te$, $(H^Te-\sqrt r h)/\sqrt\tau$ and $\sqrt r D_ov$. The same identity holds after deleting the isolated coordinate. Maximum absolute entries of $A+A^T+2L^TL$, $B-C^T+2L^TJ$ and $D-J^TJ$ were 1.49e-11, 2.28e-13 and 4.45e-16. Symmetry follows from the admittance formula.

Independently integrate radiated power from the same boundary solution $P$. For each unit direction $n$, average $e^{ikn\cdot x}$ at the three midpoints between each panel's centroid and vertices, then multiply by panel area to form row $a_n$. With panel normals $\nu_i$ set $b_{n,i}=a_{n,i}(n\cdot\nu_i)$.

$$
h_n=\frac{ik}{4\pi}(\rho c\,a_n V+b_n P),\qquad
G=\int h_n^*h_n\,d\Omega/(\rho c).
$$

Use 12 Gauss points in polar cosine and 24 uniform azimuths. Reducing to 8 by 16 changed worst relative power by at most 1.32e-7 over all 19 frequencies including 990 and 1320 Hz. For reference power $R_0>0$, measure worst power error by $\|R_0^{-1/2}(R(\widehat Z)-R_0)R_0^{-1/2}\|_2$. Weak error compares minimum eigenvalues. The Gram row compares only power matrices.

| Midpoint reference | Max relative Frobenius | Max relative weak | Max relative power |
|---|---:|---:|---:|
| Reciprocal impedance | 0.00012444 | 0.00011667 | 0.00011690 |
| Raw impedance | 0.000341 | 0.4077 | 1.1655 |
| Far-field Gram | 0.00542 | 0.00459 | 0.00993 |

At 110 Hz symmetrization alone gave 1.16565 worst relative power error against raw data. At 55 Hz the raw minimum was -8.25e-7, precluding relative whitening there. Reciprocal, fitted and far-field minima were 2.29251e-7, 2.29264e-7 and 2.29030e-7. Angular refinement shares the boundary discretization error. At 1320 Hz raw relative impedance error reached 0.0114. These checks establish continuous-time passivity and sampled agreement within this band, with no guarantee of fit optimality or extrapolation accuracy.

The nine training solves took 28.25 s and fitting with realization and projection took 2.23 s. Dense state matrices $A,B,C,D$ used 1800 bytes. A 440 Hz transfer solve averaged 9.75 microseconds over 5000 calls. This measures frequency queries only.

#### 162. How can two different clocks share a lossless junction?

Use two manufactured return paths on unit blocks $k=0,\ldots,399$. Each path transports the same coordinate $x\in[0,1]$ from block $k-2$ to $k$. For path $i$ set physical time to $k+t_i(x)$, with $J_i=t_i'$ and

$$
t_i=x+c_i(k)\sin^2(\pi x)/\pi,\qquad
(c_1,c_2)=(0.045\cos(2\pi k/3),0.035\sin(2\pi k/5)).
$$

Store $A_i=J_i a_i$ for outgoing trace $a_i$, starting with zero history. The incoming trace is $-A_{i,k-2}/J_{i,k}$. In physical time scatter with $S=2vv^T-I$, $v=(\sqrt{0.8},\sqrt{0.2})^T$, then add Trial 158's drive to path one. For a reference invert the current map with five Newton steps and read the previous physical trace by ten-point Lagrange interpolation. Doubling uniform intervals per block from 1024 to 2048 changed the common-grid traces by 3.83e-11 relative. Final reference energy was 0.8401468942.

Use $n$ and $5n/4$ Gauss nodes on the two paths. Multiply incoming traces by $r_i=\sqrt{w_iJ_i}$ for Gauss weights $w_i$ on $[0,1]$. Form frames $U_i$ by QR with positive diagonal on the first $m$ Legendre columns at $2t_i-1$, weighted by $r_i$. Precompute all 15 block phases. For stacked weighted inputs $b$ define

$$
Q=\begin{bmatrix}v_1U_1\\v_2U_2\end{bmatrix},\qquad
z=2Q(Q^Tb)-b.
$$

Since $Q^TQ=I$, scattering preserves the sum of squared norms, including components outside the shared frames. Add weighted drive $d_w$ to $z$, charge source work $d_w^T(2z+d_w)$ and multiply each output by $J_i/r_i$ for storage. Charge motion the difference between arriving and departing squared norms for each flight arriving through block 400. Final energy combines outgoing block 399 and incoming block 400.

Reconstruct stored traces in the native Legendre basis, divide by $J_i$ and integrate physical trace errors at twice the node counts. Closure below uses native quadrature and reference energy as denominator. Setup and median of seven warm runs exclude reference and reconstruction.

| $n,m$ | Relative trace | Last ten | Relative final energy error | Closure | Setup / run (ms) |
|---|---:|---:|---:|---:|---:|
| 32, 24 | 0.129 | 0.136 | -0.00852 | 3.07e-14 | 4.98 / 8.27 |
| 64, 48 | 0.000954 | 0.00187 | -5.02e-7 | 2.89e-14 | 10.36 / 9.20 |
| 96, 72 | 0.000219 | 0.000621 | -3.07e-8 | 2.67e-14 | 17.38 / 9.86 |
| 160, 120 | 2.77e-5 | 9.66e-5 | -4.64e-9 | 1.32e-16 | 42.54 / 13.79 |

At the finest setting tripling the nodes gave last-ten error 9.6580e-5. At the coarsest, recomputing motion and energy on doubled nodes gave closure 1.27e-7. As a control keep the exact diagonal entries of $S$ on all modes but transfer only cross terms through $U_iU_j^T$. At $(96,36)$ this reduced trace error from 0.00494 to 0.00390 while losing 2.62e-5 of energy in absolute units. At $(96,24)$ it lost 0.0847. Norm preservation alone cannot certify the waveform.

#### 163. Is the late error accumulated timing drift?

Hold Trial 162's node counts at 96 and 120. Project the reference directly onto the shared physical-time basis with 384 Gauss nodes. For 72 columns, the relative projection residual over ten-block windows beginning at 0, 90, 190, 290 and 390 grew from 7.16e-14 through 1.55e-6, 3.08e-5 and 0.000149 to 0.000419. Doubling the quadrature gave the same last value to six significant digits. The band $0.4<|2t-1|<0.8$ contained 88.3% of the last window's squared residual.

Restart at block 390 by replacing both preceding blocks with sampled reference histories. The first block already had 0.000635 relative error. Over the last ten blocks, fitting one small time shift per path per block explained only 2.93e-7 of the uninterrupted squared error. Compute this fraction by summing $\langle e,y'\rangle^2/\langle y',y'\rangle$ and dividing by total squared error, using physical weights and finite differences of reference $y$. These diagnostics implicate limited local representation. The shift test covers only first-order uniform shifts within each block.

Redistribute basis resolution by evaluating Legendre columns at $\cos(\theta-a\sin2\theta-b\sin4\theta)$ with $\theta=\arccos(2t-1)$. Keep transport and scattering unchanged. Trace comparisons use triple node counts. Timings are medians of nine warm runs.

| Columns | $(a,b)$ | First ten | All | Last ten | Restart last ten | Run (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 72 | (0, 0) | 1.37e-13 | 0.000219 | 0.000621 | 0.000637 | 9.49 |
| 72 | (0.08, 0.04) | 5.36e-11 | 0.000122 | 0.000377 | 0.000383 | 9.51 |
| 72 | (0.12, 0.06) | 1.88e-7 | 9.18e-5 | 0.000262 | 0.000280 | 9.41 |
| 92 | (0, 0) | 5.06e-14 | 8.89e-5 | 0.000276 | 0.000284 | 9.87 |

The stronger warp improved late accuracy at the expense of early accuracy. Its independently reintegrated closure was -2.97e-11. Increasing the unwarped basis gave comparable overall accuracy on this manufactured pair.

#### 164. Can work be integrated through a focus?

Return to Trial 160's sinusoidal focusing wall. Split each cycle into launches at $2k+x$ and $2k+2-x$ for $0\le x\le1$. Measure $x$ from the attracting endpoint. With $J$ the absolute derivative of current launch time with respect to the integration coordinate and $I$ the positive-sign return contribution, start with $I=0$. Solve for encounter offset $m$ by five Newton steps from $x$.

$$
m+0.04\sin(\pi m)=x,\quad x'=2m-x,\quad
g=\frac{1+0.04\pi\cos(\pi m)}{1-0.04\pi\cos(\pi m)},\quad
a=I+d(t),\quad I'=ga,\quad J'=J/g.
$$

Integrate source work density $(a^2-I^2)J$ and motion work density $(g-1)a^2J$ by trapezoids in the launch coordinate. At $T=2k+2$ include both source halves and only the first motion half of the current cycle, carrying the second motion half into the next balance. Stored energy integrates $a_2^2J_2+(g_1a_1)^2J'_1$. The identity $(ga)^2J'=ga^2J$ makes this discrete balance telescope even with inadequate quadrature.

At 256 uniform intervals per half, reconstructing absolute times from offsets caused a collision in block 204. Retained offsets still had minimum gap 4.42e-25 at time 400. Four first-half rays starting at $(1,128,213,255)/256$ agreed in offset and Jacobian within 1e-14 relative with 70-digit absolute-time propagation using 50 fixed-point iterations per flight. Yet the integral of a constant over each unit half was 1.72e19. A few accurate rays and roundoff closure missed a severe quadrature failure near the repelling endpoint.

Resolve both endpoints with $z\in[-80,80]$, spacing $1/N$, distance $h=1/(1+\exp|z|)$ and initial $J=h(1-h)$. For $z>0$ store distance to one, otherwise distance to zero. Advance the distance by the same offset equation with coefficient -0.04 at the one end and +0.04 at the zero end, using the same signed coefficient in the gain. Switch to distance from zero when the updated distance from one exceeds one half. This preserves small distances without forming an absolute time for transport.

| Time | Energy at $N=32$ | Cumulative wall work | Largest unit-measure error so far |
|---:|---:|---:|---:|
| 48 | 281.524749378 | 279.628721944 | 2.22e-16 |
| 194 | 2.88278997314e10 | 2.88278997295e10 | 1.33e-15 |
| 400 | 5.78121612749e21 | 5.78121612749e21 | 1.72e-13 |

Source work was 1.89602743393. Rates 16 through 128 agreed on the displayed energies. Independent backward rays with 32768 physical intervals per unit at time 48 gave energy 281.5247493782 and wall work 279.6287219443. At time 400 the wall supplies nearly all the energy and source work falls below floating-point resolution in the total. The late checks cover selected rays, measure and refinement. They provide no independent full physical trace at that time. The two offsets exploit known periodic attracting and repelling trajectories.

#### 165. Can panels track a focus without knowing its orbit?

Use Trial 158's drive and $L(s)=1+0.04\sin(\pi s+0.53+0.36\sin(\sqrt2 s))$. From launch $t$, solve $s-L(s)=t$ by five Newton steps from $t+1$. Return at $F(t)=s+L(s)$ with gain $g=(1-L')/(1+L')$ at $s$. Iterate edges $t_0=0,\ t_{k+1}=F(t_k)$. Cover the first interval with $\lceil R t_1\rceil$ equal panels. On each unit panel coordinate $x$ store ten Gauss values of $J=dt/dx$ and $P=JI$ for incoming amplitude $I$, initially zero. Recover launch times by summing preceding widths and integrating the local Legendre interpolant of $J$.

$$
P_+=P+Jd(t),\qquad
\Delta W_s=\int(P_+^2-P^2)/J\,dx,\qquad
\Delta W_m=\int(g-1)P_+^2/J\,dx,\qquad
(J',P')=(J/g,P_+).
$$

Bisect panels wider than $1.5/R$ after transport, interpolating both densities and halving them on each child. To retain at most $B$ panels, repeatedly choose the adjacent pair minimizing $\max(f_w^3,f_E)$ for fractions of total width and energy $\int P^2/J\,dx$. For pair width $w$, energy $E$ and $\mu=\int P\,dx/w$, reset on one panel to

$$
J=w,\qquad P=w\left[\mu+(2x-1)\sqrt{3\max(0,E/w-\mu^2)}\right].
$$

This preserves width, integrated amplitude and energy in exact arithmetic. The sign of the slope is arbitrary and local phase can be lost. In a guarded run refuse scores above 1e-12. At $R=8$, $B=64$ refused near launch time 79.85 and $B=96$ near 135.82. With $B=128$ all 511 merges through flight 500 passed. The largest merged fractions were 1.33e-5 in width and 1.07e-15 in energy.

Check the waveform by backward propagation from both edges of the final interval at inward distances $h=(t_{k+1}-t_k)e^{-z}/2$, $0\le z\le160$. For signed offset $H=\pm h$ about a return edge with encounter $s$, solve $\delta+L(s+\delta)-L(s)=H$ using six Newton steps and sine differences in product form. Continue with $2\delta-H$ and accumulate earlier drives with the product of gains. Invert the panel clock from the nearer edge to interpolate $P/J$. Use trapezoids weighted by $h$ in $z$ for relative physical $L^2$ error. At $k=500$, spacing $1/128$ and $R=8$, the following runs allow all merges. Timings are medians of five forward runs excluding observation.

| $B$ | Relative trace | Run (ms) |
|---:|---:|---:|
| 48 | 0.00662 | 114 |
| 64 | 0.000377 | 128 |
| 96 | 1.04e-5 | 143 |
| 128 | 8.15e-6 | 156 |

At $B=128$ spacings $1/256$ and $1/512$ gave 8.38e-6 and 8.28e-6. Energy was 9.69872564004e52 against 9.69872564086e52. The two stored arrays used 20480 bytes. Of 1280 absolute node times, 628 failed to advance strictly. At the original comparison spacing, unrestricted splitting at $R=8,16$ used 639 and 1256 panels with errors 8.15e-6 and 1.34e-8.

At flight 200, freezing the original 16 panels or skipping splits beyond 64 gave energies 4.55e20 and 4.57e20 against 1.34e21 despite relative work closure below 2e-16. Those runs took 33.5 and 44.2 ms versus 65.3 ms for unrestricted splitting at $R=8$. The 800-flight attempt failed the absolute Newton residual check of 2e-13. This limits the tested horizon. The reverse calculation shares the geometry and edge times.

#### 166. When should the shared basis change?

On Trial 162's two clocks, use Trial 163's 72-column frames with $(a,b)=(a,a/2)$ for $a\in\{0,0.08,0.12\}$. At a decision block choose the first minimizer of $\sum_i\|b_i-U_iU_i^Tb_i\|^2$ for weighted incoming traces $b_i$. Both paths use that choice. History remains in native coordinates. Compare scoring every block, holding one choice for 20 blocks and scoring the first two blocks of each group of 40 separately for even and odd returns.

Use the original drive, then replace its carrier by $\sin(10\pi t)+0.4\sin(20.5\pi t)$ with the same envelope. Gate this second drive by $\sin^2(\pi t)$ on odd blocks and zero on even blocks for a third test. The 1024 to 2048 interval reference changes were 3.83e-11, 6.81e-9 and 1.27e-8. Report relative physical trace errors over 400 blocks at triple quadrature. Costs are original-drive setup and median of nine warm marches in milliseconds, excluding reference and reconstruction.

| Choice | Original | Higher carrier | Odd only | Setup / march |
|---|---:|---:|---:|---:|
| Fixed zero | 0.000219 | 0.01237 | 0.02182 | 17.9 / 9.73 |
| Fixed 0.08 | 0.000122 | 0.00785 | 0.01398 | 17.4 / 9.58 |
| Fixed 0.12 | 9.18e-5 | 0.00618 | 0.01043 | 17.1 / 9.95 |
| Every block | 9.19e-5 | 0.00617 | untested | 54.1 / 22.21 |
| Hold 20 | 9.18e-5 | 0.00618 | 0.02182 | 50.6 / 10.48 |
| Paired 40 | 9.18e-5 | 0.00618 | 0.01043 | 49.2 / 10.16 |
| Fixed zero, 92 columns | 8.89e-5 | 0.00597 | see Trial 168 | 21.4 / 9.57 |

The paired rule retained original first-ten error 1.37e-13 versus 1.88e-7 for fixed 0.12. Holding for 20 always sampled the silent parity on the gated test. Changing to 21 gave 0.01973 overall but increased last-ten error from 0.04687 to 0.05099. Paired scoring restored 0.02365 last-ten error with 359 changes of frame. For the higher carrier, increasing fixed unwarped resolution to $(n,m)=(160,120)$ gave 0.00224 at 42.7 / 13.5 ms. Scoring the present projection misses future feedback error.

#### 167. Does the passive A05 fit close the loop on two clocks?

Replace Trial 162's instantaneous junction with Trial 161's projected 13-state A05 realization. The return paths remain manufactured. Set one block to $T=0.01$ s and $S=\operatorname{diag}(3.42329452,0.20995401)$ using the unrounded fit scales. In block time, with incident wave $b$, state $x$ initially zero, load input $u$, output $y$ and scattered wave $z$, use

$$
u=(D+S^2)^{-1}(2Sb-\sqrt T Cx),\qquad
\dot x=TAx+\sqrt T Bu=A_cx+B_cb,\qquad
y=\sqrt T Cx+Du,\qquad z=b-Su.
$$

Then $\|b\|^2-\|z\|^2=u^Ty$ and load loss density is $\|\sqrt T Lx+Ju\|^2$. Add the drive to the first scattered path as before. Use unwarped frames to project weighted inputs onto common coefficients $\beta$. For shifted orthonormal Legendre integration take $K_{00}=1/2$, $K_{j,j-1}=-K_{j-1,j}=1/(2\sqrt{4j^2-1})$ for $1\le j<m$, zero elsewhere. Stack modes first and precompute the linear solution

$$
(I-K\otimes A_c)X=e_0\otimes x_{\rm start}+(K\otimes B_c)\beta,\qquad
x_{\rm end}=x_{\rm start}+A_c X_0+B_c\beta_0.
$$

Lift only the correction $-Su$ through the frames, leaving the remaining incident components unchanged. Precompute quadratic forms for integrated load work and loss on the same coefficients. Compare against physical-time returns with Trial 162's interpolation and diagonalized loaded dynamics. Integrate each mode by exponential propagation with eight Gauss points per uniform subinterval and eight-point interpolation of forcing. Use Simpson quadrature for work. This reference uses the same fitted load. Doubling from 1024 to 2048 intervals changed full and last-ten traces by 1.67e-10 and 2.45e-9. Doubling again gave 1.07e-12 and 1.88e-11.

| $n,m$ | First ten | All | Last ten | Setup / march (ms) |
|---|---:|---:|---:|---:|
| 32, 24 | 0.0724 | 0.181 | 81.2 | 7.17 / 9.85 |
| 64, 48 | 6.03e-7 | 1.74e-6 | 0.000393 | 23.0 / 12.34 |
| 96, 72 | 1.26e-9 | 9.27e-9 | 2.62e-6 | 52.1 / 14.02 |
| 160, 120 | 5.40e-13 | 5.67e-13 | 5.39e-11 | 171 / 22.87 |

Relative trace errors use triple quadrature against 4096 intervals. The finest results approach the reference refinement differences. Setup covers grids and the block operator. March is the median of seven warm runs over 400 blocks including work diagnostics, excluding fitting, reference and reconstruction.

At $(96,72)$ source and motion supplied 1.97410910981 and 0.00711822647. Load work 1.98122728191 covered loss 1.98122728166 and stored $\|x_{\rm end}\|^2/2=2.51732\times10^{-10}$. Path energy was 5.43638e-8. Absolute native closure was 1.67e-14. Reintegrating path motion and energy at triple order while retaining native source and load work gave residual 4.38e-7 relative to path energy. The coarsest run also closed within 1.5e-14 yet left 0.000369 on the paths. Neither balance nor agreement with this reference measures the fit error against a moving boundary solution.

#### 168. Can one energetic block guide the next window?

Return to Trial 166's lossless junction. Share the same nodes, clocks and weights between the zero and 0.12 frames. Begin unwarped. At each boundary $k$ of windows of length $W$, find the earliest maximizer of $\sum_i\|b_{i,j}\|^2$ over $k-W\le j<k$. If this maximum is zero keep the previous frame. Otherwise reconstruct that block's input from history at $j-2$ and phase $j\bmod15$, score both frames as in Trial 166 and hold the winner for the next window. This uses only completed blocks.

Add a fourth carrier $\sin[\pi(5t+1.25t^2)]$ under the same envelope. Its reference changed by 2.58e-10 on doubling to 2048 intervals. Each windowed run switched once. Checks required constant choice within each window, finite diagnostics and absolute scattering loss below 1e-11 per block.

| Drive | Fixed 0.12 | Fixed zero, 92 columns | $W=20$ | $W=40$ | Last ten, $W=40$ |
|---|---:|---:|---:|---:|---:|
| Original | 9.1824e-5 | 8.8859e-5 | 9.1827e-5 | 9.1827e-5 | 0.000262 |
| Higher carrier | 0.006180 | 0.005974 | 0.006180 | 0.006180 | 0.01601 |
| Odd only | 0.010432 | 0.010441 | 0.010432 | 0.010424 | 0.02358 |
| Chirp | 0.000394 | 0.000373 | 0.000394 | 0.000394 | 0.001155 |

The first four result columns cover the full trace. For the gated drive every even input had zero energy and odd inputs were positive from block 3 onward. Windows of 20 and 40 first switched at blocks 40 and 120 respectively. First-ten error stayed at 1.40e-9 versus 5.63e-8 for fixed 0.12 and 1.97e-14 for fixed 92 columns.

| Gated drive | Setup (ms) | March (ms) | Sum (ms) |
|---|---:|---:|---:|
| Fixed 0.12 | 16.71 | 11.70 | 28.42 |
| Fixed zero, 92 columns | 20.36 | 11.57 | 31.93 |
| Hold 20 | 51.62 | 12.07 | 63.69 |
| Paired 40 | 50.89 | 11.98 | 62.87 |
| Window 20 | 27.50 | 12.44 | 39.94 |
| Window 40 | 26.81 | 11.84 | 38.65 |

Sum the separate medians of five setups and eleven warm marches before rounding. Most savings against paired scoring came from building fewer frames and sharing grids. Fixed 92 columns cost less overall and gave lower full errors on three drives. The window avoids sampling only silence here, but one loud block can miss a quieter component requiring a different basis. These short drives do not test sustained changes of spectrum.

#### 169. How long can a local reflection clock follow a focus?

Trial 165's absolute Newton residual reached one floating-point spacing, $2.274\times10^{-13}$, at flight 513, exceeding the $2\times10^{-13}$ cutoff. Write launch time as $2k+u$. Reduce the slow phase before converting to double precision, with $M=2^{112}$ and $a=2337354790035095259810903916205678$ approximating $M\sqrt2/\pi$.

$$
\theta_k=2\pi((ka)\bmod M)/M,\quad
d_k(x)=0.04\sin(\pi x+0.53+0.36\sin(\sqrt2 x+\theta_k)),\quad
h=d_k(1+u+h).
$$

Take five Newton steps from zero and return $u+2h$ relative to $2(k+1)$. Evaluate the gain from $d'_k$ at the encounter. Keep Trial 165's panel transport and merge guard, evaluating the drive only in the first four intervals. At flight 800 the largest local residual was 1.43e-16 or less. At $k=10^{15}$ the isolated phase error was 1.65e-17 radians against 0.513 from reducing the double product.

Check four launches at 0.125, 0.625, 1.625 and 1.875 against 135-digit absolute propagation. For launch offset $H$ from an edge whose local encounter is $s$, solve $\delta-[d_k(s+\delta)-d_k(s)]=H$ with sine differences in product form and propagate $2\delta-H$. After 800 flights the nearer-edge distances ranged from 7.63e-87 to 2.01e-85. Relative errors stayed below 7.3e-15 in distance and 2.0e-15 in the return derivative.

Use the high-precision edges rounded to double for Trial 165's backward trace, extending $z$ to 240 at spacing $1/256$. Increasing the cutoff from 210 to 225 to 240 gave energies 7.02241406674e84, 7.0224243278564e84 and 7.0224243278595e84. Timings are medians of five warm forward marches excluding observation.

| $R,B$ | Merges | Relative trace | Relative energy bias | March (ms) |
|---|---:|---:|---:|---:|
| 8, 128 | 877 | 8.30e-6 | -8.63e-11 | 229 |
| 16, 256 | 1733 | 2.55e-8 | -2.30e-13 | 358 |
| 16, 320 | 1669 | 1.31e-8 | -2.29e-13 | 511 (single run) |

At half the observation density the first two trace errors were 8.12e-6 and 2.56e-8. At $(8,96)$ the merge guard refused a pair with energy fraction 1.11e-12. Even at $(8,128)$, 618 adjacent reconstructed times failed to increase in both absolute and local coordinates. The panel densities still resolve those scales. Accumulated work overflowed at flight 2904 with the local root residual still below 1.43e-16.

#### 170. Which integration variable resolves a moving layer?

Set wave speed to one. Drive with $w(s)=\sin^2(\pi s/4)e^{8\pi i s}$ on $[0,4]$, zero elsewhere. Sample $t=j/256$ for $0\le j\le4096$. Compare relative complex trace norms using Gauss-Legendre integration. Times are medians over seven warm evaluations of all samples excluding rule construction.

**Spherical shell.** Observe on axis at $r=3.01$ with radius $a=1+s/2$ and density $(1+0.7\mu)w(s)$ for polar cosine $\mu$. In the retarded single layer, integrate the delta function over angle first. Clip both endpoints to the drive interval.

$$
\phi(t)=\int_{(t-r-1)/1.5}^{(t-r+1)/0.5}
\frac{a+0.7[r^2+a^2-(t-s)^2]/(2r)}{2r}w(s)\,ds.
$$

Integrate the quadratic times each of the three exponentials analytically for the reference. For material-angle integration solve $s+R(s)=t$ with $R^2=r^2+a^2-2ra\mu$ over the active angles. Divide $a^2(1+0.7\mu)w$ by $2R(1+R')$. At orders 40 and 64 the emission-time errors were 2.72e-8 and 8.93e-14 (13.3 and 19.2 ms), versus 3.07 and 0.00949 (18.0 and 27.6 ms) in angle. At order 1024 the angular error fell to 4.79e-9 with the Jacobian and stayed at 0.499 without it.

For a flux check write the axial field as $F/r+G'/r+G/r^2$ with derivatives in retarded time $\tau=t-r$, $F=\int aw/2\,ds$ and $G=0.7\int[a^2-(s-\tau)^2]w/4\,ds$ on the same bounds. Integrate $4\pi(|F'|^2+|G''|^2/3)$ over $[-1,7]$ using order 64 and 16384 trapezoids to get 59.64791219. For finite radius replace the squares by $\Re[\overline{F'}(F'+F/r)]$ and $\Re[\bar p(p+G'/r+2G/r^2)]$ with $p=G''+G'/r$. At order 32 and 8192 trapezoids the finite-radius integral differed by only 7.42e-9 relatively while the axial trace error was 0.0178.

**Two-dimensional line source.** Observe from the origin with source at $(1-Vs,b)$, $V=0.75$, $b=0.02$. Set $H=1-V^2$, $D=\sqrt{(1-Vt)^2+Hb^2}$, $f=\max(0,(t^2-1-b^2)/(t-V+D))$ and $g=2D/H$. The interior of the wave cone contributes

$$
\int_0^{\min(f,4)} \frac{w(s)\,ds}{2\pi\sqrt{H(f-s)(f-s+g)}}=
\int_{u_-}^{u_+}\frac{w(f-g\sinh^2 u)}{\pi\sqrt H}\,du,
\qquad u_\pm=\operatorname{asinh}(y_\pm/\sqrt g),
\quad (y_-,y_+)=(\sqrt{\max(f-4,0)},\sqrt f).
$$

Compare also direct integration in $y=\sqrt{f-s}$. Independently integrate over positive axial distance $z=\sqrt{(t-s)^2-(1-Vs)^2-b^2}$ with weight $1/(2\pi\sqrt{D^2+Hz^2})$, reversing the endpoints. Doubling this reference from 256 to 512 points changed it by 4.30e-13. At order 64 the errors in $u,y,s$ were 2.52e-13, 2.55e-13 and 0.0482 in 15.2, 17.0 and 16.7 ms. Direct integration in $s$ still missed by 0.0242 at 128. After the last front at $4+\sqrt{4+b^2}$, the fraction of squared trace through time 16 was 6.47e-9 with the carrier and 0.0867 without it. A cutoff based on front arrival can discard a substantial tail.

#### 171. Does a coupled A04 scrape survive time refinement?

Use the first motion interval of the first candidate in the seed 42 scrape frame, lasting $1/960$ s. Retain the recorded motion, continuous contact and 729 solid coordinates. Freeze the acoustic geometry at Trial 154's coaxial A04 profiles. This omits the recorded disc's lateral offset, tilt and initial height of 4.905 mm versus 5.3 mm in the acoustic model. Place three axial microphones at 55, -45 and 155 mm.

Per body keep the central gauge and average each of three rings of eight gauges. Map the resulting four speeds to normal velocity with $n_z\max(0,1-|3r/R-j|)$, $j=0,\ldots,3$, using $R=102.5,22$ mm respectively. Evaluate Trial 154's $[Z;H]$ at Laplace frequency $s=\delta(z)/\Delta t$ in place of $i\omega$ with

$$
\delta(z)=1.5-2z+0.5z^2,\qquad z_j=\eta e^{-2\pi i j/N},\qquad \eta=(10^{-7})^{1/N}.
$$

Inverse transform and divide coefficient $l$ by $\eta^l$ to obtain $K_l$. Use $(N,m,\text{azimuth order})=(128,4,96)$ at 96 kHz and $(256,4,128)$ at 192 kHz. Start with zero acoustic history. At each midpoint use imposed speeds $d$ and modal trace $T$ from the midpoint pose and opening displacement. Solve $u=d+Tv$, $[F;p]_i=\sum_{l=0}^i K_l u_{i-l}$, returning $-T^TF$ through the solid solve. Eliminate the instantaneous eight-port term within contact iteration. The refined run used up to twelve iterations with successive velocity norm difference below 1e-15.

The direct 96 kHz run took 54.8 s and the refined run 35.8 s with a different contact iteration, excluding kernel construction. Summing just the 100 histories averaged 0.243 ms over 100 synthetic replays. Relative differences below use the direct 96 kHz solution as denominator, except for the final two rows which use pair-averaged 192 kHz outputs. Measure solid velocity in the mass norm.

| Change | Port speed | Solid velocity | Load | Microphones |
|---|---:|---:|---:|---:|
| Remove interbody boundary blocks | 0.000885 | 0.672 | 0.917 | 0.791 |
| Omit force return | 0.000891 | 0.672 | 0.0186 | 0.0124 |
| $m=2$, order 96 | 2.66e-5 | 0.0187 | 0.0371 | 0.00861 |
| $m=1$, order 64 | 0.000138 | 0.101 | 0.176 | 0.0371 |
| Refine coupled solve | 0.000420 | 0.978 | 0.409 | 0.516 |
| Repeat each prescribed coarse port speed twice | 0 | — | 0.409 | 0.515 |

Removing return changed the weak second microphone by 37.4%. Time refinement changed the three channels by 48.5%, 84.7% and 68.0%, with maximum absolute difference 0.0211 Pa. The largest linear contact impulse discrepancy persisted at 1.138e-7 N s. The frozen model failed the time refinement check even with identical port input.

For contact impulse $I$ the absolute step residual $|\Delta E+\Delta t\,v^TDv-v^TI+\Delta t\,(u-d)^TF|$ stayed below 3e-23 J in both direct runs. Acoustic work rose from 1.735 to 1.750 pJ and stayed cumulatively positive on this input. Yet the symmetric part of the lower triangular convolution matrix for $F$ had minimum eigenvalues -2.50e-5 and -4.64e-5 before time weighting. Both finite records admit inputs extracting energy from rest. Structural closure cannot certify this load as passive.

#### 172. How does the A05 return affect a recorded pick?

Combine Trial 124's prescribed seed 42 pick and zero initial state with Trial 125's vent correction and Trial 161's projected 13-state exterior. Use the fitted drive areas $S_{ii}/100$ to convert outward volume flows to wall and vent speeds $u=P v$. Integrate $\dot x=Ax+Bu$, apply $-P^T(Cx+Du)$ to the dry coordinates and track loss $\|Lx+Ju\|^2$. Eliminate the linear exterior response including feedthrough at eight Gauss stages within each of eight nonlinear updates. Use 32-point quadrature for the modal propagator integrals.

Restart full-mass DOP853 at each of the eight constant-velocity segments with relative tolerance 2e-13 and absolute tolerance 2e-21. The 12.34 s reference gave contact from 2.981325 to 22.935950 ms and peak cavity pressure 0.3784 Pa. Relaxing both tolerances by 100 changed wall and vent force traces by 4.12e-12 and 9.87e-13. Compare relative endpoint trace errors at matching times. Balance is maximum absolute total energy residual divided by final pick supply. Timings exclude the fit and use medians of three warm Python runs.

| Rate (kHz) | Saddle velocity | Cavity pressure | Wall force | Vent force | Balance | Setup / march (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 12 | 1.34e-5 | 2.26e-5 | 8.80e-6 | 2.24e-5 | 7.64e-7 | 5.02 / 364 |
| 24 | 5.52e-8 | 8.87e-8 | 9.02e-8 | 8.84e-8 | 2.98e-9 | 4.90 / 701 |
| 48 | 1.86e-9 | 1.61e-9 | 7.88e-9 | 1.91e-9 | 9.65e-11 | 5.08 / 1449 |

Of 26.32 microjoules supplied, exterior work was 0.8515 nJ, leaving 0.7634 nJ stored and 0.0881 nJ dissipated. Omitting the force return in the reference changed overall state by 0.0168 yet changed saddle velocity by 0.374 and pressure by 0.748.

In the 1600 endpoint samples at 48 kHz, sum squared Fourier magnitudes outside 55–935 Hz, doubling interior one-sided bins. Rectangular windows put 34.6% and 25.1% of wall and vent speed power outside the fit band, versus 1.20% and 4.48% for force. Hann windows gave 40.9% and 34.7% for speed and 0.446% and 5.24% for force. These short records are sensitive to leakage. Agreement with the integrated fit leaves its extrapolation error unresolved.

#### 173. Can a second change of variable reduce oscillatory error?

Compose Trial 170's line integral with a redistribution of its square-root coordinate. For Gauss nodes $x\in[0,1]$, choose $d=0.1+0.9x$, $Z=x/\sqrt d$ and $y=y_-+(y_+-y_-)Z$. Integrate

$$
\frac{(y_+-y_-)(d+0.1)w(f-y^2)}
{2\pi\sqrt H\,d^{3/2}\sqrt{g+y^2}}.
$$

When $y_-=0$, the maximum of $\sqrt{x(1-x)}\,|(Z^2)'|$ on 100001 uniform samples fell from 0.650 for $Z=x$ to 0.538. This measures phase variation relative to node spacing. Explicit composition through $\operatorname{asinh}$ agreed within 1.84e-14 at order 48 across four cases. Use Trial 170's time grid, lifted reference and timings, with carrier $e^{2\pi i\nu s}$.

| $V,b,\nu$ | Order | Hyperbolic | Square root | Composed | Composed (ms) |
|---|---:|---:|---:|---:|---:|
| 0.75, 0.02, 4 | 40 | 0.00234 | 0.00157 | 4.25e-8 | 10.6 |
| 0.75, 0.02, 4 | 48 | 5.93e-7 | 2.83e-7 | 8.60e-13 | 12.4 |
| 0.90, 0.02, 8 | 48 | 1.16 | 1.16 | 1.42 | 12.7 |
| 0.90, 0.02, 8 | 80 | 1.74e-5 | 1.36e-5 | 3.51e-13 | 21.3 |
| 0.75, 0.0002, 4 | 64 | 3.86e-13 | 3.90e-13 | 1.35e-12 | 16.7 |
| 0.75, 0.02, 0 | 16 | 4.44e-14 | 1.43e-11 | 9.08e-8 | 3.72 |

The uniform time grid misses $t=1/V$ for $V=0.75$. At that instant with $b=0.0002$ and $\nu=4$, the composed order-64 error was 8.46e-8 against a 512-point hyperbolic reference. Reducing $b$ to 1e-7 gave errors 2.79e-9, 0.00781 and 0.0351 respectively. As the root separation shrinks, the hyperbolic map removes a sharp amplitude factor that phase redistribution reintroduces.

#### 174. What drives the A04 time discrepancy?

Replay Trial 171's fixed input $u_i$ as the sum of a constant step $u_0$ from rest and the remainder $u_i-u_0$. Compare 96 kHz to pair-averaged 192 kHz. The step alone gave relative microphone and load differences 0.5151 and 0.4083. The remainder gave 0.2219 and 0.1243 against its own fine response, but its difference norms were only 0.472% and 0.547% of the full differences. The step dominates this zero-history test.

Using 4096-point zero-padded transforms of all three microphone records, frequencies at or above 6 kHz carried 44.5% of fine squared amplitude and 74.9% of squared difference. At 12 kHz the fractions were 8.65% and 36.3%. Comparing the coarse trace to the early or late fine samples gave 0.467 or 0.578. Linearly interpolate the coarse trace at indices $i+x$ for $2\le i\le97$, scanning $[-2,2]$ in increments of 0.01. The best shift of one sample reduced the pair-average discrepancy from 0.513 to 0.378 on that interior. A single time shift leaves substantial error.

To isolate the BDF2 time symbol, reconstruct a coarse kernel from the fine coefficients. For coarsening factor $a$ choose the branch with $q(1)=1$ so that $\delta(q)=\delta(z)/a$.

$$
q=2-\sqrt{1+2\delta(z)/a},\qquad
K^{(a)}_i=[z^i]\sum_{j=0}^{255} K_j q^j .
$$

For $a=2$ this gives $q=2-\sqrt{1+\delta(z)}$. Use 1024 unit-circle samples and retain $200/a$ coefficients. Against the independently assembled 96 kHz replay the reconstructed microphone and load responses differed by 2.87e-8 and 7.14e-9. Dropping the final 24 fine coefficients changed them by 3.51e-6 and 2.14e-6. Reconstruction from finite history is approximate.

As a counterfactual, replace the step by $u_0 x^3(10-15x+6x^2)$ with $x=\min(1,t/t_r)$ at each rate's midpoints. Compare reconstructed 48 and 96 kHz responses and then independently assembled 96 and 192 kHz responses, always averaging finer pairs.

| Rise (microseconds) | Microphones 48 / 96 | Microphones 96 / 192 | Load 96 / 192 |
|---|---:|---:|---:|
| 1 | 0.789 | 0.515 | 0.408 |
| 100 | 0.773 | 0.397 | 0.240 |
| 250 | 0.667 | 0.267 | 0.113 |
| 500 | 0.325 | 0.122 | 0.0196 |

Even a pure delay $\tau=0.055/343$ s gives a BDF2 to exact ratio $\exp[(i\omega-\delta(e^{-i\omega\Delta t})/\Delta t)\tau]$ with gain 0.267 and phase lag 1.98 radians at 12 kHz sampled at 96 kHz. At 192 kHz these become 0.837 and 0.588 radians. This illustrates frequency-dependent attenuation and delay. Smoothing changes the excitation and still leaves a 12.2% microphone mismatch at the longest rise. The experiment provides no physical justification for filtering the recorded input.

#### 175. How much propagation delay can be taken out of BDF2?

Replay Trial 171's fixed 100 port samples at 96 kHz and repeat each twice at 192 kHz. Use its contours with level 4 and azimuth order 96 at both rates. For travel time $\tau=r/343$, extract $m$ whole samples from the exponential in each dynamic quadrature term. Keep the static correction and the original $1+s\tau$ factor in the double layer.

$$
s=\delta(z)/\Delta t,\qquad E_m=z^m\exp[-s(\tau-m\Delta t)].
$$

For the 55 mm scalar delay, choosing $m=\lfloor\tau/\Delta t\rfloor$ raised the 96 kHz gain at 12 kHz from 0.267 to 0.967 and reduced phase lag from 1.98 to 0.0507 radians. Against the cell-averaged step $\operatorname{clip}(i+1-\tau/\Delta t,0,1)$ over 128 samples, relative error fell from 0.0623 to 0.00717. At twice the rate over 256 samples it fell from 0.0558 to 0.0162.

Compare that per-ray choice on microphone rows alone or on all rows with one common shift per microphone, using $m=\lfloor d/(343\Delta t)\rfloor$ for $d=41.5,45,141.5$ mm respectively and zero shift on boundary rows. Count a cell as early if its end time is at most $d/343$. Report the largest channel ratio of early to full pressure norm and the relative difference against pair-averaged fine output.

| Shift | Early at 96 kHz | Microphones | Load | Second microphone peak at 96 kHz (Pa) |
|---|---:|---:|---:|---:|
| None | 0.113 | 0.5155 | 0.4088 | 0.000670 |
| Common per microphone | 1.02e-4 | 0.3816 | 0.4088 | 0.000712 |
| Per microphone ray | 7.26e-6 | 0.4292 | 0.4088 | 0.0259 |
| Per ray everywhere | 4.45e-5 | 0.9445 | 0.9961 | 36.7 |

The common shift preserves relative delays within each microphone sum under the original symbol. Independent shifts can upset cancellation. Against the same spatial solve at $s=i\omega$, relative microphone errors for input direction $u_0$ at 6 kHz were 0.589, 0.401, 0.301 and 0.334 in table order. At 12 kHz they were 0.998, 1.835, 2.190 and 3.813. Suppressing early pressure does not ensure harmonic accuracy.

Shifting boundary rays also changed Trial 171's minimum work eigenvalues to -1969 and -32248. The fine second microphone peaked at 208 Pa. Tightening $\eta^{128}$ at 96 kHz from 1e-7 to 1e-11 and then 1e-14 changed the pressure trace by 0.0125 and 1.25e-6 relative to each new trace. The final peak was still 36.88 Pa and the minimum eigenvalue -1973.46. Contour aliasing alone cannot explain this finite-record instability. Microphone-only changes retain the original load's passivity defect. Setup took 7.64 s. Building the unshifted and two per-ray kernels together took 55.6 and 109.6 s at the two rates, versus 22.1 and 43.6 s for the common shift alone.

#### 176. What history survives an A04 restart?

Split the actual cold replay of Trial 171's prescribed input halfway through the interval. At split index $n=50$ or $100$, add the following saved contribution to the fresh convolution of the second half.

$$
h_i=\sum_{j=0}^{n-1}K_{i+n-j}u_j,\qquad 0\le i<n.
$$

This reproduced the uninterrupted second half within 2.84e-15 relatively for both loads and microphones at both rates. Discarding history gave microphone and load errors of 2.49 and 5.56 at 96 kHz, 2.54 and 4.88 at 192 kHz. Subtracting the first retained speed from the entire suffix instead gave errors between 0.991 and 1.011. Even with history carried, the second-half rate discrepancies were 0.823 and 0.672. A correct restart reproduces the discretization error too.

The frame begins at 2.833333 s without a preceding motion record in the archive. Projecting the disc's opening translational velocity onto its rotated normal gives 0.00016467315 m/s. Define $b$ with four zero plate speeds followed by four copies of that speed. Compare constructed histories by convolving deviations from a constant baseline with assumed zero steady output. Use a 250 microsecond prefix at normalized midpoints $x$ for the last two cases, then retain only the recorded interval. Compute work from the full recorded speeds, $\Delta t\sum_i u_i^TF_i$.

| Assumption | Prefix and retained input to convolution | Fine peak (Pa) | Fine retained work (pJ) |
|---|---|---:|---:|
| Rest | $u$ | 0.03069 | 1.755 |
| Steady opening | $u-b$ | 0.0001875 | 0.04231 |
| Steady first sample | $u-u_0$ | 0.0001874 | 0.04173 |
| Rise from rest | $bx^3(10-15x+6x^2)$ then $u$ | 0.005156 | -0.09643 |
| Pulse about opening | $0.01b[4x(1-x)]^3$ then $u-b$ | 0.0003185 | 0.05233 |

The fine rise already supplied 0.986 pJ before the retained interval. Negative work over a suffix alone cannot establish extraction from rest. The fine pulse changed microphone and load traces by 0.968 and 0.446 relative to steady opening despite matching its endpoint. Linear interpolation through the opening and recorded midpoints with a held tail changed steady-opening rate discrepancies from 0.2223 and 0.1237 to 0.2212 and 0.1233. Median full convolution times over five batches of 100 steady replays were 0.280 and 0.794 ms. These alternatives quantify sensitivity to unknown history. None recovers the missing physical prefix.

#### 177. Can a smooth map retain the hyperbolic endpoint resolution?

Redistribute Trial 170's hyperbolic variable using the ratio of mean to terminal absolute emission-time slope. For $L=u_+-u_-$, take $c=\min(f,4)/(2L\sqrt{f(f+g)})$ when $f>0$ and $c=1$ otherwise. For Gauss nodes $x$ on $[0,1]$ use

$$
k=2c(1-c),\quad z=x[1+k(1-x)],\quad d=c(1-x)+z,\quad
u=u_-+Lz/d,\qquad \frac{du}{dx}=\frac{Lc[1+k(1-x)^2]}{d^2}.
$$

This retains the smooth amplitude in $u$ while reducing the terminal slope of $s=f-g\sinh^2u$. Use Trial 173's carrier and Trial 170's time grid and timing convention. For the independent lifted reference integrate uniformly in $\log(D/\sqrt H+z_{\rm axial})$ with 1024 Gauss points. Add probes at $t=1/V+b\{0,\pm1,\pm100\}$. Across ten cases the 512-point reference differed by at most 8.82e-14 in relative norm including probes. The table separates grid error from relative error at $1/V$ for three maps.

| $V,b,\nu$ | Order | New grid | New at $1/V$ | Hyperbolic at $1/V$ | Trial 173 at $1/V$ | New grid (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 0.75, 1e-7, 4 | 72 | 8.02e-14 | 5.26e-14 | 1.66e-11 | 0.0150 | 27.5 |
| 0.37, 3e-6, 6.25 | 90 | 3.92e-14 | 1.11e-14 | 0.0191 | 0.000491 | 34.2 |
| 0.50, 1e-7, 8 | 104 | 6.01e-14 | 7.14e-14 | 0.000683 | 0.00525 | 40.0 |
| 0.985, 1e-7, 12.5 | 140 | 2.11e-13 | 1.77e-13 | 1.11e-15 | 0.000276 | 53.3 |
| 0.26, 1e-7, 16 | 168 | 1.49e-13 | 4.17e-10 | 2.40 | 0.00785 | 63.7 |

At Trial 173's difficult $V=0.75,b=10^{-7},\nu=4$ point the new order-64 error was 1.91e-14. The extra work is unnecessary for some drives. Without a carrier at the same gap, plain hyperbolic order 20 gave grid error 1.14e-14 in 4.05 ms versus 3.28e-10 in 5.85 ms with redistribution.

The order heuristic $\lceil40+8|\nu|\rceil$ fails near the end of the drive. With $b=10^{-7}$ and $(V,\nu)=(0.255,32)$, order 296 differed from order 592 by only 3.37e-10 on the grid yet missed the 2048-point lifted value at $1/V$ by 1.05e-4. At $(0.26,48)$ order 424 missed by 6.38e-5. Adding 32 nodes reduced these point errors to 1.28e-12 and 2.59e-12, comparable to the scale of reference uncertainty on doubling to 4096 points. Refinement needs explicit close-approach checks.

#### 178. How far does a wider passive A05 fit carry the pick?

Keep Trial 161's 2744 panels, reciprocal admittance family, scaling, residual and energy identity. Extend the nine training frequencies to 30 from 55 through 3245 Hz at 110 Hz spacing. The analytic Jacobian uses $dY^{-1}=-Y^{-1}(dY)Y^{-1}$ and the same inverse derivative inside the oscillator term. Relative differences from numerical differentiation at initialization stayed below 9e-10. Direct starts with 8, 10, 12 and 14 oscillators all exhausted 1200 evaluations with half squared residuals between 0.000760 and 0.00601. Five reached 0.000267 in 513 evaluations (0.443 s).

Add 10, 20, 40 and 50 Hz, reset $\alpha=1$ and set the second oscillator frequency to zero before refitting. Its frequency derivative vanishes there. Grow the solution one oscillator at a time with new row $(0.01,-0.01)$, unit diagonal damping, zero initial damping couplings and successive starting frequencies $0.8,2,3,1.6,2.4$. Use unit parameter scales and Levenberg-Marquardt tolerances $10^{-11}$ for gradient and cost and $10^{-10}$ for step. Drop the isolated position as in Trial 161. The six fits took 7.86 s combined. The last three hit the evaluation cap. The 25 new training solves took 81.7 s excluding far-field integration. Across 54 direct solves through 3300 Hz including checks, the maximum relative solve residual was 4.59e-16. Repeating 55 Hz reproduced the stored impedance exactly.

Test at 5, 15, 25, 30, 35 and 45 Hz, then at multiples of 110 Hz through 3300 Hz. Use Trial 161's maximum relative Frobenius, weak eigenvalue and worst power errors. Compare impedance with $Z_r$ and fitted power with the independent far-field Gram matrix $G$. For new samples use 18 by 36 directions. Reducing to 12 by 24 changed worst power by at most 8.38e-5 on the new test points through 3300 Hz.

| Fit and test range (Hz) | Frobenius vs $Z_r$ | Weak vs $R(Z_r)$ | Power vs $R(Z_r)$ | Frobenius vs $G$ | Weak vs $G$ | Power vs $G$ |
|---|---:|---:|---:|---:|---:|---:|
| Original 13 states, 990–3300 | 0.325 | 0.454 | 0.689 | 0.199 | 0.470 | 0.705 |
| Wider 13 states, 990–3300 | 0.0692 | 0.00732 | 0.0266 | 0.0740 | 0.0209 | 0.0962 |
| 21 states, 990–3300 | 0.0426 | 0.00460 | 0.0456 | 0.0966 | 0.0172 | 0.113 |
| 23 states, 990–3300 | 0.0134 | 0.00385 | 0.0163 | 0.0692 | 0.0167 | 0.0870 |
| 23 states, 110–880 | 0.000518 | 0.000107 | 0.000223 | 0.00521 | 0.00455 | 0.0101 |
| 23 states, 5–45 | 0.000474 | 0.00481 | 0.00528 | 0.00187 | 0.0296 | 0.194 |

At 5 Hz the raw power matrix had minimum eigenvalue -1.05e-6, versus 1.51e-11 for reciprocal power and 1.56e-11 for $G$. Even reciprocal power differed from $G$ by 0.190 in worst direction there and 0.0720 at 3300 Hz. On the upper test set the 23-state cross impedance had maximum relative complex error 0.0240 and phase error 0.0240 radians.

The ten-oscillator cost reached 1.46e-6. The projected 23-state matrices $A,B,C,D$ occupied 5000 bytes. A 440 Hz transfer query averaged 14.0 microseconds over 5000 evaluations. The realization agreed with the formula within 1.64e-14 absolutely on test frequencies. Trial 161's three certificate residuals were 1.06e-11, 1.14e-13 and 1.78e-15. The rightmost pole was -6.72 per second. A pair at $-59.6\pm21353i$ per second suggested checking just above the fit band. At 3350, 3398, 3450, 3600 and 4000 Hz the relative impedance errors were 0.343, 0.671, 0.137, 0.0645 and 0.0727. At 3398 Hz worst power error against $G$ was 0.330, versus 0.0420 for reciprocal boundary power and 0.000152 between angular rules. Passivity permits a spurious narrow resonance.

Replay Trial 172's recorded pick with 23 states at 48 kHz. Relative changes from its original 13-state DOP853 reference were 6.29e-6 for saddle velocity, 3.41e-5 for cavity pressure, 0.000921 for wall force and 0.000129 for vent force. The corresponding 24 versus 48 kHz differences within the new fit were 5.49e-8, 8.84e-8, 9.11e-8 and 8.81e-8. Setup and march took 7.12 and 1391 ms at 48 kHz, 5.47 and 702 ms at 24 kHz. Peak pressure was 0.378396 Pa, exterior work 0.85150 nJ, dissipation 0.08846 nJ and normalized balance residual 9.65e-11. In the original Hann-windowed reference the fractions above 3245 Hz were only 9.57e-10 and 3.15e-12 for wall and vent speeds and 2.83e-7 and 7.34e-9 for forces. This pick barely tests the extrapolation spike.

#### 179. Does the common microphone delay help across histories?

Cross Trial 175's unshifted and common-delay kernels with Trial 176's recorded speeds and four starting assumptions. Use order 96 at both rates. Measure early pressure from the beginning of each excitation including any constructed prefix. Compare rates only over the recorded interval after averaging fine pairs. Each pair below gives unshifted then common-delay results. RMS pools all three microphones and 100 retained cells.

| History | Early peak at 96 kHz (microPa) | Relative microphone difference | RMS difference (microPa) | Relative load difference |
|---|---:|---:|---:|---:|
| Rest | 7928 / 0.317 | 0.5155 / 0.3816 | 3091 / 2565 | 0.4088 |
| Steady opening | 10.4 / 0.000772 | 0.2223 / 0.1291 | 14.6 / 8.58 | 0.1237 |
| Pulse | 2.45 / 0.00108 | 0.2870 / 0.1802 | 25.8 / 16.3 | 0.1440 |
| Rise | 61.3 / 0.0529 | 0.3227 / 0.1935 | 376 / 226 | 0.2546 |

Changing only the microphone delay changed retained loads by less than 3e-11 relatively at either rate. For steady opening the common-delay microphone differences were 0.170, 0.0810 and 0.183 by channel. From rest the second microphone still differed by 0.776. At 192 kHz with the common delay, switching from steady opening to pulse, rise or rest changed retained pressure by 0.960, 17.4 or 106 relative to steady opening. The delay reduced both early pressure and rate discrepancy in all four cases. Unobserved history still dominates the choice of waveform.

#### 180. Can exact time projection preserve the wavefront?

Normalize sphere radius, sound speed and characteristic impedance to one. Place two centers $d=2.375$ apart, with gap $g=d-2$. Keep only uniform outgoing waves and enforce mean normal speed on each sphere. In the orthonormal sum and difference basis $U=[(1,1)^T,(1,-1)^T]/\sqrt2$, the mean pressure and microphone transfers for signs $\sigma=+1,-1$ are

$$
a=\frac{e^{-gs}-e^{-ds}}{2ds},\qquad
b=\frac{a-(e^{-gs}+e^{-ds})/(2d)}s,\qquad
L_\sigma=1+1/s+\sigma b,\qquad
Z_\sigma=\frac{1+\sigma a}{L_\sigma},\quad
H_\sigma=\frac{\sum_j U_{j\sigma} e^{-s\tau_j}/(1+\tau_j)}{L_\sigma}.
$$

Use surface travel times $\tau=(1.8125,2.0625)$. Dropping $b$ omits the velocity induced on the other sphere. At $s=0.2i$ this changed difference-mode resistance from 0.001444 to 0.001138.

Hold each input for one cell of length $h$ and average each output over its cell. The two box integrals give the exact projection of a continuous transfer $F$ at discrete log frequency $w$,

$$
F_h(w)=\sum_{k\in\mathbb Z}
\left[\frac{2\sinh(w/2)}{w+2\pi i k}\right]^2
F((w+2\pi i k)/h).
$$

Separate the unit pressure feedthrough and free microphone paths first. For $\tau/h=m+\alpha$ with integer part $m$, replace each pure delay by $e^{-mw}(1-\alpha+\alpha e^{-w})$. Sum the remainder through $|k|=128$. For $N=24/h$ invert on $w_j=(-\log(10^{-10})+2\pi i j)/(2N)$ by real inverse FFT and undo the exponential damping on the first $N$ taps.

Drive the spheres from rest with $\sin^4(\pi t/8)(\cos 2t,\sin 4t)$ on $[0,8]$, averaged by 16-point Gauss quadrature. For an independent reference let $J$ exchange spheres, $x$ integrate outgoing amplitude and $y'=x$. Integrate

$$
x'=u-x-J\frac{y(t-g)-y(t-d)-x(t-g)-x(t-d)}{2d}.
$$

Difference the primitives $x+J[y(t-g)-y(t-d)]/(2d)$ and $\sum_j x_j(t-\tau_j)/(1+\tau_j)$ at cell edges and divide by $h$. DOP853 with dense delayed history on intervals of 1/8 and 1/16 agreed within 5.44e-13 relatively on the finest grid. Integrating by parts against the drive derivative gave work 1.83488297025613. Compare relative trace norms and relative final work error. Times are medians of five builds and eleven direct marches after warmup.

| $h$ | Mean pressures | Microphone | Work | Build / march (ms) |
|---:|---:|---:|---:|---:|
| 1/2 | 0.0721 | 0.147 | 0.188 | 3.48 / 0.147 |
| 1/4 | 0.0182 | 0.0643 | 0.0509 | 6.20 / 0.310 |
| 1/8 | 0.00458 | 0.0237 | 0.0130 | 12.6 / 0.646 |
| 1/16 | 0.00115 | 0.000915 | 0.00326 | 33.0 / 1.46 |
| 1/32 | 0.000286 | 0.000229 | 0.000815 | 69.4 / 3.51 |

The minimum eigenvalue of the symmetric causal pressure convolution before multiplication by $h$ stayed above 0.000820 on these horizons. At the finest step, extending to 512 aliases per side and damping $10^{-12}$ changed traces by 1.87e-11. At $h=1/16$ the cross pressure and two microphone paths first exceeded 1e-9 in zero-based cells 6, 29 and 33. Keeping only $k=0$ moved all three to cell zero, with early peaks up to 0.000412.

A collinear receiver exposes a separate spatial error. Set $\tau_2=\tau_1+d=4.1875$. The remote microphone path began in cell 35 at $g+\tau_1$, well before cell 67. Its early peak was 0.00385 against a full peak of 0.187. Averaging over the nearer sphere lets an incoming disturbance excite its entire surface at once. Exact time projection preserves that shortcut.

#### 181. Can an A04 restart use displacement and velocity pairs?

Fit Trial 171's level 4 impulse responses by the eigensystem realization algorithm. For $m=1,2$ use $96m$ kHz, azimuth orders 96 and 128 respectively, $n=50m$ and the recorded input repeated $m$ times per cell. Normalize each output by its norm across all eight inputs and taps 1 through $2n$, collecting the scales in diagonal $S$. For $0\le i,j<n$ form block Hankel matrices and truncate the first singular value decomposition to rank $r$.

$$
H_{\ell,ij}=S^{-1}K_{i+j+\ell},\quad H_1\simeq U\Sigma V^T,\quad
A=\Sigma^{-1/2}U^TH_2V\Sigma^{-1/2},\quad
B=(\Sigma^{1/2}V^T)_{:,1:8},\quad
C=S(U\Sigma^{1/2})_{1:11,:},\quad D=K_0.
$$

Use the first eight columns for $B$ and first eleven rows for $C$. Output $Cx+Du$ before advancing $x^+=Ax+Bu$. Saving the midpoint state as double precision bytes reproduced uninterrupted model suffixes bit for bit for the original continuation, a modified prefix, silence and Gaussian continuation. The last two continued for $74m$ cells, with Gaussian standard deviation 0.0001 m/s and NumPy seed 181. Pairs below give relative microphone / load errors against convolution. The withheld impulse taps start at $2n+1$ and end at $124m-1$.

| Rate (kHz), rank | Spectral radius | Original suffix | Silent suffix | Withheld taps | Fit (ms) | March / convolution (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 96, 192 | 0.99064 | 8.04e-5 / 0.000278 | 0.00780 / 0.000210 | 0.188 / 0.0106 | 28.5 | 0.662 / 0.282 |
| 192, 256 | 0.99462 | 0.000428 / 0.000450 | 0.00280 / 0.000166 | 0.120 / 0.00957 | 206 | 1.90 / 0.788 |

The models occupied 324800 and 563904 bytes. Full replay times are medians over five batches of 50. A fixed state bounds history storage but cost more here. Stability alone also missed negative minimum eigenvalues of the symmetric load convolution over $2n$ cells, -2.50e-5 and -4.62e-5, close to the original kernels.

For an explicit pair representation take the last $r/2$ columns of a thin QR basis for $[B,W]$ and transpose them to obtain $R$, using a standard Gaussian $r$ by $r/2$ matrix $W$ with seed 181. Then $RB\simeq0$ and

$$
\binom q{hv}=T x,\qquad T=\begin{bmatrix}R\\R(A-I)\end{bmatrix},\qquad q^+-q=hv.
$$

The two condition numbers of $T$ were 963 and 507. Relative increment errors stayed below 1.60e-14 and restoring via $T^{-1}$ changed model suffixes by less than 9.46e-13. These pairs encode the acoustic state in discrete coordinates.

The mechanical port endpoints alone lose information. Add 0.00016467315 m/s on all four disc ports over the first half of the prefix and its negative over the second, leaving the first and last cell of each half unchanged. This preserves integrated displacement and final speed. With identical continuation the convolution suffix changed by factors 5.51 / 5.86 and 5.68 / 6.46 relative to the original suffix norms. The models captured these differences within 0.000109 relatively. Neither encoding reconstructs the missing prehistory in Trial 176.

#### 182. Can fitted poles guide the next A05 boundary solves?

Start from Trial 178's 23-state model and 34 training frequencies. For each pole $2\pi(-b+if)$ with $0<f\le4000$ Hz, score the distance to the nearest training frequency divided by $b$. If the largest score exceeds one, solve at its center $f$. Add both $f\pm b$ when the center's relative impedance error exceeds 0.01. Warm start Trial 178's fit on the enlarged set and repeat.

| Center (Hz) | $b$ (Hz) | Score | Center error before refit | Refit (s) |
|---:|---:|---:|---:|---:|
| 3398.4085 | 9.4912 | 16.16 | 0.671 | 3.51 |
| 3351.0513 | 16.6046 | 2.28 | 0.285 | 4.98 |
| 3339.0795 | 2.2705 | 2.04 | 0.142 | 4.47 |

The nine direct solves took 23.88 s excluding far-field integration, with maximum relative residual 7.42e-16. Each refit reached 1200 evaluations. The final maximum score was 0.0992. A narrow pole remained at $2\pi(-2.564+3339.129i)$ per second. The three certificate residuals stayed below 1.46e-11, the transfer and realization agreed within 1.73e-12 on training data, and a query averaged 15.7 microseconds.

Compare maximum relative impedance error against reciprocal boundary impedance $Z_r$ and worst power error against its resistance or the independent far-field Gram matrix $G$. Pairs give Trial 178 / final fit. The last column compares boundary and far power directly. Use 110 Hz spacing through 3300 Hz, 25 Hz above, and local checks at 3332, 3335, 3337 through 3342 and 3345 Hz.

| Check (Hz) | Impedance | Power vs boundary | Power vs far field | Boundary vs far field |
|---|---:|---:|---:|---:|
| 990–3300 | 0.0134 / 0.00411 | 0.0163 / 0.00233 | 0.0870 / 0.0714 | 0.0720 |
| 3398 | 0.671 / 0.00797 | 0.357 / 0.00388 | 0.330 / 0.0420 | 0.0420 |
| Local | 1.21 / 0.0118 | 1.31 / 0.00956 | 0.786 / 0.833 | 0.832 |
| 3325–3600 | 0.661 / 0.110 | 0.473 / 0.396 | 0.870 / 0.866 | 0.781 |

At 3340 and 3525 Hz the boundary and far powers disagree even before fitting. The angular check from 12 by 24 to 18 by 36 directions differed by at most 0.000351 across both grids. Pole coverage can improve interpolation of a questionable target. It cannot detect every structure absent from the fit.

At 48 kHz the pick changed from Trial 178 by 3.34e-5 in saddle velocity, 7.63e-5 in cavity pressure, 0.00116 in wall force and 8.70e-5 in vent force. Setup and march took 5.54 and 1415 ms. The normalized balance residual was 9.65e-11 with peak pressure 0.378403 Pa, exterior work 0.85152 nJ and dissipation 0.08921 nJ. The 24 kHz replay took 5.37 and 693 ms and differed by at most 9.12e-8 in these four traces.

#### 183. How much resistance certifies the A04 restart?

Take only the eight force rows $C_F,D_F$ of Trial 181. For the unmodified transfer $H(z)=D_F+C_F(zI-A)^{-1}B$, a negative real Rayleigh quotient on the unit circle bounds the required isotropic feedthrough shift from below. Locate candidates with 8192 impulse taps and local minimization. Check them at rational points $z=(n+it)^2/(n^2+t^2)$ with $n=10^{10}$ and $t=39937287,0$ at 96 and 192 kHz respectively.

Use a numerical minimum eigenvector of the Hermitian part as test input $u$. In real block form let $M$ represent $zI-A$ and $L$ approximate its inverse. Refine $x=LBu$ once by adding $L(Bu-Mx)$. The error in the real power numerator is bounded by

$$
\frac{\|u\|_1\|C_F\|_\infty\|L\|_\infty\|Bu-Mx\|_\infty}
{1-\|I-ML\|_\infty}.
$$

Clearing denominators and checking in integer arithmetic gave inverse residuals below 5.73e-13. The isotropic shifts must exceed 0.0015274989 and 0.0096476423 respectively in force per speed.

For an upper bound let $e=(0,0,0,0,1,1,1,1)^T/2$ and $D'=D_F+aI-(a-b)ee^T$. This adds resistance $b$ along common disc motion and $a$ elsewhere. Use the negative of the discrete Riccati solution with $(A,B,-10^{-11}I,D'+D'^T,C_F^T)$, where the final argument denotes the cross term, as a candidate $P$. Check

$$
P\succ0,\qquad
K=\begin{bmatrix}P&C_F^T\\ C_F&D'+D'^T\end{bmatrix}
-[A\ B]^TP[A\ B]\succ0.
$$

Then storage $V=h x^TPx/2$ obeys $V^+-V\le h u^T F$ for every step. For each of $P,K$ take a numerical Cholesky factor after subtracting $10^{-13}I$. Verify that the original matrix minus the factor product has positive diagonal exceeding the sum of the absolute off-diagonal entries in every row. All binary coefficients and factors scaled exactly to integers by $2^{160}$, with triple products checked at $2^{480}$. The smallest row margin exceeded 9.07e-14 across all eight checks. This certifies the stored matrices under exact arithmetic. A regenerated fit or rounded implementation needs its own check.

| Rate (kHz) | $a$ | $b$ | Total work (pJ) | Full load error | Original suffix load error | Gaussian suffix load error |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | 0.0015276 | 0.0015276 | 1.91529 | 0.00691 | 0.0244 | 0.000379 |
| 192 | 0.00964775 | 0.00964775 | 2.89639 | 0.0393 | 0.124 | 0.00253 |
| 96 | 0.00306 | 0.000060 | 1.74159 | 0.000276 | 0.000984 | 0.000713 |
| 192 | 0.01062 | 0.000005 | 1.75513 | 0.000105 | 0.000448 | 0.00260 |

Convolution gave 1.73455 and 1.75458 pJ. The directional correction preserves this recording better at some cost on the Gaussian continuation. With prescribed speeds microphone outputs are unchanged. At 192 kHz the directional model's silent suffix reduced storage from 0.91008 to 0.01170 pJ with zero input work. The added resistance is numerical regularization. The certificate supplies no physical calibration of that loss. Verification time was unmeasured.

#### 184. Does local scattering recover the shadow arrival?

Isolate one scattering event in Trial 180's collinear geometry. Place a prescribed outgoing monopole at distance $d=2.375$ from a rigid unit sphere and the receiver at $r=2.8125$ on the opposite axis. Advance the source phase by one unit to measure travel from its nominal surface. There is no return scattering at the source. The free path takes $t_0=d+r-1=4.1875$. The shortest exterior path follows two tangents and a surface arc,

$$
t_*=\sum_{a\in\{d,r\}}\left(\sqrt{a^2-1}+\arcsin(1/a)\right)-1
=4.58104252.
$$

Cancel incident normal derivative mode by mode. With $h_n=j_n-i y_n$ the outgoing spherical Hankel function and primes denoting argument derivatives, the transfer through degree $L$ is

$$
H_L(k)=\frac{e^{-ikt_0}}{d+r}
+ik e^{ik}\sum_{n=0}^L(-1)^n(2n+1)
h_n(kd)j'_n(k)\frac{h_n(kr)}{h'_n(k)}.
$$

At zero use scattered terms $(-1)^n n/[(n+1)(rd)^{n+1}]$. Degree zero matched the averaged single scattering transfer within 1.41e-16 absolutely at 4096 wavenumbers from 0.01 to 80. Modal flux defects $\left||1-2j'_n/h'_n|^2-1\right|$ stayed below 1.12e-15 through degree 96 at 1024 points from 0.2 to 64.

Drive with $\sin^{12}(\pi t/2)\cos(\omega(t-1))$ on $[0,2]$. Invert by FFT over 32 time units at 128 samples per unit, retaining angular frequencies below 80. Compare with degree 96 over 64 units at 256 samples per unit and cutoff 120, subsampled over the original interval. Peaks before $t_0$ and between $t_0$ and $t_*$ are divided by the reference peak. The last column uses relative trace norm.

| $\omega$ | $L$ | Before free arrival | In shadow interval | Trace error |
|---:|---:|---:|---:|---:|
| 4 | 0 | 0.0699 | 0.0604 | 1.23 |
| 4 | 24 | 4.18e-5 | 5.69e-5 | 9.67e-5 |
| 4 | 48 | 6.27e-11 | 5.70e-11 | 1.09e-10 |
| 14 | 0 | 0.0267 | 0.00367 | 1.16 |
| 14 | 12 | 0.156 | 0.114 | 1.13 |
| 14 | 24 | 0.0140 | 0.0217 | 0.0792 |
| 14 | 48 | 2.37e-9 | 2.09e-9 | 5.13e-9 |
| 14 | 80 | 1.39e-13 | 1.39e-13 | 4.34e-13 |

At $k=14$ the relative normal derivative residual by 256-point Gauss quadrature fell from 1.00 at degree zero to 5.30e-5 at degree 24 and 8.23e-15 at degree 48. At fixed degree the maximum trace change under time and cutoff refinement was at most 2.25e-13 of the reference peak. The direct path alone reached 0.000711 of the reference peak in the shadow interval at carrier 14. The scattered field must cancel it. Low degrees can initially worsen arrival even while conserving modal flux. Both refined references stayed below 1e-9 of peak before the exterior arrival. No runtime was measured.

#### 185. What produced the A05 power discrepancies?

Test for fictitious resonances of the exterior integral equation. Independently estimate Dirichlet eigenfrequencies inside the closed 57 mm extrusion. On the 2744-panel geometry's active face solve the planar Dirichlet Laplacian with linear triangles and consistent mass. For planar eigenvalue $\lambda$ the first axial harmonic gives

$$
f=\frac{c}{2\pi}\sqrt{\lambda+(\pi/0.057)^2}.
$$

Split each triangle into four by edge midpoints three times. At 239, 1081, 4577 and 18817 interior nodes the first pair moved from 3343.11 and 3537.48 Hz to 3340.88 and 3531.33, then 3340.26 and 3529.63, finally 3340.098 and 3529.182 Hz. These modes belong to the auxiliary closed domain. Their proximity to Trial 182's discrepancies suggests a numerical resonance and gives no measurement of physical cavity modes.

Augment the exterior boundary equations $Ap=b$ with interior null-field equations $Cp=d$. Use the same layer potentials without the boundary jump for interior rows. On each mesh draw 48 distinct active face triangles with NumPy seed 185. Move their centroids one quarter of the way toward $(0,-72)$ mm in plane, then set depth to 28.5 mm. All points were inside the outline with at least 9.61 mm lateral clearance. Fit the first 24 rows and reserve the remaining 24. For equal row weights the least squares update reuses the original factorization,

$$
p_0=A^{-1}b,\qquad W=A^{-*}C^*,\qquad
p_c=p_0+A^{-1}W(I+W^*W)^{-1}(d-Cp_0).
$$

On 2744 panels compare unaugmented / augmented results. Estimate the condition number of $A$ in the 1-norm. Measure worst relative power discrepancy against $G$ as in Trial 182 and interior RMS over both unit port drives on reserved points. The final column is $\|Ap_c-b\|_F/\|b\|_F$.

| Hz | Condition estimate | Power discrepancy | Reserved RMS (Pa) | Boundary residual |
|---:|---:|---:|---:|---:|
| 3325 | 2355 | 0.207 / 0.0224 | 81.0 / 1.55 | 0.00312 |
| 3339 | 13396 | 0.799 / 0.0226 | 457 / 1.60 | 0.00315 |
| 3340 | 12730 | 0.832 / 0.0227 | 434 / 1.60 | 0.00315 |
| 3400 | 670 | 0.0409 / 0.0239 | 21.5 / 1.92 | 0.00318 |
| 3525 | 17724 | 0.781 / 0.0283 | 197 / 2.45 | 0.00299 |
| 3575 | 1465 | 0.0820 / 0.0305 | 15.7 / 2.58 | 0.00284 |

The original boundary residuals were below 7.34e-16. At 3340 Hz the correction changed $G$ by 0.683 relatively, so both responses require recomputation before refitting. Comparing 744 to 2744 panels relative to the finer result reduced the impedance difference from 0.760 to 0.0207 and the far Gram difference from 0.673 to 0.00565 there. At 3400 Hz the impedance difference rose from 0.0201 to 0.0212. Across both meshes swapping the interior sets changed corrected impedance by at most 0.00164. Comparing the full Gram matrices on 18 by 36 and 24 by 48 directions gave worst power differences below 3.23e-10.

The sharp conditioning peaks and independent interior checks support the fictitious resonance interpretation. Mid-depth constraints miss even axial harmonics. Maximum edges of 42.9 and 26.0 mm both exceed one eighth wavelength across this band, so these comparisons leave spatial convergence open.

#### 186. Can a restartable shell separate kinetic and compression energy?

Take unit density, wave speed and source radius. For a unit-normalized spherical harmonic of degree $\ell=0$ or $1$, write the potential as $w/r$, with pressure $w_t/r$ and velocity minus the potential gradient. On $1\le r\le R=2.8125$ the physical energies are

$$
T=\tfrac12\int_1^R[(w_r-w/r)^2+\ell(\ell+1)(w/r)^2]\,dr,\qquad
V=\tfrac12\int_1^R w_t^2\,dr.
$$

The potential formulation uses $V-T$ in the action. Add $u w(1)$ for prescribed radial speed $u$. Expand $w$ in $N$ shifted Legendre functions with coefficients $q$, endpoint vectors $a,b$ at $1,R$ and matrices $2T=q^TKq$, $2V=\dot q^TM\dot q$. Integrate $K$ with $2N$ Gauss points. For $W=b^Tq$ impose the outgoing load

$$
M\ddot q+Kq=au-b(\dot W+W/R+\ell z/R^2),\qquad
\dot z=W-z/R.
$$

Omit $z$ at degree zero. The exterior storage $S$ and escaping amplitude $g$ close the balance,

$$
S=\frac{(1+\ell)W^2+\ell(W-z/R)^2}{2R},\quad
g=\dot W-\ell(W-z/R)/R,\quad
\frac{d}{dt}(T+V+S)=u w_t(1)-g^2.
$$

March from rest by implicit midpoint to time 12. Compare with the outgoing solution $w=A'+\ell A/r$ evaluated at $t+1-r$, where $A''+(1+\ell)A'+2\ell A=u$ with zero prehistory. Use DOP853 and 160 radial Gauss points. Halving the maximum step from 1/64 to 1/128 changed reference traces, energies and work by less than 1.1e-14 relatively. Use a slow drive $\sin^4(\pi t/8)\cos(2t)$ on $[0,8]$ and Trial 184's fast pulse at $\omega=14$. Save at times 4 and 1 respectively.

At 512 steps per unit these are relative pressure trace errors and the maximum microphone magnitude before $R-1$ divided by the reference peak.

| Drive | $\ell$ | $N$ | Surface | Microphone | Early peak |
|---|---:|---:|---:|---:|---:|
| Slow | 1 | 32 | 1.08e-6 | 9.74e-6 | 4.74e-8 |
| Fast | 1 | 8 | 2.79 | 1.24 | 0.538 |
| Fast | 1 | 32 | 1.89e-4 | 0.00249 | 2.46e-5 |
| Fast | 1 | 48 | 4.74e-6 | 0.00249 | 6.20e-10 |
| Fast | 0 | 32 | 1.91e-4 | 0.00249 | 2.47e-5 |

At $N=32$ the slow dipole checkpoint held $(T,V,S)=(0.171126,0.099159,0.001506)$. Across both drives and degrees at this resolution the separate $T,V$ errors were below 1.17e-6 relatively. Saving 512 or 520 bytes of doubles recovered the suffix and final state bit for bit. Setup took 0.83–1.05 ms and 6144 steps took 12.9–13.3 ms without energy reads, medians of five after warmup. The step and observation matrices occupied 34816 or 35880 additional bytes.

Across $N=8,16,32,48$ and rates 128 and 512 the peak cumulative balance defect stayed below 4.48e-13 of input work. Yet a single unit cell at rate 512 and $N=32$ produced microphone pressure −0.00305 immediately and reached 0.0197 before arrival for either degree. The energy identity alone cannot enforce travel time.

#### 187. Can a passive two-port model enforce the first arrival?

Center uniform volume ports of radius 0.5 at Trial 184's two axial points. The two radii together shorten the shortest exterior path by one, giving the same $t_*=4.58104252$. For $r_i\in\{d,r\}$, center separation $D_{ij}$ and angular separation $\gamma_{ij}$ use $F=3j_1(k/2)/(k/2)$ and the real spectral density

$$
B_{ij}(k)=(kF)^2\left[\operatorname{sinc}(kD_{ij})-
\Re\sum_{n\le k+9\sqrt[3]k+6}(2n+1)
(\cos\gamma_{ij})^n h_n(kr_i)h_n(kr_j)\frac{j'_n(k)}{h'_n(k)}\right].
$$

Here $\operatorname{sinc}(x)=\sin(x)/x$ and the angular factor applies only on the axis. For period parameter $P=32$, step $h$ and cutoff 512 use weights $4B(k)\operatorname{sinc}^2(kh/2)/P$ for held inputs and cell-averaged outputs. A direct oscillator sum on positive integer multiples of $2\pi/P$ preserved random input work within 2.47e-15 of peak storage at rate 64. Raising cutoff from 32 to 512 reduced the impulse precursor from 0.00159 to 5.87e-9 of peak.

To force exact zeros, sample half-integer multiples instead and sum weights sharing $x=\cos(kh)$ into $N=P/(2h)$ bins. Write the two diagonal weight vectors as $a,c$ and the cross weights as $z$. Take the QR basis $Q$ of $\sqrt a\,T_j(x)$ for Chebyshev degrees $0$ through $N-1$. Multiplication by $x$ couples only neighbors. Use

$$
J=\operatorname{diag}(Q^T\operatorname{diag}(x)Q,\operatorname{diag}(x)),\qquad
G=\begin{bmatrix}
Q^T\sqrt a & Q^T(z/\sqrt a)\\
0 & \sqrt{c-z^2/a}
\end{bmatrix}.
$$

Keep only the first entry of column one and zero the first $m=\lfloor t_*/h\rfloor$ entries of column two. In the first block store only the three central diagonals. Thus a signal needs at least $m$ steps to cross. With consecutive states $v,w$ advance by

$$
s=2Jw-v+hGu,\qquad p=G^T(s-v)/2,\qquad
E(v,w)=(\|v\|^2+\|w\|^2)/2-v^TJw.
$$

Since $\|J\|_2<1$, storage is positive and $E(w,s)-E(v,w)=h u^Tp$. Compare 12 units against cell averages of Trial 184's refined FFT with transfer $ikF^2e^{-ik}H_{96}(k)$. Average the pulse input with 16 Gauss points per cell.

| Steps per unit | First nonzero cell from zero | Relative error at 4 | Relative error at 14 | Build (s) | March at 14 including energy (ms) |
|---:|---:|---:|---:|---:|---:|
| 16 | 73 | 0.00471 | 0.0122 | 0.452 | 2.28 |
| 32 | 146 | 0.00118 | 0.00312 | 0.457 | 5.21 |
| 64 | 293 | 0.000296 | 0.000784 | 0.559 | 13.2 |
| 128 | 586 | 7.40e-5 | 0.000196 | 1.24 | 39.7 |

All preceding cells were exactly zero. Reverse impulse errors stayed below 7.83e-14 relatively and random work defects below 7.24e-13 of peak energy. At rate 64 the projection changed the first 16 units of cross response by 2.29e-9 relatively. The two state vectors occupied 32768 bytes and reproduced a random suffix exactly. The half-integer grid also forced a sign-reversed mirror around time 16 and a sign reversal after 32 units, both within 1.32e-12 relatively. This finite lossless construction returns the wave.

#### 188. Which interior points detect even axial modes on A05?

For the second axial harmonic replace $\pi$ by $2\pi$ in Trial 185's frequency estimate. Its sine vanishes at mid-depth. Pair the first 12 lateral positions at depths 14.25 and 42.75 mm, swap to positions 13–24 for a sensitivity check and reserve positions 25–48 at evenly spaced depths from 12 to 45 mm. Compare the original solve, 24 mid-depth constraints and 24 paired constraints with equal row weights. Split every triangle into four, preserving geometry, normals, port basis and interior points.

| Hz | Panels | Worst power discrepancy, original / middle / paired | Reserved RMS, paired (Pa) | Relative boundary residual, paired |
|---:|---:|---:|---:|---:|
| 3340 | 2744 | 0.832 / 0.0227 / 0.0211 | 1.77 | 0.00311 |
| 3340 | 10976 | 0.968 / 0.00816 / 0.00844 | 0.934 | 0.00128 |
| 3781 | 2744 | 0.0344 / 0.0359 / 0.0399 | 4.45 | 0.00119 |
| 3781 | 10976 | 0.0836 / 0.00674 / 0.00675 | 1.53 | 0.000411 |
| 6190 | 2744 | 0.992 / 0.991 / 0.0685 | 13.3 | 0.0101 |
| 6190 | 10976 | 1.024 / 1.024 / 0.0196 | 3.93 | 0.00287 |

At 6190 Hz on the fine mesh the original symmetric resistance had eigenvalues −8.358 and 1.025 in force per speed, while $G$ had 0.9318 and 393.051. The worst discrepancy uses the same drive for both powers. The generalized eigenvalues of $(\operatorname{sym}\Re Z-G,G)$ were −1.02407 and −0.02784. Dividing the two separate minima compares different drives. Pairing restored positive resistance with minimum 0.9671 against 0.9499 for the recomputed $G$. Reserved RMS fell from 1091 Pa despite the original boundary residual of 1.51e-15.

At 3340, 3781 and 6190 Hz the paired coarse-to-fine impedance differences relative to the fine result were 0.0112, 0.00842 and 0.0134. Worst relative far power differences were 0.0127, 0.0359 and 0.00489. Direct stacked least squares on 2744 panels agreed with the update within 2.07e-14 relatively at 3340 and 6190 Hz. Refining nearby nonself integrals within 1.5 maximum panel edges from four to six subdivision levels changed paired coarse impedance and Gram matrices by less than 1.58e-7 relatively, yet the six-level power discrepancy at 6190 Hz was 0.0755. The fine maximum edge of 13 mm still exceeds one eighth wavelength there, about 6.9 mm. Pairing also misses harmonics with axial index divisible by four.

Across these three frequencies assembly and the initial solve took 2.44–2.53 s per frequency on 2744 panels and 50.6–52.4 s on 10976. The paired update added 27 ms and 0.43–0.47 s respectively, excluding diagnostics.

#### 189. Can outgoing wave pieces carry the shell state?

For Trial 186's purely outgoing solution retain the profile of $A$ over the last $L=R-1$ time units. Group identical held values into runs or prescribe polynomial pieces of degree $d$. Store a remaining cell count and the derivatives $A,\ldots,A^{(d+2)}$ at the start of each surviving piece. At a join preserve $A,A'$ and recover higher derivatives from

$$
A^{(i+2)}=u^{(i)}-(1+\ell)A^{(i+1)}-2\ell A^{(i)},\qquad 0\le i\le d.
$$

Within a piece $u^{(d+1)}=0$, so the differentiated equation closes the state. Use matrix exponentials for full steps and midpoint reads at both ends of the queue. Start with $L/h$ silent cells. For shell energies replay the pieces at $r=1+t-s$ for emission time $s$, using four Gauss points per cell and $z=A(t-L)$ at the outer edge. Six points changed the energy vector by less than 1e-11. Packed doubles for $p$ pieces and the current state take $8[(d+4)p+d+3]$ bytes, excluding container overhead.

The table uses degree $\ell=1$, 512 steps per unit and 12 time units. Compare smooth inputs against Trial 186's continuous solution. For abrupt inputs compare with exact held-input evolution of $(A,A')$ and a ring of 928 delayed microphone samples. The sparse input is one for the first quarter unit and −1 for one cell at time 1, otherwise zero. Random cells use independent signs and uniform magnitudes from 0.5 to 1 with NumPy seeds 189 and 190.

| Drive and representation | Peak packed bytes | Relative microphone error | March (ms) |
|---|---:|---:|---:|
| Slow, cubic at 8 pieces per unit | 944 | 1.68e-5 | 14.95 |
| Fast, cubic at 16 pieces per unit | 1728 | 0.00205 | 15.02 |
| Fast, cubic at 32 pieces per unit | 3352 | 0.000131 | 15.17 |
| Fast, held midpoint samples | 29720 | 7.61e-6 | 16.59 |
| Sparse, held runs | 184 | 8.59e-15 | 14.77 |
| Random, held runs | 29720 | 4.14e-16 | 16.55 |

All profile tests at rates 128 and 512 for both degrees had exact silence before the grid-aligned delay and bitwise replay from a piece boundary. For abrupt inputs at time 2 the total storage agreed within 8.61e-16 absolutely with $\int u\,d(A'+\ell A)$ minus the integral of $(A'')^2$ over emissions already past $R$. At rate 512 the 32-term dipole shell gave microphone errors 0.408 and 1.36 on sparse and random inputs. The pressure ring alone needed 7448 bytes including current state and took about 12.1 ms, but it retains only the delayed observation history.

Times are medians of five after warmup. Profile marches exclude grouping, fitting, map construction and energy reads. A separate energy read at rate 512 took 0.76–0.87 ms. Cubic Hermite interpolation uses endpoint values and slopes, requiring one interval of preview. Compression depends on the drive. These tests cover outward propagation only.

#### 190. Can a finite impulse response remove the chain's return passively?

Keep the early cosine moments of Trial 187's folded weights $B_i$ at nodes $x_i$. For memory $D$ retain $0\le j<D/h$,

$$
H_j=h\sum_i B_i\cos(j\arccos x_i),\qquad
H_0\gets H_0/2,\qquad p_n=\sum_j H_j u_{n-j}.
$$

Explicitly zero both cross entries for $j<\lfloor t_*/h\rfloor$ and discard all later taps beyond the memory. Truncation can make $C(\theta)=\sum_j H_j\cos(j\theta)$ indefinite. Let $\mu$ be its smallest sampled eigenvalue over a full circle of spacing $\Delta=2\pi h/16384$. Add $\delta I$ to $H_0$ with

$$
\delta=\max\left(0,\frac{\Delta^2}{8}\sum_j j^2\|H_j\|_\infty
+10^{-11}\sum_j\|H_j\|_\infty-\mu\right).
$$

The first term bounds linear interpolation error for every unit drive's quadratic form by bounding its second derivative. Thus in exact arithmetic the symmetric transfer has positive semidefinite real part between samples. Parseval applied to any zero-extended input prefix gives nonnegative cumulative work from rest. The numerical reserve is heuristic for floating-point error.

At rate 64 and $P=32$ the shifts for 8, 12 and 16 units were 0.000388, 0.000219 and 8.16e-7. At 16 units the unshifted minimum was −3.35e-7 and an independent grid of $3\cdot2^{19}$ points gave a corrected minimum of 4.81e-7. The shift adds artificial damping even at DC, where the resulting diagonal entries were 4.87e-7 and 6.58e-6.

Over 80 units the chain returned the entire impulse peak after the initial 16 units. The filter returned exactly zero. Its early cross and first self responses differed from the chain by 1.92e-9 and 6.65e-7 relatively. At rates 32, 64 and 128 the 16-unit filters reproduced the first nonzero cell and reciprocal responses exactly. A second impulse at time 40 repeated the first response. Random drives with seed 190 had positive cumulative work at every step and bitwise replay from time 32. At rate 64 moments took 0.424 s, the shift computation took 0.0445 s and direct convolution took 4.09 microseconds per step with 16368 history bytes and 32768 kernel bytes. The 12-unit relative cross errors against the continuous reference were 0.000296 and 0.000784 for carriers 4 and 14.

To estimate what was discarded, regenerate moments at rate 64 with $P=2D$ and cutoff 512. Compare over 48 units with a longer numerical reference at $P=96$ and cutoff 768, using the same held inputs. The omitted peak is relative to the reference cross impulse peak.

| Memory | Omitted peak | Relative pulse error at 4 | Relative pulse error at 14 |
|---:|---:|---:|---:|
| 12 | 5.07e-4 | 6.84e-4 | 3.41e-4 |
| 16 | 2.03e-6 | 2.19e-6 | 1.02e-6 |
| 24 | 1.02e-9 | 1.90e-9 | 1.16e-9 |
| 32 | 6.88e-13 | 1.64e-10 | 9.49e-10 |

The first self impulse still differed by about 1.39e-5 relatively at 24 and 32 units. Finite memory removes recurrence by construction and loses the physical tail beyond the window. These comparisons bound neither the infinite-time tail nor the error for other geometries.

#### 191. Can a real outgoing boundary store energy at higher degrees?

Keep Trial 186's shell. For each spherical harmonic introduce $\ell$ real states $x_j$ starting at zero. With $d_\ell=\dot W$ and $d_{-1}=d_0=g$, use

$$
\dot x_j=d_j,\qquad d_{j+1}=d_{j-1}+(2j+1)x_j/R,\qquad 0\le j<\ell.
$$

Subtract the terms for $j=\ell-1,\ell-3,\ldots\ge0$ from $\dot W$ to recover $g$, then advance the recurrence in increasing order. The outgoing spherical Hankel recurrence gives the load $f$ replacing the parenthesis in Trial 186. Multiply each difference by $d_j$ and telescope to obtain

$$
f=d_{\ell-1}+(\ell+1)W/R,\qquad
S=\frac{(\ell+1)W^2+\sum_j(2j+1)x_j^2}{2R},\qquad
f\dot W=\dot S+g^2.
$$

Implicit midpoint preserves this quadratic balance with midpoint power. For Trial 186's fast drive compare 40 time units with the inverse FFT of the surface, microphone and escaping transfers, respectively. With $H=h_\ell^{(2)}$ these are

$$
\frac{-i}{H'(k)}\left(H(k),H(kR),i^{\ell+1}e^{-ikR}/k\right),\qquad k>0.
$$

Set DC to zero. Doubling period 64 and tripling the sampling rate changed the reference traces by less than 1.3e-13 relatively. At 48 Legendre functions and 512 steps per unit the relative trace errors were

| Degree | Surface | Microphone | Escaping | Escaping with degree-zero load |
|---:|---:|---:|---:|---:|
| 2 | 5.23e-6 | 0.00248 | 0.00249 | 0.0927 |
| 8 | 4.79e-5 | 0.00249 | 0.00257 | 0.965 |
| 16 | 3.82e-4 | 0.00440 | 0.00469 | 1.95 |
| 32 | 2.12e-4 | 0.0212 | 0.0230 | 0.545 |

At degree 32 the microphone peak was only 0.00157. Over 12 units doubling the rate reduced microphone error to 0.00529 and the relative error in $S(3)$ from 0.0168 to 0.00421. The independent storage estimate integrated $R^2 p(R)v_r(R)-g^2$ using velocity transfer $H'(kR)/H'(k)$. Its value 7.50e-8 changed by 9.69e-6 relatively between rates 1024 and 2048.

At rate 512 the matched 48-function marches took 54.0–65.5 ms over 40 units without energy reads, with 1.35–1.56 ms setup (medians of five after warmup). Checkpoints of 784–1024 bytes replayed exactly from time 3. Peak cumulative balance defects stayed below 2.13e-10 of work. Yet a single unit cell at degree 32 produced pressure up to 0.0262 before arrival. The global radial basis still couples distant points immediately.

#### 192. Can a local action enforce the shell travel time?

For $\ell=0,1$ match radial spacing to time step $h$, so $N=(R-1)/h$ is integral. Let $q_i=w(1+ih)$, $p_i=(q_i^+-q_i)/h$, $G_i=(q_{i+1}-q_i)/h$, and use bars for temporal midpoints. A step of the action with the exterior load applied separately is

$$
\frac h4\sum_{i<N}(p_i^2+p_{i+1}^2-G_i^2-(G_i^+)^2)
+h\left(u\bar q_0-\frac12\sum_i k_i\bar q_i^2\right).
$$

Use trapezoidal weights for $2\ell h/(1+ih)^2$ (half at both ends) and add one to $k_0$ for the inner boundary. Store rightgoing and leftgoing amplitudes $A_i,B_i$ on each edge. Starting from rest, solve at each node with missing incident waves omitted,

$$
m_i p_i=2(A_{i-1}+B_i)-k_i\bar q_i+
\delta_{i0}u-\delta_{iN}(p_N+\ell\bar z/R^2),\qquad
A_i^+=p_i-B_i,\quad B_i^+=p_{i+1}-A_i.
$$

Here $m_i$ counts adjacent edges. Use Trial 186's midpoint $z$ equation with $W=q_N$. The outer $W/R$ load cancels the boundary term from integrating the radial cross term by parts. The edge update preserves $G_i=B_i-A_i$. Squaring the outgoing amplitudes and subtracting the incoming squares gives Trial 186's work balance with

$$
2T=h\sum_i G_i^2+\sum_i k_i q_i^2-W^2/R,\qquad
2V=h\sum_i(A_i+B_i)^2.
$$

For uniform random forcing (seed 192) over four units, substituting successive states in the discrete action equations including outer virtual work gave maximum absolute residual 1.90e-13 or less. Every node first responded at its own index. At rates 32, 128 and 512 a unit cell first reached the microphone at indices 58, 232 and 928 for both degrees. A lumped linear hat discretization with implicit midpoint at degree zero reached absolute pressures 0.0316, 0.0232 and 0.0159 before those indices.

Against Trial 186's fast reference the dipole microphone relative error fell from 0.00197 to 0.000123 to 7.68e-6. At rate 512 both drives and degrees gave separate checkpoint energy errors below 2.56e-6 relatively. For a quarter-unit step followed by a negative unit cell at time 1, and for random signed amplitudes, relative pressure errors were below 9.60e-7 against exact held-input propagation sampled at midpoints. Across all runs the peak balance defect was below 4.95e-15 of peak work and replay was bitwise exact. At rate 512 the 12-unit marches took 43.9–47.6 ms without energy reads (medians of five after warmup) with 22280 or 22288 checkpoint bytes. Both edge count and steps per unit grow with rate.

#### 193. Can outgoing sphere poles continue the two-port tail?

Keep Trial 190's first $M=12/h$ taps from $P=64$ and cutoff 512, including the prescribed zeros before the first arrival cell. Continue the response with residues of the rigid unit sphere. For each degree $0\le n\le20$ take every root $s$ of

$$
(s+n+1)P_n(s)-sP_n'(s)=0,\qquad
P_n(s)=\sum_{j=0}^n\frac{(n+j)!}{2^j j!(n-j)!}s^{n-j}.
$$

For Trial 187's opposing ports set $a_i=e^{-s(r_i-1)}P_n(sr_i)/(r_i^{n+1}P_n(s))$ and $F(z)=3j_1(z)/z$. Including the hold and average gives

$$
W_s=-\frac{h(2n+1)F(is/2)^2 e^{12s}\operatorname{sinc}^2(ish/2)}
{1+n(n+1)/s^2}
\begin{pmatrix}a_1^2&(-1)^n a_1a_2\\(-1)^n a_1a_2&a_2^2\end{pmatrix},
\qquad H_{M+j}=\Re\sum_s W_s e^{jhs}.
$$

For each pole advance $q_s\gets e^{hs}q_s+u_{k-M}$ from rest and add $\Re\sum_s W_s q_s$ to the early convolution. For certification only, expand $J=40/h$ tail taps and add $\sum_s\|W_s\|_\infty |e^{hs}|^J/(1-|e^{hs}|)$ to Trial 190's shift bound. At rate 64 the largest pole modulus was 0.984496 and the remainder bound 1.56e-21. The shift 4.82e-7 left both diagonal DC gains near 4.82e-7. This certifies the computed model in exact arithmetic subject to the numerical qualifications in Trial 190. It does not bound angular truncation error.

At rate 64 compare relative cross errors within each window against held impulse moments ($P=96$, cutoff 768) and Trial 187's continuous pulse reference (period 64, rate 256).

| Window | Held impulse | Carrier 4 | Carrier 14 | Carrier 14 reference peak / overall peak |
|---|---:|---:|---:|---:|
| 0–12 | 1.07e-8 | 2.96e-4 | 7.84e-4 | 1 |
| 12–16 | 1.04e-5 | 1.10e-4 | 2.33e-4 | 3.04e-4 |
| 16–20 | 6.74e-7 | 2.46e-5 | 3.27e-5 | 2.04e-6 |
| 20–24 | 1.40e-5 | 4.68e-5 | 9.43e-5 | 1.56e-7 |
| 24–48 | 4.57e-4 | 5.51e-5 | 4.49e-5 | 3.96e-10 |

Changing the pulse reference to period 80 and rate 512 changed the last window by 7.63e-7 and 3.13e-6 relatively for carriers 4 and 14. Against this finer reference the carrier 14 error over 12–16 was 0.260, 0.00953, 0.000539, 0.000233 and 0.000230 at degrees 4, 8, 16, 20 and 22. The two self impulse errors over 48 units remained near 1.39e-5.

At rates 32, 64 and 128 reciprocal impulse traces agreed exactly with first cells 146, 293 and 586. Over 80 units random drives (seed 193) gave positive work at every prefix and exact replay after $32/h+3$ steps. At rate 64 construction took 0.919 s, certification including a finer grid check 0.147 s and marching 12.3 microseconds per step with 19680 state bytes and 43056 operator bytes. The cross impulse peak after time 64 was 2.95e-27 of its overall peak. The continuation retains a decaying tail, but the sphere supplies the poles and the known shortest path supplies the onset.

#### 194. Does the local shell still work with the higher-degree outlet?

Use Trial 192's edges with $\ell(\ell+1)$ replacing $2\ell$ in the angular weights. Couple only the last node to Trial 191. Let $D_j$ be the midpoint value of $d_j$, $a_j=(2j+1)/R$ and $b=k_N+\ell/R$. Solve

$$
D_{-1}=D_0=g,\quad D_\ell=p_N,\quad
D_{j+1}-D_{j-1}=a_j\bar x_j,\quad
\bar x_j=x_j+hD_j/2,\quad
(1+hb/2)p_N+D_{\ell-1}=2A_{N-1}-bq_N.
$$

Advance $x_j^+=x_j+hD_j$. Since $\sum_{j<\ell}a_j\bar x_jD_j=p_ND_{\ell-1}-g^2$, the node work again gives $\Delta(T+V+S)=h(up_0-g^2)$. Precompute the dense map from the old ladder states and the last equation's right side to the derivatives and escaping amplitude. A tridiagonal solve for $D_0,\ldots,D_\ell$ agreed within 2.92e-13 in maximum absolute difference on one random vector per tested degree through 128. The dense map alone occupied 8976 bytes at degree 32 and 134160 at degree 128.

For Trial 191's 40-unit pulse test the relative errors were

| Degree | Rate | Surface | Microphone | Escaping |
|---:|---:|---:|---:|---:|
| 2 | 512 | 6.57e-6 | 1.41e-5 | 1.89e-5 |
| 8 | 512 | 7.53e-5 | 1.62e-4 | 2.18e-4 |
| 16 | 512 | 4.21e-4 | 0.00129 | 0.00155 |
| 32 | 32 | 0.0847 | 3.37 | 3.58 |
| 32 | 128 | 0.00608 | 0.168 | 0.195 |
| 32 | 512 | 0.000385 | 0.0102 | 0.0118 |
| 32 | 1024 | 9.62e-5 | 0.00254 | 0.00295 |
| 64 | 128 | 0.0290 | 1.44 | 1.64 |
| 64 | 512 | 0.00190 | 0.0858 | 0.100 |

At degree 64 the reference microphone peak was only 1.52e-11. Exact onset and energy balance coexist with large relative errors in weak, poorly resolved modes. To check $S(3)$ independently, invert the transfers $-R i^{\ell-j}h_j^{(2)}(kR)/(kH'(k))$ for $x_j$ and for $W$ at $j=\ell$. At degrees 2, 8, 16 and 32 the reference energies changed by less than 1.6e-14 relatively between rates 1024 and 2048. At rate 512 the shell's largest relative storage error among them was 0.00197 or less.

Both microphone and escaping traces were exactly zero before step $N$. Impulses first reached the microphone at indices 58, 232 and 928 at rates 32, 128 and 512 for degrees 2, 8, 16 and 32. Degrees 64 and 128 passed at rates 32 and 512, even with first pressure only 1.71e-22 at degree 128 and rate 32. For that coarse case, after four units of random input (seed 194) and eight of silence, 0.00458 of peak work remained stored, falling to 2.21e-11 at rate 512. Across pulses, impulses and random drives, peak balance defects stayed below 2.86e-14 of peak work. Checkpoints at time 3 for pulses and 2 otherwise reproduced the suffix and final state bit for bit.

At degree 32 and rate 512 the local march used 22536 checkpoint bytes and 177 ms compared with Trial 191's 1024 bytes and 65.5 ms. Doubling the local rate took 44808 bytes and 495 ms. Times exclude energy reads and use medians of five after warmup. The extra radial state buys exact travel time on this matched grid. The outlet still assumes a spherical boundary with separated angular modes.

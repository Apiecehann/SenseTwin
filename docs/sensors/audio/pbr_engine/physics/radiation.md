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

## Radiation experiments

Trial numbers are stable across the physics topics. The [shared wave domain](#shared-wave-domain) sets the acceptance criteria. A test can balance work and still predict pressure before the first physical arrival.

| Evidence | Where to look |
|---|---|
| [Production comparisons](radiation_baselines.md) | A04 replay and controls 1–4, adaptive contact 6 and 10, air and load baselines 90, 93 and 99, string and pick comparisons 106, 111, 119 and 124 |
| [Earlier screen models](radiation_screen_trials.md) | Remaining trials 5–23 on prescribed motion, moving loads and local contact history |
| [Contact history and compression](radiation_contact_trials.md) | Trials 24–89 on distributed friction, transfer between surfaces and loss of material history |
| [String and load alternatives](radiation_string_trials.md) | Remaining trials 91–129, including the [A05 geometry](radiation_string_trials.md#125-how-does-the-exterior-load-feed-back-into-a-free-release) and [cancellation benchmark](radiation_string_trials.md#128-can-a-passive-fit-preserve-power-when-wall-and-vent-flows-cancel) used below |

### Propagation and feedback

| Question | Trials |
|---|---|
| How do source moments, receiver distance and panel motion affect pressure and work? | [130](radiation.md#130-when-do-monopole-dipole-and-quadrupole-moments-predict-the-far-field)–149 |
| Which diffraction tails, mutual reactions and reflection times must survive reduction? | [150](radiation.md#150-what-reaches-a-receiver-in-the-shadow-of-a-half-plane)–169 |
| Does a coupled replay survive refinement and restart? | [170](radiation.md#170-which-integration-variable-resolves-a-moving-layer)–183, with the [A04 scrape](radiation.md#171-does-a-coupled-a04-scrape-survive-time-refinement) and [A05 pick](radiation.md#172-how-does-the-a05-return-affect-a-recorded-pick) |
| Can scattering and stored energy agree with the first arrival? | [184](radiation.md#184-does-local-scattering-recover-the-shadow-arrival)–194 |
| Can fitted edges improve weak modes without shifting onset? | [195](radiation.md#195-can-fitted-edges-preserve-the-shell-delay) |
| How do angular modes interact on a deformed body or between two spheres? | [196](radiation.md#196-can-a-spherical-outlet-handle-a-deformed-body), [197](radiation.md#197-how-much-do-mutual-returns-change-the-shadow) |
| Can recursive returns reproduce echoes and preserve work? | [198](radiation.md#198-can-two-spheres-exchange-finite-histories), [199](radiation.md#199-how-much-does-deformation-change-the-pair), [200](radiation.md#200-can-a-fitted-pair-preserve-work), [201](radiation.md#201-can-deformed-bodies-return-echoes-beyond-the-stored-lags) |
| Can current pressure drive both bodies accurately and stably? | [202](radiation.md#202-can-self-pressure-act-without-a-delay), [203](radiation.md#203-can-both-bodies-respond-in-the-current-step), [204](radiation.md#204-can-a-recursive-tail-replace-the-long-history), [205](radiation.md#205-can-exponential-integration-recover-continuous-motion) |
| Can the coupled pair preserve passivity and late echoes? | [206](radiation.md#206-can-midpoint-motion-match-resonance-and-slope), [207](radiation.md#207-can-finite-pressure-rows-certify-passivity), [208](radiation.md#208-which-component-can-supply-unearned-work), [209](radiation.md#209-can-certified-pressure-rows-continue-indefinitely), [210](radiation.md#210-can-both-ports-share-echo-histories) |
| How do stage timing and delay projection affect work and onset? | [211](radiation.md#211-can-gauss-stages-improve-motion-without-losing-passivity), [213](radiation.md#213-can-three-permeable-shells-exchange-delayed-pressure), [215](radiation.md#215-what-happens-when-delays-fall-inside-a-cell) |
| Can isolated outgoing fields resolve strong coupling? | [212](radiation.md#212-can-deformed-bodies-reuse-local-outgoing-fields), [214](radiation.md#214-can-an-isolated-solve-control-near-coupling) |
| What does it cost to preserve arrival times? | [216](radiation.md#216-when-do-subcells-align-all-returns), [217](radiation.md#217-how-many-distinct-arrivals-must-be-scheduled), [218](radiation.md#218-can-rounding-keep-every-path-from-arriving-early), [219](radiation.md#219-can-local-time-grids-preserve-work-and-onset), [220](radiation.md#220-does-the-capped-march-stay-bounded-online) |
| Can we control early pressure and preserve passive work? | [221](radiation.md#221-can-local-taylor-subtraction-replace-arrival-splits), [222](radiation.md#222-can-one-sided-delays-preserve-passive-work), [223](radiation.md#223-how-much-pressure-can-arrive-early-across-all-missed-paths), [224](radiation.md#224-can-mass-compensation-recover-accuracy-at-the-passive-port) |
| Can passive pressure stay accurate and local? | [225](radiation.md#225-can-a-conjugate-stage-transform-restore-accuracy), [226](radiation.md#226-can-a-passive-spring-cancel-the-added-inertia), [227](radiation.md#227-what-accuracy-does-fixed-cell-work-allow), [228](radiation.md#228-does-a-shared-energy-tank-preserve-propagation-delay), [229](radiation.md#229-can-delayed-energy-transfers-restore-locality) |
| What energy actually travels between shells? | [230](radiation.md#230-can-solid-angle-allocate-work), [231](radiation.md#231-what-crosses-the-receiver-surface), [232](radiation.md#232-can-independent-passive-lines-reproduce-the-field) |
| Can one shared air element balance work and respect travel time? | [233](radiation.md#233-how-do-directions-recover-delayed-pressure), [234](radiation.md#234-how-much-energy-remains-in-flight), [235](radiation.md#235-when-does-the-closed-loop-return-pressure) |
| How far do exact arrivals and energy accounting extend? | [236](radiation.md#236-can-exact-paths-protect-the-first-return), [237](radiation.md#237-can-higher-orders-separate-storage-from-escape) |
| How do sealed boxes transmit pressure? | [238](radiation.md#238-what-does-sealing-a-cube-change), [239](radiation.md#239-how-does-sound-cross-two-sealed-boxes), [242](radiation.md#242-can-boundary-panels-recover-the-gap-response) |
| What changes with shared duct radiation or patch motion? | [240](radiation.md#240-how-do-neighboring-duct-mouths-shift-resonances), [241](radiation.md#241-what-changes-when-both-patches-move-together) |
| How do openings connect nested boxes? | [243](radiation.md#243-do-openings-need-a-separate-source), [248](radiation.md#248-can-analytic-maps-join-open-boxes) |
| How do elasticity and cavity resolution affect sealed boxes? | [244](radiation.md#244-how-does-a-free-elastic-cube-radiate), [245](radiation.md#245-can-rectangular-subdomains-resolve-the-sealed-gap) |
| What survives insertion and closure? | [246](radiation.md#246-what-does-a-sliding-shutter-trap), [247](radiation.md#247-what-does-insertion-drive), [249](radiation.md#249-does-energy-balance-determine-closure-work) |
| How accurately can we estimate lid work? | [250](radiation.md#250-what-power-crosses-a-moving-edge), [251](radiation.md#251-what-does-a-split-mesh-predict), [252](radiation.md#252-how-sensitive-is-closure-to-aperture-weighting), [255](radiation.md#255-how-reliable-is-the-edge-fit) |
| What transfers to other moving parts? | [253](radiation.md#253-what-work-balances-a-smooth-piston), [254](radiation.md#254-does-that-force-match-a-compressible-gas) |
| How does a finite rim approach the slit limit? | [256](radiation.md#256-what-does-a-blunt-strip-remove), [257](radiation.md#257-does-rim-shape-matter), [258](radiation.md#258-what-changes-with-no-penetration), [259](radiation.md#259-what-if-the-amplitude-changes) |
| Which edge modes improve the field and work? | [260](radiation.md#260-does-one-corner-mode-improve-front-work), [261](radiation.md#261-what-do-logarithmic-modes-improve), [262](radiation.md#262-can-a-local-correction-recover-moving-edge-work), [263](radiation.md#263-can-the-matching-map-run-in-single-precision), [264](radiation.md#264-how-many-moving-edge-modes-help) |
| How do mode selection, precision and window motion interact? | [265](radiation.md#265-can-a-static-wedge-choose-its-own-enrichment), [266](radiation.md#266-does-orthogonalization-stabilize-moving-modes), [267](radiation.md#267-what-does-single-precision-cost-in-the-march), [268](radiation.md#268-can-shifting-the-window-add-energy), [269](radiation.md#269-do-the-combined-changes-improve-held-out-pulses) |
| Can a moving correction improve work and remain passive? | [270](radiation.md#270-can-a-symmetric-action-correct-the-moving-patch), [271](radiation.md#271-do-exponential-wave-modes-improve-the-fit), [272](radiation.md#272-when-does-a-polynomial-basis-change-the-march), [273](radiation.md#273-how-much-work-error-cancels), [274](radiation.md#274-what-can-a-passive-face-fit-reproduce), [275](radiation.md#275-do-exponential-modes-improve-the-symmetric-action) |
| Can dynamic storage pay for a moving patch? | [276](radiation.md#276-does-a-moving-oscillator-improve-the-field), [277](radiation.md#277-can-a-tank-always-pay-for-a-stiffness-change) |
| What energy and delay belong to a moving slit? | [278](radiation.md#278-what-does-a-regular-slit-mode-store), [279](radiation.md#279-can-two-slit-modes-share-the-same-energy-balance) |
| How can slit histories exchange waves with a live field? | [280](radiation.md#280-can-the-prompt-response-run-separately), [281](radiation.md#281-can-a-collar-synchronize-the-two-clocks), [282](radiation.md#282-can-a-closed-radial-grid-pay-for-the-return) |
| Which slit returns are causal on the laboratory clock? | [283](radiation.md#283-can-three-radii-share-one-history), [284](radiation.md#284-which-modes-can-available-samples-determine), [285](radiation.md#285-can-the-slit-green-function-enforce-the-arrival-cone) |
| Which passive slit filters preserve arrival times? | [286](radiation.md#286-can-a-passive-fit-respect-nodal-arrivals), [287](radiation.md#287-what-changes-for-cell-averages) |
| How does the return path affect accuracy and support? | [288](radiation.md#288-can-a-lossless-hub-resolve-both-modes), [289](radiation.md#289-does-cell-support-survive-feedback) |
| Can pair delays, spatial slopes or shifted clocks repair early returns? | [290](radiation.md#290-what-do-pair-delays-cost), [291](radiation.md#291-does-a-spatial-slope-repair-feedback), [292](radiation.md#292-can-a-shifted-clock-follow-every-chord) |
| What if uniform feedback closes before projection? | [293](radiation.md#293-can-continuous-closure-preserve-cell-support), [294](radiation.md#294-what-do-slope-and-reporting-latency-add) |
| How do nonuniform loads, cubic feedback and moving clocks affect closure? | [295](radiation.md#295-can-a-nonuniform-load-close-before-projection), [296](radiation.md#296-what-does-cubic-feedback-return), [297](radiation.md#297-do-shifted-clocks-recover-physical-work) |
| Can a passive slit filter hold a static displacement? | [298](radiation.md#298-can-a-passive-filter-hold-static-displacement) |
| How do moving nonlinear loads respond to a tone with and without bias? | [299](radiation.md#299-can-motion-and-variable-cubic-feedback-coexist), [300](radiation.md#300-how-does-a-bias-change-the-periodic-response) |
| How do stationary cubic feedback and static correction affect the return? | [301](radiation.md#301-does-stationary-cubic-feedback-preserve-arrivals), [305](radiation.md#305-can-the-open-filter-hold-a-nonlinear-static-load) |
| Can a reversing slit support a work test and a causal scalar load? | [302](radiation.md#302-can-a-reversing-slit-give-an-exact-work-test), [304](radiation.md#304-can-a-cubic-load-march-through-reversal) |
| Do laboratory marches remain stable and passive? | [303](radiation.md#303-can-a-short-pulse-hide-late-growth), [306](radiation.md#306-does-consistent-rate-interpolation-restore-passivity) |
| How do tip acceleration, scalar forcing and input resolution affect work? | [307](radiation.md#307-can-a-slit-reverse-with-varying-proper-acceleration), [308](radiation.md#308-can-a-force-drive-the-transformed-mode), [311](radiation.md#311-can-sampling-miss-a-force-with-zero-impulse) |
| What changes when the wave drives the cavity length or history is compressed? | [309](radiation.md#309-what-changes-with-a-prescribed-cavity-length), [310](radiation.md#310-can-wave-pressure-move-the-endpoint), [312](radiation.md#312-what-does-a-conservative-pressure-queue-lose) |
| How well does finite storage preserve signed returns and cancellation? | [313](radiation.md#313-can-cells-follow-the-packet), [314](radiation.md#314-can-periodic-flux-carry-the-sign), [315](radiation.md#315-what-does-a-cubic-queue-discard), [316](radiation.md#316-can-a-return-still-cancel-after-2048-reflections), [317](radiation.md#317-do-partial-moments-improve-the-cell-shape) |
| How much error comes from merging cells and how much from the time step? | [318](radiation.md#318-can-a-fixed-number-of-cubics-follow-the-packet), [319](radiation.md#319-what-changes-without-merging), [320](radiation.md#320-how-do-the-earlier-fits-compare), [321](radiation.md#321-does-midpoint-damping-resolve-the-late-wave), [322](radiation.md#322-what-happens-when-only-the-time-step-shrinks) |
| How do material panels affect phase, ordering and cost? | [323](radiation.md#323-does-refining-energetic-steps-recover-phase), [324](radiation.md#324-can-material-coordinates-resolve-the-late-wave), [325](radiation.md#325-can-local-panels-preserve-arrival-order), [326](radiation.md#326-how-much-does-higher-local-order-cost) |
| How can panels follow repeated force changes? | [327](radiation.md#327-must-panels-end-at-force-changes), [328](radiation.md#328-can-reflected-pieces-share-their-original-panel) |
| How do slit clocks affect causality and loss? | [329](radiation.md#329-can-a-scalar-slit-clock-read-the-future), [333](radiation.md#333-what-does-a-tip-return-discard), [334](radiation.md#334-can-angular-retiming-preserve-arrivals) |
| How do independent clocks exchange work and delayed waves? | [330](radiation.md#330-can-independent-clocks-resolve-a-triangle), [331](radiation.md#331-how-can-an-instantaneous-spring-exchange-work), [332](radiation.md#332-can-state-clocks-share-exact-delays), [335](radiation.md#335-what-do-unmatched-schedules-cost), [336](radiation.md#336-can-a-fixed-set-of-echo-trains-resolve-recurring-jumps) |
| How can moving apertures preserve arrival bounds and contract in label coordinates? | [337](radiation.md#337-which-chord-bounds-a-moving-aperture), [340](radiation.md#340-can-a-finite-aperture-matrix-retain-its-support-and-contract), [341](radiation.md#341-can-a-fit-leave-earlier-rows-unchanged) |
| How do moving walls and changing wave speeds affect work and echoes? | [338](radiation.md#338-what-work-accompanies-time-dependent-characteristic-speeds), [339](radiation.md#339-can-signed-packets-follow-the-moving-walls) |
| How does compressing signed flights affect echoes and work? | [342](radiation.md#342-does-a-bounded-signed-fit-preserve-echo-fronts), [345](radiation.md#345-can-recent-flights-retain-their-own-edges) |
| Can a moving aperture contract with a fixed memory window? | [343](radiation.md#343-can-a-moving-aperture-forget-old-inputs) |
| How do finite slit models account for storage and early returns? | [344](radiation.md#344-can-finite-radial-states-conserve-slit-energy), [346](radiation.md#346-can-a-finite-slit-filter-separate-storage-from-loss) |
| How do projection and delay affect loss and echo timing? | [347](radiation.md#347-can-a-joint-projection-protect-recent-fronts), [348](radiation.md#348-can-a-weighted-fit-guarantee-loss-over-each-wall-step), [349](radiation.md#349-can-delayed-label-averages-prevent-early-arrivals) |
| What survives transport by a prescribed map? | [350](radiation.md#350-can-we-transport-the-fronts-separately-from-the-carrier), [351](radiation.md#351-what-does-a-known-transport-map-preserve) |
| When do diffraction and impedance gradients matter? | [352](radiation.md#352-how-much-does-transverse-diffraction-change-a-moving-packet), [353](radiation.md#353-can-a-narrow-band-recover-the-reflected-wave-from-changing-impedance) |
| Can moving echoes share phases or work integrals? | [354](radiation.md#354-can-overlapping-echoes-share-one-phase), [355](radiation.md#355-can-we-integrate-work-without-resolving-every-oscillation) |
| Which Fourier bands retain coherent beams? | [356](radiation.md#356-can-many-beams-share-a-fourier-band), [357](radiation.md#357-what-does-automatic-band-selection-guarantee) |
| What does keeping the residual cost and preserve? | [358](radiation.md#358-can-weak-fourier-modes-wait), [359](radiation.md#359-can-cell-means-preserve-weak-echoes) |
| How does sealed air respond to wall motion? | [360](radiation.md#360-when-does-wall-motion-shift-pressure-phase), [361](radiation.md#361-can-rigid-startup-leave-the-air-quiet), [362](radiation.md#362-when-can-moving-duct-pulses-share-a-history) |
| How do vents affect pressure and ringing? | [363](radiation.md#363-does-a-small-vent-behave-like-a-seal), [364](radiation.md#364-what-remains-in-a-neck-after-closure), [365](radiation.md#365-does-mean-pressure-measure-ringing) |
| Can a moving chamber and vent share a wave history? | [366](radiation.md#366-how-does-the-exterior-affect-a-moving-chamber), [367](radiation.md#367-does-the-wave-arrive-on-time), [368](radiation.md#368-how-much-air-can-be-treated-as-uniform), [369](radiation.md#369-what-does-a-moving-probe-detect-before-arrival) |
| What changes when waves cross in moving gas? | [370](radiation.md#370-how-accurately-can-we-trace-characteristic-feet), [371](radiation.md#371-why-does-the-return-change-before-the-pulse-comes-back), [372](radiation.md#372-do-acoustic-null-labels-decouple-the-waves) |
| Can slow amplitudes capture shear and resonance? | [373](radiation.md#373-can-one-crossing-integral-recover-the-missing-wave), [374](radiation.md#374-does-a-shear-wave-feed-back-into-sound), [375](radiation.md#375-how-far-can-two-changes-of-basis-separate-the-carrier), [376](radiation.md#376-can-potential-vorticity-eliminate-the-transverse-unknown), [377](radiation.md#377-can-fourier-modes-capture-resonant-transfer) |
| How do fitted waves and feedback compare with the vessel model? | [378](radiation.md#378-can-samples-reveal-the-modulation), [379](radiation.md#379-what-does-a-moving-chamber-graph-miss), [380](radiation.md#380-can-a-closed-sum-reproduce-the-vessel-channels), [381](radiation.md#381-can-variable-impedance-ducts-close-a-harmonic-graph) |
| Which duct graphs support causal feedback and distributed returns? | [382](radiation.md#382-can-the-stationary-graph-carry-a-pulse), [383](radiation.md#383-can-moving-branches-balance-work-during-a-chirp), [384](radiation.md#384-can-endpoint-histories-recover-distributed-conversion), [385](radiation.md#385-where-do-endpoint-delays-fail), [386](radiation.md#386-can-the-tangent-graph-run-one-sample-at-a-time) |
| How do fitted tapers and live endpoint histories extend the graph? | [387](radiation.md#387-can-a-fitted-taper-retain-internal-reflection), [388](radiation.md#388-can-the-background-advance-online-too), [389](radiation.md#389-how-many-endpoint-potentials-are-necessary) |
| What history does a variable area segment need? | [390](radiation.md#390-do-state-potentials-suffice-in-a-variable-area-duct), [391](radiation.md#391-when-is-a-cubic-memory-kernel-exact), [392](radiation.md#392-can-ordered-conversions-handle-general-tapers) |
| What survives sampling and feedback in fitted ducts? | [393](radiation.md#393-can-three-samples-determine-a-cubic-memory), [394](radiation.md#394-does-sampled-cubic-memory-survive-feedback), [395](radiation.md#395-can-sampled-cones-conserve-work-on-the-graph) |
| How do energy, arrival times and sampling interact in a stationary duct? | [396](radiation.md#396-does-conserving-modal-energy-preserve-arrival-times), [397](radiation.md#397-can-staggered-scattering-remove-the-reflection-image), [398](radiation.md#398-which-frequency-errors-come-from-sampling), [399](radiation.md#399-can-a-shifted-contour-recover-rigid-echoes) |
| Can delays and poles preserve duct feedback and arrival times? | [400](radiation.md#400-do-stable-fitted-poles-survive-rigid-feedback), [401](radiation.md#401-can-four-radius-samples-give-lossless-compact-memory), [402](radiation.md#402-can-physical-modes-take-over-after-the-drive) |
| Can a live duct drive preserve arrival times and work? | [403](radiation.md#403-can-a-sliding-window-follow-a-live-drive), [404](radiation.md#404-which-cuts-need-a-separate-echo), [405](radiation.md#405-can-the-sliding-split-generate-energy), [406](radiation.md#406-can-symmetric-windows-preserve-drive-work) |
| Can a finite spectral tail preserve work and sharp echoes? | [407](radiation.md#407-can-a-sharp-echo-keep-its-phase-at-late-times), [408](radiation.md#408-does-a-positive-tail-recover-drive-work), [409](radiation.md#409-can-a-finite-ring-carry-the-live-tail), [410](radiation.md#410-what-changes-with-held-input-and-mean-pressure) |
| How do input reconstruction, coupling and motion affect work? | [411](radiation.md#411-can-a-fitted-sine-recover-continuous-work), [412](radiation.md#412-can-both-ports-supply-work), [413](radiation.md#413-can-a-free-pulse-follow-affine-motion) |
| Where do finite tails and sampled junctions lose accuracy? | [414](radiation.md#414-how-long-can-four-nodes-follow-a-held-tone), [415](radiation.md#415-what-if-the-drive-frequency-is-unknown), [416](radiation.md#416-does-averaging-commute-with-joining-ducts) |
| Can pressure moments and resonant densities resolve long memories? | [417](radiation.md#417-can-pressure-moments-close-the-junction), [418](radiation.md#418-can-a-density-replace-resonant-lines) |
| When can a junction be eliminated before folding? | [419](radiation.md#419-does-elimination-scale-to-an-unequal-star), [420](radiation.md#420-is-selective-correction-cheaper), [421](radiation.md#421-what-if-the-delays-do-not-align) |
| How do unequal delays and coincident modes affect a uniform star? | [422](radiation.md#422-can-two-phase-coordinates-resolve-the-held-star), [423](radiation.md#423-can-local-poles-recover-one-continuous-response), [424](radiation.md#424-when-can-one-asynchronous-delay-be-summed-exactly), [425](radiation.md#425-what-happens-when-tangent-poles-coincide) |
| Which phases must survive a held graph reduction? | [426](radiation.md#426-can-the-correction-skip-unused-coefficients), [427](radiation.md#427-when-can-two-delay-series-share-a-fold), [428](radiation.md#428-which-phases-belong-to-the-ports), [429](radiation.md#429-can-a-single-free-bridge-connect-four-ports) |
| When do Laurent expansions resolve returns and angular waves? | [430](radiation.md#430-can-two-return-axes-separate), [431](radiation.md#431-when-do-opposing-delays-share-one-phase), [432](radiation.md#432-does-angular-energy-balance-certify-the-wave), [433](radiation.md#433-do-extra-centers-resolve-the-gap) |
| How do trace bases, sparse corrections and symmetry affect accuracy and cost? | [434](radiation.md#434-can-orthogonal-traces-resolve-the-gap), [435](radiation.md#435-can-a-gaussian-shorten-the-held-star-calculation), [436](radiation.md#436-where-should-image-multipoles-sit), [437](radiation.md#437-which-reflection-blocks-can-be-omitted) |
| When can symmetry or receiver responses be reused? | [438](radiation.md#438-can-reflection-symmetry-accelerate-the-image-fit), [439](radiation.md#439-can-receiver-adjoints-cover-an-angular-interval), [440](radiation.md#440-can-symmetric-factors-survive-unequal-radii) |
| How far can geometry change before reuse fails? | [441](radiation.md#441-can-gmres-rescue-divergent-corrections), [442](radiation.md#442-can-rotated-pairs-share-a-factorization), [443](radiation.md#443-how-far-can-a-circle-deform), [444](radiation.md#444-when-does-radius-interpolation-pay) |
| What can be reused as a rigid wall deforms? | [445](radiation.md#445-can-local-taylor-series-follow-the-wall), [446](radiation.md#446-can-rational-continuation-recover-the-wall-field), [447](radiation.md#447-can-source-locations-follow-the-shape), [448](radiation.md#448-can-wall-pressure-predict-both-fields) |
| How can wall maps handle new drives and close neighbors? | [449](radiation.md#449-can-a-wall-map-accept-new-drives), [450](radiation.md#450-can-two-walls-share-one-pressure-map), [451](radiation.md#451-can-energy-balance-miss-a-wall-error), [452](radiation.md#452-can-finer-integration-resolve-a-narrow-gap) |
| Can adapted pressure modes and corrected integration reduce gap costs? | [453](radiation.md#453-can-fewer-pressure-modes-resolve-the-gap), [454](radiation.md#454-can-the-cross-layer-integrate-its-nearest-singularity-analytically), [457](radiation.md#457-what-does-combining-the-spatial-methods-save) |
| Can passive loads retain repeated returns and long tails? | [455](radiation.md#455-can-two-spherical-dipoles-retain-every-delayed-return), [456](radiation.md#456-can-a-positive-mixture-retain-the-cylindrical-tail) |
| How do angular delays and sphere pair propagation affect feedback? | [458](radiation.md#458-can-three-axial-modes-exchange-energy-passively), [459](radiation.md#459-what-changes-with-the-sphere-pair-green-function), [461](radiation.md#461-where-does-energy-go-under-angular-projection) |
| How can broadband returns between rigid walls be computed faster? | [460](radiation.md#460-how-important-are-broadband-returns-between-lobed-walls), [462](radiation.md#462-can-fixed-distance-nodes-predict-new-cross-matrices) |
| How does motion affect arrivals and work? | [463](radiation.md#463-can-moving-patches-reuse-retarded-times), [465](radiation.md#465-can-a-moving-wall-preserve-sharp-returns-and-work), [466](radiation.md#466-does-guarding-retarded-time-make-a-block-causal), [468](radiation.md#468-does-a-characteristic-mesh-preserve-moving-wall-work), [474](radiation.md#474-can-an-enriched-action-follow-a-curved-wall) |
| How accurately can a sampled path preserve the front and tail? | [464](radiation.md#464-can-a-short-delay-line-retain-a-long-tail), [467](radiation.md#467-what-does-strict-fractional-delay-cost), [469](radiation.md#469-what-does-exact-packet-timing-cost), [470](radiation.md#470-how-much-gain-comes-from-the-physical-derivative) |
| What does storing delayed waves cost in a lossless network? | [469](radiation.md#469-what-does-exact-packet-timing-cost), [471](radiation.md#471-what-does-bounded-delay-storage-dissipate), [473](radiation.md#473-what-drifts-on-a-common-delay-grid), [475](radiation.md#475-can-bounded-segments-avoid-extra-jumps) |
| Can an exact front coexist with a dissipative projection? | [472](radiation.md#472-can-exact-fronts-and-projected-waves-gain-energy-together), [476](radiation.md#476-when-is-a-fixed-front-infeasible) |
| Can a late packet or window be queried without replay? | [477](radiation.md#477-can-one-packet-be-recovered-in-isolation), [478](radiation.md#478-can-adjacent-packet-coefficients-share-work), [481](radiation.md#481-can-a-whole-window-share-the-packet-scan) |
| How do spectral truncation and clustered modes affect a lossless network? | [479](radiation.md#479-what-does-a-finite-spectrum-preserve), [480](radiation.md#480-can-unitary-crossings-count-clustered-modes) |
| Can local corrections restore sharp returns to a finite spectrum? | [482](radiation.md#482-can-local-jumps-repair-a-gaussian-filter), [483](radiation.md#483-can-a-late-point-skip-distant-edges), [484](radiation.md#484-does-compact-support-help-with-three-delays) |
| What information survives folding a flight into a standing wave? | [485](radiation.md#485-what-must-a-standing-wave-retain) |
| When can local corrections share work? | [486](radiation.md#486-can-nearby-returns-share-a-contour), [487](radiation.md#487-can-moments-replace-edge-and-sample-pairs) |
| What can local and global eigenspaces compress? | [488](radiation.md#488-can-scattering-eigenchannels-keep-fixed-delays), [489](radiation.md#489-can-a-small-solve-retain-the-physical-delays), [490](radiation.md#490-how-many-global-modes-connect-two-junctions) |
| What must a reduced junction model retain? | [491](radiation.md#491-can-local-corrections-restore-sharp-fronts), [492](radiation.md#492-can-a-dark-state-be-released), [493](radiation.md#493-can-one-probe-avoid-enumerating-returns) |
| Which fronts survive finite storage? | [494](radiation.md#494-how-many-fronts-remain-in-flight), [495](radiation.md#495-can-fixed-storage-preserve-later-jumps) |
| How does switching redistribute stored energy? | [496](radiation.md#496-what-does-switching-cost-in-a-finite-basis), [497](radiation.md#497-can-a-packet-carry-the-switch-mismatch) |
| Can different pulse shapes share propagation work? | [498](radiation.md#498-can-several-pulse-shapes-share-one-front-queue), [499](radiation.md#499-can-one-probe-reuse-side-moments) |
| Can fronts survive repeated switching? | [500](radiation.md#500-can-envelope-jumps-handle-repeated-switches) |
| What limits late queries on the two-junction control? | [501](radiation.md#501-can-contour-inversion-recover-a-late-probe), [502](radiation.md#502-can-a-scalar-phase-give-the-residues), [503](radiation.md#503-can-squaring-skip-the-projected-march) |
| Which methods allow arbitrary graph wiring? | [504](radiation.md#504-can-arbitrary-wiring-preserve-repeated-modes), [505](radiation.md#505-can-arbitrary-wiring-share-a-powered-update), [506](radiation.md#506-when-can-a-nodal-solve-replace-path-doubling), [507](radiation.md#507-can-pressure-elimination-recover-invisible-cycles), [508](radiation.md#508-can-real-nodal-inertia-count-every-mode), [509](radiation.md#509-do-mixed-junction-ranks-still-permit-sparse-elimination), [510](radiation.md#510-can-a-directed-cut-preserve-the-full-phase-count) |
| When does graph preprocessing pay off? | [511](radiation.md#511-can-a-feedback-cut-handle-interior-forcing), [512](radiation.md#512-does-recursive-separation-beat-cached-sparse-orderings), [513](radiation.md#513-what-can-a-recursive-scattering-cache-reuse), [514](radiation.md#514-can-spectral-partitioning-recover-locality-after-relabeling) |
| How can a graph solver detect hidden modes and unreliable edits? | [515](radiation.md#515-can-a-scattering-tree-recover-modal-residues), [516](radiation.md#516-which-solver-should-handle-local-edits), [517](radiation.md#517-can-elimination-retain-hidden-modes), [518](radiation.md#518-can-cayley-inertia-count-arbitrary-unitary-networks), [519](radiation.md#519-does-successful-fallback-guarantee-accurate-ports), [520](radiation.md#520-what-does-guarded-modal-recovery-cost-end-to-end) |
| How do loss, dispersion and weak rotations affect graph solvers? | [521](radiation.md#521-where-does-a-passive-dispersive-leaf-store-energy), [522](radiation.md#522-can-contours-count-damped-poles), [523](radiation.md#523-can-paired-ports-preserve-weak-rotations), [524](radiation.md#524-does-passive-time-stepping-preserve-fronts), [525](radiation.md#525-do-residues-predict-passive-modal-decay) |
| Which pole and rotation data survive parameter changes and graph reduction? | [526](radiation.md#526-can-simple-poles-follow-changing-loss), [527](radiation.md#527-which-angle-should-be-stored), [528](radiation.md#528-what-if-the-two-paths-differ), [529](radiation.md#529-which-rotation-chains-can-be-fused) |
| How can a solver preserve small phase differences and check the resulting fields? | [530](radiation.md#530-can-symbolic-paths-preserve-phase-cancellation), [531](radiation.md#531-which-phases-can-a-spanning-forest-remove), [532](radiation.md#532-can-a-precision-selector-check-every-field), [533](radiation.md#533-can-the-compiler-discover-a-shared-phase-difference), [534](radiation.md#534-which-input-should-the-phase-difference-replace) |
| How do nonlinear phases and weak coupling affect field accuracy and cost? | [535](radiation.md#535-can-polynomial-division-preserve-a-nonlinear-phase), [536](radiation.md#536-when-is-checking-the-phase-worth-its-cost), [537](radiation.md#537-what-does-a-known-ring-add-to-phase-correction) |
| How do cycles and exact constraints affect weak fields? | [538](radiation.md#538-can-wiring-reveal-the-cycles-to-scale), [539](radiation.md#539-when-can-a-detected-null-space-be-treated-as-exact), [540](radiation.md#540-can-a-weak-field-leak-between-drives), [541](radiation.md#541-which-cycles-need-a-coupled-solve) |
| How do pivot choices and precision affect cancellation? | [542](radiation.md#542-which-zeros-survive-a-change-of-basis), [543](radiation.md#543-can-a-singleton-cycle-prevent-cancellation), [544](radiation.md#544-can-wiring-alone-choose-the-pivots), [545](radiation.md#545-how-much-does-fixed-point-recovery-cost) |
| Can precision and solver reuse keep up with changing inputs? | [546](radiation.md#546-can-one-moving-angle-anchor-all-six-rotations), [547](radiation.md#547-can-the-solve-choose-its-own-precision), [548](radiation.md#548-when-does-motion-invalidate-inverse-reuse), [549](radiation.md#549-can-a-real-solve-handle-motion-of-every-body) |
| How do moving lines, solver precision and wall work affect accuracy? | [550](radiation.md#550-how-much-does-relative-geometry-save-for-moving-lines), [551](radiation.md#551-when-does-mixed-precision-need-a-complex-residual), [552](radiation.md#552-does-causal-propagation-recover-moving-wall-work), [553](radiation.md#553-can-a-smooth-cutoff-preserve-complex-feedback) |

For the spherical shell, the lossless chain in [Trial 187](radiation.md#187-can-a-passive-two-port-model-enforce-the-first-arrival) returns the wave. Truncation in [Trial 190](radiation.md#190-can-a-finite-impulse-response-remove-the-chains-return-passively) removes the recurrence but also cuts the tail. [Trial 193](radiation.md#193-can-outgoing-sphere-poles-continue-the-two-port-tail) tests a decaying continuation. The separate local march in [Trial 194](radiation.md#194-does-the-local-shell-still-work-with-the-higher-degree-outlet) combines the outlet from [191](radiation.md#191-can-a-real-outgoing-boundary-store-energy-at-higher-degrees) with the travel time of [192](radiation.md#192-can-a-local-action-enforce-the-shell-travel-time). Weak high-degree signals still require refinement.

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

#### 195. Can fitted edges preserve the shell delay?

Keep Trial 194's radii and one step per edge. At $\omega=\ell+1/2$ transfer $(y,y')$ across each edge of length $h$ using $y''=[\ell(\ell+1)/r^2-\omega^2]y$. Write the transfer rows as $(A,B)$ and $(C,D)$. A degree 26 Taylor expansion agreed with the spherical Hankel basis for $A,B/h,D$ within 2.06e-12 in absolute value. With $\theta=\omega h$ fit the edge impedance and add the two endpoint weights to the respective nodes,

$$
Z=\frac{h\cos^2(\theta/2)}{B},\qquad
(\Delta k_L,\Delta k_R)=\frac{(A-\cos\theta,D-\cos\theta)}{B}.
$$

Add one to $k_0$. Require positive impedances and nonnegative assembled weights. Degree 128 at rate 32 failed this check. In the node equations weight each incident wave and its contribution to the adjacent edge count by its own $Z$, including at the outlet. Weight the edge squares in both energies by the same $Z$. The outgoing update and Trial 194's work identity carry over.

For $u=\sin^{12}(\pi t/2)\cos(\nu(t-1))$ on $[0,2]$ and zero elsewhere, compare 40 units against Trial 191's transfers. Entries give relative trace errors from Trial 194 and then the fit.

| Degree | Rate | $\nu$ | Surface | Microphone | Escaping |
|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 14 | 0.00608 → 0.00252 | 0.168 → 0.0268 | 0.195 → 0.0170 |
| 32 | 512 | 14 | 0.000385 → 0.000157 | 0.0102 → 0.00168 | 0.0118 → 0.00106 |
| 64 | 128 | 14 | 0.0290 → 0.0104 | 1.44 → 0.0980 | 1.64 → 0.194 |
| 64 | 512 | 14 | 0.00190 → 0.000646 | 0.0858 → 0.00614 | 0.100 → 0.0122 |
| 64 | 512 | 128 | 0.00375 → 0.00158 | 0.0659 → 0.0438 | 0.0963 → 0.0741 |

At degree 64 and carrier 14 the microphone peak was 1.52e-11. Tripling reference rate and extending the period from 64 to 80 changed that trace by at most 1.46e-5 relatively. The best fit depends on the output. At degree 32, rate 512 and carrier 14, fitting at $0.85\ell$ reduced microphone error to 0.000977 but raised escaping error to 0.00256.

Impulse arrivals at rates 32, 128 and 512 were exactly at steps 58, 232 and 928. Across fitted pulses, impulses and random drives (seed 195), replay was bitwise exact and peak balance defects were below 1.35e-14 of peak work. At degree 64 and rate 32, eight silent units after four random units left 0.00663 of peak work stored. At degree 64 and rate 512 fitting increased setup from 0.207 to 1.25 ms and array storage from 49704 to 57128 bytes. The checkpoint stayed at 22792 bytes and the 40-unit march took 175 ms versus 200 ms (medians of five after warmup without energy reads).

#### 196. Can a spherical outlet handle a deformed body?

For $\mu=\cos\vartheta$ set the inner radius $a=1+0.25P_2(\mu)$ and outer radius $R=2$. An axial point source at $z=0.5$ inside the body gives an exact exterior pressure $p=e^{-ikd}/d$ with $d^2=r^2+z^2-2rz\mu$. Prescribe its inner flux density $-a^2p_r+(1-\mu^2)a'p_\mu$ per unit $\mu$ and azimuth. The exact far amplitude is $e^{ikz\mu}$.

Map $r=a+bx$ with $b=R-a$ and $0\le x\le1$. Use tensor Legendre degrees $(n,L)$ in $(2x-1,\mu)$ with $n+2$ and $3(L+1)$ Gauss points. For test function $v$ integrate

$$
\frac{r^2}{b}p_xv_x+b(1-\mu^2)
\left(p_\mu-\frac{(1-x)a'}b p_x\right)
\left(v_\mu-\frac{(1-x)a'}b v_x\right)-k^2br^2pv.
$$

Subtract the outer modal load $R^2 k h_\ell^{(2)\prime}(kR)/h_\ell^{(2)}(kR)$ times the corresponding pressure and test traces. The inner flux supplies the right side. Check relative pressure and far amplitude errors with 192 angular Gauss points. Normalize outgoing power as $-\Im\int\bar p R^2p_r\,d\mu/(2k)$, exactly one for the source.

| $k$ | $(n,L)$ | Inner | Outer | Far | Absolute power error |
|---:|---:|---:|---:|---:|---:|
| 4 | (8,16) | 4.80e-8 | 1.29e-9 | 1.16e-9 | 1.01e-9 |
| 14 | (8,40) | 0.162 | 0.168 | 0.167 | 0.0784 |
| 14 | (20,16) | 0.00106 | 0.000419 | 0.000390 | 2.67e-6 |
| 14 | (16,32) | 8.68e-9 | 7.62e-9 | 7.65e-9 | 1.48e-9 |
| 14 | (20,40) | 8.99e-14 | 1.19e-13 | 7.92e-14 | 3.04e-14 |

At $k=14$ and $(20,40)$ doubling angular quadrature kept all three field errors below 1.67e-13. Applying the monopole load to every mode gave 0.0139 far error despite a power imbalance of only 6.22e-15. The dense matrix occupied 11.86 MB and assembly and solve took 31.6 and 33.8 ms (medians of five after warmup). This harmonic test couples angles inside a stationary axisymmetric shell and separates them only at the spherical outlet.

#### 197. How much do mutual returns change the shadow?

Replace Trial 184's source by a unit sphere with prescribed normal speed. Keep the other sphere rigid and both local polar axes pointing toward the opposite center. In the basis $Y_n=\sqrt{2n+1}P_n$ with measure $d\mu/2$, unit outgoing speed in mode $n$ produces

$$
p_n=a_n h_n^{(2)}(kr)Y_n(\mu),\qquad a_n=-i/h_n^{(2)\prime}(k).
$$

Project this field and $i\partial_{r_{\rm receiver}}p_n/k$ on the opposite surface with 128 Gauss points to form $P,V$. For a unit drive in each column on the first sphere, the two outgoing coefficient matrices and pressure responses are

$$
A=(I-V^2)^{-1},\quad B=-VA,\qquad
Z_s=ZA+PB,\quad Z_c=ZB+PA,\qquad
Z_{nn}=a_n h_n^{(2)}(k).
$$

Sum both fields at the microphone. For $k=0.2,2,4,8,14,20,28,36$ the monopole solution agreed with the closed two-monopole formula within 1.87e-14 absolutely. A single scattering at degree 48 agreed with the independent spherical expansion within 1.67e-13.

With 239 check points compare the Hermitian parts of $Z_s\pm Z_c$ against far-field power for unit-normalized symmetric and antisymmetric drives. Across degrees 0, 4, 12, 24, 36, 48 and 64 relative power and transpose reciprocity defects stayed below 6.31e-12. Yet for a uniform drive the worst combined surface speed residual fell from 0.248 at degree 0 to 0.0417, 2.97e-5 and 2.49e-11 at degrees 36, 48 and 64. At degree 64 and $k=14$ the solve including projections took 6.11 ms (median of nine after warmup) and $V$ occupied 67600 bytes.

Use Trial 195's carrier 14 pulse uniformly on the first sphere. Invert the transfers over period 32 at rate 128 with $0<k<80$. Compare the first 24 units against degree 80 with 176 Gauss points, period 64, rate 256 and cutoff 96. The last column measures peak microphone magnitude before Trial 184's $t_*$ divided by reference peak 0.22216.

| Degree | Relative microphone error | Mean self pressure error (relative) | Mean cross pressure error (relative) | Early fraction |
|---:|---:|---:|---:|---:|
| 0 | 1.16 | 0.0127 | 0.143 | 0.0272 |
| 12 | 1.20 | 0.00795 | 0.191 | 0.157 |
| 24 | 0.0747 | 0.000303 | 0.00892 | 0.0216 |
| 36 | 2.27e-5 | 1.26e-7 | 3.17e-6 | 1.23e-5 |
| 48 | 4.91e-9 | 2.63e-11 | 7.21e-10 | 2.28e-9 |
| 64 | 9.71e-10 | 2.33e-11 | 6.74e-10 | 6.25e-10 |

At degree 64 building 407 frequencies took 1.56 s. Truncating successive applications of $-V$ after 1, 2, 4, 8 and 12 scatterings gave microphone errors 0.103, 0.139, 0.0246, 0.000796 and 2.59e-5. A second reflection alone made the answer worse. The full solve includes repeated returns, but finite angular resolution and band-limited inversion still allow a signal before the geometric arrival.

#### 198. Can two spheres exchange finite histories?

Keep Trial 197's pulse, reference and first 24 units. At degree 48 exchange outgoing speed vectors $a=e_0u+G*b$ and $b=G*a$, where $*$ denotes discrete convolution and $G$ comes from $-V$. Apply the opposite pressure row $P_0$ and both microphone rows to the same histories. For each body's own monopole use $1-1/(1+s)$, integrating the exponential over one step with a degree-nine interpolant through the current and nine preceding samples.

For Trials 198 and 201 invert exchange and observation rows on a period-32 grid at rate $F$. Extrapolate real DC linearly in $k^2$ from 0.001 and 0.0005. Keep unit weight through 36, then taper by the regularized beta function $I_{1-x}(12,12)$ with $x$ increasing linearly to one at the last bin below $\min(180,\pi F)$. Zero higher bins and retain lags 1 through $22F$. Trace errors below are relative Euclidean norms.

| Rate | Self | Cross | Microphone | Build (s) | ms/step | Kernel / checkpoint (bytes) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 7.73e-6 | 1.95e-4 | 6.11e-5 | 0.984 | 1.03 | 14350336 / 552080 |
| 64 | 2.55e-9 | 1.80e-9 | 5.03e-9 | 1.58 | 2.71 | 28700672 / 1104016 |
| 128 | 2.89e-11 | 1.54e-9 | 5.02e-9 | 1.67 | 5.44 | 57401344 / 2207888 |

Replay from step $3F+7$ was exact. At rate 64 work $\sum u p_s/F$ was 0.16006950354 against 0.16006950365. The early microphone fraction was 2.21e-9. Suppressing lags before 3/16 for exchange and cross pressure and before 3 and 1 for the respective microphone rows raised microphone error to 3.01e-6. On the period-32 grid the largest exchange spectral radius was 0.623, the largest singular value 2.09 and the antisymmetric DC resistance -5.75e-10. These samples alone establish neither stability nor passivity.

#### 199. How much does deformation change the pair?

Use two identical surfaces $a=1+0.05P_2(\mu)$ with centers 2.375 apart and microphone 2.8125 beyond the second center. The gap is 0.275. A ray normal to the first surface and tangent to the second, followed by the second body's meridian arc and a tangent to the microphone, gives arrival 4.52707204.

Scale each outgoing Hankel mode to unit radial value at the equator. Project local and opposite normal speeds $i\partial_n p/k$ onto Trial 197's basis with $2L+24$ Gauss points and measure $a\sqrt{a^2+(1-\mu^2)(a')^2}\,d\mu/2$. Call the matrices $X,Y$ and the projected constant $d$. Solve

$$
(X\pm Y)(A\pm B)=d.
$$

Use the same measure to integrate surface pressures for work. At degree 64 the spherical limit matched Trial 197 within 6.94e-14 through $k=36$. Prescribing Trial 196's exact source speeds on both surfaces gave relative surface, far and microphone errors below 2.79e-14 at $k=0.2,2,14,36,64$. For uniform drive, 311 independent nodes at Trial 197's frequencies gave speed residual at most 6.19e-11 and relative power defect at most 3.36e-14. Adding 48 and 64 raised these to 1.83e-4 and 2.43e-8.

Repeat Trial 197's pulse inversion with reference degree 112, period 64, rate 256 and cutoff 96. Raising reference degree to 144 changed all traces by less than 3.82e-13 relatively. The reference microphone peak was 0.20620.

| Shape and degree | Self | Cross | Microphone | Early fraction | Build (s) |
|---|---:|---:|---:|---:|---:|
| Spheres 80 | 0.0219 | 1.12 | 0.778 | 6.73e-10 | 0.726 |
| Deformed 24 | 3.51e-4 | 0.00898 | 0.0681 | 0.0198 | 0.0925 |
| Deformed 36 | 1.52e-7 | 5.27e-6 | 1.20e-5 | 7.45e-6 | 0.145 |
| Deformed 48 | 2.35e-11 | 7.02e-10 | 4.32e-9 | 1.49e-9 | 0.221 |
| Deformed 64 | 1.52e-11 | 5.08e-10 | 5.79e-10 | 4.04e-10 | 0.366 |

Starting with $X^{-1}d$ and applying $-X^{-1}Y$ successively at degree 64 gave microphone errors 0.110, 0.153, 0.0316, 0.00142 and 2.91e-6 after 1, 2, 4, 8 and 16 returns against the direct solve on the same grid.

#### 200. Can a fitted pair preserve work?

At rate 32 fit separate self, cross and first-drive microphone responses $H$ from Trial 199. Use 381 positive bins through 50 on a period-48 grid at degree 96 plus zero response at DC. With $z=e^{-ik/32}$ minimize squared residuals of

$$
H\left(1+\sum_{j=1}^{16}a_jz^j\right)
-\sum_{j=0}^{639}b_jz^{j+D}
$$

over real coefficients with squared-norm penalty 1e-10. Set $D=0,9,145$ respectively. Both pressure outputs combine self and cross responses by symmetry. The microphone covers only the first drive. Cross and microphone traces stayed exactly zero before their delays.

On 4096 frequencies the minimum real part of either pressure eigenvalue $S\pm C$ was -2.47 for a 14-unit FIR, -4.58e-6 with recursion, -1.62e-8 for a 20-unit FIR and 8.08e-9 with recursion. For the last fit add 1e-7 to self resistance. Maximum pole modulus was 0.8736. Write $S\pm C=N_\pm/Q$ with common denominator and expand $N_\pm\bar Q=\sum c_jz^j$. On a $2^{22}$-point grid the real minima for minus and plus were 5.03e-8 and 8.94e-8. Both exceed the linear interpolation error bounds $(2\pi/2^{22})^2\sum j^2|c_j|/8$ of 2.19e-8 and 2.69e-8. This checks continuous-frequency passivity of the fitted pressure pair in floating point.

Against degree 112, period 79, rate 256 and cutoff 72, carriers 6, 14 and 24 gave first-24-unit errors below 2.18e-6 and relative work errors below 1.57e-7. At carriers 32 and 44 microphone errors reached 0.00221 and 1.66. Passivity does not extend the accurate bandwidth.

For $2^{18}$ two-input Gaussian samples (seed 2026), minimum cumulative work was 0.0211, replay from sample 137 was bitwise exact and peak output after 1024 silent samples was 1.82e-24 over the next 1024. Coefficients and state occupied 17000 and 26864 bytes. Training responses took 1.25 s. Median fit and 1024-sample block times after warmup were 85.8 and 1.26 ms over five and 21 runs respectively.

#### 201. Can deformed bodies return echoes beyond the stored lags?

Exchange projected speed moments with Trial 198's kernels at degree 48. For local and opposite integrated pressure rows $p,t$ and microphone rows $M$ in Trial 199's outgoing basis, use

$$
G=-YX^{-1},\qquad Z=pX^{-1},\qquad
C=(t-ZY)X^{-1},\qquad H=MX^{-1}.
$$

The two histories satisfy $a=du+G*b$ and $b=G*a$. Cross pressure is $C*a$ and self pressure combines $C*b$ with the direct response $Zd$ to $u$. Shift the tapered direct impulse by one time unit and keep lags zero through $23F$. Delay the returning self contribution equally. At rate 64 only self pressure arrives 64 samples late. Advance it by 64 samples offline for errors and work. Cross pressure and microphone retain their original timing. This leaves simultaneous live mechanical feedback untested.

| Rate | Aligned self | Cross | Microphone | Build (s) | ms/step | Model / checkpoint (bytes) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5.54e-5 | 0.00160 | 4.42e-4 | 0.321 | 0.901 | 14356624 / 558088 |
| 64 | 1.05e-8 | 3.01e-7 | 8.03e-8 | 0.658 | 2.54 | 28712848 / 1116168 |

At rate 64 against Trial 199 the early microphone fraction was 1.47e-9 and aligned work was 0.16031878978 against 0.16031878923. Restart at step $F+7$ was exact at both rates. At rate 64 the last two units through time 128 retained 8.43e-36 of the first 24 units' output norm. Peak sampled exchange radius and singular value were 0.793 and 2.15. Aligned symmetric and antisymmetric resistances stayed positive on sampled $0<k\le36$ but reached -6.59e-9 and -1.80e-10 over the full grid. At rate 32 the symmetric minimum was -5.15e-5. Decay in this run gives no passivity guarantee.

After the two-unit pulse and 22 units of history, disabling exchange by setting $G=0$ gave exactly zero microphone output in both windows below. With exchange enabled, compare against Trial 199's period-64 reference sampled at rate 64. Drift measures the relative change when extending the reference period to 96. Each error uses its own window's reference norm. The two recursive norms are only 1.09e-7 and 1.84e-9 of the first 24 units' reference norm.

| Time window | Reference norm | Recursive norm | Relative error | Reference drift |
|---|---:|---:|---:|---:|
| $[24,30)$ | 7.375e-8 | 7.366e-8 | 0.00183 | 1.79e-8 |
| $[30,36)$ | 1.2445e-9 | 1.2447e-9 | 0.00161 | 1.14e-6 |

#### 202. Can self pressure act without a delay?

At $F=64$ the last 64 samples of Trial 201's unshifted periodic direct impulse contain 0.460 of its norm. Keeping only lags 0 through 1408 gives maximum absolute response error 0.248 below $k=36$. Instead fit the isolated $Zd$ at degree 48 on $k=0,0.1,\ldots,48$ with zero DC and conjugate reflection. For $z=e^{-ik/F}$ use

$$
S_0(z)=\sum_{j=0}^{12}b_j z^j+\sum_{\ell=1}^6 c_\ell z/(1-p_\ell z).
$$

Start with poles $\exp(s/F)$ for $s=-1,-1\pm2i,-2,-1\pm4i$. Six times fit $S_0-H\sum_\ell r_\ell z/(1-p_\ell z)$ to target $H$ by least squares and replace the poles with the eigenvalues of $\mathrm{diag}(p)-\mathbf1 r^\top$. Refit without the correction, add 7e-9 to $b_0$ and cascade nine real second-order sections. Current gain was 0.99777936571 and maximum pole modulus 0.984507.

On a $2^{22}$-point grid the first 12288 impulse samples gave minimum real response 7.06e-9. Trial 200's interpolation bound was 2.32e-9 or less. Weighting the absolute impulse by $r^j$ with $r=e^{0.008}$ bounds the omitted response by $r^{-12288}|b_0|\prod(1+r|\mathrm{zero}|)/\prod(1-r|\mathrm{pole}|)$, below 8.74e-28. This floating-point passivity check covers only the isolated load.

Against degree 112, period 64, rate 256 and $0\le k<181$, maximum absolute sampled error through 48 was 7.50e-9 and reached 0.462 through 180. For $\sin^{12}(\pi t/2)\cos(\omega(t-1))$ on $[0,2]$, carriers 14, 44, 64 and 128 gave relative errors 7.08e-9, 1.97e-8, 1.00e-5 and 0.0464 over $[0,24)$. No alignment was applied.

Sampling took 0.217 s and median fitting took 4.85 ms. Median filter calls for one and 1024 samples took 14.8 and 22.3 µs. Coefficients and state occupied 432 and 144 bytes. For $2^{18}$ Gaussian samples with seed 2026, minimum cumulative work was 0.00981 and replay from sample 71 was exact.

#### 203. Can both bodies respond in the current step?

Keep Trial 201's degree-48 delayed rows at rate 64. Combine their returning pressure and Trial 202's filter history into $h$, so $p=h+g u$ with current gain $g$. For identical initially resting ports with mass $M=0.5$, damping $R=0.15$ and stiffness $K=98$, apply Trial 202's carrier-14 force only to the first port. Solve for midpoint velocity before updating either history.

$$
u=\frac{f-h+2MFv-Kq}{2MF+R+K/(2F)+g},\qquad
q'=q+u/F,\qquad v'=2u-v.
$$

For a reference use Trial 199's degree-112 pressure matrix and both microphone drives at rate 256, period 64 and $0<k<96$. Add $R+i(Mw-K/w)$ to each pressure diagonal and solve for both velocities. Use $w=2F\tan(k/(2F))$ for midpoint mechanics and $w=k$ for continuous mechanics. Relative trace errors over $[0,24)$ separate the two effects. Extending the period to 96 changed each reference below 5.5e-15.

| Reference | Driven speed | Other speed | Driven pressure | Other pressure | Microphone |
|---|---:|---:|---:|---:|---:|
| Midpoint | 9.73e-9 | 3.07e-7 | 1.00e-8 | 3.42e-7 | 9.99e-8 |
| Continuous | 0.0386 | 0.0844 | 0.0385 | 0.0457 | 0.0381 |

Radiation work $\sum u^\top p/F$ was 0.035150553549 against 0.035150553546 for midpoint mechanics. Its cumulative minimum was zero. Subtracting damping, radiation work and final mechanical energy from applied work left -1.39e-17. The symmetric and antisymmetric pressure resistances sampled at spacing $\pi/128$ had minima 1.87e-10 and 6.60e-9 at DC. Positivity between samples remains unchecked.

With the first speed prescribed instead, self, cross and microphone errors were 1.44e-8, 3.01e-7 and 8.03e-8 without the former 64-sample delay. The build with saved filter took 0.702 s. Prescribed and coupled runs took 2.94 and 2.62 ms per step. Coupled model and checkpoint used 28701496 and 1104192 bytes. Replay from step 71 was exact. The output norm over $[126,128)$ was 2.78e-37 of the first 24 units.

#### 204. Can a recursive tail replace the long history?

Prescribe Trial 203's carrier-14 speed. Keep the first $L$ lags of the exchange, pressure and microphone rows and call the remaining blocks $T_0,T_1,\ldots$. With Gaussian projections $X,Y$ to 12 channels per side, normalized by the square root of the original dimension and seeded with 204, form $H_s=[XT_{i+j+s}Y]_{i,j=0}^{95}$. Truncate the singular value decomposition $H_0\approx U\Sigma V^\top$. For $P=\Sigma^{-1/2}U^\top$ and $Q=V\Sigma^{-1/2}$ use

$$
A=PH_1Q,\qquad B=P[XT_i]_{\rm vertical},\qquad
C=[T_jY]_{\rm horizontal}Q,\qquad T_j\approx CA^jB.
$$

Feed each moment leaving the retained history into this recurrence. The last column divides the output norm over $[126,128)$ by that over $[0,24)$. Both late errors use Trial 201's microphone windows and Trial 199's period-64 reference.

| $L$ / rank | Pole radius | Error 24–30 | Error 30–36 | Final norm ratio |
|---|---:|---:|---:|---:|
| 512 / 124 | 0.984508 | 2.02e-6 | 3.99e-6 | 7.92e-36 |
| 576 / 128 | 1.016075 | 1.41e-6 | 3.33e-6 | 1.57e23 |

Both fits reproduced the original tail within 5.61e-10 in absolute Frobenius norm and had peak sampled exchange radius 0.793. Neither test caught the unstable second fit. For 512 lags the first 24 units matched Trial 203's prescribed errors to three significant figures. Work was 0.16031879092 against 0.16031878923. The symmetric resistance reached -6.42e-9 on 1025 samples from DC to Nyquist, so this compression lost passivity. Zeroing the first 17 exchange and pressure lags and the first 264 and 112 respective microphone lags raised the early microphone fraction from 1.47e-9 to 6.18e-4 and the microphone error to 0.161.

The 512-lag build took 1.03 s and stepping took 0.691 ms with direct filtering in a block. Model and checkpoint used 10660632 and 403536 bytes. Replay from step 701 was exact. Coupled motion with this compression remains untested.

#### 205. Can exponential integration recover continuous motion?

Return to Trial 203's full delayed rows. For $x=(q,v)^\top$, $A=\left[\begin{smallmatrix}0&1\\-K/M&-R/M\end{smallmatrix}\right]$, $b=(0,1/M)^\top$ and $E=\exp(A/F)$, integrate free motion exactly. Approximate the forced increment by fitting 80 real vector weights to the exact harmonic increment.

$$
x_n=Ex_{n-1}+\sum_{j=0}^{79}B_j(f-p)_{n-j},\qquad
\sum_j B_j z^j\approx(ikI-A)^{-1}(I-zE)b.
$$

Use 1025 evenly spaced frequencies through 48, enforce DC by eliminating $B_0$ and append $10^{-7}I$ to the least-squares matrix with zero target. If $v_*$ omits the current force term, solve $(f-p)_n=(f_n-h_n-gv_*)/(1+g B_{0,v})$. The fit took 6.03 ms. Model and checkpoint used 28702776 and 1105456 bytes. Steps took 2.66–2.88 ms.

| Carrier | Driven speed | Other speed | Driven pressure | Other pressure | Microphone | Absolute relative work error |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 9.99e-9 | 3.30e-7 | 1.24e-8 | 2.94e-7 | 9.59e-8 | 2.29e-10 |
| 14 | 1.00e-8 | 3.02e-7 | 9.43e-9 | 3.43e-7 | 9.84e-8 | 1.32e-9 |
| 24 | 5.23e-9 | 2.83e-7 | 1.26e-8 | 8.14e-7 | 8.45e-7 | 4.58e-9 |
| 32 | 4.92e-7 | 3.99e-4 | 1.06e-5 | 8.69e-4 | 0.00239 | 7.51e-9 |

Errors use Trial 203's continuous reference. Period extension changed traces by less than 1.35e-14. Cumulative radiation work stayed nonnegative. The final energy residual stayed below 4.38e-11 in magnitude, but trapezoidal integration of net mechanical power gave peak transient imbalance up to 6.78e-5. At carrier 14 replay from step 71 was exact and the final norm ratio was 2.77e-37.

Sampled absolute mobility error through 48 stayed below 1.64e-8, yet real mobility reached -0.0620 over the full band. For each symmetry sign the sampled product of the exchange determinant and $1+YZ_\pm$ (mobility $Y$, pressure impedance $Z_\pm$) had zero winding to roundoff and magnitude above 0.327 on the reflected grid with spacing $\pi/128$. This checks the tested coupling numerically. The fitted mechanics lack a general passivity guarantee.

#### 206. Can midpoint motion match resonance and slope?

In Trial 203's midpoint solve replace mass and stiffness by

$$
s=\sqrt{K/M}/(2F),\qquad m=M\cos^2s,\qquad \kappa=K(\sin s/s)^2.
$$

At $k=14$ the reactance $mw-\kappa/w$ with $w=2F\tan(k/(2F))$ vanishes and its derivative equals $2M$. The stored energy $E=(m\|v\|^2+\kappa\|q\|^2)/2$ satisfies $E'-E=u^\top(f-p-Ru)/F$. Use midpoint speed for work. With 65536 independent two-port Gaussian force samples from seed 206 and no acoustic load, peak cumulative imbalance was 1.31e-12 or less.

At spacing 0.001 through 48, tuning at $F=64$ reduced peak absolute mobility error from 2.396 to 0.00198. Doubling the rate successively gave 4.90e-4, 1.22e-4 and 3.05e-5. With Trial 203's full load at 64, carrier 14 gave relative errors of 0.000968 in driven speed and 0.00104 at the microphone against continuous motion. At 32 they rose to 0.0160 and 0.0157. Peak work imbalance stayed below 2.78e-17 across carriers 6, 14, 24 and 32. The mechanical update alone took 4.40 µs. Coupled steps took 2.35–2.44 ms with 28701512 model bytes and 1104192 checkpoint bytes. Replay at step 71 was exact for carrier 14.

#### 207. Can finite pressure rows certify passivity?

Fit the complete pair response at $F=64$ using Trial 199's period-64 data below 56 and zero DC. Start the self row with 3072 samples of Trial 202's isolated impulse, undoing its 7e-9 gain addition. Fit the residual with 2688 real taps per row starting at lags 36, 18, 290 and 113 for self, cross and the two microphone drives. Stack real and imaginary parts and weight each singular value $\sigma$ of the delayed Fourier matrix by $\sigma/(\sigma^2+10^{-14})$ in the inverse. Add 5e-10 to the current self tap, giving $g=0.99777935921$. Fitting took 0.853 s.

In the orthonormal sum and difference channels, write $H=S\pm C$ for self and cross pressure rows. Seek a real causal factor $L$ such that on the unit circle

$$
\Re H=|L|^2+d_0+\sum_{j>0}d_j\cos(j\theta),\qquad
\delta=d_0-\sum_{j>0}|d_j|>0.
$$

Factor $\Re H-2\times10^{-10}$ by taking the inverse transform of its logarithm on $2^{22}$ points, halving the endpoints of the causal half, discarding negative lags and exponentiating back in frequency. Truncate the impulse to 3072 taps and take four Newton corrections to the autocorrelation equations. Recompute the residual exactly from the stored binary coefficients using integer arithmetic at scale $2^{160}$ for the factor and $2^{320}$ for its products. Subtract the squared norm at lag zero and twice the autocorrelation at positive lags. Both margins exceeded 1.99997e-10. This 4.84 s check covers every frequency of the pressure pair. Microphone rows are observations.

For a modal speed prefix $x$ of length $N$, zero outside the prefix, let $y=L*x$. The nonnegative loss per sample and energy retained at the cut are

$$
F D_n=y_n^2+\delta x_n^2+\tfrac12\sum_{j>0}|d_j|(x_n+\operatorname{sgn}(d_j)x_{n-j})^2,\qquad
F E_N=\sum_{n\ge N}y_n^2+\tfrac12\sum_{j>0}|d_j|\sum_{i=N-j}^{N-1}x_i^2.
$$

Their sum over past losses and current storage gives prefix work. For $2^{18}$ Gaussian pairs from seed 2026, minimum cumulative work was 0.01058. Relative modal balance errors stayed below 2e-14 at cuts 71, 3071, 12345 and 262144.

Prescribing Trial 202's pulse on the first port gave relative self, cross and first microphone errors of 5.84e-10, 1.11e-9 and 8.33e-10 at carrier 14 over $[0,24)$ against period 96. At 44 the cross error reached 0.0518 despite relative work error of only 1.50e-9. The finite impulse ends at lag 3071.

#### 208. Which component can supply unearned work?

Close the two ports with $p=h+gu$, forming $h$ from both prior speeds. Compare the same carrier-14 test against Trial 203's continuous reference. Each configuration replayed the outputs and final state exactly from step 701.

| Acoustic load / mechanics | Driven speed error | Microphone error | µs per step | Model / checkpoint bytes |
|---|---:|---:|---:|---:|
| Trial 204 rank 124 / 205 | 1.00e-8 | 9.84e-8 | 705 | 10661912 / 404976 |
| Trial 207 / 205 | 1.85e-9 | 2.66e-9 | 17.9 | 99584 / 50432 |
| Trial 207 / 206 | 0.000968 | 0.00104 | 16.9 | 98328 / 49168 |

Apply 8192 independent Gaussian force pairs from seed 208 to the two finite filters from rest. With Trial 205, radiation absorbed 3.66147 while net work into the mechanics $\sum u^\top(f-p)/F$ reached a minimum of -1.62284 and ended at -1.62094. The fitted mechanics supplied energy even though the response decayed. With Trial 206 the corresponding minima for radiation and mechanics were 8.68e-6 and 0.000558. At the end, radiation work 3.222830 comprised 0.00005614 stored and 3.222774 lost. At cuts 71, 701 and 8192 total work less damping, both stores and radiation loss had magnitude below 4.36e-14.

#### 209. Can certified pressure rows continue indefinitely?

Taper the period-64 response with the regularized beta function $I_{(96-k)/56}(16,16)$, clipping its argument to $[0,1]$, and invert on 4096 points. Sample all four impulses every eighth step on $[18,36)$ and compensate decay by $e^{(t-18)/2}$. Stack 65 windows of 80 samples per row. For the leading 36 right singular vectors in columns, fit the one-row shift by least squares. Convert its eigenvalues $\lambda$ to rates $p=8\log\lambda-0.5$.

Fit exponential amplitudes on $[26,36)$ with row weights $e^{0.45(t-27)}$. Blend into that continuation over $[27,31]$ with $I(8,8)$ on normalized time. Blend from the isolated self response and otherwise silent rows into these impulses over $[10,14]$ with $I(10,10)$. Repeat Trial 207's residual fit with 1024 taps. For each corrected impulse $h$ use

$$
A(z)=\prod_p(1-e^{25p/64}z^{25}),\qquad
B=(A*h)_{0:2884},\qquad H=B/A.
$$

The first nonzero lags remained 0, 18, 290 and 113. The exact sum of absolute delayed denominator coefficients was below 0.706475, guaranteeing a stable inverse. The estimated largest pole modulus was 0.990475. Apply Trial 207's certificate to $\Re[(B_s\pm B_c)\overline A]$ with a 1e-10 reserve and integer scales $2^{180}$ and $2^{360}$. Both margins exceeded 9.9996e-11 before division by $|A|^2$. Build and certification took 0.330 and 4.20 s.

For prescribed carrier 14 compare first microphone traces to period 96. The last column measures the relative difference between period-64 and period-96 references.

| Window | Reference norm | Trial 207 error | Recursive error | Period sensitivity |
|---|---:|---:|---:|---:|
| 24–30 | 7.37e-8 | 0.000235 | 2.65e-7 | 1.79e-8 |
| 30–36 | 1.24e-9 | 0.0121 | 6.45e-5 | 1.14e-6 |
| 36–42 | 3.27e-11 | 0.389 | 0.000751 | 5.20e-5 |
| 42–48 | 1.00e-12 | 9.21 | 0.00788 | 0.00133 |
| 48–54 | 2.66e-14 | 36.8 | 0.0338 | 0.0540 |
| 54–60 | 1.18e-15 | 1 | 0.897 | 1.09 |

The recurrence continues without a cutoff. From 48 onward the reference variation exceeds the measured recursive error, limiting claims of late accuracy. Six separate streaming filters took a median 7.67 ms per 1024 samples against 1.26 ms for the finite rows. Recursive model and state used 99496 and 138384 bytes. Replay from sample 71 was exact.

#### 210. Can both ports share echo histories?

Keep one 2883-sample history of $x=A^{-1}u$ per port for all pressure and microphone rows. Compute the delayed denominator contribution $r_n=\sum_{j=1}^{36}A_{25j}x_{n-25j}$ and delayed pressure numerator output $b_n$ from both histories. Use $h_n=b_n-gr_n$ in Trial 206's current solve, return $p_n=h_n+gu_n$ and append $x_n=u_n-r_n$. Both microphone numerators have zero current gain.

For each symmetry mode take $B=B_s\pm B_c$. Apply Trial 207's loss and storage formulas to the **zero-extended prefix of $x$** with Trial 209's factor. Even after $x$ ends, $A*x$ and $B*x$ can overlap. Their future supply is included in the full convolution identity and must be subtracted to recover storage for work through the cut.

$$
E_N^{\rm air}=E_N-\frac1F\sum_{n\ge N}(A*x)_n(B*x)_n,\qquad
\frac1F\sum_{n<N}u_np_n=E_N^{\rm air}+\sum_{n<N}D_n.
$$

In Trial 208's Gaussian test both modal stores and losses were nonnegative within 1e-14 at the same three cuts. At 8192, radiation work 3.22262785 split into storage 0.00005817 and loss 3.22256968. Peak mechanical imbalance was 3.81e-14 or less. At the cuts the radiation and total balance residuals stayed below 7.11e-15 and 4.54e-14 in magnitude. Offline convolution agreed with pressure and microphone outputs within 4.17e-16. Restart at 3101 reproduced outputs and final state exactly. After 384 unforced units the final two units had 1.24e-75 of the driven output norm.

Against Trial 203's continuous reference at period 96, cross pressure and microphone output stayed exactly zero before 0.275 and 2.0375 respectively in the live solve. Relative trace errors cover $[0,24)$. Work errors retain their sign.

| Carrier | Driven speed | Other speed | Driven pressure | Other pressure | Microphone | Radiation work error |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 0.00136 | 0.00121 | 0.00136 | 0.00240 | 0.00143 | +0.00154 |
| 14 | 0.000968 | 0.000828 | 0.000977 | 0.00132 | 0.00104 | -0.000220 |
| 24 | 0.00548 | 0.00236 | 0.00549 | 0.00513 | 0.00531 | -0.00786 |
| 32 | 0.0160 | 0.0228 | 0.0160 | 0.0148 | 0.0156 | -0.0298 |
| 44 | 0.0351 | 0.0655 | 0.0352 | 0.0410 | 0.0352 | -0.0675 |

Across 21 paired runs of 2048 samples the median step took 17.41 µs against 15.99 µs for Trial 208's passive finite model. Model and checkpoint fell to 92600 and 46160 bytes. The certificate covers the stored coefficients for this fixed symmetric pair in exact arithmetic. Other geometries need their own fit and passivity check. The two symmetry channels need not diagonalize an arbitrary pressure matrix.

#### 211. Can Gauss stages improve motion without losing passivity?

Use $s$ Gauss nodes $c_i$ on $[0,1]$, weights $b_i$ and integrated Lagrange basis $A_{ij}=\int_0^{c_i}\ell_j(t)\,dt$. At $F=64$ supply both forces at **every** $(n+c_i-1/2)/F$. Each stage has its own Trial 210 pressure history sampled once per cell. With $T=A/F$, current gain $g$ and stage histories $h$, solve for the stage velocities of each body from the common cell entrance state.

$$
[MI+(R+g)T+KT^2]u=Mv\mathbf1+T(f-h-Kq\mathbf1),\qquad p=h+gu.
$$

Advance position and velocity with the weighted stage velocities and accelerations. Since $b_i A_{ij}+b_j A_{ji}=b_i b_j$, mechanical energy changes by $\sum_i b_i u_i^\top(f_i-Ru_i-p_i)/F$ across both bodies. Positive weights preserve each bank's storage and loss inequality in the sum.

Compare central stages over $[0,24)$ with Trial 210's period-96 reference. Entries give the largest relative norm error among five traces and the signed relative error in weighted radiation work.

| Carrier | Three stages | Five stages |
|---:|---:|---:|
| 14 | 1.61e-6 / -7.20e-9 | 1.79e-9 / -4.58e-11 |
| 32 | 3.32e-5 / -4.17e-7 | 2.08e-7 / +5.13e-10 |
| 44 | 0.0240 / -2.51e-6 | 0.0240 / -5.76e-9 |

Holding the central force across stages raised the carrier-32 trace error to 0.0180 for both orders. At carrier 44 the acoustic fit alone reproduced the large cross-pressure error above angular frequency 56. Removing that contribution across the spectrum left at most 1.25e-7 relative error in the five-stage traces.

With independent standard normal forces (seed 211), the work balance residual stayed below 6.5e-15 at cuts 71, 701 and 8192. Five-stage final work 0.7956002 split into storage 0.0001432 and loss 0.7954570. Both orders replayed exactly from 3101. Across 11 paired runs of 2048 cells the three- and five-stage medians were 22.95 and 27.01 µs per cell versus about 17.6 µs for Trial 210. Checkpoints used 138416 and 230672 bytes.

**The solve needs the complete cell.** Apply a unit force only at the last stage of cell zero on the first body. Times below are relative to that force. Cross pressure and microphone first appear in cells 18 and 131. Physical delays are 0.275 and 2.0375.

| Stages | Output clock | Self pressure | Cross pressure | Microphone |
|---:|---|---:|---:|---:|
| 3 | First node | -0.012103 | 0.269147 | 2.034772 |
| 3 | Center | -0.006052 | 0.275198 | 2.040823 |
| 3 | Cell end | 0.001761 | 0.283011 | 2.048636 |
| 5 | First node | -0.014159 | 0.267091 | 2.032716 |
| 5 | Center | -0.007080 | 0.274170 | 2.039795 |
| 5 | Cell end | 0.000733 | 0.281983 | 2.047608 |

Cell end gives the release time. Assigning results to their node times gives precursors even at the center for five-stage cross pressure. The work proof permits this coupling within a cell.

#### 212. Can deformed bodies reuse local outgoing fields?

For Trial 199's coaxial pair with radial deformation $0.05P_2$, reuse isolated outgoing harmonics at each frequency. Recompute translated traces and far-field phases for center distance $D$. In each symmetry channel combine the local and translated pressure $P$, normal speed $V$ and far field $Y$ with the channel sign. Use surface weights $W$ and include the square root of the directional weights divided by four in $Y$.

$$
C=P^*WV,\quad H=Y^*Y+(C-C^*)/2,\quad r=P^*W\mathbf1,\quad Hx=r,\quad \Re(r^*x)=\|Yx\|^2.
$$

Half the sum and difference of channel impedances give self and mutual response. At degree 64 use 152 surface and 384 directional nodes, auditing with 311 and 448. Across $k=0.2,2,4,8,14,20,28,36$ and $D=2.15,2.375,3,5$, maximum relative errors by distance against degree 112 of Trial 199 were 4.78e-10 self, 5.89e-9 mutual and 2.85e-9 microphone. Relative power discrepancy stayed below 1.80e-14.

Power agreement alone missed inadequate angular resolution. At $D=2.375$ include 48 and 64 in the boundary test. For the separate carrier-44 pulse use 1222 frequencies below 80 at period 96 and compare the microphone over $[0,24)$.

| Degree | Peak weighted speed residual | Relative microphone error | Build (s) |
|---:|---:|---:|---:|
| 36 | 0.231 | 1.79 | 0.979 |
| 64 | 0.0597 | 1.43e-4 | 2.65 |
| 80 | 1.22e-4 | 1.47e-9 | 3.92 |

Even degree 36 matched power within 2.61e-14. The frequency checks establish neither a causal time march nor convergence of repeated isolated solves.

#### 213. Can three permeable shells exchange delayed pressure?

Use uniform permeable source shells with radii $(8,10,12)/64$, center distances $(D_{12},D_{13},D_{23})=(32,40,48)/64$ and microphone distance $L=80/64$ from each center. These sources admit air on both sides. They do not enforce the impermeable scattering condition of Trial 212.

Let $S_d$ delay by $d$, $q_j$ integrate source rate $u_j$ from rest and $d_{ij}=D_{ij}-a_i-a_j$. With unit density and sound speed the mean pressure and microphone are

$$
p_i=\frac{(1-S_{2a_i})u_i}{8\pi a_i^2}
+\sum_{j\ne i}\frac{S_{d_{ij}}(1-S_{2a_i})(1-S_{2a_j})q_j}{16\pi a_i a_j D_{ij}},
\qquad m=\sum_i\frac{(S_{L-a_i}-S_{L+a_i})u_i}{8\pi L a_i}.
$$

Use two Gauss stages with $(M,K,R)=(0.5,98,0.15)$. Store the entrance primitive and both rates per shell per cell. Integrate the linear rate within each delayed cell. At $F=64$ all edges align. Driving shell one with $e^{-8(t-2)^2}\cos(k(t-2))$ first excited shells two and three in cells 14 and 20 and the microphone in cell 72.

Compare both nodes over $[0,24)$ with a period-128 frequency solve using spherical form factors $\sin(ka_i)/(ka_i)$ and 64-point self integration. At carrier 14 the relative microphone error was 0.000113. Truncating the reference coupling after zero, one and three mutual interactions gave 0.111, 0.00963 and 0.000146. At carrier 44 the largest relative error among seven traces fell from 0.00263 to 0.000327 to 0.0000408 as $F$ doubled from 64 to 256. Signed work errors were -0.000706, -0.0000447 and -0.00000281.

For standard normal stage drives (seed 213), independently integrate the eventual far-field energy of each zero-extended prefix. Use directional averages of squared sums of $(S_{a_i}-S_{-a_i})u_i/(2a_i)$ shifted by projected center positions, scaled by $1/(4\pi)$. Pairwise relative shifts are uniform on $[-D_{ij},D_{ij}]$. At cuts 71, 701 and 8192 the differences from radiation work were below 9e-15. Final work was 2.41199 and peak mechanical imbalance 1.03e-14 or less. Replay from 3101 was exact. At $F=64$ state used 6672 bytes and 11 runs of 2048 cells took a median 32.89 µs per cell.

#### 214. Can an isolated solve control near coupling?

Return to Trial 212's eight frequencies and degree 64. With isolated block $H_0$, the stationary update $x\gets x+H_0^{-1}(r-Hx)$ can amplify error. Instead factor $H_0$ once per frequency and solve $HH_0^{-1}z=r$ by GMRES, then recover $x=H_0^{-1}z$. Apply $H$ through the weighted fields without assembling it. Allow one cycle of 65 steps per sign at relative tolerance 1e-12.

| Distance | Peak stationary spectral radius | Relative microphone error after 32 updates | Max GMRES steps per sign | Median direct / GMRES (ms) |
|---:|---:|---:|---:|---:|
| 2.15 | 1.479 | 4.91e4 | 23 | 1.09 / 3.24 |
| 2.375 | 1.208 | 29.4 | 21 | 1.18 / 2.69 |
| 3 | 1.016 | 0.184 | 16 | 1.28 / 2.27 |
| 5 | 0.643 | 6.69e-8 | 11 | 1.26 / 1.88 |

Both signs converged in all 32 cases. Recomputed relative residuals stayed below 8.53e-13, relative microphone differences from direct solves below 7.94e-12 and relative power defects below 1.19e-13. The nearest pair still had a 5.16e-5 boundary residual. Direct solves were faster for these small systems even with field generation and isolated factorization excluded from timings.

#### 215. What happens when delays fall inside a cell?

Repeat Trial 213 with radii $(129,163,195)/1024$, distances $(529,647,791)/1024$ and $L=1294/1024$. For each positive history delay $Fd=l+\alpha$ with $l\ge1$, split the receiving cell at $\alpha$. Read lag $l+1$ before the split and $l$ afterwards. Project the shifted linear rate or its quadratic primitive $v$ onto the receiving linear basis.

$$
\widehat v_i=2\int_0^1\ell_i(t)v(t)\,dt.
$$

Two Gauss points per piece integrate the products exactly. Orthogonality preserves the work against a linear receiving rate. At $F=64$ with seed 215, integrating Trial 213's far field on a refined grid at 1024 matched work within 4.89e-15 at the same cuts. Final work was 2.48788, peak mechanical imbalance 7.33e-15 or less and restart at 3101 exact. State and delay arrays used 6824 and 4224 bytes. The projected march took a median 28.74 µs per cell under Trial 213's timing procedure.

Drive both first-cell nodes of shell one with unity and then stop. All prior cells were silent. The last column integrates the squared projected trace before arrival as a fraction of its squared norm **in that cell only**.

| Trace | Arrival in cells | Early fraction |
|---|---:|---:|
| Shell two pressure | 14.8125 | 0.438 |
| Shell three pressure | 20.1875 | 0.0206 |
| Microphone | 72.8125 | 0.437 |

Evaluating the delayed source rates directly for the **output-only microphone** kept all samples before 72.8125 silent and first responded at 73.2113. Pressure feedback retained the projection and its within-cell leakage. At carrier 44 and rates 64, 128 and 256, projected microphone errors were 0.00868, 0.00234 and 0.000839 versus 0.0182, 0.00345 and 0.00162 for direct sampling. Signed work errors fell from -0.000760 to -0.0000473 to -0.00000293. Direct sampling improved onset here at the cost of greater trace error.

#### 216. When do subcells align all returns?

Divide each Trial 215 cell at $F=64$ into 16 equal subcells. Every delay in Trial 213's permeable shell equations is then an integer number of subcells. Advance the Gauss stages at 1024, sampling the force on this finer grid. A rate polynomial of degree $s-1$ has a primitive of degree $s$, so $s$ Gauss points integrate its product with a receiving rate exactly.

With three stages, drive each shell separately at unity for 16 subcells. The first nonzero pressure and rate intervals for pairs 12, 13 and 23 started at subcells 237, 323 and 433. Removing the corresponding incoming coupling isolated returns at 474, 646 and 866. Microphone responses began in subcells 1165, 1131 and 1099 by source. Earlier intervals were silent and shifts of 1 through 15 subcells reproduced all traces exactly. This covers grid-aligned changes. A solve uses all stage forces within a subcell.

For Trial 213's carrier 44 compare all stages over $[0,24)$ against the period-128 reference. Report the largest Gauss-weighted relative norm error among seven traces and medians over 11 runs of 2048 subcells.

| Stages | Largest error | Signed relative work error | State (bytes) | Microseconds per subcell |
|---:|---:|---:|---:|---:|
| 2 | 6.37e-7 | -1.09e-8 | 107264 | 31.50 |
| 3 | 1.61e-9 | -1.43e-13 | 143000 | 32.07 |
| 4 | 3.43e-12 | -8.55e-15 | 178736 | 31.49 |

At 2048 the three-stage error fell to 1.01e-10. At 1024 the three-stage cost was about 513 microseconds per original cell. Repeating Trial 213's random audit with seed 216 across all orders gave nonnegative prefix work, mechanical imbalance below 4.86e-17, far-field discrepancies below 2.26e-17 and exact replay from 3101.

#### 217. How many distinct arrivals must be scheduled?

Use ticks of $1/1024$ and base cells of 16 ticks. Trial 215's diameters and gaps in pair order 12, 13, 23 are $(258,326,390,237,323,433)$. For a generic case add $\sqrt{p}/100$ ticks respectively for $p=(2,3,5,7,11,13)$. Start on shell one at zero, or inject one change in each cell $n$ at offset

$$
\left(\sqrt{17}+\frac{n^2\bmod379}{10}+\frac{n}{10^5}\right)\bmod16
$$

in ticks. Count distinct (shell, time) pairs before the horizon, including injections. On the lattice propagate each occupied pair through its diameter and the four delay terms per neighbor. For generic delays enumerate the three mutual crossing counts that admit a connected Euler walk from shell one. Its parity fixes the endpoint. Add arbitrary diameter counts on visited shells. These six counts capture all delay sums since the shortest mutual term is always available. Rational independence separates distinct vectors. Rounding radicals down to $10^{-11}$ tick resolution with accumulated error bounds left all horizon tests unchanged. Direct enumeration at 128 cells gave 7514 walks and 454 generic pairs for one onset.

| Cells | Lattice, once | Generic, once | Lattice, repeated | Generic, repeated |
|---:|---:|---:|---:|---:|
| 128 | 445 | 454 | 11710 | 11799 |
| 256 | 5206 | 12708 | 324773 | 545789 |
| 512 | 17494 | 517100 | 3230803 | 41135283 |
| 1024 | 42070 | 25442705 | 18480317 | 3902819450 |

Over $N$ cells lattice occupancy is $O(N)$ for one onset and $O(N^2)$ with distinct phases. Generic single-onset growth is $\Theta(N^6)$ since a fixed fraction of the six-dimensional simplex satisfies connectivity and parity. Repeated independent phases can give $\Theta(N^7)$ while sums remain distinct. The finite jitter sequence tests 1024 cells. The last 72 cells alone contained 2904789 lattice and 1502420968 generic pairs with repeated inputs. These counts describe a schedule before amplitude evaluation. They measure neither required solver storage nor elapsed time.

#### 218. Can rounding keep every path from arriving early?

Use Trial 217's generic geometry with $L$ increased from Trial 215 by $\sqrt{17}/100$ ticks. In physical time let $C(x)=\lceil Fx\rceil/F$. Set

$$
r_i=C(a_i),\quad D'_{ij}=r_i+r_j+C(d_{ij}),\quad
L'=C(L+\max_i(r_i-a_i)).
$$

Recompute all gains for this geometry. The Gram matrix with entries $L'^2-(D'_{ij})^2/2$ was positive definite in the tests. Each mutual delay adds a rounded gap and up to two rounded diameters. Both microphone edges also move later or stay fixed. Each edge gains less than five steps, so a path of $m$ edges starting on the grid can slip by up to $5m/F$. At 256 the first pair took 600 steps for ten crossings versus 592.566 physically.

Compare the three-stage march with period-128 references for both geometries at carrier 44. Sample the central stage every $F/128$ steps over $[0,24)$. Each error is the largest relative norm error among seven traces.

| Rate | Against rounded geometry | Against original geometry | Original microphone error from time 8 | State (bytes) |
|---:|---:|---:|---:|---:|
| 256 | 4.57e-7 | 0.366 | 1.84 | 35960 |
| 512 | 2.88e-8 | 0.153 | 1.13 | 71672 |
| 1024 | 1.80e-9 | 0.153 | 1.14 | 143288 |
| 2048 | 1.13e-10 | 0.0763 | 0.567 | 286232 |
| 4096 | 7.04e-12 | 0.0373 | 0.274 | 572120 |

The same rounded geometry at 512 and 1024 explains the plateau. At 1024 the state remained 143288 bytes through 65536 steps. Median step times at 256 and 1024 were 29.97 and 30.49 microseconds under Trial 216's procedure. Both passed its energy and replay checks. Rounding bounds history at fixed rate but changes the physical response.

#### 219. Can local time grids preserve work and onset?

Use Trial 217's generic delays to $10^{-11}$ tick resolution. Split each shell's grid at its own scheduled arrivals. For each receiving interval $I$ of length $h$, translate each source segment $J$ by its delay $d$. Project the delayed rate for self terms or its integrated primitive for mutual terms onto the three receiving Gauss basis functions with weights $w_i$.

$$
\widehat v_i=\frac{1}{h w_i}\sum_J\int_{I\cap(J+d)}
\ell_i((t-\inf I)/h)v(t-d)\,dt.
$$

Three Gauss points on each overlap integrate degree five exactly. Multiplying by $h w_i u_i$ and summing recovers the exact delayed work against any quadratic receiving rate. At a common cut, zero-extend the rates and apply Trial 213's nonnegative far-field identity. The Gauss mechanical update preserves quadratic work balance. This argument needs consistent gains and complete overlaps, even when some arrival splits are omitted. Every positive delay here exceeds the base step. Random and step drives at 64 with weighted caps 9 and 4 over 2 and 32 time units respectively gave nonnegative work at common cuts and imbalance below 5.56e-16 (seed 219).

Limit the cost of scheduling a split to one per self traversal and two per mutual traversal, retaining all pressure terms. With cap 6 and a single initial split on shell one, the carrier-44 solve added 77, 141 and 141 intervals over $[0,12)$. Compare with the period-128 reference on the same nodes.

| Rate | Combined weighted rate and pressure error | Common endpoint velocity error |
|---:|---:|---:|
| 64 | 3.33e-4 | 8.45e-6 |
| 128 | 4.74e-5 | 1.61e-7 |
| 256 | 6.10e-6 | 4.88e-8 |
| 512 | 1.38e-7 | 3.41e-10 |
| 1024 | 2.22e-8 | 4.14e-11 |

For a step at $\sqrt{17}$ ticks and rate 64, allowing nine traversals gave exact interval starts for both direct and return pressures and rates, four isolated alternating crossings of pair 12 and six isolated self returns. With weighted cap 4 the third alternating pressure began 0.700 cells early and the fifth self return 0.887 cells early. With cap 6 the fourth alternating pressure still began 0.514 cells early, with first peak 7.93e-18. Projection can spread a missed front across its receiving interval. Accuracy and energy balance alone cannot certify strict onset.

#### 220. Does the capped march stay bounded online?

At 64 supply one change on shell one per cell using Trial 217's offsets repeated every 1024 cells and levels $(-1)^n$ from rest. Each push receives the whole cell's event. Enqueue the 11 or 73 distinct offsets for weighted cap 2 or 4. Split at due times, clip the overlap integrals to available history, then retain only segments intersecting the maximum delay window. Fixed event density, finite offset range and fixed cap bound both queues and history independently of elapsed time.

The first 192 cells matched the offline capped grids and all stage and state outputs exactly. Restoring before cell 93 reproduced subsequent outputs and work exactly. Wall times include energy checks for each indicated block. Checkpoints are serialized bytes at block end.

| Cap | Cells in block | Wall time (s) | Checkpoint (bytes) |
|---:|---:|---:|---:|
| 2 | 512–1023 | 0.737 | 47794 |
| 2 | 1024–2047 | 1.463 | 47794 |
| 2 | 2048–4095 | 2.943 | 47794 |
| 4 | 512–1023 | 1.367 | 320179 |
| 4 | 1024–2047 | 2.729 | 320179 |
| 4 | 2048–4095 | 5.429 | 320179 |

Across 4096 cells, caps 2 and 4 peaked at 20 and 87 local steps per cell, 276 and 1323 overlaps per cell, 1011 and 5474 retained segments and 346 and 5250 pending splits. Prefix work stayed nonnegative with mechanical imbalance below 2.12e-15. The measured cost grew roughly linearly with duration. This bounded implementation inherits Trial 219's early returns beyond the scheduled fronts and assumes the current input event is known before advancing the cell.

#### 221. Can local Taylor subtraction replace arrival splits?

Repeat Trial 219's unit step at $\sqrt{17}$ ticks on shell one. Write $g_i=1/(8\pi a_i^2)$ and $b_{ij}=1/(16\pi a_i a_jD_{ij})$. At each arrival $\tau$ combine incoming delayed pressures $H$ and expand the new displacement $Q$ in $x=(t-\tau)/l$, $l=1/16$. Set $Q_0=Q_1=0$. For cap $m$ use $n=0,\ldots,m$ and step increment $f$.

$$
Q_{n+2}=\frac{l^2}{M(n+1)(n+2)}
\left(f\delta_{n0}-H_n-(R+g_i)(n+1)Q_{n+1}/l-KQ_n\right).
$$

Send each nonzero polynomial along Trial 213's edges as $-g_i\dot Q$ for self and $\pm b_{ji}Q$ for mutual terms. Use zero before arrival and multiply displacement after arrival by

$$
W=126z^5-420z^6+540z^7-315z^8+70z^9,\qquad
z=\min(1,\max(0,(3-x)/2)).
$$

Sum these displacements into $q_*$ and compute $p_*$ from their actual derivatives and primitives, including the delayed self term from $\dot WQ$. Project $F_{\rm drive}-M\ddot q_*-R\dot q_*-Kq_*-p_*$ onto a uniform three-stage grid by 18-point Gauss integration split at each $x=0,1,3$. Solve for the remainder with Trial 219's overlaps and add the fields back.

At rate 64 keep only the shortest directed crossing from shell one to two plus instantaneous damping. Compare pressure on shell two at the Gauss nodes of five cells centered on the arrival cell against the two local oscillators advanced by matrix exponential in time since arrival. Exact pressure was zero before arrival and peaked at 0.00319 in the samples. Counts use all edges over 12 time units for one step. The last column counts arrivals in the busiest 13-cell window including terms with zero new displacement.

| Cap | Maximum early magnitude | Maximum error | Arrivals | Nonzero displacements | Window count |
|---:|---:|---:|---:|---:|---:|
| 2 | 5.68e-10 | 1.83e-8 | 66 | 11 | 16 |
| 4 | 1.03e-12 | 2.24e-9 | 327 | 73 | 50 |
| 6 | 6.56e-16 | 7.29e-11 | 1253 | 360 | 150 |

Even cap 6 leaked on the first isolated self return. The remainder pressure reached 8.96e-13 before arrival when sampled at 1025 equally spaced points from the first occupied cell boundary up to the front, excluding the front. The unsplit remainder can spread across that cell.

For all edges compare the combined rate and pressure at uniform Gauss nodes over $[0,2)$ against a split solve at 4096 with weighted cap 8. The 2048 comparison differed by less than 1.88e-9 in the same weighted relative norm.

| Rate | Split cap 8 | Subtract cap 2 | Subtract cap 6 | Maximum mechanical imbalance at cap 6 after subtraction and reconstruction |
|---:|---:|---:|---:|---:|
| 64 | 1.38e-5 | 8.52e-4 | 9.07e-4 | 1.91e-8 |
| 256 | 2.19e-7 | 1.16e-5 | 1.19e-5 | 4.69e-12 |
| 1024 | 7.87e-10 | 3.83e-8 | 3.95e-8 | 1.13e-15 |

Radiation work stayed nonnegative at cell ends in these runs. Raising the degree reduced isolated leakage without restoring the split method's work identity or matching its overall accuracy.

#### 222. Can one-sided delays preserve passive work?

Use Trial 218's original generic geometry and three Gauss stages with $h=1/F$. For delay $r$ in cells let $N=\lceil r\rceil$, $\alpha=N-r$, $B_0=1$, $B_{j+1}=B_j(\alpha+j)/(j+1)$. Replace each expanded delay separately by the finite impulse response

$$
H_p(z)=z^N\sum_{j=0}^{p-1} B_j(1-z)^j,\qquad z=e^{-i\theta}.
$$

Use four taps for self and microphone rates and five for mutual primitives. A path from a cell boundary starts no earlier than the sum of the rounded lags. This allows less than one cell of rounding delay per edge and assumes all stage inputs of the current cell are available. At 64 and 1024 a unit first cell on shell one first reached shells two and three and the microphone in cells $(15,21,73)$ and $(238,324,1166)$.

The filters alone can supply energy. Minimize the first shell's real self response on 4096 equally spaced angles from 0.01 to $\pi$ and impose the corresponding cosine from rest for 4096 cells on that shell alone. Work divided by squared rate norm was -27.84 at 64 and -31.89 at 1024. Add the following local pressure to each shell, using the four mutual delays $d$ of each pair.

$$
C_i(z)u_i=c_i(6-8z+2z^2)u_i,\qquad
c_i=\frac83\left(g_i B_4(2a_i/h)+h\sum_{j\ne i}b_{ij}\sum_d B_5(d/h)\right).
$$

Here $B_p(r)$ uses the fractional offset of lag $r$. To check sufficiency, first use exact phases $e^{-ir\theta}$ for $0<\theta\le\pi$. With Gauss matrix $A$ and weights $w$, the stage primitive is $hQ$ times the rate, where

$$
Q=A+\frac{z}{1-z}{\bf1}w^T.
$$

In the Gauss weighted inner product this is the compression of integration on the unit interval with $y(0)=zy(1)$. Products of a quadratic test and a cubic primitive integrate exactly. The modes $e^{i(\theta+2\pi n)t}$ give eigenvalues $1/(\theta+2\pi n)$ for $i$ times integration. Hence $iQ$ is Hermitian in that metric with eigenvalues $-1/(2\pi-\theta)\le\lambda\le1/\theta$.

Put $k=\theta/h$, $P_{ii}=\sqrt{2g_i}\sin(ka_i)$ with $P$ diagonal and $S_{ij}=\operatorname{sinc}(kD_{ij})$ using $\sin x/x$ and unit diagonal. Expanding Trial 213 gives the Hermitian part in each stage mode as

$$
P[I+\theta\lambda(S-I)]P.
$$

The directional plane-wave Gram matrix $S$ has spectrum in $[0,3]$. For nonnegative $\lambda$ the middle factor is a convex combination of $I$ and $S$. For negative $\lambda$ up to angle $2\pi/3$, $|\theta\lambda|\le1/2$. Above that angle $|\theta\lambda|\le1$ and the absolute off-diagonal row sum of $S$ is at most $2h/(\theta D_{\min})<1$ for these geometries and rates.

Differentiating the truncated series after removing the exact phase bounds its error by

$$
p B_p\int_0^\theta (2\sin(t/2))^{p-1}\,dt.
$$

For $p=4$ substitute $x=\sin(t/2)/\sin(\theta/2)$ and bound the denominator below by $\sqrt{1-x^2}$ to obtain $(8/3)B_4|1-z|^4$. For $p=5$, $\sin(s\theta/2)/\sin(\theta/2)$ increases with $\theta$ for $0<s<1$. Its fourth power averages at most $3/8$ over $s\in[0,1]$, giving $(15/8)B_5\theta|1-z|^4$. Since $\|Q\|_w\le1/\theta$, $\Re C_i=c_i|1-z|^4$ dominates the absolute row sum of the Hermitian perturbation in each mode. The mutual signed sum cancels the primitive pole at zero. Conjugate symmetry and zero extension of each input prefix therefore give nonnegative port work by Parseval. This proof excludes the output-only microphone.

Compare Trial 213's carrier 44 against the period-128 reference over $[0,12)$ at all Gauss nodes. Use relative weighted norms combining the six rate and pressure traces and separately for the microphone.

| Rate | Bare combined | Corrected combined | Bare microphone | Corrected microphone |
|---:|---:|---:|---:|---:|
| 64 | 0.119 | 2.54 | 0.0260 | 0.484 |
| 128 | 0.00582 | 1.24 | 0.00234 | 0.236 |
| 256 | 1.78e-4 | 0.354 | 3.55e-4 | 0.0672 |
| 512 | 4.06e-5 | 0.598 | 1.81e-5 | 0.113 |
| 1024 | 2.50e-6 | 0.312 | 3.08e-6 | 0.0591 |

For 16 blocks of 4096 independent standard normal stage forces (NumPy default generator, seed 222), corrected runs at 64 and 1024 used 9368 and 143384 state bytes and took 2.69 and 2.66 seconds including work checks. Last-block replay was exact, prefix work stayed nonnegative and block mechanical imbalance stayed below 1.85e-16. The correction varies with fractional offsets and can dominate the signal error.

#### 223. How much pressure can arrive early across all missed paths?

For Trial 219's weighted cap $m$, bound the sum of the contributions from paths costing more than $m$, each restricted to times before its own geometric arrival. Scheduled paths from an aligned split stay silent until arrival by induction over their edges. For an arrival at $\tau$ measure each full path in

$$
\|v\|_\tau=h^{-1/2}\|e^{-\sigma(t-\tau)}v(t)\|_2,\qquad x=\sigma h=0.8.
$$

This dominates the unweighted early norm divided by $\sqrt h$. Shifting the arrival with the delay preserves the norm. Integration from rest costs at most $1/\sigma$ by convolution with the decaying exponential. On intervals of length at most $h$ the unweighted orthogonal projection costs at most $c=\cosh x$ in this norm. Indeed for projection $y$ of $v$, $\int y^2=\int vy$. Apply weighted Cauchy-Schwarz and use $\|Wy\|_2\|y/W\|_2\le c\|y\|_2^2$ for the exponential weight $W$. This follows by averaging $(W^2-a)(b-W^2)\ge0$ against $y^2$ with $a,b$ the interval extremes of $W^2$ and $b/a\le e^{2x}$.

With $\beta=c/\sigma$, each projected integration in the local Gauss equations costs at most $\beta$. Bound the acceleration using the forcing plus absolute damping and spring terms and absorb both feedback terms. The resulting rate gain and the self and mutual propagation matrices are

$$
G_i=\frac{\beta}{M-(R+g_i+K\beta)\beta},\qquad
A_{ii}=g_i c G_i,\qquad B_{ij}=4 b_{ij}\beta G_j\quad(i\ne j).
$$

All other entries vanish. The mutual projection acts directly on the delayed continuous primitive. The factor four counts all signs separately. Require positive denominators and $\|A+B\|_1<1$. Starting with $v_{-1}=0$, $v_0=e_1/\sqrt{2x}$ for a unit step, bound the incoming load at cost $n$ by $v_n=Av_{n-1}+Bv_{n-2}$ for $n\ge1$. The first edges crossing the cap and all their descendants give

$$
T=(I-A-B)^{-1}[Av_m+B(v_{m-1}+v_m)],\qquad
P_m=\sum_i(1+g_iG_i)T_i,\qquad U_m=\sum_i G_iT_i.
$$

For Trial 220's repeated changes, in any observation cell shift its right boundary back by each path's delay and group events by source cell. One source cell can straddle its right boundary and successive future cells contribute at most $1,e^{-x},e^{-2x},\ldots$ in the early norm. With jumps at most two the cell RMS bound is $2(1+1/(1-e^{-x}))P_m=5.632P_m$.

| Rate | Cap | Column sum norm | Single pressure | Single rate | Repeated pressure |
|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 0.265 | 0.0284 | 0.00173 | 0.160 |
| 64 | 4 | 0.265 | 0.00211 | 1.28e-4 | 0.0119 |
| 64 | 6 | 0.265 | 1.55e-4 | 9.45e-6 | 8.75e-4 |
| 64 | 12 | 0.265 | 6.25e-8 | 3.81e-9 | 3.52e-7 |
| 256 | 4 | 0.0469 | 4.59e-7 | 6.06e-9 | 2.59e-6 |
| 1024 | 4 | 0.0111 | 3.67e-10 | 1.20e-12 | 2.07e-9 |

Computing the bound takes one three-vector recurrence per cap increment and a three-shell solve. At 64 explicit summation through cost 81 agreed within 1e-14 relative through cap 19. Eight isolated self and eight shortest alternating returns each satisfied their path bounds at caps 2, 4 and 6.

For a direct check replay the first 64 cells of Trial 220 on each fixed split grid. Enumerate paths while total delay minus one cell per traversal can still reach the horizon. Propagate each jump separately along all 95 nonempty paths. The full pressure sum matched the coupled solve within 3.84e-15. For paths beyond the cap, cut each contribution at its own arrival, sum before squaring, integrate on the union of cuts with three Gauss points and sum energies over shells. At cap 2 the 85 missed paths peaked at cell 61 with RMS 2.07e-7. At cap 4 the 49 missed paths peaked at cell 51 with RMS 6.16e-16, below the replay discrepancy. The conservative bound discards cancellation and controls neither pointwise peaks nor total waveform error.

#### 224. Can mass compensation recover accuracy at the passive port?

Trial 222's added impedance starts with $4c_i i\theta+O(\theta^3)$. Compensate this inertial term by using $\Delta M_i=4hc_i$ and $M'_i=M-\Delta M_i$ in the mechanical solve. Check positivity before use. The minimum tested mass was 0.172 at 64. Separate three pressure readings, with stage acceleration $a_{\rm stage}$ from the same Gauss solve.

| Pressure | Definition | Work interpretation |
|---|---|---|
| Port | $p_{\rm port}=p_{\rm geom}+C_i u_i$ | Passive by Trial 222, balances $M'_i$ |
| Geometry | $p_{\rm geom}$ from the bare delayed terms on the compensated trajectory | Estimates the original pressure, omits correction work |
| Reconstructed | $p_{\rm rec}=p_{\rm port}-\Delta M_i a_{\rm stage}$ | Balances $M$, subtracts kinetic energy from port work |

Repeat Trial 222's reference comparison. Pressure columns now use the three pressures alone. Rate and microphone errors are shared by all readings.

| Carrier | Rate | Port | Geometry | Reconstructed | Source rates | Microphone |
|---:|---:|---:|---:|---:|---:|---:|
| 44 | 64 | 4.18 | 0.151 | 0.658 | 0.119 | 0.123 |
| 44 | 256 | 0.358 | 7.60e-4 | 0.00399 | 7.14e-4 | 9.73e-4 |
| 44 | 512 | 0.634 | 3.15e-4 | 0.00176 | 3.14e-4 | 3.08e-4 |
| 44 | 1024 | 0.313 | 3.74e-5 | 2.15e-4 | 3.85e-5 | 3.89e-5 |
| 44 | 2048 | 0.151 | 4.43e-6 | 2.59e-5 | 4.63e-6 | 4.52e-6 |
| 14 | 2048 | 0.0421 | 9.73e-7 | 9.64e-7 | 1.19e-6 | 9.62e-7 |

All three pressure readings and the rates retained the ceiling arrival cells on the other shells at every doubling from 64 through 2048. The microphone also retained its ceiling arrival. Repeating the random audit at 64 and 1024 used the same state sizes and took 3.37 and 3.39 seconds with all readings. Replay was exact. Port and reconstructed block balances with their respective masses differed by less than 6.58e-16. Geometry pressure with original mass left maximum defects 0.578 and 1.29e-4.

All three random prefix works stayed nonnegative, but a single cell disproves reconstructed passivity. From rest prescribe shell one's stage rates $u=(6,-3,6)^T$ with other shells silent. Set $a_{\rm stage}=(hA)^{-1}u$ using Trial 222's Gauss matrix and drive with $M'_1 a_{\rm stage}+(R+g_1+6c_1)u+KhAu$. The endpoint velocity is 24. At 64, 1024 and 2048 the port works were 12.75, 0.976 and 0.473. Subtracting $\Delta M_1\,24^2/2$ gave -81.71, -6.36 and -3.08. Compensation improved rate and microphone accuracy while leaving a substantial pressure error at the passive port. Neither alternative reading carries both its passivity guarantee and the original mechanical balance.

#### 225. Can a conjugate stage transform restore accuracy?

Keep the original mass and feed Trial 222's passive operator the stage rates $T_i u_i$. Return $T_i$ times its pressure to mechanics. Test both $P=I$ and the Gauss mean projection $P={\bf1}w^T$ with

$$
T_i=I+(t_i-1)P,\qquad t_i^2=\frac{2a_i g_i}{2a_i g_i+4hc_i}.
$$

This matches the leading low-frequency self inertia on constant stages. Both transforms are self-adjoint in the Gauss metric, so work agrees cell by cell. Store $t_i q_i$ at the left endpoint since $w^TT_i=t_iw^T$. Undo the transform on each delayed microphone contribution before summation.

On an isolated harmonic the bare target is $Z=g_i(1-e^{-2ika_i})$. Trial 222's corrected self response $Z_c$ is scalar across stages. A conjugate transform can only multiply the response measured along the input by a nonnegative real gain. Even allowing a separate optimum $\max(0,\Re(Z/Z_c))$ at each frequency leaves absolute impedance error 0.412 on shell one at $F=2048$, $k=44$. The phase error survives.

Trials 225–229 reuse Trial 222's smooth comparison with separate relative Gauss norms for rates, pressure and microphone. At 2048 both transforms gave pressure errors 0.171, 0.0409 and 0.0909 for carriers 44, 14 and 31 respectively, against 0.162, 0.0342 and 0.0998 before transformation. At 44 the rate and microphone errors rose from 0.0294 and 0.0295 to 0.0311 and 0.0313. In Trial 222's random audit the largest cell work mismatch was 4.06e-19.

#### 226. Can a passive spring cancel the added inertia?

Add $\kappa_i q_{\rm stage}$ to Trial 222's corrected pressure in the solve, with $\kappa_i=4hc_i k_*^2$. Its work equals the change in $\kappa_i q_i^2/2$ by Gauss integration. Its impedance $\kappa_i/(ik)$ cancels the leading $4hc_i ik$ only at the chosen positive carrier $k_*$. Compare pressure errors at $F=2048$ with Trial 224's compensated port.

| Load | Carrier 14 | Carrier 44 | Unit step |
|---|---:|---:|---:|
| Compensated port | 0.0421 | 0.151 | 0.0455 |
| Spring at 14 | 0.0170 | 0.145 | 0.219 |
| Spring at $\sqrt{14\cdot44}$ | 0.0515 | 0.111 | 0.658 |
| Spring at 44 | 0.219 | 0.0200 | 1.80 |

Drive shell one with the step over $[0,2)$ and sample the split reference at 4096. Halving its rate changed the combined sampled reference by 2.36e-10. Tuning to 44 gave rate and microphone errors 0.00385 and 0.00451 at 44 but 0.333 and 0.307 at 14. The added static stiffness also raised step rate error from 4.12e-6 to 0.296.

#### 227. What accuracy does fixed cell work allow?

Take Trial 224's passive work in every cell as given. Weight the target rate and pressure by $\sqrt{hw}$ and normalize each by its own whole-record norm. Call the resulting cell vectors $u,p$ and divide the required cell work by the product of those norms to get $W$. Seek replacements $x,y$ with $x^Ty=W$ minimizing the root mean square of the two relative errors. For $A_\pm=\|u\pm p\|^2/2$ the sharp minimum satisfies

$$
e_{\min}^2=\frac12\sum_{\rm cells}\sup_{-1<z<1}
z\left(2W-\frac{A_+}{1-z}+\frac{A_-}{1+z}\right).
$$

Indeed, completing squares with multiplier $2z(W-x^Ty)$ gives $x\pm y=(u\pm p)/(1\mp z)$. Bisect $A_+/(1-z)^2-A_-/(1+z)^2=2W$ for 48 steps. At a limiting endpoint the vanishing numerator leaves a free vector whose norm supplies the missing work. This relaxation allows arbitrary stage vectors. Mechanical and causal constraints can only raise the minimum.

At 2048 the smooth reference floors were 0.0711 at 44 and 0.0205 at 14. Using only the total discrepancy $D=|\sum(W-u^Tp)|$ gives the much weaker Cauchy bound $\sqrt{1+D}-1$ of 2.81e-6 and 7.00e-8. Against the compensated trajectory with reconstructed pressure the cell floors were still 0.0711 and 0.0205. Trial 224's first abrupt cell against geometry pressure gave 3.01.

As a control, let $S$ be cumulative port work and $J=\sum_i\Delta M_i v_i^2/2$ the kinetic subtraction. Add $(\Delta B)u/\langle u,u\rangle$ to reconstructed pressure with $B=(J-S)_+$, now using the physical cell product $\langle u,p\rangle=h\sum_i u_i^T\operatorname{diag}(w)p_i$ and zero correction at zero rate. Cumulative work becomes $(S-J)_+$. At 2048 neither smooth drive needed correction. Alternating the sign of Trial 224's prescribed stages gives endpoint speed $24n$ after $n$ cells. The ratio $S/J$ fell from 0.133 to 0.00133 in 256 cells, as bounded stage work accumulates at most linearly while $J$ grows quadratically. All 256 prefixes needed correction and pressure error against geometry reached 71.2. This control changes work on a recorded trajectory. Feeding that pressure back requires solving mechanics again.

#### 228. Does a shared energy tank preserve propagation delay?

Remove Trial 222's correction and keep its bare one-sided history $H$. Start with credit $E=0$. With $G=\operatorname{diag}(g_i)$ acting on shells, solve the original mechanics at pressure $p=Gu+\alpha H$. Write $u=u_0-\alpha r$ from the zero-history solve and the linear response $r$ to forcing $H$. The available balance is

$$
E+\langle u,p\rangle=c+b\alpha-Q\alpha^2,\quad
c=E+\langle u_0,Gu_0\rangle,\quad b=\langle u_0,H-2Gr\rangle,
$$
$$
Q=R\langle r,r\rangle+\tfrac M2\|hw^Td\|^2+\tfrac K2\|hw^Tr\|^2,
$$

where $d$ is the acceleration response and stage sums apply separately to each shell. The expression for $Q$ follows by taking the mechanical work of the response from zero initial state. Use $\alpha=1$ if feasible. Otherwise take the larger root in $[0,1)$ and leave zero credit. For $b<0$ use $2c/(\sqrt{b^2+4Qc}-b)$ to avoid cancellation. The accepted balance becomes the next credit, guaranteeing nonnegative prefix work.

At $E=0,u=0$ the work condition alone permits every $\alpha\in[0,1]$. The coupled equations select the pressure. After the first limiter event, prescribe zero stages by choosing acceleration $-(hA)^{-1}{\bf1}v$ on each shell and force $M a_{\rm stage}+Kq+H/2$. The solve recovered $H/2$ within 8.69e-12 at 64 and 1024. A prescribed-rate rule that always takes full history at zero would miss this solution.

For Trial 222's adverse cosine, construct forces from the prescribed rates using the largest feasible history fraction at each fixed rate. Replaying those forces in the coupled solve limited 4061 and 3752 of 4096 cells at 64 and 1024. Minimum prefix work exceeded -4.53e-16 and the mechanical residual divided by summed absolute stage drive work stayed below 1.82e-13. Yet adding $F$ to shell two's stage forces in the first limited cell (18 or 269) changed shell one's pressure immediately by up to 1.65 or 2.05. The shared multiplier transmits information across the gap even though the impulse test from rest passes.

#### 229. Can delayed energy transfers restore locality?

Give each shell its own credit and apply Trial 228's quadratic there, bisecting for 53 steps when full history is unaffordable. Collect due transfers before solving. For local work $W_i$ send $s_i=\eta\max(W_i,0)$ in equal shares to the two other shells and retain $E_i+W_i-s_i$. Each share travels for $\lceil F(D_{ij}-a_i-a_j)\rceil$ cells.

```mermaid
flowchart LR
    H[Delayed pressure history] --> S[Local mechanical solve]
    E[Local credit] --> S
    S -->|Actual work| B[Settle local balance]
    B -->|Retained credit| E
    B -->|Share of positive work| P[Transfers in flight]
    P -->|After gap delay| R[Receiving shell credit]
```

For $0\le\eta\le1$ both retained balances and packets stay nonnegative in exact arithmetic. Collection moves energy between accounts. Settlement increases their total by $\sum_i W_i$. Starting empty, this total equals cumulative port work. Gauss mechanics with the same pressure gives $\Delta E_{\rm mech}=\langle u,f-Ru\rangle-\sum_i W_i$ with original $M$. The implementation rounds tiny negative balances to zero after checking against -1e-13.

At $\eta=0.05$ neither local nor shared limits activated on the following smooth drives. Both reproduced the bare errors.

| Carrier | $F$ | Rates | Pressure | Microphone |
|---:|---:|---:|---:|---:|
| 44 | 64 | 0.0219 | 0.123 | 0.0260 |
| 44 | 256 | 3.27e-5 | 1.84e-4 | 3.55e-4 |
| 44 | 1024 | 4.61e-7 | 2.60e-6 | 3.08e-6 |
| 44 | 2048 | 2.79e-8 | 1.58e-7 | 1.78e-7 |
| 14 | 2048 | 2.84e-9 | 2.50e-9 | 3.85e-9 |

Without transfers the initially resting receivers could supply no work and their combined rate error was 1 at 2048. At 14 a share of 0.005 still limited shell two in 406 cells and left receiver rate error 0.126. Shares of 0.05 and 0.25 reduced it to 3.60e-9. The fraction and equal split are heuristics. Credit tracks available work without identifying the physical energy carried by each acoustic path. Limiting can distort pressure and break linear superposition.

At 64 and 1024 the prescribed adverse cosine gave final bare work -891 and -63.6. Local limiting gave 0.0156 and 0.0160. Separately drive shell one with forces constructed for that cosine using **bare** pressure and let all shells respond. Shell one limited 4075 and 3754 times. Minimum total prefix work was 0.0151 and 0.00245. Maximum storage discrepancies stayed below 3.16e-16 and absolute mechanical defects below 9.05e-8.

Perturb shell two by $10F$ at the middle shell-one limiting event (cells 2058 and 2180). Also repeat Trial 228's exact force perturbation, where only shell one was limiting. In both tests the first changes on shells one and three and at the microphone came after $(15,28,71)$ and $(238,434,1132)$ cells respectively. Both rates and pressures met the expected fronts. The delay guarantee concerns cell boundaries with all stages available together.

Across Trials 225, 226, 228 and 229 the unit first cell retained Trial 222's ceiling arrivals at every doubling from 64 to 2048. The random audits below all had exact final-block replay and nonnegative prefix work. Times include the checks performed during each march. The local run checked storage every cell. Neither tank limited during these timings, so they exclude the cost of frequent switching.

| Method | State bytes at 64 / 1024 | Seconds at 64 / 1024 | Peak block mechanical defect |
|---|---:|---:|---:|
| All stages / mean only (time range across both) | 9368 / 143384 | 3.26–3.29 / 3.27–3.29 | 1.91e-16 |
| Spring at 44 | 9368 / 143384 | 2.71 / 2.71 | 4.52e-16 |
| Shared tank | 9376 / 143392 | 2.70 / 2.72 | 4.76e-16 |
| Local transfers at 0.05 | 11720 / 179240 | 3.87 / 3.98 | 5.24e-16 |

#### 230. Can solid angle allocate work?

Keep Trial 229's local solves and gap delays. Send the fraction $(1-\sqrt{1-(a_j/D_{ij})^2})/2$ of positive work from $i$ to $j$, the fraction of directions from the source center intersecting the receiver. The totals were 0.04757, 0.03052 and 0.02077. Check that each total is at most one. This preserves the credit proof even though overlapping directions can count twice.

All impulse fronts matched Trial 229. The switched perturbation retained the same arrivals at 64 and 1024 with minimum closed-loop prefix work 0.0143 and 0.00245 before perturbation. The same random audits took 3.58 and 3.69 seconds with unchanged storage, exact replay and no limiting. The smooth tests in Trial 229's table also never limited.

Now force only shell one with $\sin^6(\pi t/144)$ for $0\le t\le144$, then zero through 160. Compare at Gauss stages with the periodic frequency solution of period 256, omitting DC. Doubling the period at $F=256$ gave relative differences below 1.5e-12 each for pressure and microphone and 1.60e-10 for receiver rates.

| $F$ | Limited cells on shell one | Relative pressure error | Microphone | Receiver rates | Bare pressure error |
|---:|---:|---:|---:|---:|---:|
| 64 | 1476 | 0.264 | 0.111 | 18.75 | 1.49e-10 |
| 128 | 2889 | 0.264 | 0.113 | 19.17 | 9.17e-12 |
| 256 | 5743 | 0.264 | 0.114 | 19.22 | 8.06e-12 |

Refinement failed to remove the error. Limiting began near time 70.18. At 256 the bare source did 7.64e-8 positive work but only 1.86e-9 net work. Sending 3.64e-9 and receiving even all eventual returns of 3.43e-15 leaves a deficit of 1.77e-9. The rule exports energy that the source needs back during the pulse.

#### 231. What crosses the receiver surface?

Use Trial 218's generic geometry with unit density and wave speed. Prescribe primitives $q_j=A_j\sin^6(\pi s)\sin(k(s-1/2))/k$ on $0<s=t-\tau_j<1$, zero elsewhere, with $A=(1,0.1,1)$ and $\tau=(0,0.25,0)$. At distance $r$ from a shell of radius $a$, use subscripts $-$ and $+$ for evaluations at $t-|r-a|$ and $t-r-a$. With $u=\dot q$ the pressure and radial speed are

$$
(p,v_r)=\frac{(u_--u_+,\ \operatorname{sgn}(r-a)u_--u_++(q_--q_+)/r)}{8\pi ar}.
$$

Sum pressure and vector velocity before forming products. On shell two take the exterior trace. Integrate outward flux $\Phi=\int p\,v_n\,dS$ and compare with independent volume storage inside the shell and work from Trial 213's mean pressure.

$$
\tfrac12\int_{V_2}(p^2+|\mathbf v|^2)\,dV
=\int_0^t(u_2\bar p_2-\Phi)\,dt'.
$$

Use $n$ Gauss nodes each in radius and polar cosine and $n$ midpoint azimuths on the reflected half domain with doubled weights. At times 0.75, 1, 1.25 and 2.25, maximum absolute balance error across both carriers fell from 6.45e-11 to below 2.48e-13 with Simpson rates 512 to 2048 at $n=24$. At time 1 storage was 0.00327 and 0.00305 for 14 and 44. Both volumes emptied by 2.25.

Integrate $\max(-p v_n,0)$ locally over area and time through 2.25 at $n=64$, rate 512. The incident field combines shells one and three. The last column gives signed total outward energy, equal to shell two's net work.

| $k$ | Sum of separate incident ingress | Coherent incident ingress | All fields ingress | Net outward |
|---:|---:|---:|---:|---:|
| 14 | 0.01006 | 0.00847 | 0.00740 | 0.001054 |
| 44 | 0.00719 | 0.00694 | 0.00670 | 0.002062 |

Incident net flux integrated to within 3e-17 of zero. Interference changes the inward portion, so independent positive shares cannot measure it. Clipping also slows quadrature convergence. At 44 and rate 512, separate shell-one ingress changed from 0.005836 to 0.005845 between orders 24 and 64. Surface evaluation took 0.17 and 2.53 seconds. At rate 1024 the first nonzero separate flux samples at 44 moved from $(247,437)$ at order 8 to the gap ceilings $(238,434)$ at orders 32 and 64. Coarse nodes miss the nearest points.

#### 232. Can independent passive lines reproduce the field?

For each pair use two oppositely directed lines. Write $d_i=2a_i$, $\ell=D_{ij}-a_i-a_j$ and $g_i=1/(2\pi d_i^2)$. Read the same signed taps from right to left for the reverse line.

```mermaid
flowchart LR
    A["+i"] -->|Diameter i| B["−i"]
    B -->|Gap| C["+j"]
    C -->|Diameter j| D["−j"]
    D --> E[Escaped wave]
```

At each tap on shell $i$ add $s u_i$ to incoming amplitude $x$, where $s=\pm\sqrt{g_i/8}$. Return $2sx+s^2u_i$ to its pressure sum. The first input is zero. The change in squared amplitude equals tap work per unit time. Thus cumulative port work equals escaped squared amplitudes plus current ring and filter squared norms, all scaled by $1/F$ from rest. Ideal colocated pressure and rate exchange work at the same time. Distributed propagation already carries energy between taps. Adding a delayed credit transfer there would count travel twice.

For length $L$ use either $z^{\lceil FL\rceil}$ or $z^{\lfloor FL\rfloor}(a+z)/(1+az)$ with $z=e^{-ik/F}$, fractional part $\delta$ of $FL$ and $a=(1-\delta)/(1+\delta)$. The latter maps ring output and memory to filtered output and new memory by the orthogonal matrix with diagonal $(a,-a)$ and both off-diagonals $\sqrt{1-a^2}$. For segment transfers $A,B,C$ the mutual response is

$$
Z^{\rm line}_{ij}=-\sqrt{g_i g_j}\,B(1-A)(1-C)/4.
$$

At $F=64,256,1024,2048$ a shell-two impulse matched the discrete response at 44 to within 5.50e-15 absolute. At 64 the ceiling fronts were $(15,28)$ and the all-pass fronts $(14,27)$, one cell early as at every tested rate. Relative mutual vector error at 44 against exact **line** delays fell from 0.843 to 0.0423 for ceilings and 0.0127 to 8.33e-8 for all-pass. Yet exact 3D mutual pressure per rate is $-2Z^{\rm line}_{ij}/(ikD_{ij})$ with exact delays. The relative model errors remain 3.94 at 14 and 13.36 at 44.

Across 8192 standard normal rate triples from NumPy's default generator seeded with 232, minimum prefix work exceeded 0.00204 and peak absolute balance error stayed below 3.62e-12. Replay of 512 further steps was exact. State occupied 4176–125136 bytes for pointers, rings and memory. Median step times over five 4096-step runs ranged from 8.59 to 8.94 microseconds.

There is a structural obstruction. For the exact three-shell resistance $R=(Z+Z^*)/2$, Trial 222's continuous $PSP$ gives $R/k^2\to{\bf1}{\bf1}^T/(4\pi)$ as $k\to0$. Each positive semidefinite two-port contribution has trace at least twice the magnitude of its off-diagonal by its determinant bound. Summing and applying the triangle inequality requires

$$
\operatorname{tr}R\ge2\sum_{i<j}|R_{ij}|.
$$

After scaling by $4\pi/k^2$ the rank-one limit requires $3\ge6$. Independent passive pair sums therefore fail even at sufficiently small nonzero frequencies. This argument allows shared wave states coupling all three ports.

#### 233. How do directions recover delayed pressure?

Use Trial 217's generic permeable shells with centers $x_i$, diameters $d_i=2a_i$ and gaps $\ell_{ij}$. For uniform unit direction $n$ write $b_i=\sin(ka_i)/(a_i\sqrt{4\pi})$ and $y_i=b_i e^{ikn\cdot x_i}$. The resistance is the positive semidefinite Gram matrix $\operatorname{Re}\langle yy^*\rangle$. Since $n\cdot(x_i-x_j)$ is uniform on $[-D_{ij},D_{ij}]$, the mutual resistance is $b_i b_j\sin(kD_{ij})/(kD_{ij})$.

To recover the causal response, expand the two sines and fold each signed lag onto its absolute value. With $D=D_{ij}$ this gives

$$
Z_{ij}=\sum_{s,t=\pm1}\frac{st}{4\pi d_i d_j}
\left\langle e^{-ik|n\cdot(x_i-x_j)+sa_i-ta_j|}\right\rangle
=\frac{i b_i b_j e^{-ikD}}{kD}.
$$

In the continuum the four densities cancel before the gap. The remaining impulse response is a sum of steps starting at $\ell_{ij},\ell_{ij}+d_i,\ell_{ij}+d_j,\ell_{ij}+d_i+d_j$ with gains $(1,-1,-1,1)/(4\pi d_i d_jD)$. Finite positive angular weights preserve the Gram property but generally leave uncancelled early taps.

Put shell two at the origin and shell one on the polar axis. Use $N$ Gauss nodes in polar cosine and $N$ midpoint azimuths over $[0,\pi]$ by reflection in the centers' plane. Compare the three mutual entries at $k=44$ by relative Euclidean error. Times cover one folded complex response with precomputed taps, medians of five batches of five.

| $N$ | Resistance error | Complex error | First lag for pair 12 (gap 0.23147) | Time (µs) |
|---:|---:|---:|---:|---:|
| 16 | 0.786 | 1.32 | 0.01588 | 56.5 |
| 32 | 1.18e-12 | 0.187 | 0.00825 | 198 |
| 64 | 7.77e-14 | 0.0382 | 0.00451 | 1084 |
| 256 | 6.85e-14 | 0.000305 | 0.00127 | 17606 |

Instead integrate the continuous steps against $\max(0,1-|F\tau-m|)$ at lag index $m$ for constant rates and cell-averaged pressure. At $F=64,256,1024,2048$ the complex errors at 44 were 0.0370, 0.00246, 0.000154 and 0.0000385. Every first nonzero coefficient was at $\lfloor F\ell_{ij}\rfloor$, the cell containing the arrival.

#### 234. How much energy remains in flight?

Center the triangle at its circumcenter, with circumradius $r$ and $B=r+\max_i a_i$. For piecewise constant rates define the outgoing amplitude

$$
w(n,t)=\sum_i\sum_{s=\pm1}\frac{s}{d_i}u_i(t-B-n\cdot x_i-sa_i).
$$

All delays lie in $[0,2B]$. At a cell boundary zero the future input. Integrate $\langle w^2\rangle/(4\pi)$ over the past for escape and the future for storage. This partitions eventual far-field energy in shifted time. It does not locate energy inside a physical volume.

Keep $1+\lceil2BF\rceil$ rate triples, newest first. At the start of the newest cell, form the future-energy Gram matrix $G$ from intersections of shifted cell intervals clipped to positive time. For endpoints $X=x+n\cdot x_i$, $Y=y+n\cdot x_j$, difference $\langle\max(0,\min(X,Y))\rangle$ at both ends of each interval and sum with the signed amplitude weights. Split the mean into $0<X\le Y$ and $0<Y<X$. The first region intersects caps about $x_i/r$ and $(x_j-x_i)/D$ with thresholds $-x/r$ and $(x-y)/D$. Integrate $x$ times the cap intersection area plus $r$ times its first axial moment, divided by $4\pi$. For coincident axes on the same shell integrate the smaller endpoint directly over a uniform projection on $[-r,r]$.

For thresholds $p,q$ inside $(-1,1)$ set $c=-D/(2r)$, $m=\sqrt{1-p^2}$, $h=\sqrt{1-q^2}$ and $l=\sqrt{1-c^2}$. Take $(\alpha,\beta,\gamma)$ as componentwise inverse cosines of $((q-pc)/(lm),(p-qc)/(lh),(c-pq)/(mh))$ clipped to $[-1,1]$. The area and first moment are

$$
A=2(\pi-\gamma-p\alpha-q\beta),\qquad
J=\alpha m^2+\beta h^2 c-qh l\sin\beta.
$$

An empty cap gives zero. A full cap leaves the other cap alone, with area $2\pi(1-p)$ and axial moment $\pi(1-p^2)$ for threshold $p$ along its own axis. Project the moment onto the first axis if needed.

The block matrix $S_{ij}=G_{i+1,j+1}$ in history indices, padded with zeros, stores the energy left after one cell. The cell escape matrix is $G-S$. Both are Gram matrices on disjoint time intervals. The newest block column of $G$ matched the pressure coefficients divided by $F$ with delayed terms halved for symmetry to within 5.0e-16. This gives the increment in energy when the new rate triple enters.

For 8192 standard normal triples (NumPy default generator, seed 234) followed by a full flush, maximum absolute prefix defects in work minus storage and escape stayed below 3.36e-12. Storage ended at zero. Minimum eigenvalues of both forms exceeded -7.62e-16. Costs include both dense forms and the pressure map. Evaluation times are medians of five batches of 512 reads.

| $F$ | History (bytes) | Maps (bytes) | Setup (ms) | Evaluation (µs) |
|---:|---:|---:|---:|---:|
| 64 | 1824 | 837216 | 8.70 | 10.2 |
| 128 | 3600 | 3250800 | 41.8 | 36.2 |
| 256 | 7152 | 12809232 | 239 | 203 |

After half a unit at unit rates, stored energy was 1.301391. Summing separate shell energies gave 1.240729 and reversing shell one gave 1.156203. Direct interval integration over 262144 Fibonacci directions gave 1.30139086 for the coherent case. Cross terms matter even in the energy still in flight.

#### 235. When does the closed loop return pressure?

Connect Trial 213's three oscillators to one air element on a single graph. Use Trial 233's geometry and $L=(1294+\sqrt{17}/100)/1024$. Pair terms evaluate one shared pressure map. Passivity applies to the sum of port work.

```mermaid
flowchart LR
    M[Three local Gauss solves] -->|Rates and entrance displacements| A[One shared air history]
    A -->|Projected delayed pressures| M
    A --> Q[Read-only microphone]
    M -->|Rate prefixes| E[Independent far-field audit]
```

Include instantaneous self pressure in each local solve. Generalize Trial 215's split projection to $s=1,3,5$ Gauss stages. For receiving Lagrange basis $l_i$ and weight $w_i$, project each delayed trace $v$ as $\int_0^1 l_i(t)v(t)\,dt/w_i$. Use $s$ Gauss points on each overlap. Rates have degree $s-1$ and their primitives degree $s$, so even the primitive product integrates exactly. Every positive delay here exceeds one cell.

Drive shell one with Trial 213's pulse at 44. Compare over 12 units to the period-128 frequency solution using relative Gauss-weighted Euclidean errors across all three shells for each port quantity.

| $F$ | Stages | Rates | Pressure | Microphone | Signed relative air work error |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0.0548 | 0.0616 | 0.0745 | -0.0943 |
| 64 | 3 | 1.08e-4 | 3.95e-4 | 4.31e-4 | -2.27e-6 |
| 64 | 5 | 1.04e-7 | 7.07e-7 | 8.39e-7 | -4.58e-12 |
| 256 | 5 | 2.56e-11 | 4.53e-10 | 6.24e-10 | -1.28e-14 |
| 1024 | 3 | 1.63e-9 | 2.10e-8 | 6.67e-8 | -1.44e-13 |
| 1024 | 5 | 7.76e-15 | 2.58e-13 | 6.14e-13 | -1.30e-14 |

At rates 64 and 1024 use 8192 standard normal stage force triples (seed 235). At cuts 71, 701 and 8192 zero-extend the rate prefix and compute all stage correlations by padded FFT. Integrate the polynomial overlaps at fractional lags and average over Trial 233's uniform projections, splitting at integer lags. Eventual far-field energy agreed with cumulative air work within 4.94e-14. This independent audit gives no online storage and escape split at higher order. Trial 234 tested that split only for constant rates.

Final mechanical balance defects stayed below 1.69e-14 and replay from 3101 was bitwise exact. Checkpoints occupied 4568–214616 bytes and tap arrays 2112–16896 bytes. Marching took 18.7–22.3 µs per cell across the six cases (medians of seven 2048-cell runs excluding the audit).

**Strict travel time failed.** Apply unit force on shell one for the first cell. At rate 64 with three stages, shell two first responded in cell 14 at local node 0.11270 with pressure 3.69e-7, before the physical arrival at 14.81415 cells. Projection spreads a partial arrival across the receiving cell. Subtract a second run with mutual terms disabled to isolate the return to shell one. At all three orders it began in cell 28 instead of 29 at rate 64 and cell 58 instead of 59 at rate 128. At rate 64 the five-stage early cell peaked at 1.32e-12 against a return peak of 0.000254. Even small advances can accumulate across successive projections.

#### 236. Can exact paths protect the first return?

Repeat Trial 235's one-cell unit force for 1.5 time units at $F=64,128,256$ with three and five stages. Represent the pulse by opposite steps one cell apart. For each delayed edge append an oscillator to the path, driven by the preceding rate or displacement with signed gain $-w$,

$$
M\ddot x_j+(R+g_j)\dot x_j+Kx_j=-w y_i.
$$

Evaluate the cascade by matrix exponential at time since the sum of the delays, returning zero before arrival. After two delayed oscillator connections, project the next forcing onto the remaining fraction of its arrival cell using Trial 235's quadrature, sample later cells and march that remainder on the original graph. Include the incident pressure in the reported total. Six connections exhausted all paths in this window.

At $F=64$ the two-hop calculation used 148 oscillator events and 402 projected inputs against 1416 oscillator events for exhaustive enumeration. At three stages the relative weighted pressure error fell from 0.00562 to 1.94e-6 and at five from 0.00153 to 8.06e-8. Median times for 96 cells rose from 2.04 to 34.6 ms and from 2.10 to 40.6 ms respectively over seven runs with fresh exponential caches.

All six cases had zero sampled pressure before the direct arrival and zero isolated mutual return before twice that delay. One exact hop still left an early return of 3.36e-11 at 64 with three stages. With two, the projected remainder already reached 5.99e-16 at 44.11270 cells before its first possible arrival at 44.44246. **The guarantee ends at the chosen depth.** At that setting the absolute work defect fell from 1.53e-8 to 4.62e-14 when integrating on intervals split at exact arrivals and cell boundaries with six Gauss nodes. Eight nodes gave the same rounded defect.

#### 237. Can higher orders separate storage from escape?

Use Trial 234's shifted far field and newest-first history with Trial 235's stage polynomials. Construct the future-energy matrix $G$ by replacing each interval overlap with the integral of both shifted Lagrange bases multiplied together. For distinct centers condition on the direction cosine $z$ along their separation $D$. The relative shift gains $Dz$ and the common shift gains $h\cos\phi$ with $h=\sqrt{r^2-D^2/4}\sqrt{1-z^2}$. For midpoint time $t$ including deterministic shifts, the fraction surviving the time cut is $\arccos(\operatorname{clip}(-t/h,-1,1))/\pi$ for $h>0$. For a common center average over its uniform axial projection.

Split at changes in overlap and coverage. Use the stage count for polynomial quadrature and 24 Gauss nodes with a sine substitution on partial coverage and angular intervals. With $J$ inserting a zero newest cell and dropping the oldest, storage at the end of the cell uses $S=J^TGJ$ and escape uses $G-S$.

At $F=64$ replay Trial 235's 8192 random force cells and flush with zero **rates**. Compare cumulative pressure work against storage plus accumulated escape at every cut. Times for both dense forms are medians of five batches of 512 evaluations.

| Stages | Matrix pair (bytes) | Setup (s) | Both forms (microseconds) | Maximum absolute defect |
|---:|---:|---:|---:|---:|
| 1 | 831744 | 1.76 | 9.63 | 2.58e-14 |
| 3 | 7485696 | 4.45 | 141 | 1.47e-14 |
| 5 | 20793600 | 7.67 | 405 | 2.42e-14 |

Final storage vanished and minimum eigenvalues exceeded -1e-18. The one-stage matrix agreed with the analytic construction within 9.87e-16 per entry. Raising quadrature to 32 changed higher-order entries by less than 6e-16. At the five-stage escape peak in cell 6265, direct integration over 1048576 Fibonacci directions gave 0.00062771669, within 6.48e-8 relative of the matrix result. This audit costs more than the march at higher orders.

#### 238. What does sealing a cube change?

Use unit density and sound speed with $e^{ikt}$ for the stationary frequency tests. Give a unit cube a uniform top piston and rigid remaining faces. Match the mechanical impedance $Z_m=0.15+2i(k-2.5^2/k)$ in a solid surrogate with no interior air and a sealed box with a unit-depth air column. Neither resolves elastic waves in the solid. Under unit force,

$$
v=(Z_m+Z_e+Z_i)^{-1},\qquad Z_i=0\ \text{or}\ -i\cot k,\qquad p_{\rm mic}=H_e v.
$$

For the exterior use the single layer with kernel $e^{-ikR}/(4\pi R)$ and solve $(K'-I/2)\sigma=-ikv_n$ for unit piston speed. Average top pressure for $Z_e$ and sample $H_e$ at $(0.2,0.15,2.5)$ relative to the center. Collocate constant panels on $n\times n$ face grids with horizontal symmetry. Correct the static gradient within three panel widths by order-eight tensor Gauss integration and integrate the singular self pressure analytically to leading order.

Sweep $k=0.50$ through 4.50 by 0.01. With $n=16$ the solid surrogate's microphone magnitude peaked at 0.2464 near 2.33. The sealed peaks were 0.2480 and 0.2582 near 2.18 and 3.40. At 3.14 the cavity load suppressed the response from 0.07653 to 0.000388. Identical prescribed speeds would give identical exterior fields.

For $n=8,16,24$ median evaluation times were 2.55, 27.2 and 141 ms per frequency including a second rigid translation load. Maximum relative disagreement between angular far power and piston resistance was 2.09%, 0.94% and 0.59%. The last grid used only every 25th frequency, where both complex microphone traces changed by less than 0.38% in relative Euclidean norm from $n=16$.

#### 239. How does sound cross two sealed boxes?

Center a half-unit cube inside Trial 238's unit cube. Only the top pistons move. Each connected air region has its own pressure field. A piston transmits force and motion between neighboring regions. No air path crosses a sealed wall.

```mermaid
flowchart LR
    F[Unit force] --> I[Inner piston]
    C[Inner cavity] <-->|Pressure and speed| I
    I <-->|Speed and pressure| G[Connected air gap]
    G <-->|Pressure and speed| O[Outer piston]
    O <-->|Speed and pressure| E[Exterior air]
    E --> M[Microphone]
```

Use $N$ finite volumes per unit length in the gap of volume $7/8$. Sum nearest-neighbor pressure differences with weight $1/N$ into $K$, cell volumes into $M$ and signed top face areas into columns of $B$ summing to $1/4,-1$. Fold horizontal symmetries and solve both loads by sparse factorization. For $A=\operatorname{diag}(1/4,1)$ include the half-cell pressure correction,

$$
Z_g=ik[B^T(K-k^2M)^{-1}B+A/(2N)],\qquad
[Z_g+A(Z_m I+\operatorname{diag}(-i\cot(k/2),Z_e))]v=(1,0)^T.
$$

Use $p_{\rm mic}=H_e v_o$ and the $n=16$ exterior at 81 frequencies from 0.5 to 4.5 by 0.05. Compare each complex trace to the next finer volume grid in relative Euclidean norm. Median solve times exclude the shared exterior, which averaged 27.7 ms per frequency.

| $N$ | Reduced unknowns | Solve (ms) | Peak magnitude at 2.45 | Change to next grid |
|---:|---:|---:|---:|---:|
| 8 | 68 | 0.202 | 0.5044 | 24.6% |
| 16 | 496 | 1.34 | 0.4949 | 6.38% |
| 24 | 1620 | 6.09 | 0.4835 | 2.75% |
| 32 | 3776 | 19.7 | 0.4773 | 2.40% |
| 48 | 12528 | 160 | 0.4712 | — |

At $N=32,k=2.5$ the microphone magnitude was 0.3888. Imposing $v_o=0$ left the inner piston moving and forced silence by construction. This checks the wiring only. Across grids the absolute input minus mechanical dissipation and exterior resistance work stayed below 3.15e-13. Using integrated far power instead left up to 0.68% relative discrepancy. Refining only the exterior to 24 at $N=32$ changed the trace by 0.371% on every fifth sample. These harmonic solves give no transient arrival times.

#### 240. How do neighboring duct mouths shift resonances?

Place three uniform circular mouths of radius $a=0.05$ on a rigid baffle at intervals of 0.30. Mouth one terminates a closed-end duct. Mouths two and three share a folded open duct. Both ducts have unit length, plane waves and no internal loss. For disk area $A$ use the half-space load

$$
Z_{ij}=\frac{ik}{2\pi A}\int_{A_i}\int_{A_j}\frac{e^{-ikR}}{R}\,dA_j\,dA_i.
$$

Reduce the double area integral by disk overlap at offset $2a\sin t$, with fractional overlap $1-(2t+\sin 2t)/\pi$. Integrate over $0\le t\le\pi/2$ and offset angle by Gauss quadrature. With outward speeds $v$, $p=Zv$, $s=\sin k$ and $c=\cos k$, solve $sp_1-icv_1=s$, $sp_2-icv_2-iv_3=0$ and $p_3=cp_2+isv_2$. Find complex zeros of the determinant near 1.5 and 2.9.

| Configuration | Real part of pole | Imaginary part | Quality factor |
|---|---:|---:|---:|
| Closed-end duct alone | 1.50701 | 0.002711 | 278 |
| Open duct with independent end loads | 2.89790 | 0.01905 | 76.1 |
| Open duct with mutual loading | 2.88298 | 0.03538 | 40.7 |
| Coupled pair, lower pole | 1.50700 | 0.002748 | 274 |
| Coupled pair, upper pole | 2.88293 | 0.03533 | 40.8 |

Mutual loading of the open ends nearly doubled the decay rate. At order 12 all five poles were within 5.16e-14 of order 96. Across 401 evenly spaced samples from 0.1 to 20 plus the real parts of the poles, independent hemisphere integration of the squared coherent disk pattern agreed with air work within 4.66e-14 relative. A solve at 2.9 took 20.3 microseconds with precomputed geometry (median of five batches of 512). The folded duct model accounts for end placement only and omits bend scattering.

#### 241. What changes when both patches move together?

Translate two parallel square patches of width 0.6 along their common normal, keeping their separation at 0.8. Prescribe a free-space monopole pulse $q(s)=\sin^4(\pi s)\sin(44s)$ on $[0,1]$ and zero elsewhere. For axial separation $z$ from source at emission $s$ to receiver at observation $t$, solve $s+R=t$ with $R$ the full distance. Write $v,a$ for source speed and acceleration at emission, $b=vz/R$ and $D=R(1-b)$. Differentiate at fixed spatial position before sampling the moving receiver,

$$
p=\partial_t\frac{q(s)}{4\pi D}
=\frac{q'(s)+q(s)(b-v^2+za)/D}{4\pi D(1-b)}.
$$

Average over patch pairs by triangular offset weights in each transverse direction. Sample $[0,2.5]$ at 512 per unit time. At constant speed the first possible arrival is $0.8/(1-v)$. At $v=0.2$ the first nonzero sample was 1.00195 and at $-0.2$ it was 0.66797. Even at 0.02 freezing the geometry gave 70.4% relative trace error. Using only $q'(s)/(4\pi D)$ gave 1.99%.

For displacement $0.05\sin(4t)$ five Newton steps left a maximum time residual of 4.45e-16 or less. Onset solved $t=0.8+0.05\sin(4t)$ at 0.79757 and the first nonzero sample was 0.79883. A fixed-position central difference of the potential with independent bisection and step 1e-6 agreed within 3.87e-10 relative at order eight. At order 12, swapping patches and reversing the trajectory changed the pressure integral weighted by $q(2.5-t)$ by 1.62e-9 relative at rate 512.

Order 12 used 78 distinct offsets. Against order 48 the relative errors were 4.75e-7 for speed 0.2 and 1.47e-6 for oscillation. Median whole-trace times over five runs were 7.17 and 30.0 ms. These prescribed sources and receivers test retarded propagation only. A moving scatterer would also require solving for the boundary response.

#### 242. Can boundary panels recover the gap response?

Replace only Trial 239's gap solve. Keep the same mechanics, exterior and 81 frequencies. On the outer and inner cubes use $N$ and $N/2$ panels per edge with normals pointing out of the gap. For the signed piston profiles $Q$ of Trial 239 solve for boundary traces $U$ with the single and double layers $S,D$ of Trial 238's kernel,

$$
(I/2+D)U=SQ,\qquad Z_g=ikQ^TWU,
$$

where $W$ weights panel areas by symmetry multiplicity. Cache panel moments through degree 40 in the expansion of the exponential. Use order 12 tensor Gauss quadrature inside three panel widths and order four farther away, with analytic self terms for degrees zero and two.

Constant-panel collocation left spurious resistance and unequal mutual entries. Compare the raw calculation to the lossless reciprocal projection $i\operatorname{Im}(Z_g+Z_g^T)/2$. The table gives relative complex microphone differences from the 48-cell-per-edge volume calculation and median times for the raw solve including mechanics, excluding exterior evaluation.

| $N$ | Reduced unknowns | Solve (ms) | Raw difference | Projected difference |
|---:|---:|---:|---:|---:|
| 8 | 66 | 0.299 | 10.6% | 11.2% |
| 16 | 252 | 16.9 | 2.96% | 3.16% |
| 24 | 558 | 86.2 | 0.593% | 0.699% |
| 32 | 984 | 285 | 0.561% | 0.510% |

At $N=32$ setup took 0.892 s. The maximum relative input balance defect fell from 0.414% to 4.75e-16 after projection. This enforces the assumed gap physics algebraically. The independent far-power discrepancy still reached 0.674%. Raising quadrature orders to 18 and six changed the projected trace by 5.61e-10 or less on every fourth frequency.

The projected peak was 0.4701 at 2.45 against 0.4712 for the volume calculation. The last panel refinement changed the trace by 1.16% and the last volume refinement by 2.40%. Their closer mutual agreement is a cross-check of the gap alone. Neither discretization establishes the continuum error.

#### 243. Do openings need a separate source?

Give both rigid cubes of Trial 239 a centered square opening of side 0.25 in the top face. A hole is geometry. Its two sides share pressure and normal flow measured in the same direction. A unit volume source distributed uniformly in the core drives the entire connected field.

```mermaid
flowchart LR
    S[Volume source] --> C[Core]
    C <-->|Inner opening| G[Gap]
    G <-->|Outer opening| E[Outgoing exterior]
    E --> M[Microphone]
```

Keep ordinary finite volume neighbors across the inner opening. For source weights $b$ summing to one and area injection matrix $Q$ at the outer opening, solve

$$
(K-k^2M)p=ik(b-Qv),\qquad p_{\rm top}-ikv/(2N)=Z_e v.
$$

Use Trial 238's exterior with one velocity per independent open panel. With the outer wall sealed, opening the inner wall reduced the number of constant pressure modes from two to one. With only the outer hole open, core injection at $k=1$ gave zero microphone pressure. Driving the gap instead gave a pole at $0.56959+0.003590i$ for $N=32$.

With both holes open, locate zeros of $1/(b^Tp)$ starting at 0.55 and 1.6. Time both solves together per frequency on $0.2,0.3,\ldots,2$ plus the two pole real parts, excluding setup.

| $N$ | Lower pole | Upper pole | Median (ms) |
|---:|---:|---:|---:|
| 16 | 0.52336 + 0.002915i | 1.57854 + 0.000395i | 15.4 |
| 24 | 0.53527 + 0.003198i | 1.62895 + 0.000500i | 81.9 |
| 32 | 0.54131 + 0.003349i | 1.65454 + 0.000570i | 329 |

At $N=32$ the gap to core mean pressure ratios were approximately 1.082 and −0.126 at the two poles. The regions can oscillate in opposition despite local continuity. At $k=1$ the RMS mismatch of linear pressure extrapolations from either side of the inner opening fell from 15.2% to 7.39% of the mean pressure difference from $N=16$ to 32. On the finest grid both opening powers agreed with input within 1.72e-13 relative, while far power differed by up to 0.3023%.

#### 244. How does a free elastic cube radiate?

Suspend a unit cube freely in zero gravity with no supports. Apply uniform unit harmonic traction upward on top. Compare a solid with a cube containing a sealed central cavity of side 0.5. Use solid density and both Lamé constants equal to four. In the symmetry sector of the load, integrate vector Legendre polynomials through total degree 18 by 19-point Gauss quadrature per axis, subtracting the void. Keep 128 mass-normalized modes including vertical translation. Affine strain, translation mass and cavity overlap checks passed.

For squared elastic frequencies $d$, exterior normal traces $Q$, area weights $W$, projected load $f$ and overlaps $C$ with rigid cavity cosine modes of squared frequencies $\lambda$, solve

$$
\left[\operatorname{diag}\left(0.03d/k+i(k-d/k)\right)+Q^TWZ_eQ+
ikC^T\operatorname{diag}((\lambda-k^2)^{-1})C\right]v=f.
$$

Use 20 cavity modes per axis for the hollow case and omit the last term for the solid. Evaluate Trial 238's exterior on all six faces at Trial 239's frequencies and panel resolution. Geometry stays linearized about rest.

| Cube | First positive dry frequency in sector | Microphone peak | Radiated share there | Median solve after exterior (ms) |
|---|---:|---:|---:|---:|
| Solid | 4.4395 | 0.1125 at 4.40 | 80.5% | 1.72 |
| Hollow | 3.1506 | 0.1377 at 2.65 | 74.9% | 8.19 |

Exterior maps took a median 31.7 ms per frequency. Relative input balance errors stayed below 1.43e-15 and far power discrepancies reached 1.16%. Reducing degree to 16 changed the complex microphone traces by 0.717% and 5.60% respectively. Removing cavity air alone changed the hollow trace by 29.5%. The hollow response remains sensitive to structural resolution.

#### 245. Can rectangular subdomains resolve the sealed gap?

Repeat Trial 239 with a quarter of the gap split into four blocks above, four below and three beside the core. Use a horizontal spacing of 0.25. On each shared face expand signed normal velocity in $m$ normalized cosines per axis with opposite outward signs. Match projected pressure by eliminating shared velocities. For transverse eigenvalue $\lambda_t$, $r=\sqrt{\lambda_t-k^2}$ and depth $L$, the Neumann maps before multiplication by $ik$ are

$$
G_{\rm same}=\coth(rL)/r,\qquad G_{\rm opposite}=1/(r\sinh(rL)).
$$

For perpendicular faces multiply the two normalized endpoint factors of each compatible box cosine mode and divide by its full eigenvalue minus $k^2$. These block integrals are analytic. Interface expansions remain finite.

| $m$ | Shared unknowns | Peak at 2.45 | Median including mechanics, excluding exterior (ms) |
|---:|---:|---:|---:|
| 4 | 132 | 0.47008 | 0.511 |
| 8 | 520 | 0.46489 | 4.43 |
| 12 | 1164 | 0.46358 | 29.4 |
| 16 | 2064 | 0.46302 | 138 |

Splitting the side blocks at midheight changed the order 12 microphone trace by 5.01e-6 relative. Raising order from 12 to 16 changed it by 0.181%. Order 16 differed by 2.85% from Trial 239's finest grid and 2.36% from Trial 242's projected panels. The close agreement at order four disappears under refinement. At order 16 the gap was purely reactive, with relative asymmetry below 3.07e-14 and relative input imbalance below 3.77e-15.

#### 246. What does a sliding shutter trap?

Place the unit box in a concentric reflecting room of side two, with or without the sealed half-unit cube already suspended inside. Open the entire top. Start at zero centered velocity with $p=\sin^2(4\pi(z+0.5))$ in the bottom quarter of the box and zero elsewhere. Use staggered leapfrog with $h=1/N$, $\Delta t=h/2$ and unit air density and wave speed. Prescribe a sweep along positive $x$ over time $T$, abruptly zeroing normal speed on each strip as the edge clears it.

The last strip disconnects room and box. Preserve cell pressures and all remaining velocities. For each removed face with half-step speeds $v^\pm$, the discrete energy lost is $h^3v^-v^+/2$, the centered kinetic energy less $h^3(v^+-v^-)^2/8$. This measures deleted grid energy. The imposed shutter has no resolved edge forces.

At $T=4,N=40$ the initial pressure integral was 0.125. Without the inner cube the net outflow was 0.17289 and the trapped mean was −0.04789. With the cube these became 0.18163 and −0.06472. After one more time unit the respective spatial standard deviations were 0.1312 and 0.1374. The runs took 6.53 and 6.64 s. Across runs the flow balance, sealed integral drift and corrected energy errors were below 3e-16 absolute. The sealed core stayed silent. At $N=24$ shortening the nested sweep from four to two changed the trapped mean from −0.06473 to −0.00620.

#### 247. What does insertion drive?

Reduce the box and exterior to a unit-area guide on $[0,2]$ with a rigid floor at zero, an initially open cut at one and outgoing $p=u$ at two. Start from rest. Block one quarter of the area over length 0.5 with quintic smoothstep transitions of width $1/16$. Prescribe the lower end at $1.25-S(\min(t/T,1))$ with $S(s)=10s^3-15s^4+6s^5$. The final excluded volume below the cut is $1/8$.

For open area $A$ use $\partial_t[A(1+p)]=-\partial_x(Au)$ and $\partial_t u=-\partial_x p$. Integrate area over pressure cells and staggered velocity cells. Use midpoint pressure, velocity and face area for the flux update with $\Delta t=h/2$. Before closure, net outward flux integrated at one plus stored $\int_0^1 Ap\,dx$ equals displaced volume. Include changing kinetic and compression weights in the imposed motion work.

At $T=20,N=256$ per unit length the peak flow was 0.02445 and the net outflow at insertion end was 0.125423. Work was 6.417e-6 and 6.105e-6 had escaped at the outlet. Absolute mass and energy discrepancies through time 28 were below 1.06e-15 and 1.67e-18. A stationary insert gave silence.

For separate instantaneous closures discard the cut face kinetic energy and propagate the remaining rigid-ended guide modes for four units, sampling at 512 per unit. The table excludes the constant mode from the floor peak.

| Wait after insertion | Trapped mean | Discarded energy | Peak floor oscillation |
|---:|---:|---:|---:|
| 0 | −4.84e-4 | 3.32e-10 | 7.42e-4 |
| 2 | 4.11e-5 | 5.95e-12 | 8.48e-5 |
| 8 | −1.18e-8 | 8.30e-19 | 6.27e-8 |

At $N=128$ the immediate peak was 7.26e-4. The late peak was 1.33e-7, so the small residual is poorly resolved. The guide omits transverse flow and three-dimensional scattering. No runtime was recorded.

#### 248. Can analytic maps join open boxes?

Replace Trial 243's interior by Trial 245's blocks and a half-unit-deep core. Use constant normal velocities on square hole panels. Integrate each cosine over each panel for velocity projection and use the transpose for pressure work. Use 128 modes per transverse axis on parallel faces at the holes and order eight on internal cuts. For outer and inner velocities $v,q$, quarter-opening area weights $a$ and reduced interior impedance $Z$, solve

$$
\left[Z+\operatorname{diag}(\operatorname{diag}(a)Z_e,0)\right]
\binom{v}{q}=-\frac{8i}{k}\binom{0}{a}.
$$

The right side is the sealed core response to unit volume injection. Opposite signs on either side of each opening enforce pressure continuity in the panel averages. At $N=32$ the two radiating poles were $0.55095+0.003592i$ and $1.71020+0.000758i$. Increasing internal order to 12 moved each by less than 1e-5 in magnitude of the complex difference. At $k=1$ the microphone read $-0.01423+0.001108i$. Over Trial 243's sampling rule the maximum relative opening work defect was 1.05e-13 and the far discrepancy reached 0.303%. Median interior and total solves took 9.28 and 317 ms.

Closing only the outer hole isolates the interior error. For $N=64,96,128$ and parallel cutoff 256 the first positive resonance was 1.70626, 1.70977 and 1.71158. Trial 243's volume method gave 1.66805 and 1.68046 at 48 and 64. The disagreement persists even without exterior radiation. Internal order alone cannot establish accuracy near the rim.

#### 249. Does energy balance determine closure work?

Repeat Trial 246 with each strip's open fraction $f$ sampled at step midpoints during its traversal. Multiply the pressure difference and the return flux by $\sqrt f$ in the staggered updates. Let $q$ be the centered scaled velocity so that flux per full area is $\sqrt f\,q$. Compare two updates at a change from $f$ to $g$.

* Preserve the time integral $u$ of the pressure drop per unit length. Set $q=\sqrt g\,u$ and charge $h^3(f-g)u^2/2$ to closure.
* Preserve $q$. At zero opening its kinetic energy remains in a disconnected variable that cannot affect the field.

Both subtract the staggered correction $h^3(f-g)[\Delta t(p_{\rm below}-p_{\rm above})/h]^2/8$ from the energy removed. For the nested case at $N=40,T=4$ the following fractions use initial discrete energy.

| Preserved quantity | Trapped mean | Closure charge | Disconnected energy | Correction | Run (s) |
|---|---:|---:|---:|---:|---:|
| Pressure drop integral | −0.06837 | 13.92% | 0 | 0.0562% | 6.50 |
| Scaled velocity | −0.06722 | 0 | 13.12% | 0.0406% | 6.41 |

Both balanced flow and corrected energy within 3e-16 absolute. At $N=24$ reducing the time step fourfold left the first mean at −0.07053 while the charge fell from 13.81% to 13.47%. Neither balance selects a physical edge law. A fixed opening needs only connected air and field continuity. A moving lid also requires accounting for work at the advancing edge. These gravity-free trials prescribe motion or hold geometry fixed. None resolves three-dimensional insertion followed by closure with the solid reaction and surviving air field evolved together.

#### 250. What power crosses a moving edge?

Consider a straight, rigid, zero-thickness screen occupying $y=0,\ \xi=x-Vt<0$ in linear potential acoustics. For $|V|<c$ put $\beta=\sqrt{1-V^2/c^2}$ and $z=\xi+i\beta y$. The leading singular potential is $A\operatorname{Im}\sqrt z$. With $u=\nabla\phi$, $p=-\rho\phi_t$ and $e=(\rho |u|^2+p^2/(\rho c^2))/2$, integrate the inward energy flux on a contour moving with the edge. Substitution on $z=r e^{i\theta}$ gives power removed from the wave per unit edge length

$$
P=-\lim_{r\to0}\oint (pu-Ve\,\hat x)\cdot n\,ds
=\frac{\pi\rho}{4}V\beta A^2.
$$

For an independent check use $\phi=\operatorname{Im}[(1.3+b(t-V\xi/(c^2\beta^2))+0.37z)\sqrt z]+0.2\xi$ at $\rho=1.2,c=1$. At time zero sum midpoint fluxes around $[-2r,r]\times[-r,r]$ with spacing $r/n$ and centered derivative offsets $r/(4n)$. For $b=0,r=0.4,n=512$ the absolute error stayed below 3.5e-8 at $V=0,\pm0.25,0.8,0.99$. The rates at $\pm0.25$ were $\pm0.3855525$. For $b=0.8,V=0.25,n=2048$, shrinking $r$ from $1/4$ to $1/4096$ reduced the error from 0.685 to 0.000650. The exact local law leaves $A$ to be determined by the surrounding field.

#### 251. What does a split mesh predict?

Repeat Trial 246 at $T=4$ on a half-room by symmetry. Use separate box and room meshes with trilinear elements, endpoint quadrature and lumped mass $M$. March the pressure integral $q$ with $\dot q=p,\ \dot p=Lq$ by two half kicks around a full drift. Here $L$ is the discrete Laplacian. Tie accelerations at coincident open nodes by their mass-weighted mean. Release node column $j=0,\ldots,N$ at $4jh$, retaining both states. The leapfrog energy is

$$
E=\tfrac12\left(\|p\|_M^2-\langle q,Lq\rangle_M
-\tfrac14\Delta t^2\|Lq\|_M^2\right).
$$

Raw loss sums the changes in the last term at release. Separately, after closure apply $I-(h^2L/12)^2$ to both fields $N/2$ times and report $1-E_{\rm filtered}/E_0$. This diagnostic includes energy removed by smoothing. Each pair below gives the empty and nested results in that order.

| $N$ | $\Delta t/h$ | Trapped mean pressure | Raw loss | Filtered deficit |
|---:|---:|---:|---:|---:|
| 96 | 1/2 | -0.047373 / -0.063898 | 2.50% / 2.87% | 12.15% / 13.89% |
| 96 | 1/8 | -0.047380 / -0.063904 | 0.16% / 0.19% | 12.10% / 13.85% |
| 128 | 1/2 | -0.047520 / -0.064088 | 2.48% / 2.82% | 12.41% / 14.17% |
| 160 | 1/2 | -0.047610 / -0.064206 | 2.47% / 2.82% | 12.56% / 14.33% |

At $N=160$ varying the pass count from $N/4$ to $3N/4$ moved the deficits from 11.67% to 12.79% and 13.32% to 14.58%. The pressure integral and normalized energy ledger closed within 7e-15 throughout refinement. At $N=32$ the isolated cosine mode matched its discrete solution within 2e-14 and the air volumes were 8 and 7.875. The finest runs including all filters took about 22 s each.

#### 252. How sensitive is closure to aperture weighting?

On the same geometry place $q$ at cell centers and use centered leapfrog with the six-neighbor Laplacian. Multiply the coupling across each lid face by $k(f)$ for midpoint open fraction $f$. A decrease $\delta k$ removes $h\,\delta k [q]^n[q]^{n+1}/2$ per face from the staggered energy, where brackets denote the jump and the two levels straddle the change. At $N=128,\Delta t=h/2$ apply Trial 251's filter after sealing.

| Coupling | Trapped mean pressure | Raw loss | Filtered deficit |
|---|---:|---:|---:|
| Open until fully covered | -0.047988 / -0.064665 | 6.23% / 7.13% | 12.39% / 14.21% |
| $f$ | -0.048936 / -0.065896 | 12.20% / 14.12% | 12.61% / 14.59% |
| $f^2$ | -0.049379 / -0.066478 | 12.11% / 14.06% | 12.44% / 14.45% |

Absolute work and flow residuals stayed below 7.4e-14 across 44 runs. Extrapolating means linearly in $h$ from $N=96,128$ gave -0.04810 to -0.04798 and -0.06473 to -0.06463 across these laws and a half-covered cutoff. Trial 251's last two grids give -0.04797 and -0.06467 by the same rule. Use about **-0.048 and -0.0647** as numerical pressure references for this pulse and sweep. Agreement on the mean leaves the edge work unresolved.

#### 253. What work balances a smooth piston?

Take unit density and wave speed to the left of $X(t)=m(t-\sin(\pi t)/\pi)/2$ for $0\le t\le1$, with $V=\dot X$. Send $a=0.06\sin^2(\pi(t-X))$ on $0\le t-X\le1$ and zero elsewhere. For a quadratic wave model impose $u=V(b+p)$, with $b=1$ for piston drive and $b=0$ for scattering alone. The reflected pressure is $r=((1-V)a-bV)/(1+V)$, so $p=a+r,\ u=a-r$. Moving-boundary energy balance gives

$$
\dot E=Ve-pu=-V\left(bp+(p^2-u^2)/2\right).
$$

At time one recover the reflected field by solving $t+X(t)=1+x$ and integrate $a^2+r^2$ from $-1$ to $X(1)$. With 65536 midpoint samples, $m=0.12,b=1$, the energy change 0.00129879 matched integrated work within 1.1e-14. The linear term alone gave 0.00116291. Imposing $u=V$ instead left a 0.000267 discrepancy against the quadratic force. For $b=0$ the wave lost 0.000157 despite zero drive term. This identity tests the chosen wave model.

#### 254. Does that force match a compressible gas?

Remove the incident pulse. Use initially resting isentropic gas with $P=\rho^{1.4}/1.4$ and unit ambient density. The exact left-going simple wave has $u=V$ at the piston, $\rho=(1-0.2u)^5$ and gauge pressure $F=((1-0.2u)^7-1)/1.4$. At time one invert $x=X(t)+(1.2V(t)-1)(1-t)$ before characteristics intersect. Compare excess work $-\int VF\,dt$ with the change in total gas energy plus ambient pressure times the volume change.

| $m$ | Exact excess work | Quadratic model, $F=-V/(1+V)$ | Linear force, $F=-V$ |
|---:|---:|---:|---:|
| 0.12 | 0.00508710 | 0.00491118 | 0.00540000 |
| -0.12 | 0.00573559 | 0.00600358 | 0.00540000 |

At 65536 midpoints the exact mass and both full and excess energy balances held within 2e-16. Six halvings of $|m|$ gave approximately second-order peak force error and third-order absolute work error for both approximations. The gas has $F=-V+0.6V^2+O(V^3)$. Exact work balance in Trial 253 does not recover this coefficient. Smooth moving parts require the normal motion and traction of the chosen fluid model. Trial 250 applies only where the local moving slit and its singular field are justified.

#### 255. How reliable is the edge fit?

For each coupling in Trial 252 estimate $A^2$ from the potential jump across cell centers a distance $d$ behind the edge at heights $\pm h/2$. Divide the squared jump by $2(d+\sqrt{d^2+(\beta h/2)^2})$ and integrate Trial 250's power along the advancing edge and over time. Sample each trailing strip only once it exists. Normalize work by initial discrete energy.

Calibrate each strip separately by marching a two-dimensional unit-amplitude square-root field with the same coupling and step. Divide by the mean squared amplitude recovered over the last 32 of 96 cell crossings. First-strip factors were 0.883, 1.216 and 1.368 respectively. The last two blocks differed by less than 2.4e-6 across the first eight strips. This corrects the response to a steady straight edge. Transients, corners and the ends of the sweep remain in the box data.

Fit an intercept plus a power of $h$ separately on each of the first four strips for $N=64,80,96,112,128$. The ranges span strips and couplings.

| Assumed leading error | Empty edge work | Nested edge work |
|---|---:|---:|
| $\sqrt h$ | 12.52–12.68% | 14.19–14.49% |
| $h$ | 11.66–12.11% | 13.23–13.87% |

Fitting $N=48,64,80,96$ predicted the held-out $N=128$ values within 0.19% relative for $\sqrt h$ and 0.63% for $h$. Halving the step for linear coupling at $N=64,96$ moved the first six calibrated estimates by less than 0.057 percentage points. The finite-grid prediction favors **about 12.6% and 14.3%** for this example. The fit exponent remains empirical. Neither the filtered deficits nor the raw grid losses establish an exact closure fraction. A different trajectory, incident field or moving part requires a new field solution.

#### 256. What does a blunt strip remove?

Use Trial 250's coordinates and $K=\pi\rho V\beta/4$. Map $\operatorname{Re}w>0$ to the exterior of a semi-infinite strip of physical thickness $h$ with its front at $\xi=0$.

$$
z=w\sqrt{w^2+a^2}+a^2\operatorname{asinh}(w/a),\qquad
h=\pi a^2/\beta,\qquad
\phi=A\operatorname{Im}w+B\operatorname{Re}(w^2).
$$

This is the scattering condition $u_n=Vn_x p/(\rho c^2)$ with no piston drive. In steady translation $p=\rho V u_x$ and the front has $u_x=0$. On $w=ia\sin\theta$ for $|\theta|<\pi/2$, $u_y=\beta(A/2-Ba\sin\theta)/(a\cos\theta)$ and $dy=2a^2\cos^2\theta\,d\theta/\beta$. Thus $P=V\int\rho u_y^2\,dy/2=K(A^2+2B^2a^2)$. The pure mode gives the slit power at every thickness **at fixed asymptotic amplitude**, since $z/w^2\to1$ at infinity. The field on a finite matching contour changes with thickness.

Take $\rho=1.2,c=1,A=1.3$, $B=0,0.2$, $a=1/2,1/8,1/32$ and $V=0,\pm0.25,0.8,0.99$. With 32768 midpoints the maximum absolute power error was 0.01251 for uniform physical spacing and below 6e-16 for uniform $\theta$. The Jacobian cancels the corner singularities. Independently recover gradients by centered radial and tangential chords of half-length $\pi |w|/(2N)$ on the right semicircles $|w|/a=1.25,4$. Maximum inward flux error fell from 7.24e-4 at $N=32$ to 6.89e-10 at 32768.

#### 257. Does rim shape matter?

Independently solve Laplace's equation with linear triangles in the upper half of the stretched square $|\xi|,|\beta y|\le1$. Prescribe $\operatorname{Im}\sqrt z$ on the outer square, zero ahead on the symmetry line and zero normal derivative on the strip. Compare a vertical front of stretched half-thickness $d$ with a bevel joining $(-d,d)$ to the origin. Use spacing $d/n$ near the tip and $n$ layers per doubling of square radius.

For $r=\max(|\xi|,|\beta y|)$ let $\chi$ equal one through radius $R$ and fall linearly to zero at $2R$. In stretched coordinates measure the power relative to the unit slit by

$$
\frac{4}{\pi}\int \left[\chi_\xi(\phi_\xi^2-\phi_{\beta y}^2)
+2\chi_{\beta y}\phi_\xi\phi_{\beta y}\right]\,dS.
$$

At $n=16,R=1/4$ this agreed within 5e-11 with $-4/\pi$ times the centered derivative of the minimized upper-half integral $\int|\nabla\phi|^2\,dS$ under horizontal shifts $\pm10^{-5}\chi$.

| $d$ | Blunt, $n=64,R=1/4$ | Beveled, same grid scale |
|---:|---:|---:|
| 1/16 | 0.919316 | 0.945312 |
| 1/256 | 0.991450 | 0.993239 |
| 1/4096 | 0.999277 | 0.999390 |

Across five thicknesses, halving $R$ at $n=64$ changed the ratios by less than 3.2e-6. Refining from $n=32$ to 64 changed them by less than 8.2e-5. Both shapes approach the slit value with the same finite outer data. The finite-thickness difference depends on the rim and its surrounding solution.

#### 258. What changes with no penetration?

Translate an ellipse of semiaxes $(1,b)$ at $U=(V,W)=(0.25,0.06)$ in unit-density incompressible potential flow at rest at infinity. For $|w|\ge1$ use physical position relative to the center $[(1+b)w+(1-b)/w]/2$ and $\phi=-\operatorname{Re}[(bV+iW)/w]$. At $w=e^{i\theta}$ the outward normal times arc length is $(b\cos\theta,\sin\theta)d\theta$. Bernoulli pressure is

$$
p=(|U|^2-|u-U|^2)/2+b\dot V\cos\theta+\dot W\sin\theta.
$$

With $(\dot V,\dot W)=(-0.08,0.13)$, $2^{18}$ midpoints and $b=2^{-j}$ for $j=1,\ldots,13$, normal slip stayed below 7.1e-14. Whole-body power into the fluid matched the derivative of $\pi(b^2V^2+W^2)/2$ within 2.2e-15. Steady net power vanished to the same tolerance.

For steady motion integrate power **into the body** $-\int pU\cdot n\,ds$ over the nose. With $\theta=bs$, the leading power density per unit $s$ is $[1+(W/V)s]/[\pi(1+s^2)]$ in units of $\pi VW^2/2$. The odd term integrates to zero over the symmetric cap, so $|\theta|<kb$ captures $2\arctan(k)/\pi$ in the thin limit. At $b=2^{-28}$, midpoint integration in $\theta=b\sinh t$ with 32768 panels per side gave 0.500000, 0.844042 and 0.999883 for half-angles $b,4b,\sqrt b$. The last limit agrees with Trial 250 for $\beta=1,A=-\sqrt2 W$ from the thin ellipse's tip potential. This local contribution cancels over the body. Nose speed relative to the solid grows as $(1+b)W/b$, limiting the physical use of incompressibility.

#### 259. What if the amplitude changes?

On Trial 256's strip take $\phi=[A(t)-mV\xi/(c^2\beta^2)]\operatorname{Im}w$ with $A(t)=1.3+mt$ and $m=0.8$. The spatial correction satisfies the wave equation and moving scattering condition together. Integrating $Ve-pu_x$ on the front gives

$$
P=K\left[A(t)^2-\frac12\left(\frac{mh}{\pi c\beta}\right)^2\right].
$$

Check inward flux minus stored energy rate on the mapped rectangle $0<\operatorname{Re}w<1,\ |\operatorname{Im}w|<1$. The centered energy difference at $t\pm0.5$ is exact in time because energy is quadratic. Use Gauss–Legendre integration with quadratic grading toward the imaginary axis and the corner heights $\pm a$. At order 128 the absolute residual stayed below 1e-10 for $\rho=1.2,c=1,V=0.25,\pm0.8,0.99$, $h=0.4,0.2,0.1,0.05$ at time zero and $h=0.4$ at $t=-1.625$.

At $V=0.8,h=0.4,t=0$ the instantaneous slit estimate 0.764538 exceeds 0.758019. Halving thickness quarters the difference. At the amplitude zero the strip still gives -0.006519. This correction applies to affine excitation at constant speed. These two-dimensional tests leave the three-dimensional box estimates in Trial 255 unchanged.

#### 260. Does one corner mode improve front work?

Use Trial 257's blunt mesh at $d=1/16$ with exact outer values $\operatorname{Im}w$ from Trial 256, so normalized work is one. For $p=z-id$ add one unknown multiplying $(I_h\chi)(S-I_hS)$, where $I_h$ denotes nodal linear interpolation and $S=-\operatorname{Im}[(pe^{-i\pi/4})^{2/3}]$. Apply Trial 257's taper with $R=d/2$ to $\max(|\operatorname{Re}p|,|\operatorname{Im}p|)$. The absolute vertical distance matters. A one-sided taper left nonzero values between fixed symmetry nodes. The corrected taper vanishes along the whole line.

Integrate enriched triangles by 14-point Gauss rules in each coordinate, cubing the radial coordinate from the vertex nearest the corner. On the front use the same cubic grading toward the corner. Compare the tangential derivative with $1/(2a\cos\theta)$ on $w=ia\sin\theta$. Work is its numerical squared norm with measure $4\,d(\beta y)/\pi$.

| $n$ | Linear work | Enriched work | Linear derivative error in $L^2$ | Enriched error |
|---:|---:|---:|---:|---:|
| 4 | 0.834405 | 1.007251 | 0.367 | 0.01374 |
| 8 | 0.866653 | 1.003880 | 0.329 | 0.00726 |
| 16 | 0.893072 | 1.001988 | 0.294 | 0.00393 |
| 32 | 0.914546 | 1.001001 | 0.263 | 0.00216 |

At $n=32$ Trial 257's flux at $R=1/4$ gave 1.000143 and 1.000053 respectively. Increasing triangle order to 22 changed enriched work and derivative error by less than 5e-11. For 27552 and 27553 free unknowns median assembly and sparse solve times were 73.6 and 182.3 ms. At $n=16$ enrichment raised the stiffness condition number from 19618 to 139155. Unit diagonal scaling gave 10364 and 10371.

#### 261. What do logarithmic modes improve?

Restore Trial 257's outer data. Fit $\operatorname{Im}F$ with real coefficients by matching $\operatorname{Im}\sqrt z$ on the three outer sides and $\operatorname{Re}F=0$ on the two strip segments for zero normal flow. Use arc-length weighted least squares in the stretched plane with 192 Gauss points per segment, normalized columns and relative singular value cutoff 1e-13. Validate with 385 points per segment.

Compare powers starting at $z$, a hybrid replacing the highest power by $w$, and odd powers starting at $w$. For the logarithmic fit replace the four highest odd powers by $wq^k\log q$ for $k=1,\ldots,4$, where $q=1+(w/L)^2$ and $z(iL)=-1+id$. Both mapped families satisfy the strip condition identically.

At $d=1/16$ use 32 coefficients throughout. The cut error is the maximum potential difference from Trial 257's $n=64$ solution on $z=iy$ for $y\ge1/4$. Measure front work by averaging $(\operatorname{Re}F_w)^2$ on $w=ia\sin\theta$ over $0<\theta<\pi/2$. Times are median assembly and fit over five runs.

| Basis | Outer and strip residual norms | Cut error | Front work | Scaled condition number | ms |
|---|---:|---:|---:|---:|---:|
| Powers of $z$ | 0.401, 0.537 | 0.217 | 0.033452 | 640 | 1.68 |
| Hybrid | 7.13e-4, 1.34e-3 | 1.90e-4 | 0.916329 | 640 | 1.74 |
| Odd powers of $w$ | 7.92e-5, 0 | 2.52e-5 | 0.9192723791 | 1.1e4 | 1.65 |
| With logarithms | 7.02e-10, 0 | 2.52e-5 | 0.9192723791 | 1.4e8 | 1.69 |

The hybrid's flux at $|w|=1/2$ exceeded front work by 0.00271. Both mapped gaps were below 3e-12. At $d=1/256$ both mapped families gave 0.9914337313 and cut error 2.39e-6. Doubling fit quadrature preserved these work values. The finite element cuts themselves changed by 4.01e-5 and 5.28e-6 on refinement from 32 to 64. The logarithms sharply reduced the boundary residual at a conditioning cost. These cuts cannot resolve a corresponding field improvement.

#### 262. Can a local correction recover moving edge work?

Take $c=\rho=1$, $V=1/4$, $\beta=\sqrt{1-V^2}$, $z=x-Vt+i\beta y$, $\tau=t-V\operatorname{Re}z/\beta^2$ and $r=|z|/\beta^2$. Use the exact field

$$
\phi=\operatorname{Im}\sqrt z\,\frac{\sin(2\pi r)}{2\pi r}\cos(2\pi\tau)+0.37\operatorname{Im}(z^{3/2}).
$$

On $[-1,1]\times[0,1]$ use centered leapfrog, cell width $h=1/n$, $C=\Delta t/h=1/2$, exact starting levels and exact outer ghosts through time one. Reflect the bottom row with multiplier $1-2k$ where $k$ is the open face fraction. In cell units fit $\operatorname{Im}\sqrt z$, $\tau\operatorname{Im}\sqrt z$ and $\operatorname{Im}(z^{3/2})$ on three rows by six columns at the current time. Divide the first coefficient by $\sqrt h$ to recover amplitude. For eight subcell phases precompute each mode's defect $\delta_t^2\phi-C^2\Delta_h\phi$ using undivided differences. Add the fitted combination of selected defects $D$ to the next field on four rows by eight columns.

Charge $-\langle\phi^{+}-\phi^{-},D\rangle/C^2$ plus $2\sum(k-k^+)\phi^+\phi$ on the bottom row. Exact integrated work is $\pi V\beta/8$. At $n=256$ the first two errors are relative final grid norms for potential and its last time difference. Amplitude error is RMS over time. All rows fit the same three modes.

| Defects applied | Potential | Pressure | Amplitude | Relative work error | March, s |
|---|---:|---:|---:|---:|---:|
| None | 1.16e-3 | 0.0640 | 0.0812 | -3.53% | 1.79 |
| First | 2.82e-5 | 6.92e-4 | 3.86e-4 | -0.0251% | 1.86 |
| All three | 2.87e-5 | 5.12e-4 | 2.07e-4 | -0.0352% | 1.84 |

With fitting alone, integrating the fitted amplitude squared overestimated work by 23.5%. Applying the first defect reduced that excess to 0.045%. Energy balance including outer drive closed within 2.2e-14 over $n=16$ through 256 even without correction.

In Trial 252's three-dimensional box use linear coupling, eight midpoint phases, half the cross-lid difference for fitting and opposite first-mode corrections on the two sides. Skip columns outside $4\le j\le N-4$ counting from zero. Include the correction in transferred flow, work and the final face closure charge. At $N=128$ work as a fraction of initial energy rose from 12.198% to 12.480% empty and from 14.120% to 14.466% nested. The nested correction charge alone was 3.205%, partly offset by changed grid work. The six-thread nested march took 4.75 and 4.68 s in single runs. Absolute energy and mass defects stayed below 4e-14. These finite-grid results leave sweep ends and three-dimensional corners unresolved. Trial 255's extrapolations provide context only.

#### 263. Can the matching map run in single precision?

For Trial 261's logarithmic basis omit the identically zero strip rows. Factor the weighted, column-scaled outer matrix $A=QR$ in FP64. For each similarly scaled output matrix $M$ precompute $MR^{-1}$ by triangular solves in FP64. Store this and $Q^T$ in FP32. Each new weighted trace $b$ then gives $(MR^{-1})(Q^Tb)$ directly. Sample the cut at 129 equally spaced points and use the squared norm of 96 weighted front derivatives for work. Reuse assumes fixed geometry, quadrature and basis.

With $d=1/16$, 32 modes and 576 input samples, assembly including validation took 6.11 ms and table preparation 0.247 ms. The online tables occupied 102528 bytes. Median time per trace over nine batches of 200 was 3.03 microseconds versus 10.09 for FP64 QR with an online triangular solve. These timings exclude trace collection and validation.

Check an independent potential $\operatorname{Im}[w/(1-(w/1.4)^2)]$ against exact cut values and 193-point front quadrature. The FP32 tables gave maximum cut error 1.50e-7 and absolute work error 3.23e-9. Direct FP32 QR also looked accurate on this field. For the unit left singular vector of the smallest singular value, direct FP32 QR instead differed from FP64 by 0.960 in validation norm and 0.197 on the cut. The tables reduced these differences to 5.78e-8 and 7.45e-9. At 64 modes the validation difference reached 3.38e-7 even with FP64 preparation. This stress test measures sensitivity relative to an FP64 solve, with no independent physical reference.

#### 264. How many moving edge modes help?

Retain Trial 262's grid and coordinates. Replace the sinc and cosine product by the average of $A(t)=\exp[-((t-0.5)/0.18)^2]$ over $[\tau-r,\tau+r]$. Multiply the $0.37$ term by $\,{}_0F_1(5/2,-(2.5r)^2)\sin(5\tau+0.4)$. The exact work is $(\pi V\beta/4)\int_0^1 A(t)^2\,dt$.

In cell units fit local wave solutions of degree $j+m\le p$, ordered by degree then increasing $j$. With $\nu=j+1/2$ use

$$
\operatorname{Im}(z^\nu)\sum_{k=0}^{\lfloor m/2\rfloor}c_k\tau^{m-2k}r^{2k},\qquad
c_0=1,\qquad c_k=c_{k-1}\frac{(m-2k+2)(m-2k+1)}{4k(\nu+k)}.
$$

Normalize columns before taking the pseudoinverse. Fit 18 current samples per phase or include the same 18 previous samples. For six modes the second frame reduced the worst scaled condition number from 1080 to 10.6. For ten it fell from 76071 to 35. At $n=256$ use Trial 262's errors. The last column times an isolated NumPy update on a ten by ten array, median of five batches of 2048.

| Fitted / corrected | Frames | Potential | Pressure | Amplitude | Relative work error | Microseconds |
|---|---:|---:|---:|---:|---:|---:|
| 3 / 1 | 1 | 4.04e-5 | 8.81e-4 | 4.06e-4 | -0.0144% | 16.0 |
| 6 / 1 | 2 | 4.14e-5 | 8.71e-4 | 2.44e-4 | -0.0141% | 17.0 |
| 6 / 3 | 2 | 4.14e-5 | 6.98e-4 | 1.94e-4 | -0.0207% | 16.7 |
| 10 / 10 | 2 | 4.13e-5 | 6.97e-4 | 1.64e-4 | -0.0210% | 17.0 |

Six fitted modes with three corrections captured nearly all the pressure improvement of ten corrections with 13056 versus 43520 cached bytes. One correction gave closer work. Increasing order can destabilize the march despite accurate short runs.

Initialize the four by eight patch with standard normal noise from NumPy seed 264 and zero previous field. Shift the window contents left one cell every eight steps with zero fill. Track peak field norm relative to its initial value for 4096 steps at $n=32,64$. All four rows stayed below 1.76. Correcting all 15 degree-four modes with one frame reached 70672 and 309 respectively. Two frames kept both below 2.05, yet 21 degree-five modes with two frames exceeded $10^{12}$ at step 1156 on both grids. The latter still closed the short driven energy balance within 1e-15 at $n=128$. Balance alone cannot certify stability.

#### 265. Can a static wedge choose its own enrichment?

Solve Laplace's equation on six equal-angle triangles from the origin to successive points on the unit circle. Subdivide each edge into $n$ parts and use linear elements. For wedge angle $\alpha$, map the angular interval to $[-1,1]$. Solve the weak eigenproblem $\int f'g'=\lambda\int fg$ there with degree-20 Legendre polynomials and 21 Gauss points. Restrict the basis to zero values at Dirichlet ends and leave Neumann ends free. Take the first four positive orders $\nu=2\sqrt\lambda/\alpha$, excluding the constant. They matched the analytic orders within 1e-10.

Use $s=r^\nu\sin(\nu\theta)$ for a first Dirichlet wall and cosine for Neumann. Add one candidate $\chi_h(s-I_hs)$ with nodal interpolation $I_h$ and nodal cutoff $\chi_h$ falling linearly from one at radius 0.32 to zero at 0.64. Integrate each triangle from its nearest vertex with radial substitution $t=x^6$. For baseline solution $u$, stiffness $K$, free nodes $F$, candidate coupling $h$ and self energy $e$, reuse the free factorization and maximize the decrease in Dirichlet energy

$$
d=e-h_F^TK_{FF}^{-1}h_F,\qquad
\Delta E=(h^Tu)^2/d,\qquad d>0.
$$

Prescribe the analytic sum on the outer chords with weights $(1,-0.35,0.23,0.16)$, replacing the first pair by $(0,1)$ for DN. At $n=16$ with 22 points per quadrature direction, compute relative gradient norm error by integrating exact flux against exact and interpolated traces with 28 points per chord. The fixed control uses the first angular mode with radial power $1/2$.

| Angle and walls | Linear | Fixed | First analytic | Selected | Mode |
|---|---:|---:|---:|---:|---:|
| 270° NN | 0.04894 | 0.02289 | 0.01930 | 0.01930 | 1 |
| 221° DD | 0.02874 | 0.02481 | 0.02370 | 0.02370 | 1 |
| 307° ND | 0.29130 | 0.10489 | 0.01792 | 0.01792 | 1 |
| 319° DN | 0.01839 | 0.01839 | 0.01839 | 0.01025 | 2 |

The same choices held at $n=8$ and 16 with 14 points. At order 22 testing four candidates added 177–197 ms versus 45–50 ms for the first analytic mode alone, medians of three. This selection assumes a known static wedge and wall types. The moving trials below generate Trial 264's local wave polynomials from the prescribed slit geometry.

#### 266. Does orthogonalization stabilize moving modes?

At each phase let $A,D$ contain sample and defect columns divided by the corresponding sample norm. Form $B$ from current horizontal and vertical differences and bottom values weighted by $\sqrt{2k}$, all multiplied by $C$. For two frames append unscaled current minus previous samples. Factor $BA=QR$ and set $G=DR^{-1}$. Ordinary least squares in the transformed basis gives $G(AR^{-1})^\dagger$. Weighting the residual instead gives $GQ^TB$.

For 15 one-frame modes the worst condition number fell from $1.87\times10^7$ to 9.67 for $AR^{-1}$. The ordinary correction changed by only 2.13e-10 in relative Frobenius norm and still reached gain 70672 at $n=32$. For 21 two-frame modes weighting alone delayed gain $10^{12}$ from step 1156 to 1720.

Keep the first three columns of $G$ and replace the remaining block by its SVD reconstruction retaining only singular values at most 0.5. This rejects large defect responses per unit measured input. Recover amplitude from the full weighted fit with column scaling undone. The 21-mode fit retained 19 correction directions at every phase and reproduced the first three defects within 3e-16 in Frobenius norm. At $n=256$ pressure error fell from 0.04377 for ordinary full correction to 0.000698. Noise gain stayed below 1.83 for 4096 steps but reached $1.34\times10^5$ by 65536 steps at $n=32$ with Trial 264's shift. The cutoff is empirical.

#### 267. What does single precision cost in the march?

Use Trial 264's six fitted modes and three corrections (6/3). Sum neighbor minus center differences in opposite pairs to form $Lq$. With previous potential $p$, advance $q+[(q-p)+Lq/4]$ before correction. Prepare initial values, exact boundary traces and eight factored tables in FP64. Cast once for the FP32 run, including FP32 work accumulation. Time only the one-thread C++ march with MSVC optimization, AVX2 and precise floating point, alternating precision for 11 measured runs after warmup.

At $n=256$ median time for 512 steps fell from 22.81 to 10.61 ms. Relative pressure error rose from 6.98e-4 to 7.14e-4 and relative work error changed from -0.02071% to -0.02065%. For a Gaussian centered at 0.36 with width 0.11 at $n=512$, pressure error rose from 7.14e-4 to 7.86e-4. Summing neighbors before subtracting four center values gave 8.30e-4 in FP32. The last time difference is more sensitive than potential, whose paired FP32 error was 3.30e-5.

#### 268. Can shifting the window add energy?

Trial 264's overlapping shift copied the discarded column into the left ghost for the next update. That ghost supplies boundary work. Clearing it still creates a new fixed boundary spring at the second column. For the uncorrected $n=12$ grid the eight-step spectral radii were 1.00305 and 1.00579 respectively. With zero ghosts and no correction the $n=32$ noise gain reached 43272 in 65536 steps even in FP64.

Instead mirror the first column into the ghost for each stencil, multiply its acceleration by $4/3$ and clear the ghost after use. This removes the trailing spring and changes the kinetic coefficient from four to three. Shift both levels left one cell every eight steps with overlap-safe copies and zero inflow. Assume closed bottom faces at the trailing columns and zero top and right ghosts. For first and second columns $a,c$ at the current level and $b,d$ previously, append a top zero and let $T$ take vertical differences. The leapfrog energy removed by the shift is

$$
3\|a-b\|^2+\|c-d\|^2+
\langle Ta,Tb\rangle+\langle a-c,b-d\rangle .
$$

Each cross product equals a squared midpoint norm minus one quarter the squared difference. Since $\|T\|\le2$, the two negative terms together cost at most $1.5\|a-b\|^2+0.5\|c-d\|^2$. Thus the shift can only remove energy or leave it unchanged. This bound covers the remap alone.

The free trailing face gave eight-step radii 0.99873 uncorrected and 0.99874 for 6/3. Full 15- and 21-mode corrections still gave 1.05417 and 1.22016. At $n=32$ the 6/3 run ended with 0.0187% of initial energy after 65536 steps, although the correction supplied 1.02% over the run.

#### 269. Do the combined changes improve held-out pulses?

In FP64 compose each phase's amplitude and correction maps into one $33\times36$ table. Eight tables use 38016 bytes in FP32. Compare 6/3 with Trial 266's degree-five two-frame weighted fit at cutoff 0.5 using Trial 267's kernel and timing protocol. Driven accuracy uses exact outer traces on a fixed grid. Only the noise tests shift the window.

| Gaussian center, width | $n$ | Fit | FP64 pressure | RMS amplitude error | Relative work error |
|---|---:|---|---:|---:|---:|
| 0.50, 0.18 | 256 | 6/3 | 6.98e-4 | 1.94e-4 | -0.02071% |
| 0.50, 0.18 | 256 | Degree five | 6.98e-4 | 1.68e-4 | -0.02082% |
| 0.36, 0.11 | 512 | 6/3 | 7.14e-4 | 1.50e-4 | -0.01493% |
| 0.36, 0.11 | 512 | Degree five | 7.13e-4 | 1.29e-4 | -0.01499% |
| 0.68, 0.075 | 512 | 6/3 | 1.090e-3 | 2.86e-4 | -0.03023% |
| 0.68, 0.075 | 512 | Degree five | 1.093e-3 | 2.82e-4 | -0.03044% |

At $n=128$ both held-out pulses had larger degree-five errors in all four measures including potential. At $n=256$ median times for 6/3 and degree five were 24.04 and 23.82 ms in FP64, 11.17 and 11.17 ms in FP32. The shared table size fixes the online dot product count. These results give no consistent accuracy advantage over 6/3.

With Trial 268's free face, both precisions and $n=32,64$, degree-five cutoffs 0.125, 0.25 and 0.5 kept noise gain below 1.88 over 65536 steps. Cutoff 1 reached $1.60\times10^{22}$ at $n=32$. At cutoff 0.5 the FP64 balance there closed within 2e-15 of peak energy, yet the correction supplied 8.37% of initial energy and peak energy rose 4.51%. Finite decay with boundary losses leaves passivity unproved.

#### 270. Can a symmetric action correct the moving patch?

Use Trial 262's grid, defects and error measures, Trial 264's Gaussian and Trial 268's free trailing face for noise tests. Keep the same two potential levels and six local modes as 6/3. Change the correction input from 36 samples over two levels to 32 current samples on the entire correction patch. Keep the two-level amplitude estimate separate. All trials below use fixed grids with exact outer traces for driven runs. Reported timing medians use 11 alternating-order measurements after warmup at $n=256$ for 512 steps, excluding table setup unless specified.

For each phase factor the six current mode columns as $A=QR$. With matching defect columns $D$, form $H=DR^{-1}$, $T=Q^TH$, $F=H-QT$. Reflect the lower triangle of $T$ into the upper to obtain $B$. Add $Mq$ to the next patch for current potential $q$, where

$$
M=QBQ^T+FQ^T+QF^T.
$$

This prioritizes the first mode. Exact matching by a symmetric map requires symmetric $T$, since $MQ=H$ would give $Q^TMQ=T$. The worst phase had $\|B-T\|_F/\|T\|_F=0.3005$. The correction adds stiffness $K_c=-4M$ and storage $S(q,p)=q^TK_cp$ for previous potential $p$. With all phase matrices embedded in fixed grid coordinates, work removed at a change of total stiffness is $(q^+)^T(K-K^+)q$. Summed over the march this equals Trial 262's charged work plus initial minus final $S$. Include the one-column translation at phase wrap.

| FP64 method | Pressure | RMS amplitude | Relative work error | Table bytes | March, ms |
|---|---:|---:|---:|---:|---:|
| Two-level 6/3 | 6.98e-4 | 1.94e-4 | -0.02071% | 76032 | 29.26 |
| Symmetric | 6.95e-4 | 2.26e-4 | -0.00959% | 67840 | 29.44 |

The smallest eigenvalue of patch stiffness including internal springs and bottom faces was 0.04867. Yet $K-K^+$ had eigenvalues from -0.178 to 0.270 across phases, allowing energy input even for $q^+=q$. The eight-step radius at $n=12$ was 0.99887. At $n=32,64$ peak noise gain stayed below 1.82 through 65536 steps and the balance including shift loss closed within $8\times10^{-15}$ of peak energy. These finite tests include boundary losses.

#### 271. Do exponential wave modes improve the fit?

Use Trial 264's cell coordinates. For $h_\nu=\operatorname{Im}(z^\nu)$ put $a_\nu=h_\nu\,{}_0F_1(\nu+1,(\lambda r/2)^2)$, $s=\sinh(\lambda\tau)/\lambda$ and $b=\cosh(\lambda\tau)$. Fit the six columns

$$
h_{1/2},\quad a_{1/2}s,\quad h_{3/2},\quad
2(a_{1/2}b-h_{1/2})/\lambda^2,\quad a_{3/2}s,\quad h_{5/2}.
$$

These sum infinite wave series with six fitted coefficients. Their zero-rate limits are Trial 264's quadratic basis. Test real and imaginary rates of magnitude $2\pi/n$ or $1/4$, correcting three or six modes. The former magnitude holds physical frequency or growth rate fixed. The latter changes it with resolution. At $n=512$ and $\lambda=2\pi/n$, using $a_{1/2}\exp(\pm\lambda\tau)$ directly in positions two and four gave worst scaled condition number 33235 versus 10.58 for the displayed combinations.

At $n=256$ with three corrections, real rate 0.25 changed Gaussian relative work error from -0.02071% to +0.00369% while pressure error rose from 6.98e-4 to 7.05e-4. Correcting six gave +0.00174% and 7.08e-4. Imaginary rate $0.25i$ with three gave -0.02685% and 7.03e-4. For Trial 262's cosine at triple frequency and $n=512$, real rate 0.25 with three reduced absolute relative work error from 8.16e-4 to 9.30e-5 while RMS amplitude error rose from 4.59e-4 to 5.34e-4.

For three corrections FP64 setup took 2.18 ms at zero and 2.94 ms at 0.25. March medians were 27.56 and 29.13 ms with identical table dimensions and overlapping time ranges. All tested rates and both correction counts kept noise gain below 1.82 over 65536 steps at $n=32,64$ in both precisions.

#### 272. When does a polynomial basis change the march?

Transform Trial 264's columns by an invertible matrix $U$. Compare monomials, the monomial coefficients of $P_m(\tau/1.5)$ for Legendre polynomial $P_m$ applied to complete wave modes of each angular order, QR within each order and QR across all columns. Normalize transformed sample columns. For full column rank and a fixed selector $P$ of original defects, $DPU(AU)^\dagger=DPA^\dagger$. Transform the amplitude functional too. Selecting the first transformed defects instead gives $DUP(AU)^\dagger$, generally a different map.

At degree five the worst scaled condition numbers were 742, 584, 425 and 1 respectively. With the original selector the relative FP64 correction differences stayed below 2.4e-14 in Frobenius norm for both three and 21 defects. For all 21, joint QR reduced the FP32 pseudoinverse and product error from 1.71e-6 to 1.07e-7 with transforms prepared in FP64. Casting the finished FP64 table gave 2.62e-8. All four full corrections still gave radius 1.22016 at $n=12$.

At degree two, choosing three transformed defects changed the correction by up to 34%, 124% and 90% for Legendre, separate QR and joint QR respectively, despite reproducing the first three original defects to within 3e-16. Joint QR changed Gaussian pressure error from 6.98e-4 to 7.10e-4 and RMS amplitude error from 1.94e-4 to 1.83e-4. Across these four tables FP64 march medians ranged from 30.96 to 32.94 ms.

#### 273. How much work error cancels?

Record each Trial 262 charge and subtract the integral of $(\pi V\beta/4)A^2$ over that step using eight Gauss points. For step residuals $e_i$, compare the signed sum, largest absolute prefix sum, $\sum|e_i|$ and the sum of absolute residuals after grouping by eight-step cycles. Use absolute work units so zero leading amplitude remains testable.

| Gaussian at $n=256$ | Signed | Peak prefix | Steps | Cycles |
|---|---:|---:|---:|---:|
| Polynomial 6/3 | -8.88e-6 | 7.93e-4 | 0.013252 | 0.0015942 |
| Real 0.25 with three corrections | +1.58e-6 | 7.98e-4 | 0.013251 | 0.0015943 |

Exact work was 0.0428892. At $n=512$ both step sums remained near 0.013254 while cycle sums fell to 0.000801. Replacing just the second exponential column by $\tau h_{1/2}$ reduced the worst linear-mode defect residual from 0.00339 to below 5e-17 at $n=256$ and restored signed error to -8.88e-6. For the ramp $A(t)=t-0.27$, the original polynomial and exponential errors were +3.68e-4 and +3.70e-4. The smaller Gaussian endpoint error depends on cancellation.

#### 274. What can a passive face fit reproduce?

Suppose a symmetric stiffness correction of bounded support follows the edge past every fixed node, vanishes before and after passage and must give $K_i-K_{i+1}\succeq0$ for total stiffness at every phase. Away from the bottom the baseline diagonal is constant. Each such diagonal drop sums to zero over passage and must vanish individually. A positive semidefinite matrix with a zero diagonal entry has a zero corresponding row. Thus each drop acts only on bottom nodes, and so does the correction by telescoping. This argument assumes a complete sweep and monotone stiffness. Other storage laws or additional dynamic states need separate analysis.

For $q=h_{1/2}$ on Trial 270's patch the unchanged upper three rows alone have stacked defect norm 0.10229 in stiffness units over eight phases, 18.29% of the original 0.55934. Thus even exact bottom matching cannot eliminate the leading defect under this restriction.

Pair each bottom spring $2k$ with added inertia $k/2$ so the bottom acceleration divides by $1+k/8$. The associated storage is $2kq^+q+(k/2)(q^+-q)^2=2k[(q^++q)/2]^2$. Decreasing $k$ therefore removes nonnegative work for arbitrary levels. For $d=\delta_t^2q$ fit the bottom residual $a+kb$, with $a=4d-\Delta_{k=0}q$ and $b=2q+d/2$. Sort samples by distance ahead of the edge and apply increasing isotonic regression to $-a/b$ with weights $b^2$ and bounds $[0,1]$. Clipping alone gave the same answer here. The full residual norm fell from 0.55425 with geometric fractions and paired inertia to 0.29082.

At $n=256$ paired Gaussian pressure error fell from 0.09296 to 0.03466 and relative work error from -3.35% to -0.481%. The fit remains much less accurate than Trial 270. With the free trailing face at $n=32,64$ no energy increase exceeded $2\times10^{-18}$ of initial energy over 65536 steps. The nonnegative release follows from the paired storage identity independently of these runs.

#### 275. Do exponential modes improve the symmetric action?

Build Trial 270's symmetric matrix and independent amplitude row with Trial 271's six columns. Compare zero, real and imaginary rates of magnitude 0.125, 0.25, 0.5 and $2\pi/n$. Use Trial 269's three pulses plus center 0.42 and width 0.055 at $n=128,256,512$. Count improvements against the polynomial symmetric action in FP64 using absolute work error with endpoint storage included.

At real rate 0.25 none of the 12 cases improved potential, pressure or work. Median pressure error rose 4.39% and RMS amplitude error improved in nine cases. At 0.5 all 12 improved potential, three improved pressure and eight improved work. The worst amplitude error ratio reached 2.11. Changing only the readout from zero to 0.25 at zero matrix rate left the Gaussian field and both work measures unchanged at $n=256$, while RMS amplitude error changed from 2.2584e-4 to 2.2568e-4. The readout never drives the field.

For the seven fixed cell rates including zero, the $n=12$ radii lay between 0.99872 and 0.99889. Every stiffness drop family had a negative eigenvalue. At 0.25 the $n=32$ noise run gained 0.206% in peak energy and the changing correction supplied 0.652% of initial energy over 65536 steps. Peak field gain stayed below 1.83 at $n=32,64$ in both precisions. The symmetric action still permits energy input.

#### 276. Does a moving oscillator improve the field?

Attach one oscillator $y$ to Trial 270's symmetric patch. Let $r$ be $\sqrt\mu$ times the leading row of the pseudoinverse of Trial 264's degree-one modes on the 32 current samples. Initialize both oscillator levels from the corresponding moving rows applied to the starting fields. With $f=\omega^2(y-rq)$ add $r^Tf$ to the next field and set $y^+=2y-y^{-}-f$. Keep the original amplitude readout. At a fixed phase the additional storage is

$$
S_r=4[(y^+-y)^2+\omega^2(y^+-rq^+)(y-rq)].
$$

Include the change of row and patch in the work. Before switching, the oscillator gains $-4fr(q^+-q^-)$. Switching releases $S_r-S_{r_{\rm next}}$ on the same pair of levels. For Trial 264's Gaussian at $n=256$, $\mu=1/4$, $\omega=1/2$, peak storage was 3.49e-7. The oscillator returned a net 5.46e-6 to the field while switching supplied 5.46e-6. The largest step balance residual was 8.1e-21. The phase zero to one stiffness drop had minimum eigenvalue -0.08161 despite an eight-step moving window radius of 0.99883 at $n=12$.

For Trial 275's four pulses at $n=256$ cross $\mu=1/16,1/4,1,4$ with $\omega=1/4,1/2,1$ in step units. Against the uncoupled patch, none of 48 cases improved potential or pressure. Median errors rose 11.2% and 5.46% respectively. RMS amplitude improved in 15 and absolute work error including endpoint storage in 20. Repeating the displayed pair of parameters at $n=128,256,512$ gave zero field improvements in 12 cases. Trial 270's march timing gave medians of 24.92 ms uncoupled and 24.26 ms coupled with overlapping ranges.

#### 277. Can a tank always pay for a stiffness change?

Let $D$ be the old minus new stiffness on the union of the two patches, including the 0.25 face drop and the shift after phase seven. For previous, current and proposed next fields $p,q,u$, credit $w=u^TDq$ to an initially empty tank with balance $B$. Release overflow. If $d=\max(0,-w-B)$ is positive, change $u$ by $t$ to remove $d$ from the proposed new field energy. Its change is $g^Tt+4t^Tt$ with $g=4(u-p)-Dq$. The most removable energy is $H=\|g\|^2/16$. For $0<d\le H$ use $t=-(1-\sqrt{1-d/H})g/8$ and credit $w+d$.

At $n=256$ capacities zero and 3e-9 required six and zero corrections for Trial 264's Gaussian, 189 and five for center 0.68 and width 0.075. The second pulse needed credit before enough work accumulated. In Trial 270's 65536-step noise test at $n=32$, capacities of zero, 0.1% and 0.2% of initial energy required 26898, five and zero corrections. No increase of field plus tank exceeded 4.1e-16 of initial energy.

**A strict deficit remains possible.** At $n=12$ take $q$ equal to the unit minimum eigenvector of the first drop on the four by nine patch, zero elsewhere. Write $U_i(q,p)$ for the unmodified symmetric step at phase $i$. Set $u=(q+U_1(q,q))/2$ and $p=U_0(q,0)-u$ so the old step proposes the minimizer of the new energy. The drop eigenvalue was -0.081639. Energy rose from 2.374489 to 2.423339 with $\|g\|=6.59\times10^{-16}$ over the whole field. An empty tank needed 0.04885 and could remove only 2.72e-32. This rules out unconditional repair by changing the next level alone for arbitrary starting pairs.

#### 278. What does a regular slit mode store?

Use Trial 262's coordinates for constant $|V|<1$, $\theta=\arg z$ on $(-\pi,\pi)$ and a circle $r=R$ in the transformed plane. Take $\phi_j=q_j(\tau,r)\sin((j+1/2)\theta)/\sqrt r$. Regular solutions follow from $q_0=F(\tau+r)-F(\tau-r)$ and $q_1=G'(\tau+r)+G'(\tau-r)-[G(\tau+r)-G(\tau-r)]/r$. At $R$ store $a=F'$ or $b=G''$ over $[\tau-R,\tau+R]$. Write $\int$ over this interval, $\int_+$ over its newer half and $\int_-$ over its older half. With integration variable $s$,

$$
q_0=\int a,\qquad q_1=\int (s-\tau)b(s)/R,\qquad L_j=\partial_r q_j-q_j/(2R).
$$

Measure energy and work in units of $\pi/\beta$. The physical energy crossing a constant $\tau$ slice has single-mode contributions

$$
E_0=(1+V/2)\int_+a^2+(1-V/2)\int_-a^2-q_0^2/(4R),\qquad
E_1=\int b^2-(\int b)^2/(2R)-3q_1^2/(4R).
$$

For each buffer call the entering and departing values $x_j,y_j$. Then $L_0=x_0+y_0-q_0/(2R)$ and $L_1=x_1-y_1-3q_1/(2R)$. Inward powers are $L_0\dot q_0+V(x_0^2+y_0^2)/2$ and $L_1\dot q_1$. Subtract tip power $Va(\tau)^2$ only from the first. The sign reverses with motion.

Start with $2m$ zeros, step by $R/m$, shift one cell and integrate piecewise constant histories with midpoint weights. Use averaged endpoint $q$ in $L$, step differences for rates and the value crossing the buffer midpoint for tip work. Either inject the analytic derivative at the entering midpoint or solve the scalar affine equation for $x_j$ matching analytic $\dot q_j+L_j$ there in boundary time. The departing sample was zero for $2m$ steps and direct injection returned the exact input sequence after that delay.

Set $R=1/8$, $F=G=\exp[-((s-0.5)/0.075)^2]$ and march to one for $V=0.25,-0.25,0.8$. Doubling $m$ from 8 through 128 reduced the worst relative trace errors for the acoustic solve from 0.00974 to 3.78e-5 for $q$ and 0.00983 to 3.82e-5 for $L$. Worst relative storage error against 64-point Gauss quadrature per coordinate at 13 times starting at $(3m+1)R/m$ spaced by $R/4$ fell from 0.00454 to 1.63e-5. Across both drives the largest cumulative balance defect was below 1.6e-15 of peak storage.

For an independent laboratory check use pressure $p=-\phi_t$, velocity $u=\nabla\phi$, energy density $e=(p^2+|u|^2)/2$ and flux $J=pu$. Integrate $\beta^3e$ with area $r\,dr\,d\theta$ at $\tau=t-Vr\cos\theta$. The transformed flux is $P=(\beta(J_x-Ve),\beta^2J_y)$. On constant $\tau$ slices integrate $\beta^3e-VP_x$ instead. Compare inward flux through the circle with storage change plus tip work using 128 Gauss points per coordinate. At $V=0.25$ through laboratory time 0.5 the first mode admitted 59.572, spent 6.778 at the tip and stored 52.794 in physical units. By time one net entry was 13.555. The second mode returned essentially all of its 26451 stored at 0.5.

#### 279. Can two slit modes share the same energy balance?

Add the fields before computing laboratory energy. The moving slice couples neighboring angular orders. In Trial 278's normalized units add the following cross term to $E_0+E_1$ and its power to the inward flux.

$$
C=-V\left[\int ab-\frac{q_0}{2R}\int b\right],\qquad
\dot C=-\frac V2\left[\dot q_0\dot q_1+
\left(L_0-\frac{q_0}{2R}\right)\left(L_1+\frac{3q_1}{2R}\right)\right].
$$

Use the same midpoint rule for both factors and leave tip work unchanged. For $G(s)=\pm0.04F(s-\delta)$ cross shifts $\delta=0,\pm1/16$ with $V=\pm0.25,\pm0.8$. Isolate $C$ by halving the difference of the two sign choices in 80-point volume quadrature. At times $10/32$ through $22/32$ spaced by $1/32$, omitting $C$ cost 2.615% to 54.61% in relative storage norm. With both histories injected directly at $m=128$, worst relative total and cross errors were 1.10e-5 and 5.78e-5. Storage remained nonnegative in all runs and cumulative imbalance stayed below 2.22e-15 of peak storage. Independent flux integration with 112 points per coordinate on both time slices gave residuals below 2.57e-13 of absolute final tip work at endpoints 0.4375, 0.5, 0.5625, 0.625 and one.

**A delay in transformed time does not settle laboratory causality.** At the circle $t=\tau+VR\cos\theta$. A return delayed by $2R$ still has at least $2R(1-|V|)$ between input and output at any two angles. A prompt angular projection on the same slice can require up to $2|V|R$ of future laboratory data. At $V=0.8$ these intervals are 0.05 and 0.20. The tests prescribe modal data and leave prompt coupling to a live exterior unresolved.

#### 280. Can the prompt response run separately?

For Trial 278's incoming and outgoing characteristics $i=\dot q+L$ and $o=\dot q-L$, set $z=Rs$ in Laplace time and $D=\exp(-2z)$. Eliminate the entering history with zero initial data.

$$
\frac{o}{i}=\frac{C+DE}{A+DB}=\frac CA+D\frac{AE-BC}{A(A+DB)}.
$$

| Mode | $A$ | $B$ | $C$ | $E$ |
|---|---|---|---|---|
| 0 | $2z-1/2$ | $1/2$ | $1/2$ | $-2z-1/2$ |
| 1 | $2z^2-5z/2+3/2$ | $-z/2-3/2$ | $z/2-3/2$ | $2z^2+5z/2+3/2$ |

For a one-step lag $d$ use $z=2m(1-d)/(1+d)$ and $D=d^{2m}$. Filter $Ci/A$ immediately and add $(Ei-Bo)/A$ after $2m$ steps. On Trial 279's pulses through time one, doubling $m$ from 8 through 128 reduced worst relative outgoing error from 0.01248 to 4.85e-5. The delayed part was zero for the first $2m$ steps. With both modes, motion and tip work included, cumulative imbalance stayed below 7.01e-13 of peak storage.

**The prompt filter has growing poles.** At $m=64$ a unit impulse through $160R$ gave peak prompt magnitudes 9.16e14 and 4.19e41. Cancellation failed with peak absolute output errors 7 and 4.02e28 against the direct history solve, whose output norms were both one. Instead, compute that solve's impulse response over the record and split it at sample $2m$ (zero based). Convolving both pieces at their original lags with standard normal samples (NumPy default generator, seed 280) gave relative errors below 4.64e-15 and work defects below 3.07e-14 of peak storage. This only checks a finite record.

Even the early kernel requires future laboratory data. At transformed lag $R/4$, the inverse transforms of $C/A$ in units of $1/R$ are 0.26612 and 0.11611. Weight each by the product of its two angular sines divided by $\pi R$ to map $\pi/3$ to $2\pi/3$. The sum is 0.29344 at laboratory lag $R(1/4-0.8)=-0.06875$ for $V=0.8$. This counterexample concerns the two-mode projection.

#### 281. Can a collar synchronize the two clocks?

March the annulus $R\le r\le B$ on $T=\tau+h$, with $h=k(r-R)\cos\theta$ and $k=VB/(B-R)$. Then $T=\tau$ at the history port and $T=t$ at the outer circle. Require $B>R/(1-|V|)$ so $|\nabla h|\le |k|<1$. The collar grows as the speed approaches one.

```mermaid
flowchart LR
    O[Exact outer incident wave at laboratory time] --> A[Tilted annulus]
    A -->|Two projected incident modes| H[Histories at transformed time]
    H -->|Returned characteristics| A
    H -->|Midpoint of first history| W[Tip work]
```

Let $(a,b,d)=\sqrt r(\phi_\tau,\phi_r,\phi_\theta/r)$ before changing time coordinates. At fixed $T$ form

$$
f=b_r+(b/2+d_\theta)/r,\quad g=a_r-a/(2r),\quad j=a_\theta/r,\qquad
a_T=\frac{f+h_r g+(h_\theta/r)j}{1-|\nabla h|^2},\quad
(b_T,d_T)=(g,j)+a_T(h_r,h_\theta/r).
$$

Use 40 angular midpoints on $(0,\pi)$ with half-odd sine differentiation for $a$ and cosine differentiation for $d$. Center radial differences at spacing $\Delta r=R/m$ with one-sided endpoints. At each end add the target minus current incoming characteristic divided by $\Delta r$ to $f$, and the same correction to $g$ with sign minus inside and plus outside. Supply exact $a+b$ at $B$. At $R$ project the live $a+b$ onto the first two sines to get $i$. With $Z$ the integral of Trial 278's second history and $y=x(T-2R)$, solve

$$
2x=i+(q_0/(2R),(3q_1/2+Z)/R),\qquad
(\dot q_0,\dot q_1,\dot Z)=(x_0-y_0,x_1+y_1-Z/R,x_1-y_1).
$$

Return $2\dot q-i$ in those modes as the target $a-b$. Advance both sides by classical RK4, retaining each stage's entering values for delayed reads. Initialize the field and past history exactly with $G(s)=0.04F(s-1/16)$. Sample $\sqrt r\,p=[V(b\cos\theta-d\sin\theta)-a]/\beta^2$ and $q$ every $R/4$ through one. The table gives worst relative errors over both velocity signs, doubling $m$ from 8 to 64. Tip error compares the integral of $x_0(T-R)^2$ with $\sqrt{\pi/2}/0.075$.

| Speed magnitude | $B/R$ | $\Delta r/\Delta T$ | Scaled pressure, coarse to fine | $q$, coarse to fine | Fine tip error |
|---|---|---|---|---|---|
| 0.25 | 2 | 4 | 0.429 to 0.00572 | 0.113 to 0.00154 | 0.000899 |
| 0.8 | 6 | 32 | 0.735 to 0.0197 | 0.314 to 0.00606 | 0.00345 |

**Check physical energy separately on the exact field.** Add Trial 279's core storage in physical units to the annular integral of $\beta^3 e-(V\hat x-\nabla h)\cdot P$ in transformed area. Subtract initial storage, which reached 163.92 at $V=-0.8$. Compare with inward outer work less tip work at $T=1/8,2/8,\ldots,2$. With 192 and 320 Gauss points per coordinate and 80 in the core, maximum residuals were below 5.49e-13 of peak sampled storage. Dropping the annular flux correction cost 4.67% to 11.46%. This quadrature checks the slice identity. Discrete energy balance for the live RK4 march and coupling to a free exterior remain open.

#### 282. Can a closed radial grid pay for the return?

At $V=0$ evolve each $j=0,1$ separately by $q_{tt}=q_{rr}-j(j+1)q/r^2$ with zero displacement at $9R$. Replace $[0,R]$ by Trial 278's initially empty history. Use equal time and radial steps $h=R/m$, diagonal mass $M$ of $h$ with half weight at $R$, and stiffness $K$ from squared neighbor differences divided by $h$ plus the mass-weighted potential. The grid exchanges radial force $F=q_r$ at its first node $e$. Factor $H=M+h^2K/4$ once and compute the free midpoint velocity $u=H^{-1}(Mv-hKq/2)$ and response $c=H^{-1}he/2$.

For entering and leaving samples $x,y$, let $Z$ be the old history integral and $Q=e^Tq$. Match the port rate $w$ and grid velocity in one scalar linear solve for $x$.

$$
w=x+(2j-1)y-j[Z+h(x-y)/2]/R,\qquad
F=x+(1-2j)y-j(Q+hw/2)/R,\qquad
w=e^T(u-cF).
$$

Shift in $x$, advance $q$ by $h(u-cF)$ and set the new velocity to $2(u-cF)-v$. The grid loses $hwF$. The corresponding history store is $h\sum a_\ell^2-j(Z^2+Q^2)/(2R)$ for current buffer samples $a_\ell$ and same-level $Z,Q$. Using radial force adds $Q^2/(4R)$ to Trial 278's store.

Initialize the exterior with Trial 278's pulse, zeroing the port node. Compare against a full grid with zero displacement at the origin. Over $10m$ steps, doubling $m$ from 8 to 256 reduced worst relative errors at $1.5R$ from 0.265 to 0.000260 for displacement and 0.463 to 0.000470 for velocity against the analytic pulse. Full-grid fine errors were 0.000347 and 0.000631. Midpoint $L=F-(Q+hw/2)/(2R)$ improved from 0.494 to 0.000512. At $m=32$ replace exterior displacement and velocity beyond the port by independent standard normal samples (NumPy default generator, seed 282). Over 65536 closed steps maximum relative energy drift was below 5.07e-12. Reconstructing $Q$ from the buffer differed by at most 1.79e-12 of peak probe displacement.

Median march times in milliseconds for $10m$ steps exclude setup and audits (11 paired runs after one warmup). Removing the inner grid gave little timing advantage at the finest resolution. The closed test covers stationary radial exchange only.

| $m$ | Mode 0 port / full | Mode 1 port / full |
|---|---|---|
| 32 | 2.58 / 2.09 | 2.56 / 2.07 |
| 128 | 17.15 / 15.17 | 17.30 / 15.27 |
| 256 | 50.54 / 50.73 | 50.08 / 50.33 |

#### 283. Can three radii share one history?

On a common transformed clock one entering characteristic per mode suffices. Use Trial 278's pulse separately for $j=0,1$, $R=1/8$, $B=6R$ and $h=R/m$. Start empty at time $-B$. Store the last $12m$ outer entering values in a circular buffer. At radius $r$ read $x$ and $y$ at delays $(B-r)/h$ and $(B+r)/h$ samples. Read the oldest value before overwriting it. For each tap use old displacement $Q$ and history integral $Z$ to compute

$$
w=x+(2j-1)y-j[Z+h(x-y)/2]/r,\qquad
L=x-(2j-1)y-(j+1/2)(Q+hw/2)/r.
$$

Solve the scalar equation $w+L=i$ at $B$ for the new $x$ using exact midpoint input. Read $R$ and $1.5R$ from that same history. Increment $Q,Z$ by $hw,h(x-y)$ respectively. The outer output $w-L$ includes prompt action. At $m=32$ a unit impulse gave immediate outputs 0.000651 and 0.000648. The first entering sample reached $R$ at step 160 and returned as $y$ at $B$ at step 384 in both modes.

Double $m$ from 8 to 256 over $20m$ steps. Worst relative Euclidean errors across modes fell from 0.00671 to 6.49e-6 for end-step probe displacement, 0.00333 to 3.23e-6 for midpoint probe rate, 0.00884 to 8.60e-6 for core $L$ and 0.00204 to 1.99e-6 for outer output. Median times per mode were 0.68 ms at 32 and 5.63 to 5.69 ms at 256 (11 marches after warmup, excluding audits).

For the newest $2r/h$ entries $a_\ell$ in chronological order, reconstruct $Z=h\sum a_\ell$ and $Q=h\sum a_\ell[1-j+j((\ell+1/2)h/r-1)]$ from zero-based indices. Check

$$
E_r=h\sum a_\ell^2-\frac{(1+2j)Q^2+2jZ^2}{4r},\qquad
E_B-E_R=h\sum_k(w_B L_B-w_R L_R)_k.
$$

Including 65536 standard normal inputs at $m=32$ (NumPy default generator, seed 283), shell storage stayed nonnegative within roundoff and the maximum shell discrepancy stayed below 1.64e-12 of peak shell storage. This checks concentric propagation in two regular modes. Laboratory samples around a moving circle arrive at different times.

#### 284. Which modes can available samples determine?

Set $B=2R$. To recover a transformed core slice at time $T$, request the outer slice at $T-(B-R)$. At each of 40 angular midpoints on $(0,\pi)$ its laboratory sample is available by time $T$ if $D=B-R-VB\cos\theta\ge0$. Interpolate the incoming $w+L$ linearly at delay $D$ using only available time samples. Fit the two columns $\sin(\theta/2),\sin(3\theta/2)$ by pseudoinverse. Run Trial 283's outer solve and use the resulting entering sequence directly on the core clock since the request already includes travel time.

Use $G(s)=0.04F(s-1/16)$ from Trial 281, $8m$ midpoint inputs from time zero and $m=8,16,\ldots,128$ by doubling. Over $V=\pm0.25,\pm0.8$ the worst relative errors fell from 0.0218 to 8.04e-5 for fitted input, 0.00686 to 2.46e-5 for core displacement and 0.0240 to 7.95e-5 for scaled pressure using midpoint displacement. Trial 279's storage error at $T=k/32$ for $k=10,\ldots,22$ fell from 0.0397 to 0.000147. The tip integral error fell from 0.0281 to 0.000101. At 128 the fit and march took 2.03 to 2.14 ms median over 11 runs after warmup with samples and interpolation indices prepared.

At speed magnitude 0.25 all rows arrived. At $+0.8,-0.8$ only 29 arrived and a unit third sine leaked into the two coefficients with norms 0.382 and 1.82 respectively. Replacing $B-R$ in $D$ by $-0.75B$ left five rows and raised the pseudoinverse norms to 14.0 and 329. Recovery depends on the two-mode assumption and available time.

Even within that assumption the first outer sample cannot determine its own prompt return. Sort by $VB\cos\theta$ and call the earliest sine row $a$. With empty history drive the first step by $(-a_2,a_1)/\|a\|$ or by zero. Both give zero observed input there. At $m=128$ the projected outgoing difference was 1.35e-6 for $+0.8$ and -3.56e-8 for $-0.8$, with the next row still 0.001232 time units away. This obstructs an instantaneous global two-mode projection at that node.

#### 285. Can the slit Green function enforce the arrival cone?

**Continuous trace.** Set $R=1$ and keep constant $|V|<1$. For a source at radius one and receiver at $r$, define $d^2=1+r^2-2r\cos\alpha$. The odd slit Green function on $(0,\pi)$ is $G(\theta-\varphi)-G(\theta+\varphi)$ with

$$
G(\alpha,\tau)=\frac{\operatorname{sgn}(\cos(\alpha/2))\,\mathbf1_{d<\tau<1+r}}
{2\pi\sqrt{\tau^2-d^2}}.
$$

The sign implements angular antiperiodicity. The upper cutoff applies to this odd sector. To check it, integrate the Laplace transform with $\tau=d\cosh u$ and 128 Gauss points. At $r=0.8$ compare with the sum of $(2/\pi)\sin(\nu\theta)\sin(\nu\varphi)I_\nu(sr)K_\nu(s)$ over $\nu=j+1/2$. For angle pairs $(\pi/3,2\pi/3-0.01),(0.05,0.1),(2.2,2.8),(1,1)$ and $s=0.5+3i,2,1+12i$, maximum absolute differences fell from 2.71e-5 at 32 modes to 6.10e-15 at 128.

At equal radii the average source normal derivative in Laplace space has kernel $-s\tau G/2$ under the transform, by symmetry and radial scaling. Add $+1/2$ times the identity outside and $-1/2$ inside. Against $I_\nu K_\nu$, $sI'_\nu K_\nu$ and $sI_\nu K'_\nu$ at argument $s$, the single layer and both one-sided derivatives agreed within 1.45e-14 over 25 modes at quadrature order 64. The interior jump leaves half the trace on the left of Green's identity.

Extend the traces oddly across zero and evenly across $\pi$. Use transformed radial $L$ from Trial 278 and let the dot denote the rate at fixed angle. For laboratory time $t$, source $\varphi=\theta+\delta$ and lag $\lambda=\tau+V(\cos\theta-\cos\varphi)$ the regular interior trace with no independent initial field satisfies

$$
q(t,\theta)=\int_{-\pi}^{\pi}\int_{2|\sin(\delta/2)|}^{2}
G(\delta,\tau)\,[2L(t-\lambda,\varphi)+\tau\dot q(t-\lambda,\varphi)]\,d\tau\,d\delta.
$$

Here $|\cos\theta-\cos\varphi|\le d\le\tau$, so $\lambda\ge(1-|V|)\tau$. For tensor Gauss quadrature take $x\in(0,\pi/2)$ and $g\in(-\pi/2,\pi/2)$ with $\tau=2\sin x$, $b=\sin x\sin g$, $\delta=2\arcsin b$ and measure $\cos x\,dx\,dg/(\pi\sqrt{1-b^2})$.

Use Trial 278's solutions with $F(s)=\exp(-((s-4)/0.6)^2)$, $G_{\rm pulse}(s)=0.32F(s-0.5)$ and transformed time $t-V\cos\theta$. On 16 angular midpoints and 33 equally spaced times from zero through eight, worst relative trace residuals over $V=\pm0.25,\pm0.8$ were 0.00503 or less, 7.04e-9 and 6.55e-15 at orders 8, 16 and 32 in double precision. At order 32 and $V=0.8$ the analytic trace check took 48.3 ms in double and 15.5 ms in single precision (five-run medians). Single precision gave worst residual 4.82e-7 or less.

**Sampled solve.** Substitute $L=i-\dot q$. On $m$ angular midpoints with $h=1/m$, interpolate linearly in angle and time from zero prehistory. For $\lambda/h=k+f$ at step $n$ use $2[(1-f)i_{n-k}+fi_{n-k-1}]$ on the right and move $(2-\tau)(q_{n-k}-q_{n-k-1})/h$ to the left under the integral. Assemble by delay and solve the dense current block once against all history and drive coefficients. Compact kernel support still permits a long recursive response.

With quadrature order $16m$ per axis the relative displacement errors through time eight were as follows. Setup and march times are for $V=0.8$ with seven timed marches after warmup.

| $m$ | Stationary | $+0.8$ | $-0.8$ | Setup (s) | Median march (ms) |
|---|---|---|---|---|---|
| 8 | 0.0158 | 0.0470 | 0.0526 | 0.0104 | 0.186 |
| 16 | 0.00324 | 0.0120 | 0.0134 | 0.122 | 0.727 |
| 32 | 0.00217 | 0.00302 | 0.00336 | 1.67 | 5.34 |

At $m=32,V=0$ halving quadrature order improved the smooth error to 0.00204 but destabilized a single standard normal vector impulse (NumPy default generator, seed 285). Over $64m$ steps the peak magnitude rose from 0.0367 in the first $4m$ to 5.96e32 in the last $4m$. The corresponding final peak at full order was 3.85e-19. This finite test cannot certify stability.

**Arrival and energy.** For each source node tabulate the impulse response $H_n$ through time eight. The first allowed index is $K=\lceil m[d+V(\cos\theta-\cos\varphi)]\rceil$ per node pair. At $m=32,V=0.8$ the largest earlier coefficient was 0.00450 against a peak of 0.0149. Even allowing $(1+1.8\pi)/m$ extra time for interpolation left 8.82e-5. The sampled inverse couples distinct nodes immediately.

Zero each early sequence, then optionally restore its sum at $K$. To preserve its first moment too, add $\sum_{n<K}(K-n)H_n$ at $K$ and subtract it at $K+1$. For a stationary unit triangular input at node $j$ use $W_n=(H_n-H_{n-1})/h$ from zero history. Integrating the square of $2W-i$ for the piecewise linear input with energy $2h/3$ gives the outgoing to incoming energy ratio

$$
1+6\left[\sum_{n,a}W_{n,aj}^2-\tfrac12(W_{0,jj}+W_{1,jj})\right].
$$

| Stationary, $m=32$ | Relative displacement error | Relative first difference error | Largest impulse energy ratio |
|---|---|---|---|
| Original | 0.00217 | 0.00380 | 0.9985 |
| Delete early terms | 0.0438 | 0.0657 | 1.354 |
| Restore sum | 0.00445 | 0.00977 | 3.830 |
| Restore both moments | 0.00258 | 0.00498 | 21.09 |

The moment correction restored smooth accuracy while injecting energy. Individual impulse tests cannot prove passivity even for the original table. A moving physical work balance would also require the appropriate flux and tip terms. The continuous arrival bound survives the clock change, but these sampled schemes do not establish a passive causal feedback port.

#### 286. Can a passive fit respect nodal arrivals?

Trials 286–289 use Trial 285's stationary unit slit, zero history, $h=1/m$, angles $\theta_j=(j+1/2)\pi/m$ and characteristics $i=\dot q+L$, $o=\dot q-L$. Smooth errors are relative Euclidean norms through time eight on the same two-mode Gaussian example. These are experimental port tests.

**A drive that gains energy.** Let $x$ be nodal samples joined linearly, $a_n=(x_n+x_{n-1})/2$ and $w=W*x$ the interval rate from Trial 285's full-order table through lag $8m$, zero thereafter. With $w$ constant per interval, the ratio of outgoing to incoming energy is

$$
\frac{\|2w-a\|^2+C}{\|a\|^2+C},\qquad C=\|x-a\|^2/3.
$$

At $m=32$ take $\omega=2\pi(3400)/8192$, $A=(1+e^{-i\omega})/2$ and a leading right singular vector $v$ of $2\widehat W-AI$. Use $x_n=\Re(v e^{i\omega n})$ for $0\le n<256$, then 256 zeros. Including the tail gives **3.15947** despite the single-node impulse result in Trial 285. This tests the finite table only.

**Fit the mean return.** Seek a real $N=8m$ tap filter $S$ with $2w=a+S*a$. Force $S_{n,jk}=0$ before $n=\lceil 2m|\sin((\theta_j-\theta_k)/2)|\rceil$ and $\sum_n S_n=-I$. On a $4N$ point Fourier grid fit the first two orthonormal sine columns $P_{jk}=\sqrt{2/m}\sin((k+1/2)\theta_j)$ by minimizing

$$
\sum_\omega D\|(A\widehat S-2\widehat W+AI)P\|_F^2,\qquad
D=(1+m^2|1-A|^2/8)^{-3}.
$$

Run 250 consensus ADMM iterations from zero. For spectrum $X$ and scaled duals $U,V$, clip singular values of $X-U$ at one to get $Z$. Set $Y=X-V$ and add $D\bar A[(2\widehat W-AI)P-AYP]P^T/(D|A|^2+0.02)$ to $Y$. Inverse transform $(Z+U+Y+V)/2$, truncate and mask. Distribute the sum correction equally among each pair's allowed taps. Transform back to $X$ and increment the duals by $Z-X,Y-X$.

**Between frequency samples.** Let $g$ be the largest singular value on $M=32N$ equally spaced frequencies. Center the polynomial by multiplying by $e^{i(N-1)\omega/2}$. Fix maximizing singular vectors at the continuous peak and take the real scalar projection with its phase aligned there. Its derivative vanishes there. Bernstein's inequality bounds its second derivative by the continuous peak times $((N-1)/2)^2$ (double the period for half-integer frequencies). Taylor expansion to the nearest grid point gives the upper bound

$$
B=g\Big/\left[1-\tfrac12\left(\frac{(N-1)\pi}{2M}\right)^2\right].
$$

Divide by $\max(1,B)$ to ensure contraction in exact arithmetic. Parseval bounds the mean energy and $C$ cancels. Scaling preserves the nodal zeros but changes the static response. At $m=32$, $g=1.009710$, $B=1.010918$ and the Frobenius norm of the summed rate taps became 0.03055. A steady drive can accumulate displacement.

| $m$ | Table / fit / bound (s) | Raw / scaled displacement error | Scaled rate error | Spring march (ms) |
|---|---|---|---|---|
| 8 | 0.013 / 0.305 / 0.005 | 0.0158 / 0.0428 | 0.0491 | 0.569 |
| 16 | 0.137 / 3.09 / 0.029 | 0.00324 / 0.0298 | 0.0280 | 1.34 |
| 32 | 1.88 / 25.7 / 0.244 | 0.00217 / 0.0260 | 0.0241 | 8.55 |

For a local spring use $u=a-k(q+hw/2)$, $2w=u+S*u$ and advance $q$ by $hw$. The current tap is diagonal. The difference in cumulative external and filter supplies equals $2k\|q\|^2$ with interval weight $h$. At $k=0.01,m=8$ the discrepancy stayed below 3.4e-15 of peak external supply for 4096 independent standard normal vectors (NumPy default generator, seed 286). Spring times are seven-run medians after warmup for $8m+1$ vectors. At $m=32$ the spring gave displacement error 0.0276. Narrowing the pulse width from 0.6 to 0.15 gave 0.0169 raw, 0.0470 scaled and 0.0471 with the spring. The spring controls drift at the cost of changing the port.

#### 287. What changes for cell averages?

Average both characteristics over angular cells of width $\pi/m$ and time intervals of width $h$. Constant reconstruction and orthogonal averaging preserve an energy inequality. The first admissible interval for separation $k$ cells uses the closest edges, since the interval can receive a wave before it ends. Define $d_k=2m\sin(k\pi/(2m))$. A tap is forbidden when $n+1\le d_{\max(k-1,0)}$. Point samples at cell centers would forbid $n<d_k$.

**Modal construction.** Use a period $T=64m$ samples and $a=16$ positive frequency bands. For $x=l/T$, $0<l<aT$, $\Omega=2\pi mx$, sum the following terms into bin $l\bmod T$ and sine mode $\min(r,2m-1-r)$, where $r=j\bmod 2m$, $\nu=j+1/2$, $0\le j<8ma$ and $\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)$.

$$
\operatorname{sinc}^2(x)\operatorname{sinc}^2(\nu/(2m))
\frac{2J_\nu(\Omega)}{J_\nu(\Omega)-iJ'_\nu(\Omega)}.
$$

Add conjugate negative frequencies and subtract the temporal alias mass $\sum\operatorname{sinc}^2(x)$ over both signs, setting the zero bin to $-1$. The squared factors account for averaging on both sides. Evaluate half orders upward from sine and cosine for $\nu\le\Omega$ and by backward ratios with 128 extra orders above the cutoff otherwise. For $m=8$, 96 orders and 187 frequencies from 1 to 85, the folded angular sum agreed with direct Bessel evaluation within 1.19e-14.

Inverse Fourier transform and apply unnormalized DCT-II across modes divided by $2m$ to obtain $c_{k,n}$. Extend by $c_m=0$, $c_{2m-k}=-c_k$ for $0<k<m$. The spatial response is $c_{|j-l|}-c_{j+l+1}$. Zero forbidden cell taps in $c$, retain $32m$ lags and recover modal taps $H$ by unnormalized DCT-III. At $m=32$ increasing $a$ from 4 to 16 reduced the largest removed early coefficient from 5.55e-6 to 1.87e-7. Aliasing and period truncation still affect the retained taps.

On $M=4096m$ frequencies take the peak modal magnitude $g$. As in Trial 286 bound the curvature directly from coefficients and divide all modes by

$$
\max\left(1,g+\frac{\pi^2}{2M^2}\max_j\sum_n n^2|H_{j,n}|\right).
$$

At $m=32$ the divisor was 1.00000531. Doubling the verification grid gave a bound of 0.99999606 after scaling. The spatial cell mask held exactly before transform roundoff, yet a coefficient of magnitude 0.237 preceded its nodal arrival. The largest nodal advance was 3.58 steps.

Use orthonormal DST-IV before and after modal convolution. Compare with 12-point Gauss quadrature per axis for both characteristics and angularly averaged displacement at interval ends. Integrate $(i+o)/2$ by interval sums. Spectrum construction was timed once and the $8m$ interval march uses the median of seven runs after warmup.

| $m$ | Spectrum (s) | Modal taps (KiB) | March (ms) | Outgoing error | Displacement error |
|---|---|---|---|---|---|
| 8 | 0.0698 | 16 | 0.148 | 0.03346 | 0.01657 |
| 16 | 0.234 | 64 | 0.591 | 0.00838 | 0.00418 |
| 32 | 1.37 | 256 | 5.71 | 0.00209 | 0.00104 |

Four extra steps cleared the nodal advances on these grids. On midpoint data at $m=32$ this increased displacement error from 0.000886 to 0.174. A cell average does not specify the location or time of arrival inside the cell.

#### 288. Can a lossless hub resolve both modes?

Give each node an identical path of $2m$ orthogonal Schur sections with $r_0=1/(8m-1)$ and $r_j=1/(4m-j)$ for $1\le j<2m$. With $b_j=\sqrt{1-r_j^2}$, forward input $x_j$ and stored return $y_j$, send $x_{j+1}=b_jx_j-r_jy_j$ onward and $z_j=r_jx_j+b_jy_j$ back. Output $z_0$ and set the next $y_j$ to $z_{j+1}$ except at the last section. There store $(2pp^T-I)x_{2m}$ with $p$ the second sine column of Trial 286. This load reflects the second mode positively and every other mode negatively.

```mermaid
flowchart LR
    I[Incident samples] --> P[Independent nodal paths]
    P -->|Forward waves| H[Orthogonal hub]
    H -->|Stored return| P
    P --> O[Outgoing samples]
```

The sum of squares in storage increases by incident less outgoing squared norm. At $m=32$ the maximum cumulative discrepancy was 8.30e-14 of peak storage over 65536 standard normal vectors (NumPy default generator, seed 288). Every cross-node return waits at least $2m$ steps, enough for every chord. For $m=8,16,32,64$ the largest forbidden coefficient was zero. Generating both load impulse responses over $8m$ steps took 1.95, 6.48, 25.5 and 98.6 ms respectively.

On endpoint-averaged drives the first mode's displacement error fell from 0.00599 to 0.0000933, while the second mode's rose from 0.848 to 0.852. Joint displacement error reached 0.444. The hub delays angular exchange until time two even between close neighbors.

**Lower bound before the hub returns.** Drive each normalized sine column $f,p$ separately with a unit step. Before time two, Trial 278's regular solutions give outgoing step responses $e^{t/4}-1$ and $e^{5t/8}[\cos(\sqrt{23}t/8)-3\sin(\sqrt{23}t/8)/\sqrt{23}]-1$. Let their difference be $\Delta(t)$. Any linear system confined to individual nodes over that interval must use the same local step response for both tests at a given node. Minimizing the two squared errors there gives weights $f_j^2p_j^2/(f_j^2+p_j^2)$. Relative to the combined input norm, the outgoing error is at least

$$
\left[\frac14\int_0^2\Delta(t)^2\,dt
\sum_j\frac{f_j^2p_j^2}{f_j^2+p_j^2}\right]^{1/2}.
$$

Numerical integration gives 0.40887 at $m=32$. This bound concerns the two step tests. It leaves room for paths that exchange waves between nearby nodes before the hub returns.

#### 289. Does cell support survive feedback?

Close Trial 287's scaled filter $H$ through a local orthogonal coupler with $a=0.8$, $b=0.6$, external drive $s$ and external return $y$. In each mode solve

$$
o=H*i,\qquad i=bs+ao,\qquad y=bo-as,\qquad
i_n=\frac{bs_n+a\sum_{k>0}H_k i_{n-k}}{1-aH_0}.
$$

```mermaid
flowchart LR
    S[External drive] --> C[Local coupler]
    C -->|Incident mean| F[Cell filter]
    F -->|Outgoing mean| C
    C --> Y[External return]
```

The denominator has magnitude at least 0.2. Orthogonality gives $\|s\|^2-\|y\|^2=\|i\|^2-\|o\|^2$ at each step. Use $s=(i_{\rm ref}-ao_{\rm ref})/b$ from Trial 287's cell averages. For $m=8,16,32$ the displacement errors were 0.0610, 0.0164 and 0.00416. At 32 the cumulative balance discrepancy stayed below 1.13e-16 of drive energy for this test and the modal impulse run. Reconstructing each spatial impulse through $64m$ steps gave minimum prefix supply 0.169 for unit input.

**Counterexample.** With zero-based indices the external response from cell 31 to cell 29 at lag 2 had magnitude **0.002105**. The interval ends at 3 steps, before the nearest edges can communicate at 3.14033 steps. The largest summed forbidden energy for one spatial impulse was 7.85e-5. Adjacent cells can exchange averages at lag zero. Feeding the mean back across the entire intermediate cell lets the next hop start too soon, even in the current solve.

Prepend zero taps to $H$ and keep the same reference. At $m=32$ the first $2m$ lags cover every forbidden arrival.

| Added steps | Largest early cell return in $y$ | Largest early nodal return in $y$ | Displacement error |
|---|---|---|---|
| 0 | 0.002105 | 0.0859 | 0.00416 |
| 1 | 0.000334 | 0.0240 | 0.108 |
| 2 | 2.48e-7 | 0.0249 | 0.210 |
| 3 | 7.92e-18 | 0.0123 | 0.307 |
| 4 | 1.13e-17 | 1.13e-17 | 0.399 |

Delaying only the feedback by four steps and reading the undelayed internal output over the common prefix gave displacement error 0.296 and early nodal magnitude 0.142. The early cell magnitude fell below 1.83e-17 on this grid. To check finer grids let $C_k=\lfloor d_{\max(k-1,0)}\rfloor$ and compute the earliest allowed monotone path $T_k=\min(C_k,\min_{0<j<k}(T_j+4+C_{k-j}))$. The maximum $C_k-T_k$ was zero at $m=32,64,128$, one step at $256,512,1024$ and two at 2048. This counts possible paths without measuring their amplitudes. Four feedback steps alone therefore give no grid-independent proof of cell support. A passive feedback port still needs an independent arrival check after composition.

#### 290. What do pair delays cost?

Continue Trial 289's stationary slit experiment with the same drive, error norms and two arrival tests. For each spatial pair at separation $k$, delay the entire scaled impulse response by $\delta=\max(0,d_k-n_0)$ steps, where $n_0$ is its first nonzero lag. At $m=32$ the maximum was 3.57822 steps. Even multiplying each entry by its exact phase $e^{-i\omega\delta}$ gave matrix gain at least 1.58382 at 0.08447 cycles per step on a 4096-point grid. Different phases change how the columns interfere.

Use taps $(1-f,f)$ at offsets $l,l+1$ with $f=\delta-l$. Interpolation starts at the floor, extrapolation at the ceiling and integer delay uses the ceiling with $f=0$. Each preserves the entry's DC sum before scaling. For padded length $N=32m+6$, sample the largest singular value on $64N$ frequencies. For sampled peak $g$, divide all taps by the centered polynomial bound $g/[1-\tfrac12((N-1)\pi/(128N))^2]$. Audit the scaled feedback response over the first $2m$ lags.

| Delay inside loop, $m=32$ | Peak before rescaling | Divisor | Largest early nodal return | Displacement error | Aligned error |
|---|---|---|---|---|---|
| None | — | 1 | 0.08585 | 0.00416 | 0.00387 |
| Uniform four steps | — | 1 | 0 | 0.3995 | 0.3385 |
| Integer | 1.71626 | 1.71677 | 0 | 0.6259 | 0.6154 |
| Interpolation | 1.55327 | 1.55374 | 0.00988 | 0.5708 | 0.5586 |
| Extrapolation | 2.51045 | 2.51121 | 0 | 0.7533 | 0.7477 |

Alignment minimizes error over a common prefix omitting the final 16 reference steps, advancing the computed trace by up to 16 steps with linear interpolation. Even the uniform delay changes each return through the loop. A single time correction leaves substantial distortion.

#### 291. Does a spatial slope repair feedback?

Project each cell onto $1,\sqrt3\,\xi$ for local coordinate $\xi\in[-1,1]$ with measure $d\xi/2$. Keep time averages. In Trial 287's angular fold replace the squared spatial weight by $ww^\mathsf{T}$ with

$$
z=\pi\nu/(2m),\qquad
w=(\sin(z)/z,\ \operatorname{sgn}(m-r-1/2)\sqrt3\,j_1(z))^\mathsf{T},
$$

where $j_1$ is the spherical Bessel function. Use sine IV for the mean and cosine IV for the slope. Mask diagonal blocks by cosine II at separations starting at zero and cross terms by sine II starting at one, then invert. Subtract alias mass on the diagonal only. The folded response matched 32-point angular quadrature within 5.14e-15 on Trial 287's Bessel grid. Use spectral norms in the curvature bound and solve Trial 289's current step as a two-component system per mode.

With 16 bands, displacement errors over both components were 0.01040, 0.002556 and 0.000640 at $m=8,16,32$. At 32 the mean error fell from 0.004164 to 0.000639. Tap storage rose from 256 to 1024 KiB and the median $8m$-step march from 1.93 to 5.44 ms. Timings here and below use seven local runs after one warmup.

Before feedback the largest forbidden cell tap was below 7.3e-16. After feedback the largest early mean-to-mean return fell to 0.000975, but the slope-to-slope return from cell 31 to 29 at lag two reached 0.002692. Eight bands gave 0.0026923 there. The largest early nodal return across components was 0.08649 with 16 bands. Resolving a slope improves smooth accuracy while still allowing an intermediate cell to transmit too soon.

#### 292. Can a shifted clock follow every chord?

Isolate a directed chain of points with stride $j$ and shift the time origin at point $p$ by $p\sigma$ steps. Each hop has residual lag $d_j-j\sigma=l+f$ with integer floor $l$. Convolve the two interpolation taps from Trial 290 once per hop. After $r$ hops multiply by $b^2a^{r-1}$ and test tap $u$ of that convolution for an early interval ending at $r(j\sigma+l)+u+1\le d_{rj}$. Compare against exact interval averages of $\exp(-((t-4)/0.6)^2)$ shifted by the accumulated residual delay, summing squared errors and reference energies over $rj<m$.

For $m=16,32,64$ matching $\sigma=d_j/j$ gave zero error and zero early taps for each stride tested separately ($j=1,2$). With unshifted clocks at 64 the largest early amplitudes were 0.01534 and 0.02840. At 32 choosing $\sigma=d_1$ for stride two left lag $-0.0075653$. Two hops gave an early amplitude $b^2a(2d_1-d_2)^2=1.65\times10^{-5}$ and four gave 6.23e-5 despite relative smooth error 6.17e-5. The impulse energy including the local reflection stayed at most one within 1e-14. A single affine clock cannot match both chord lengths per index, and reversing direction reverses the clock offset. This test covers one-way chains only.

#### 293. Can continuous closure preserve cell support?

For a stationary slit and the same instantaneous coupler everywhere, eliminate the internal characteristics in each continuous mode **before** averaging. With $J=J_\nu(\Omega)$ the external return per unit drive becomes

$$
S=\frac{J+iJ'}{J-iJ'},\qquad
Y=\frac{S-a}{1-aS}=\frac{J+9iJ'}{J-9iJ'},\qquad
o=(y+as)/b,\quad i=bs+ao.
$$

Project $1+Y$ as in Trial 287 by multiplying the derivative by nine. The direct Bessel check differed by at most 2.07e-14. For retained temporal alias mass $W$ subtract $W+a(1-W)$, approximating omitted bands by the direct reflection $-a$. Keep 16 bands and half the transform period, apply the cell mask and scale with Trial 287's bound at $M=16384m$. Double $M$ to verify. Measure DC error against $-1$ after truncation and scaling.

| Period in steps, $m=32$ | Omitted response | Divisor | DC error | Displacement error before scaling | After scaling |
|---|---|---|---|---|---|
| $64m$ | 0 | 1.043151 | 0.0461 | 0.008401 | 0.1411 |
| $128m$ | 0 | 1.002157 | 0.00473 | 0.008326 | 0.01513 |
| $128m$ | $-a$ | 1.000739 | 0.000786 | 0.001206 | 0.002874 |
| $192m$ | $-a$ | 1.000025 | 0.0000270 | 0.001206 | 0.001225 |

The last configuration gave scaled errors 0.01908, 0.004829 and 0.001225 at $m=8,16,32$. At 32 the verified gain bound was 0.9999833 and minimum spatial impulse prefix supply 0.1197. The forbidden cell response was below 3.5e-17 while the early nodal peak was 0.08658. Spectrum and initial setup took 10.41 s, taps used 768 KiB and transforming and convolving the external drive took 0.661 ms. Continuous closure avoids repeated reconstruction within the loop. Spatially varying or moving terminations would require a new analysis because this scalar elimination assumes independent modes.

#### 294. What do slope and reporting latency add?

Combine Trial 293's $192m$ period and omitted-band approximation with Trial 291's two spatial components. Apply the subtraction to both diagonal entries, keep $96m$ taps and repeat the block gain and support checks. The direct overlap residual was 1.10e-14. March times include transforms, convolution, recovery of both characteristics and displacement integration.

| $m$ | Setup through initial bound (s) | Taps (KiB) | March (ms) | Scaled displacement error | Scaled outgoing error | Maximum DC defect $\|\sum_n H_n+I\|_2$ |
|---|---|---|---|---|---|---|
| 8 | 0.770 | 192 | 0.234 | 0.008369 | 0.01155 | 1.99e-5 |
| 16 | 3.49 | 768 | 0.766 | 0.002096 | 0.002898 | 2.27e-5 |
| 32 | 15.83 | 3072 | 4.74 | 0.000548 | 0.000748 | 3.05e-5 |

At 32 the divisor was 1.0000263 and the verified gain bound 0.9999826. Minimum spatial impulse prefix supply was 0.09788. The smooth cumulative balance discrepancy was below 2.7e-17 of drive energy. Scaling raised displacement error from 0.000519 to 0.000548. The nonzero DC defect limits conclusions about long static drives.

Delay the completed report once, leaving the physical solve unchanged. At 32 the largest early nodal tap across blocks was 0.08658 with no shift and 0.02029 after three steps. Four steps brought it below 1.9e-15 on all three grids. Cell support already held to that tolerance. Treating the four-step-old displacement as current gave error 0.25632 at 32. Comparing at the original timestamps on the common prefix gave 0.000548. This latency changes when a result is available. It cannot establish physical point support at the original times or supply current feedback to another solver.

#### 295. Can a nonuniform load close before projection?

On the stationary unit slit let $c^2=0.18+0.1\cos\theta$, $a=(1-c^2)/(1+c^2)$ and $b=2c/(1+c^2)$ with $c>0$. Use $\sqrt2\sin(\nu\theta)$, $\nu=k+1/2$, with measure $d\theta/\pi$. Multiplication by $c^2$ projects to a tridiagonal matrix $B$ with diagonal 0.18 except for 0.13 at the first mode and off-diagonals 0.05. For $m$ equal cells let $F$ contain modal overlaps with $c$ times the normalized cell indicators, and $A$ the diagonal cell means of $a$. The return from the coupled solve is

$$
Y(\Omega)=2F^\mathsf T[B-\mathrm i\,\operatorname{diag}(J'_\nu/J_\nu)]^{-1}F-I.
$$

Use $32m$ modes and 48 Gauss points per cell. Recur upward for $\nu\le\Omega$ and backward from 128 extra orders above the turning region. A dense quadrature and direct Bessel check with 96 modes, eight cells and 187 frequencies from 1 to 85 differed by at most 5.28e-15. Fold $Y+A$ with Trial 287's squared sinc over four positive bands and their conjugates, subtract $A$ and set DC to $-I$. Keep the first $96m$ samples of a $192m$ transform. Apply the cell mask, divide by the larger of one and Trial 287's matrix gain bound at $8192m$, then verify at twice that resolution.

For the two-mode pulse form $s=(i-ao)/b$ and $y=bo-as$ before averaging by 12-point Gauss quadrature in each dimension. Recover $o,i$ from the filtered return with midpoint coefficients and integrate $(i+o)/2$. Times cover setup through the initial bound and the median of seven warm $8m$-step marches respectively. Errors are relative Euclidean norms.

| $m$ | Setup (s) | Taps (KiB) | March (ms) | Return error | Displacement error |
|---|---|---|---|---|---|
| 4 | 0.078 | 48 | 0.063 | 0.03169 | 0.06345 |
| 8 | 0.507 | 384 | 0.140 | 0.008776 | 0.01723 |
| 16 | 3.66 | 3072 | 0.653 | 0.002278 | 0.004467 |
| 32 | 29.93 | 24576 | 5.44 | 0.000594 | 0.001220 |

At eight cells doubling both modes and bands gave displacement error 0.01699. At 32 the mask removed up to 4.22e-6, leaving a nodal advance of magnitude 0.10269. The divisor was 1.00008613, verified gain bound 0.99993605 and minimum impulse prefix supply 0.08992. The DC defect reached 0.000136. The dense cell filters preserve the imposed cell support but still accumulate static displacement error.

#### 296. What does cubic feedback return?

Keep Trial 293's stationary $a,b,S$ and drive $s=\sin(\theta/2)\cos(1.7t)$. Solve for the internal incident wave $i$ with $o=Si$, $y=bo-as$ and

$$
D(i)=i+\gamma i^3=bs+ao,\qquad \gamma=0.5.
$$

Use $m$ angular modes and $n$ positive odd harmonics, representing each coefficient $z$ by $\sqrt2\operatorname{Re}(ze^{\mathrm i\Omega t})$ in time. From zero add 0.48 times the projected residual $bs+ao-D(i)$ until its norm is below $10^{-13}\|s\|$. Evaluate products on $2m$ angular midpoints and $8n$ uniform times. For an independent periodic reference use 64 modes and 64 odd harmonics, spherical Bessel functions with derivative corrected by $j_k/(2\Omega)$, and collocate the inverse

$$
D^{-1}(x)=2\sinh[\operatorname{asinh}(3cx/2)/3]/c,\qquad c=\sqrt{3\gamma}.
$$

Iterate the inverse on the demand until updates fall below $10^{-14}\|s\|$. The 48-by-48 reference differed by 5.90e-16. Setting $\gamma=0$ reproduced Trial 293's return within 6.95e-14. Compare zero-extended return coefficients and measure the mean loss $\langle D(i)^2-i^2\rangle$ on $3m$ by $12n$ samples.

| $m=n$ | Median solve (ms) | Return error | Error without padding | Omitted cubic energy / drive energy |
|---|---|---|---|---|
| 1 | 0.928 | 0.03189 | 0.05117 | 0.002733 |
| 4 | 1.84 | 8.86e-5 | 1.39e-4 | 2.39e-8 |
| 8 | 3.23 | 1.46e-7 | 2.69e-7 | 8.35e-14 |
| 16 | 8.93 | 1.52e-12 | 1.99e-12 | below 1e-15 |

The apparent deficit of drive energy less return and loss equals the negative squared norm of the discarded part of $\gamma i^3$ within 2e-13 of drive energy. The return carried 0.840315 of the drive energy, including 0.0004165 at the third harmonic. This measures periodic balance. It leaves startup and prefix work untested.

#### 297. Do shifted clocks recover physical work?

Use Trial 279's positive mixed pulse at shift 0.0625, scaling radius and time by eight to the unit slit. Write $w=\partial_\tau q$, $f=\partial_r q$, $\tau=t-Vr\cos\theta$. Drive Trial 293 with $s=w/3+3f$ and compare with $y=w/3-3f$. At $m$ angular midpoints and $192m+1$ samples starting at $-4$ with spacing $1/m$, multiply laboratory spectra by $P=\exp(\mathrm i\Omega V\cos\theta)$, transform by orthonormal DST-IV, apply $Y$, then invert the angular transform and multiply by $\bar P$. Recover $w=1.5(s+y)$ and $f=(s-y)/6$ on the transformed clock. Use $q=w/(\mathrm i\Omega)$ away from DC and $q=f/\nu$ at DC.

For the physical audit rotate $(f,\partial_\theta q)$ into Cartesian derivatives $(d_x,d_y)$ on the unit arc. Use $\beta=\sqrt{1-V^2}$ and

$$
p=(Vd_x-w)/\beta^2,\quad u_x=(d_x-Vw)/\beta^2,\quad u_y=d_y/\beta,\quad
e=(p^2+|u|^2)/2,\quad F=(\beta(pu_x-Ve),\beta^2pu_y).
$$

Integrate $-F\cdot n$ around the arc and subtract signed tip power $\pi V g^2/\beta$, where $\hat g=e^{-\mathrm i\Omega}(\hat w_0+\hat f_0+\hat q_0/2)/\sqrt2$ in Trial 295's basis. Compare Simpson integrals at half-unit intervals through time eight with changes in volume storage from Trial 279. Use $\beta^3 e$ on laboratory slices and $\beta^3e-VF_x$ on constant $\tau$ slices. Raising volume quadrature from 96 to 128 changed storage by less than 1.4e-12. Normalize peak discrepancies by maximum storage on each clock.

| $V$, $m=32$ | Integrated tip work | Laboratory discrepancy | Constant $\tau$ discrepancy | Laboratory discrepancy using $wf/\beta$ as inward flux |
|---|---|---|---|---|
| 0.25 | 1.69439 | 1.19e-6 | 1.46e-6 | 0.1775 |
| -0.25 | -1.69439 | 1.04e-6 | 1.10e-6 | 0.1278 |
| 0.8 | 8.74978 | 8.29e-7 | 2.13e-6 | 0.9331 |
| -0.8 | -8.74978 | 8.48e-7 | 1.06e-6 | 0.3168 |

At $V=0.8$ the laboratory discrepancy fell from 0.04263 at $m=4$ through 0.000348 and 1.36e-5. At 32 the return error was 6.66e-16 versus 0.646 without the phases. Setup took 0.274 s, phase and gain tables used 3073 KiB and a median solve took 21.45 ms. A unit impulse at node 3 reached node 31 with coefficient 0.12209 at step 13, before the chord plus clock shift allowed it at 13.09757 steps. Doubling the period left that coefficient within 3e-7. The periodic transform preserves the sampled norm while failing the laboratory arrival test.

#### 298. Can a passive filter hold static displacement?

Trial 294's integrated unit step contains a term growing as $1.5N(I+\sum H_j)/m$ after $N$ samples. At $N=10^7$ the largest modal displacement operator error was 14.28 at $m=32$. Instead store a finite filter $F$ and use the unit delay $z$ to write

$$
H(z)=-I+(1-z)F(z),\qquad q=(1.5/m)F*s,\qquad F(1)=C.
$$

For each folded mode $k$, the static radial solution $r^\nu$ gives $C=\sum_\nu 2mww^\mathsf T/(9\nu)$ over Trial 291's aliases. Evaluate the infinite sum with Hurwitz zeta. Put $x=(k+1/2)/(2m)$, $a=\sin(\pi x)/\pi$, $b=\cos(\pi x)/\pi$ and $Z_j=[\zeta(j,x)+(-1)^{j+1}\zeta(j,1-x)]/\pi^{j-3}$. Then

$$
9C_{00}=a^2 Z_3,\quad 9C_{01}=9C_{10}=\sqrt3(a^2 Z_4-ab Z_3),\quad
9C_{11}=3(a^2 Z_5-2ab Z_4+b^2 Z_3).
$$

Summing the first $16384(2m)$ angular orders directly agreed within 2.19e-10. Start with Trial 294's unscaled masked taps at twice the period and duration. Adjust taps $2m,2m+1$ to impose $\sum H_j=-I$ and $\sum jH_j=-C$. Add $10^{-5}(-1,2,-1)I$ at lags $0,m/4,m/2$ to adjust loss without changing either moment. These diagonal corrections are local and the two late taps follow every chord. Form $F_j=-\sum_{\ell>j}H_\ell$.

**Passivity between samples.** On $z=e^{-\mathrm i\omega}$ factor $I-H^*H=|1-z|^2G$. The symmetric taps give $G=G_0+\sum_{k>0}(G_k z^k+G_k^\mathsf T\bar z^k)$ with $G_k=\sum_{j\ge k}F_j-\sum_{j\ge0}F_j^\mathsf T F_{j+k}$, extending by zero. This removes the compulsory zero at DC. For an $M$-point grid let $r_k=k^2(\pi/M)^2/2$. On each interval subtract from the smaller endpoint minimum eigenvalue the sum for $p=1,\ldots,5$ of the larger endpoint Frobenius norm of the series with coefficients $r_k^pG_k$. Subtract a final $2\sum_k r_k^6\|G_k\|_F$. This iterates the linear interpolation error bound using the second derivative. Check at $M=2048m$ and $4096m$. The finer numerical bounds below exclude roundoff allowances. The factored and direct losses agreed within 2.31e-12.

| $m$ | Spectrum (s) | $F$ (KiB) | Lower bound for $G$ | Pulse displacement error | Outgoing error |
|---|---|---|---|---|---|
| 8 | 1.73 | 383.75 | 0.001225 | 0.008361 | 0.01155 |
| 16 | 7.94 | 1535.5 | 0.001122 | 0.002085 | 0.002892 |
| 32 | 36.03 | 6143 | 0.0006868 | 0.0005254 | 0.0007308 |

The maximum static operator error $\max_k(1.5/m)\|F_k(1)-C_k\|_2$ was below 6e-15. Forbidden cell taps stayed below 2.72e-15. At 32 the early nodal peak remained 0.08659.

**Long holds and release.** Generate independent unit vectors $A,B$ by normalizing two standard normal arrays of shape $(m,2)$ with NumPy's default generator seeded at 298. Hold each for $N=10^7$ samples, then $-A$ for $m$ samples and zero thereafter. With $L=192m-1$ taps, evaluate direct convolutions at $L,N,N+L,2N,2N+m+L,3N$ counting from one. Errors against $(1.5/m)C$ times the current level stayed below 1.74e-15. Both release samples were zero. These six samples test settled values. A separate full convolution with durations $L,L,m,L+1$ gave minimum cumulative supply above 0.231, agreement with integrated velocity within 4.11e-14 and released norm below 3.59e-17. The moment correction applies to the stationary uniform linear load.

#### 299. Can motion and variable cubic feedback coexist?

Combine Trial 295's load, Trial 296's laboratory tone and cubic law, and Trial 297's constant speed. On the transformed clock project $bPs+ao-D(i)$ with $o=Si$ and recover laboratory $y=b\bar P o-as$. Here $P$ acts on each temporal harmonic at each angle. Apply Trial 296's iteration with absolute tolerance 5e-14. Independently iterate the pointwise inverse on the laboratory clock, conjugating the internal scattering by the clock shifts. The 80-by-48 and 112-by-64 reference returns differed by at most 2.58e-13 across the three speeds.

| $V$ | Return fraction | Third harmonic / drive energy | Return error at $m=n=8$ | At 32 | Median solve at 32 (ms) | Mean tip power at 32 |
|---|---|---|---|---|---|---|
| 0.8 | 0.725015 | 0.000971 | 0.000243 | 1.94e-11 | 31.1 | 0.152626 |
| -0.8 | 0.876393 | 0.000372 | 0.000132 | 3.65e-12 | 38.9 | -0.148999 |
| 0 | 0.796898 | 0.000661 | 9.46e-7 | 1.49e-13 | 31.0 | 0 |

At $V=0.8$ increasing only the harmonic count from 8 to 24 left error 0.000243. Increasing only angular resolution to 24 gave 3.87e-6. At 32 the full residual on 112 angles and $16n$ times was below 2.67e-11 of drive RMS across speeds. The drive less return and nonlinear loss differed from zero by less than 5.52e-14 of drive energy. Separately, with $w=(i+o)/2$, $f=(i-o)/2$, Trial 297's mean inward flux agreed with signed tip power within 1e-12 even at coarse resolution. That equality checks the internal field independently of whether the load is resolved.

#### 300. How does a bias change the periodic response?

Use $s=\sin(\theta/2)[0.3+\cos(1.7t)]$. The cubic mixes the bias with the tone, so retain DC and every harmonic through $n=2m$. Represent DC by its mean and keep Trial 296's normalization elsewhere. Use $2m$ angular midpoints, $4n+1$ time samples and relaxation 0.4. Set $S(0)=-1$, $q_\nu(0)=i_\nu(0)/\nu$ and $q_\nu(\Omega)=(i_\nu+o_\nu)/(2\mathrm i\Omega)$ otherwise. Compare laboratory returns and transformed displacements with the inverse iteration at 112 angles and 128 positive harmonics. Reducing the reference to 80 and 96 changed them by less than 2.72e-13 and 3.96e-16 respectively.

For a purely static drive at $V=0.8$, solve $(1+a)i+\gamma i^3=bs$ independently by ten Newton steps from zero at 128 midpoints, then project and divide by $\nu$. At $(m,n)=(48,8)$ the relative displacement error was 5.38e-14 and AC leakage norm 2.96e-20. Mean inward flux and tip power both equaled 0.047184. With the tone restored, adding separate static and tone solutions at $(48,80)$ misses the change in mean displacement.

| $V$ | Returned DC / drive energy | Returned positive even harmonics / drive energy | Split mean displacement error | Joint displacement error at $(48,96)$ | Joint return error | Warm solve (ms) |
|---|---|---|---|---|---|---|
| 0.8 | 0.144969 | 0.0001134 | 0.1393 | 5.00e-14 | 1.25e-13 | 161 |
| -0.8 | 0.146163 | 0.0001481 | 0.0965 | 9.17e-14 | 1.03e-13 | 170 |
| 0 | 0.143679 | 0.0000690 | 0.1552 | 3.96e-14 | 1.33e-13 | 146 |

At $V=0.8$ joint displacement errors at $m=8,16,32$ were 6.81e-5, 1.04e-7 and 1.32e-12. At 48 the three full residuals on 112 angles and $8n+1$ times were below 8.19e-14 of drive RMS. Energy discrepancies were below 2.45e-14 of the incident mean square 0.295. The table gives one timed solve after warmup per speed. Sampling laboratory displacement at 257 phases using integer indices modulo 257 gave identical values after shifting by $10^{12}$ periods and recovered the mean within 1.73e-16 relative error. This checks periodic evaluation only. Trials 299 and 300 supply no causal march through a change of bias or speed.

#### 301. Does stationary cubic feedback preserve arrivals?

Use Trial 287's scaled $32m$ taps at $m=8,16,32,64,128$ with $h=1/m$, zero history and orthonormal DST-IV $U$. For $d=0.18+0.1\cos\theta$ at angular midpoints set $a=(1-d)/(1+d)$ and $b=2\sqrt d/(1+d)$. With $K_j=U^\mathsf T\operatorname{diag}(H_j)U$, solve the current block by seven Newton steps from zero.

$$
o_n=K_0i_n+\sum_{j>0}K_ji_{n-j},\qquad D(i)=i+0.5i^3=bs+ao,\qquad y=bo-as,\qquad q_n=\frac h2\sum_{k\le n}(i_k+o_k).
$$

Apply 12-point Gauss averages in each coordinate to $\sin(\theta/2)$ times either levels $1,-0.7,0$ changing at times 3 and 5 or the burst $e^{-((t-3)/0.9)^2}\cos(1.2t+0.43t^2)+0.6e^{-((t-5)/0.7)^2}$. Through time 12 compare with the 128 solution averaged over coarse angular cells and, for $y$ only, time cells. Sample $q$ at right endpoints. Errors are relative Euclidean norms. Times cover one filter preparation and one audited level march respectively.

| $m$ | Level $y$ | Level $q$ | Burst $y$ | Burst $q$ | Setup (s) | March (ms) |
|---|---|---|---|---|---|---|
| 8 | 0.00834 | 0.00776 | 0.0170 | 0.0156 | 0.071 | 9.0 |
| 32 | 0.000777 | 0.000436 | 0.00108 | 0.000984 | 2.18 | 47.7 |
| 64 | 0.000302 | 0.0000817 | 0.000216 | 0.000196 | 10.1 | 177 |

At 128 the levels returned 0.606959 of incident squared norm and lost 0.374520 through $D(i)^2-i^2$. The remaining 0.018521 measures net sampled supply. Across both drives and a unit impulse in the last angular cell, every prefix sum of $i^2-o^2$ was nonnegative and matched the external supply less loss within 2.78e-16 of total incident squared norm.

The march uses no future sample. Yet the closed impulse return before Trial 287's cell arrival had squared norm 3.35e-5 at 8 and 5.61e-5 at 128. At 32 a peak of 0.00189 occurred 14 cells away by the end of step 38, before the minimum 38.125 steps. Feedback can chain several cell couplings within one step. Holding level one to time 128 and releasing to 256 at 32 also left RMS displacement 8.54e-5. The mean velocity over times 96 to 128 had RMS 6.68e-7, consistent with solving the load against $\sum K_j$.

#### 302. Can a reversing slit give an exact work test?

In units $c=\rho=1$ prescribe the tip $X=\sqrt{1+t^2}-1$, $V=t/(1+X)$. For $B=x^2+y^2-t^2$, use the conformal map on the patch $D>0$ containing the observation disk.

$$
D=1+x+B/4,\quad (\tau,u,v)=(t,x+B/2,y)/D,\quad
r=\sqrt{u^2+v^2},\quad \theta=\arg(u+\mathrm i v).
$$

The tip maps to $r=0$. With $z=s/0.4$ and $P(s)=(1-z^2)_+^5(1+0.7z)$ the regular half-order solution and its laboratory traces are

$$
\phi=\frac{\sin(\theta/2)}{\sqrt{rD}}[P(\tau+r)-P(\tau-r)],\qquad
(p,\mathbf u)=(-\partial_t\phi,\nabla\phi).
$$

On the circle of radius 0.18 centered at the tip, halving a centered second-difference step from 1e-4 reduced the relative wave equation defect from 7.72e-8 to 2.00e-8. Compare the outgoing label $\tau-r=-0.4$ with travel from the tip at emission $t_e=-0.4/(1-0.4^2/4)$ by solving $t-t_e=|(x-X(t_e),y)|$. Over 65 angles from zero to $\pi$ arrivals ranged from -0.28121 to -0.16722 and agreed within 4.77e-13. The outgoing derivative vanished at 512 earlier samples per angle.

With $A=1+X/2$ integrate inward moving-boundary flux less signed tip power from $t=-1$ to 1.

$$
E(t)=\int_{-1}^t\left[\oint(Vn_x e-p\mathbf u\cdot n)\,dl-\pi V\left(P'(t/A)/A\right)^2\right]dt,\qquad
e=(p^2+|\mathbf u|^2)/2.
$$

Use cubic Hermite data for $P,P'$ on $n$ uniform subintervals of its support, time step $1/n$, Simpson integration and 48 Gauss angles on the doubled upper semicircle. Compare analytic differentiation of the interpolant against centered differences of the exact potential at step 2e-6. Compare storage at 33 equally spaced times against direct disk integration with 128 Gauss points per axis. Raising the order from 96 changed storage by at most 6.34e-11 on a peak of 22.397.

| $n$ | Relative trace error | Peak storage error / peak storage | Median of five trace and work runs (ms) |
|---|---|---|---|
| 32 | 0.000162 | 0.000399 | 0.53 |
| 128 | 2.84e-6 | 1.64e-6 | 2.19 |
| 1024 | 5.33e-9 | 2.96e-10 | 20.7 |

Signed work reached -1.43463 at reversal and ended at +0.792444. The field is prescribed. This checks the physical work formula for this trajectory independently of a feedback solver.

#### 303. Can a short pulse hide late growth?

Use Trial 285's sampled laboratory solve at order $16m$ per axis. Its retarded rate is the slope of piecewise linear $q$. At the load instead take $w_n=m(1.5q_n-2q_{n-1}+0.5q_{n-2})$ and $o=2w-i$. Substitute the current trace block into Trial 301's cubic law, starting Newton from the previous $i$ with maximum residual tolerance 1e-13.

For a manufactured drive let $P(t)=\sin^8(\pi(t-2)/4)$ on $[2,6]$ and zero elsewhere. Set $z=t-Vr\cos\theta$, $P_\pm=P(z\pm r)$ and $B_\pm=P(z\pm r-0.5)$. Primes differentiate pulse arguments. The reduced field is

$$
q=\sin(\theta/2)(P_+-P_-)+0.12\sin(3\theta/2)
[B'_++B'_--(B_+-B_-)/r].
$$

At $r=1$ form $w=q_z$, $f=(\partial_r q)_z-q/2$, $i=w+f$, $o=w-f$ and $s=(D(i)-ao)/b$. March from 0 to 12. For Trial 297's laboratory audit use the half-order sine interpolant for $(\partial_\theta q)_t$, subtract $V\sin\theta\,w$ and linearly delay $i+q/2$ by $1-V\cos\theta$ before averaging with weight $\sin(\theta/2)$ to get $g$. Compare integrated flux less tip work every half unit against 128-by-128 Gauss volume storage. Report maximum discrepancy divided by peak storage.

At $m=32,V=0.8$ setup took 1.74 s and the march 30.5 ms. Relative return error was 0.000995 and storage discrepancy 0.00104. Extending with zeros to 64 gave peak return 0.0443 over the final four units. A unit impulse at step zero and zero-based angular index $m/8$ gave returned squared norm 615.59 and final four-unit peak 0.4075. At rest the corresponding values were 118.45 and 0.3182. Multiplying every solved trace row in sine mode $\nu$ by $1-\sin^4(\nu\pi/(2m))$ reduced the moving impulse ratio to 0.880 but raised the stationary ratio to 126.02. Short pulse accuracy alone misses the growth.

#### 304. Can a cubic load march through reversal?

Use Trial 302's map with one scalar half-order mode at transformed radius $R=0.3$. On the transformed clock start empty at $T=-0.7$, take $6m$ steps of $h=R/m$ and sample the drive at midpoints. Read $y_n=x_{n-2m}$ before overwriting that ring slot. With old displacement $Q$ solve

$$
(1.45-h/(4R))w+0.02w^3=d-2y+Q/(2R),\qquad
x=w+y,\quad Q^+=Q+hw.
$$

Use six Newton steps from the linear solution. This imposes force $x+y-(Q+hw/2)/(2R)$ plus resistance $0.45w+0.02w^3$. First manufacture $d$ from $Q=P(\tau+R)-P(\tau-R)$, $x=P'(\tau+R)$ and $y=P'(\tau-R)$. Reconstruct $P$ by accumulating $hx$ at labels $\tau+R$ and fitting a backward cubic through four successive endpoints ending at the first endpoint at or above each query. Compare Trial 302's traces at 1101 times on $[-0.55,0.55]$ and 48 angles. Even allowing one coarsest step beyond the incoming label, the mapped port precedes sampled observations by at least 0.00328 laboratory units. The inverse clock at angle $\theta$ is $t=\tau/[1-R\cos\theta+(R^2-\tau^2)/4]$.

Then drive independently with $4\sin^4(\pi(\tau-T)/0.6)$ for the first 0.6 units and zero thereafter. Compare midpoint values with a continuous delay solution on three successive intervals of length $2R$. Integrate $Q'=w$ by DOP853 with maximum step 0.02, recovering $y$ from prior dense solutions and inverting the monotone cubic with $h=0$. Tightening relative tolerance from 2e-11 to 2e-13 with absolute tolerance one hundredth as large changed reference values by less than 9.49e-13 relatively at $m=512$.

| $m$ | Manufactured laboratory trace error | Independent drive $Q$ error | $w$ error | $y$ error | Median of seven independent marches (ms) |
|---|---|---|---|---|---|
| 8 | 0.01335 | 0.00248 | 0.00187 | 0.00134 | 0.098 |
| 64 | 0.000125 | 3.87e-5 | 2.90e-5 | 2.09e-5 | 0.787 |
| 512 | 1.92e-6 | 6.04e-7 | 4.54e-7 | 3.26e-7 | 6.56 |

For both drives at every doubling from 8 to 512 the first return was exactly at index $2m$ and stopping after $3m$ steps reproduced the prefix bitwise. Storage $h\sum(x^2-y^2)-(Q^+)^2/(4R)$ stayed nonnegative and agreed with $h\sum w(d-0.45w-0.02w^3)$ within 1.35e-14 of peak storage. This is a transformed scalar balance. Separately, Simpson integration of reconstructed laboratory tip power at 4097 times over the observation interval gave independent-drive work -0.421214 through reversal and -0.211855 overall at 512. A synchronous transformed port spans different laboratory times around the arc. The scalar test leaves spatially varying laboratory feedback open.

#### 305. Can the open filter hold a nonlinear static load?

Repair Trial 301's open scattering taps before closing the load. In each mode $\nu=k+1/2$ set $x=\nu/(2m)$ and $C=(\sin(\pi x)/\pi)^2[\zeta(3,x)+\zeta(3,1-x)]$. Impose $\sum H_j=-1$ and $\sum jH_j=-C$ by the minimum Euclidean norm correction over $2m\le j<3m$. At 128 this alone gave Trial 298's factored loss $G(0)=-1.09918$ in mode 122. Add $0.0023\sin^2(\pi x)(-1,2,-1)$ at lags $0,m/8,m/4$ to preserve both moments. Form $F_j=-\sum_{\ell>j}H_\ell$, recover $H=-1+(1-z)F$ and compute $q=U^\mathsf T(F*Ui)/(2m)$.

Apply Trial 298's scalar interval bound at $2048m$ and $4096m$ frequencies. At every doubling from 8 through 128 both numerical lower bounds exceeded 0.0001899, excluding roundoff allowances. Direct and factored loss differed by at most 1.04e-10. Maximum forbidden open stencil coefficient was below 7.43e-17. Neither check establishes closed spatial support. At 64 the reversal errors against 128 were 0.000303 in return and 0.0000867 in displacement.

Hold each of $1,-0.7,0$ for 256 time units with Trial 301's angular shape. At each plateau solve $(1+a)i+0.5i^3=bs$ and compare against $U^\mathsf T CUi/(2m)$. For the continuous static reference solve pointwise at 512 angular midpoints, divide each sine coefficient by $\nu$ and average over coarse cells. Halving reference resolution changed results by less than 2.85e-16 relatively for nonzero levels.

| $m$ | Relative static error at 1 | At -0.7 | Released RMS displacement |
|---|---|---|---|
| 8 | 0.00318 | 0.00321 | 2.56e-17 |
| 16 | 0.000810 | 0.000817 | 1.07e-16 |
| 32 | 0.000204 | 0.000206 | 1.76e-16 |

Nonzero plateaus matched the discrete prediction within 1.01e-15 relatively. RMS change over each final 32 units was below 8.53e-16. Finite convolution agreed with accumulated velocity within 2.55e-14 pointwise. These runs tested the stationary load and recorded no separate timing.

#### 306. Does consistent rate interpolation restore passivity?

Repeat Trial 303 with the same BDF2 velocity at the load and under the retarded integral. For delay $(k+b)h$ interpolate both $w$ and $i$ between nodes $n-k$ and $n-k-1$ with weights $1-b,b$. The resulting coefficients on four successive displacements, newest first, are $m(1.5(1-b),-2+3.5b,0.5-2.5b,0.5b)$. At $m=32$ the single-run measurements were

| $V$ | Setup (s) | March to 12 (ms) | Relative return error | Relative displacement error | Storage discrepancy | Impulse squared return to 256 |
|---|---|---|---|---|---|---|
| 0 | 2.63 | 30.6 | 0.000324 | 0.00118 | 0.00148 | 0.7881 |
| 0.8 | 2.61 | 35.0 | 0.00102 | 0.00376 | 0.00151 | 0.7533 |
| -0.8 | 2.63 | 35.2 | 0.00123 | 0.00515 | 0.00294 | 0.7342 |

Peak returns over the final four units through 256 fell below 5.52e-11 for the impulse and 1.38e-12 for the manufactured drive. Holding $s=((1+a)i+0.5i^3)/b$ with $i=\sin(\theta/2)$ through 128 gave relative displacement error 0.000200 against $2i$. After release the stationary final four-unit return still reached 1.59e-5. The stationary impulse also gave 0.001318 before the center chord arrival even after allowing $1+\pi$ steps of slack. This time-causal march still leaks across space.

**Energy counterexample.** Linearize at zero. Write the solved trace as $q=A(z)q+B(z)i$ with unit delay $z$, let $d=m(1.5-2z+0.5z^2)$ and use diagonal $L=b/(1+a)$. Eliminate $i$ to get

$$
M=I-A-B\operatorname{diag}(2ad/(1+a)),\qquad Y=2dLM^{-1}BL-I.
$$

On $z=\exp(-2\pi\mathrm i j/8192)$ for $0\le j\le4096$, the unwrapped change in $\arg\det M$ divided by $\pi$ went from $(-10,-10,0)$ in Trial 303 to approximately zero at all three speeds in table order. This sampled diagnostic cannot prove stability. Peak singular values of $Y$ were 3.361, 3.456 and 1.992 at bins 1976, 1930 and 2983.

For the corresponding unit right singular vector $v$ drive the full cubic march with $s_n=\epsilon\Re(v\exp(2\pi\mathrm i jn/8192))$ for $64m$ steps followed by as many zeros. At rest $\sum y^2/\sum s^2$ was **8.797** at $\epsilon=0.01$ and 1.698 at one. The stationary result alone disproves sampled port passivity despite decay of the tested impulse. At $V=0.8,-0.8$ the small-drive ratios were 10.787 and 3.843. Those ratios omit moving-boundary and tip work. The physical flux comparison above covers the smooth manufactured field and supplies no exact laboratory energy balance for these tones.

#### 307. Can a slit reverse with varying proper acceleration?

Trial 302's conformal construction has a restriction. If the inverse map pulls the flat laboratory metric back to $\Omega^2\eta$ in three spacetime dimensions, the mixed Ricci component gives $\partial_\tau\partial_u(\Omega^{-1})=0$. The signed proper acceleration of the fixed spatial origin along its $u$ axis is $-\partial_u(\Omega^{-1})$ there, hence constant.

For a smooth rectilinear tip $X$ with subsonic speed, use each cone's own rest frame. For $\sigma=+1$ (retarded) and $-1$ (advanced), solve for the laboratory tip time $q_\sigma$ and evaluate

$$
H=t-q_\sigma=\sigma\sqrt{U^2+y^2},\quad U=x-X(q_\sigma),\quad
V=X'(q_\sigma),\quad\gamma=(1-V^2)^{-1/2},
$$
$$
R_\sigma=\sigma\gamma(H-VU),\quad
\theta_\sigma=\arg(\gamma(U-VH)+\mathrm i y),\quad
A_\sigma=R_\sigma^{-1/2}\sin(\theta_\sigma/2).
$$

The root derivative $1-\sigma VU/\sqrt{U^2+y^2}$ is positive away from the tip. Use $\phi=A_-P(q_-)-A_+P(q_+)$ with Trial 302's pulse. The advanced term supplies an incoming benchmark requiring future data. It cannot generate causal feedback. On Trial 302's hyperbola the amplitudes and labels $q_\sigma/(1+X(q_\sigma)/2)$ matched its common amplitude and $\tau-\sigma r$ within 3.11e-15 and 6.67e-16 respectively.

Test $X=0.225t^2+t^3/15$ on the moving circle of radius 0.18 for $-0.65\le t\le0.65$. Six Newton iterations from the current-distance estimate left root residuals below 1.67e-16 on the sampled circle. On 257 times and 48 upper semicircle Gauss nodes, halving the centered difference step from 1e-4 reduced $\|\Box\phi\|_2/\|\phi_{tt}\|_2$ from 7.14e-8 to 1.84e-8. Replacing both amplitudes by their mean left 0.00752.

Integrate inward moving-circle flux less tip power $\pi X'(t)P'(t)^2/(1-X'(t)^2)$ by Simpson's rule. With 1024 time panels and 96 Gauss nodes each in radius and angle, signed tip work was -0.607702 through reversal and 0.482902 overall. Maximum discrepancy against 33 disk storage samples fell from 1.41e-8 of peak storage at half resolution to 8.80e-10. The mean-amplitude discrepancy stayed at 0.00127. This checks one varying acceleration history.

#### 308. Can a force drive the transformed mode?

Attach mass $M=0.23$ and spring $K=4.7$ to Trial 304's scalar port. Start at rest on transformed time $s\in[0,3D]$, $D=0.6$. Let $w$ and $Q_m$ denote midpoint speed and displacement. Advance $Q$ by $hw$ and solve for the velocity change with six Newton steps from the linear solution.

$$
y(s)=x(s-D),\quad x=w+y,\qquad
M\Delta v/h+(K-1/D)Q_m+1.45w+0.02w^3+2y=f.
$$

Set $B=e^{-3s}\sin(5s+6s^2)$ and let $L$ take levels $0,1,-0.6,0$ at successive intervals cut by $0.071,0.253,0.487$. Repeat these cuts in each delay alongside $2m$ uniform cells. Drive with $f=3L+B$ at midpoints. Independently prescribe $v=0.8L+B$ using one-sided endpoints and recover the required force. Charge jumps separately as impulses $M[v]$ and work $M[v^2]/2$. The three impulses were $0.184,-0.2944,0.1104$.

Compare forced motion with piecewise DOP853 using dense delayed velocities and prescribed reactions with analytic acceleration and 16-point Gauss displacement integration. Relative time-weighted RMS errors were

| $m$ | Forced displacement | Forced endpoint speed | Return $y$ | Prescribed regular force |
|---|---|---|---|---|
| 8 | 0.00579 | 0.0102 | 0.0200 | 0.00509 |
| 512 | 1.50e-6 | 2.57e-6 | 5.28e-6 | 1.33e-6 |

At 512, replaying reference endpoint speeds recovered the drive within 4.86e-6 relatively. Omitting event cuts raised forced displacement error to 0.00188. Across doublings, Trial 304's wave storage plus mechanical energy matched supplied work less resistance within 1.43e-13 of peak combined energy. The force changes the scalar state on the transformed clock. The laboratory slit trajectory remains prescribed.

#### 309. What changes with a prescribed cavity length?

In a one-dimensional laboratory cavity with unit wave speed, set $L(t)=0.60+0.12\sin(3t+0.4)+0.04\sin(5t)$ and $V=L'$. Start empty. Read amplitude $g$ at label $t-L$, solve the scalar load and write $G$ at $t+L$.

$$
b=(1-V)g,\quad 1.45w+0.02w^3=d-2b,\quad
a=w+b,\quad G=a/(1+V).
$$

Use $d=2+\sin(12t^2)$ on $[0.317,1.159)$ and zero elsewhere. Interpolate length linearly at spacing $1/m$, split at jumps and their returns, and hold the left drive. Solve on each overlap with queued intervals before averaging $G$ over the outgoing label width. Charge port power $w(d-0.45w-0.02w^3)$ and prescribed motion power $-V(aG+bg)$ separately. Averaging loses the outgoing width times the variance of $G$.

Through time 8, compare midpoints with recursive bisection of $s+L(s)=t-L(t)$ on the smooth trajectory. From $m=32$ to 512 relative time-weighted RMS errors fell from 0.0819 to 0.00525 in $w$ and 0.0861 to 0.00551 in $b$. First return was 1.60890996 against 1.60891094. At 512 port and motion work were -0.346969 and 0.347371. After accounting for averaging loss of 1.03e-6 of peak storage, the relative balance defect was 2.07e-15 or less. The load changes the emitted wave while the prescribed motion supplies work independently.

#### 310. Can wave pressure move the endpoint?

Give the laboratory endpoint unit mass, initial length one and zero speed. Use a reflecting scalar wave with incoming energy density $g^2$. For midpoint speed $w$, step $h$, old speed $v$ and external force $f$, solve

$$
a=t-L,\quad z=a+h(1-w),\quad
E=\int_a^z g(s)^2\,ds,\quad
2(w-v)=hf+\frac{2E}{1+w}.
$$

Bracket $w$ in $[-0.95,0.95]$. Set $L^+=L+hw$, $v^+=2w-v$. Reflect each consumed interval onto the outgoing label starting at $t+L$ with amplitude factor $D=(1-w)/(1+w)$ and width factor $1/D$. The wave loses $(1-D)E$, exactly the pressure impulse times $w$. In this scalar model radiation pressure is quadratic. It changes the next travel distance and differs from signed linear acoustic traction.

Seed $g=0.48\sin^3(2\pi(s+0.81)/0.4)$ on $(-0.81,-0.41)$ and zero elsewhere, using $m$ midpoint cells on the packet. Split steps of size $1/m$ at $0.107,0.493,1.193,1.857,2.337,3.281,4.081$. Apply successive forces $0,0.48,-0.63,0.32,-0.04,-0.30,0.51,-0.36$ through time 5. Compare with DOP853 integrating $\dot v=f+2(1-v)g(t-L)^2/(1+v)$ with cubic interpolation of past reflection times and speeds. Halving its step cap to 0.001 changed sampled states by at most 1.51e-11.

| $m$ | Maximum length error | Maximum speed error | Maximum front time error | Retained segments |
|---|---|---|---|---|
| 32 | 0.000125 | 0.000148 | 0.000251 | 457 |
| 512 | 3.23e-7 | 6.42e-7 | 8.53e-7 | 6995 |
| 2048 | 2.36e-8 | 4.42e-8 | 6.76e-8 | 27920 |

Reference front times were 0.19172270, 2.17786053 and 3.98709111. At 2048 pressure supplied impulse 0.13442030. Replaying $w$ as a constraint reproduced the motion bitwise and recovered $f$ within 1.76e-12 absolutely. At checks every 1/16 time unit, wave plus kinetic energy less initial energy and external work stayed within 8.52e-13 of initial energy. This version keeps spent segments.

#### 311. Can sampling miss a force with zero impulse?

On Trial 308's transformed clock retain only the first outgoing interval through $T=0.0375$ and drop the cubic term. From rest solve $M\ddot Q+C\dot Q+kQ=f$ with $C=1.45$, $k=K-1/D$. Apply one cycle $f=1000\sin(2\pi(s-A)/H)$ on $(A,A+H)$ with $A=0.01072$, $H=0.00072$, zero elsewhere.

Uniform grids with 2 through 32 panels by doubling sampled only zeros. Unsplit adaptive quadrature returned zero for both $f$ and $f^2$. Even the exact whole-interval impulse is zero. The sinusoidal particular solution plus free transient gave final $(Q,v)=(0.00030221,-0.00202017)$ and quadrature over the pulse gave work 0.000388331.

Supply analytic interval moments $I=\int f$, $J=\int f^2$ on demand. Bisect the cell with largest $J-I^2/h$ until their sum is at most $\epsilon^2\int_0^T f^2$. Advance exactly under each mean $I/h$ by the linear oscillator exponential and sum $(I/h)\Delta Q$. At $\epsilon=1/512$, 861 cells gave relative error 1.92e-7 in the state norm $\sqrt{kQ^2+Mv^2}$ and 2.83e-6 in work. At 0.01 with only 32 cells the test reported unresolved input. Without interval information the test supplied no certificate. The estimate depends on the supplied moments and controls the force projection.

Prescribing $v=f/1000$ instead gives zero final displacement and work $CH/2=0.000522$. Prescribing $+1,-1$ over the two half cycles and zero outside gives work $CH=0.001044$ and impulses $0.23,-0.46,0.23$. A velocity command requires reaction accounting even when the endpoint returns to rest.

#### 312. What does a conservative pressure queue lose?

Repeat Trial 310 keeping a FIFO of energy densities. Discard consumed intervals and write a single density $DE/[h(1+w)]$ over each new outgoing interval. This conserves reflected energy and suffices to evaluate the quadratic pressure law. It discards wave sign and spreads energy within each interval.

| $m$ | Peak queue length | Maximum speed error | Integrated absolute pressure difference from Trial 310 | Impulse before third front |
|---|---|---|---|---|
| 32 | 69 | 0.00108 | 0.0102 | 4.19e-7 |
| 128 | 265 | 7.95e-5 | 0.00108 | 6.86e-12 |
| 512 | 1049 | 5.52e-6 | 0.000159 | 9.99e-16 |
| 2048 | 4186 | 3.83e-7 | 3.61e-5 | 2.50e-22 |

Count early impulse only for cells ending after 3.4 and strictly before the third reference front. At 32 a positive cell ended at 3.96875. At 2048 maximum cumulative external work error was 1.52e-8 and the sampled balance defect was 2.03e-13 or less relative to initial energy. The prefix through 2.5 replayed bitwise at each resolution.

At $m=64$ through time 4096 with left-end force $-4(L-1)-v$, the queue peaked at 131 entries for lengths 0.99453 to 1.01980. With fixed $L=1+1/(4m)$ the peak was 129. In that stationary control the density range fell from 0.17557 at time 16 to 0.02972 at 4096 despite relative energy drift below 4.82e-16 at integer checks. Storage depends on transit time and step density. These tests establish neither a universal memory cap nor accurate long-term waveform transport.

#### 313. Can cells follow the packet?

Repeat Trial 310 with $N=m$ equal material cells covering only the initial packet. Interpolate signed endpoint samples linearly and scale the entire seed to energy $E_0=0.0288$. A piece of width $d$ with endpoint values $u,v$ carries $d(u^2+uv+v^2)/3$. Accumulate $D$ times this energy over each reflected piece and include the partial sum in storage. When the cell finishes reflecting, reuse its endpoint pair on the mapped interval with a common positive gain chosen to match the accumulated energy. This preserves the cell count provided each partial cell finishes before its return. The gain requires a nonzero template.

Through time 5 the maximum speed error against Trial 310's DOP853 reference fell from 1.27e-4 at $m=32$ to 3.74e-8 at 2048. The sum of absolute step impulse errors against $\Delta v_{\rm ref}-hf$ fell from 0.00125 to 2.35e-6. Against Trial 310's midpoint packet the integrated absolute pressure difference fell from 0.00183 to 1.60e-5. At 32, 128, 512 and 2048 Trial 312's early impulse was zero. The prefix through 2.5 replayed bitwise. Reversing the seed sign reversed the stored amplitudes and left the motion and pressure bitwise unchanged.

Trace eight equally spaced subcell midpoints per initial cell through the computed motion, multiplying their initial interpolated amplitudes by each encountered $D$. Compare the stored fit at those mapped positions by relative RMS with equal probe weights. This isolates shape error along the recorded path and excludes initial interpolation error. In Trial 312's long runs at step $1/64$, the fixed case gave 1.50e-11 at time 4096 for $N=64$. With the spring and damper the error reached 0.158 for 64 cells and 0.0401 for 256 despite relative balance defects below 4.44e-14 at integer checks. A single gain misses changes in speed within a cell.

#### 314. Can periodic flux carry the sign?

Use $s=t+rL(t)$ on $-1\le r<1$. The reflection law makes $q=(1+rv)g(s)$ periodic. With $Q=q(-1)$ from Fourier interpolation and angle brackets denoting grid means, evolve

$$
P=\frac{2Q^2}{1-v^2},\qquad \dot v=f+P,\qquad
q_t=\frac{1+rv}{L}q_r+\left(\frac{r\dot v}{1+rv}-\frac vL+\lambda\right)q,
\qquad
\lambda=\frac{v(2\langle g^2\rangle-P)-4\langle gq_r\rangle}{4L\langle g^2\rangle}.
$$

The correction enforces the instantaneous work law for $2L\langle g^2\rangle$ at nonzero wave energy. Sample Trial 310's analytic seed on $N$ uniform midpoints. Use Fourier differentiation and classical RK4 on its split time grid with $m=2048$. Compare $Q/(1-v)$ at step ends with DOP853 through time 5. Halving the reference step cap to 0.001 changed sampled incoming amplitudes by at most 1.11e-8.

| $N$ | Relative time-weighted RMS error | Peak absolute trace before first front | Early impulse by Trial 312 |
|---|---|---|---|
| 33 | 0.170 | 0.0518 | 1.42e-4 |
| 129 | 0.00376 | 1.53e-4 | 3.50e-10 |
| 513 | 0.000875 | 3.55e-6 | 1.45e-13 |

At 513 the maximum relative balance defect fell from 0.000200 with $\lambda=0$ to 4.63e-10 with correction. The uncorrected trace error was slightly smaller at 0.000863. Global interpolation still leaked ahead of the packet.

For fixed $L=257/256$ start on the uniform left endpoints and multiply mode $k$ by $\exp(i\pi k/(64L))$ each step through time 4096. At 257 points the field sampled half a grid spacing away differed from a single Fourier shift by 9.79e-12 in relative RMS and from the translated analytic packet by 3.06e-5. Repeated phase updates contributed little to the representation error.

#### 315. What does a cubic queue discard?

Initialize $m$ packet cells with cubic Legendre fits at four Gauss points each and two zero intervals filling the rest of the cavity. On each Trial 310 step discard spent intervals and write one cubic over the outgoing interval. Project the reflected amplitude $Dg$ by integrating separately over every consumed piece with four Gauss points. For the resulting cubic $p$ and outgoing right edge $b=t+h+L^+$, charge the lost energy

$$
\ell=\int_a^z [Dg(s)-p(b-(z-s)/D)]^2\,ds/D.
$$

Compare incoming midpoint amplitudes by relative time-weighted RMS and step pressures by integrated absolute difference. Alongside DOP853 use a second reference solving the same discrete midpoint dynamics independently, retaining every affine reflection piece and integrating the analytic seed squared by its primitive. Differences from this second run include the initial fit and changes in the computed path.

| $m$ through time 5 | Peak queue | Signed error vs DOP853 | Signed error vs unmerged | Cumulative loss / initial energy | Early impulse by Trial 312 |
|---|---|---|---|---|---|
| 32 | 69 | 0.00825 | 0.00212 | 3.84e-5 | 2.97e-11 |
| 128 | 265 | 0.00202 | 0.00100 | 2.45e-6 | 8.33e-15 |
| 512 | 1049 | 0.000512 | 0.000216 | 1.58e-7 | 4.37e-22 |
| 2048 | 4186 | 0.000126 | 5.60e-5 | 9.95e-9 | 1.89e-24 |

At 2048 pressure differences were 3.59e-6 against DOP853 step averages and 6.62e-7 against the unmerged run. Including loss, the relative balance defect at integer checks stayed below 7.87e-13. All prefixes through 2.5 replayed bitwise. Projection can spread a front within one output interval.

With Trial 312's fixed control at $m=64$ through time 4096 the peak was 129, loss fraction 8.24e-7 and signed error over the last eight time units 0.000157 against analytic translation. With its spring and damper through time 256 the corresponding peak was 131, loss fraction 0.00190 and late error 0.0396 against the unmerged march. Doubling $m$ gave 261, 0.000271 and 0.0181. Queue size depends on how many steps fit in the active travel interval.

#### 316. Can a return still cancel after 2048 reflections?

Isolate repeated projection with 1024 prescribed pairs of stretches $R=1.25,1/1.25$. On $[-257/256,257/256]$ alternate grids spaced $1/m$ from the left edge and shifted by half a cell, clipping both to the domain. Project the analytic packet $g$ onto the first grid. For $k$ orthonormal Legendre modes per cell integrate basis overlaps on the common subdivision with $k$ Gauss points. Apply overlap matrix $A$ forward and its transpose backward. Each transfer takes coefficients $c$ to $Ac/\sqrt R$, charges loss $(\|c\|^2-\|Ac\|^2)/R$ and delivers work $(1-1/R)\|c\|^2$. The exact pair restores the input. This prescribed test omits endpoint feedback.

Add source $j=g,-g,-g(s-0.05)$ to the returned field $u$ by projecting $j$ on the first grid. Account separately for drive work $\int j(2u+j)$ and the squared projection residual of $j$. Exact post-drive energies in units of $E_0$ are 4, 0 and 0.86750042. Use 128 Gauss points per interval split at grid and packet edges.

| $m$ | $k$ | Incoming relative $L^2$ error vs $g$ | Work of $-g$ / $E_0$ | Remaining energy after $-g$ / $E_0$ |
|---|---|---|---|---|
| 64 | 1 | 0.979 | 0.949 | 0.950 |
| 64 | 2 | 0.234 | -0.799 | 0.0548 |
| 64 | 4 | 0.000124 | -0.99999916 | 1.49e-8 |
| 256 | 4 | 9.20e-7 | -1.00000000 | 8.33e-13 |

At $m=64$ the constant fit reversed the sign of cancellation work despite a transport balance defect below $5\times10^{-15}E_0$ relative to the projected start. For cubics the shifted source left $0.86749911E_0$. A probe moving at $v=1/9$ with force $2(1-v)u_{\rm post}^2/(1+v)$ and $dt=ds/(1-v)$ measured integrated absolute force error 4.18e-6 against the analytic shifted sum. Doubling quadrature order preserved these rounded results. Setting both stretches to one also gave the same cubic cancellation residual to three significant figures.

#### 317. Do partial moments improve the cell shape?

Repeat Trial 313's long runs. For a partially reflected cell retain the accumulated outgoing width $H$, signed area $A$, first moment $B$ about the new left edge and reflected energy. For each incoming linear piece of width $d$ with values $p,q$, let $h=d/D$ and $I=d(p+q)/2$. Add $HI+hd(p+2q)/6$ to $B$ before increasing $A$ by $I$ and $H$ by $h$. On completion form endpoints $\mu\mp\delta$ with

$$
\mu=A/H,\qquad \delta=\operatorname{clip}\left(6(B/H-A/2)/H,-|\mu|,|\mu|\right).
$$

Apply Trial 313's energy normalization to this fit. Clipping assumes one sign per cell. The packet's internal zero lies on a cell edge for both counts. A mixed-sign cell with zero mean and positive energy would leave no template to normalize. Clipping and rescaling can change the fitted moments.

Let the new fit drive the motion and replay Trial 313's original rule on that same path. Use 64 subcell probes per initial cell with Trial 313's weighting. Both methods produced identical cell edges, which also matched traced endpoints at times 16, 256 and 4096.

| Cells | Time | Original relative RMS error | Moment fit relative RMS error |
|---|---|---|---|
| 64 | 16 | 0.00999 | 0.00394 |
| 64 | 256 | 0.0796 | 0.0141 |
| 64 | 4096 | 0.160 | 0.0250 |
| 256 | 16 | 0.00383 | 0.00225 |
| 256 | 256 | 0.0212 | 0.00614 |
| 256 | 4096 | 0.0402 | 0.00541 |

No opposite signs appeared at these probes. The maximum relative balance defect at integer checks stayed below 7.32e-14. Both fixed controls with 64 cells gave 1.50e-11 at time 4096. The comparison measures transport of the represented seed on a shared discrete path. It leaves the error in the coupled trajectory open.

#### 318. Can a fixed number of cubics follow the packet?

Repeat Trial 310 through time 4096 with $h=1/m$, $m=64$ and force $f=-4(L-1)-v$ held from each step start. Fit the seed on $N$ equal material cells by Trial 315's four-point Gauss rule. Omit empty space. Move complete cells by the reflection map. When the step cuts a cell, keep the unconsumed part and send the reflected part separately. Snap the new left edge to the previous right edge for discrepancies below 1e-10.

To free one slot before a cut, exclude the cell being cut and consider touching neighbours from the same initial half of the packet. For each pair with combined interval $I$ and current field $u$, project onto cubics on $I$ using four Gauss points per piece. Choose the first pair minimizing

$$
J=\int_I (u-q)^2\,ds,\qquad
q=\frac{\|u\|_{L^2(I)}}{\|\Pi_3u\|_{L^2(I)}}\Pi_3u.
$$

This requires an eligible pair and a nonzero projection. Separating the two lobes protects their common edge. The accumulated score measures local changes of shape. Rescaling preserves pair energy, so this score is neither dissipated energy nor a bound on trajectory error.

Compare against Trial 319's unmerged run at the same step. Each run advances its own endpoint. Report maximum speed difference and relative RMS differences in incoming midpoint amplitude $g$, step pressure $p=2E/[h(1+w)]$ and power $pw$. Use the entire run except for the late column, which covers the last eight time units.

| $N$ | $\sum J/E_0$ | Max speed difference | $g$ | Late $g$ | $p$ | $pw$ |
|---|---|---|---|---|---|---|
| 32 | 5.62e-5 | 4.23e-5 | 0.0147 | 0.0323 | 0.00414 | 0.000794 |
| 64 | 2.46e-5 | 5.21e-5 | 0.0121 | 0.0153 | 0.00520 | 0.000990 |
| 128 | 1.01e-5 | 3.00e-6 | 0.00498 | 0.00739 | 0.000757 | 0.000160 |
| 256 | 3.86e-6 | 1.17e-6 | 0.00293 | 0.00410 | 0.000308 | 0.0000500 |

Pressure and speed differences increased from 32 to 64 despite the smaller score. The maximum integer-time defect in wave plus kinetic energy less $E_0+\sum hfw$ stayed below $1.55\times10^{-13}E_0$. With 64 cells the prefix through 256 replayed bitwise, including after reversing the seed and undoing the sign on $g$. At fixed $L=257/256$ the relative RMS difference from analytic translation was 5.78e-7 through 256.

#### 319. What changes without merging?

Keep every affine piece of Trial 315's discrete reference, including silent intervals. On a piece starting at $s_0$ use seed label $u=u_0+d(s-s_0)$ and amplitude $d\,g_0(u)$, where $d$ accumulates reflection factors. For $F'=g_0^2$, the energy through $s$ on this piece is $d[F(u)-F(u_0)]$. Sum whole piece energies and the cut contribution. At $m=64$ through time 64, length, speed, signed amplitude and cumulative held-force work each agreed with Trial 315's implementation within 2.02e-13 in absolute value. At $m=256$ the queue reached 1048577 pieces by time 4096.

Now compare independent runs at $m$ and $2m$. Sample the fine incoming wave at the coarse midpoint using the second fine step's left edge. Compare endpoint states at common times and average the two fine pressures before forming $h\sum|p_m-\bar p_{2m}|$. The first three columns of differences give relative RMS for $g$ from time zero.

| $m$ | Through 16 | Through 256 | Through 4096 | Last eight | Max speed difference through 4096 | Integrated pressure difference through 4096 |
|---|---|---|---|---|---|---|
| 64 | 0.0101 | 0.181 | 0.437 | 0.767 | 0.00310 | 8.09 |
| 128 | 0.00538 | 0.113 | 0.353 | 0.656 | 0.00204 | 5.38 |

The late waveform remains sensitive to time resolution even with every split retained. Trial 318 measures how well the compressed run follows a particular discrete solution.

#### 320. How do the earlier fits compare?

Use Trial 318's independent trajectories and metrics at $m=64$. Let Trial 317's linear moment fit drive its own motion. Also start Trial 315's outgoing cubic projection with 64 packet cells.

| Fit | Peak cells | Max speed difference | $g$ | Late $g$ | $p$ | $pw$ |
|---|---|---|---|---|---|---|
| Linear | 32 | 0.00256 | 0.434 | 0.794 | 0.380 | 0.0666 |
| Linear | 64 | 0.00106 | 0.190 | 0.352 | 0.122 | 0.0184 |
| Linear | 128 | 0.000341 | 0.0612 | 0.0635 | 0.0320 | 0.00481 |
| Linear | 256 | 0.0000824 | 0.0165 | 0.0149 | 0.00782 | 0.00119 |
| One cubic per step | 131 | 0.00471 | 0.766 | 1.16 | 0.674 | 0.134 |

The outgoing projection discarded $0.0211E_0$. The linear fits balanced to within $7.32\times10^{-14}E_0$ at integer checks. Trial 317 sampled material probes on a shared path. Here changes in travel time also affect the sampled sign and pressure. Equal cell counts give different storage and computational costs across fits.

#### 321. Does midpoint damping resolve the late wave?

In Trial 319's unmerged solve evaluate the continuous spring and damper at the midpoint with $f=-4(L+hw/2-1)-w$. Multiplying the step impulse by $w$ gives the balance

$$
E_{\rm wave}+\tfrac12 v^2+2(L-1)^2+\sum hw^2=E_0.
$$

Through 4096 the maximum relative defect at integer checks stayed below 7.29e-14 for $m=64,128,256,512$. Applying this same diagnostic to the held force gave 0.0266, 0.0131 and 0.00648 for the first three rates. The held force has its own work balance in Trial 318.

Sample both runs at 16384 subinterval midpoints per time unit over the last nine units. Compare $g_m(t)$ on $[4087.5,4095.5)$ with $g_{2m}(t+\tau)$. Report relative RMS first at zero shift, then at the grid shift in $[-0.5,0.5]$ minimizing squared difference, using the corresponding fine signal for normalization. The pressure column uses Trial 319's unshifted full run.

| Force | $m$ | Raw $g$ | Best $\tau$ | Aligned $g$ | Integrated pressure difference |
|---|---|---|---|---|---|
| Held | 64 | 0.788 | 0.02856 | 0.175 | 8.09 |
| Held | 128 | 0.656 | 0.01160 | 0.152 | 5.38 |
| Midpoint | 64 | 0.788 | 0.02948 | 0.167 | 7.76 |
| Midpoint | 128 | 0.654 | 0.01160 | 0.143 | 4.95 |
| Midpoint | 256 | 0.537 | 0.00360 | 0.122 | 2.85 |

Alignment uses future samples offline. It shows how much of the discrepancy a constant timing shift can explain. Even the finest pair differs appreciably after alignment. Midpoint work balance alone gives little evidence of late waveform accuracy.

#### 322. What happens when only the time step shrinks?

Keep Trial 318's 128 material cubics and held force. Compare each run against Trial 319 at the same rate through 4096.

| $m$ | Merges | Max speed difference | $g$ | Late $g$ | $p$ | $pw$ |
|---|---|---|---|---|---|---|
| 64 | 244003 | 3.00e-6 | 0.00498 | 0.00739 | 0.000757 | 0.000160 |
| 128 | 488421 | 4.30e-6 | 0.00435 | 0.00826 | 0.000874 | 0.000224 |
| 256 | 977096 | 1.08e-5 | 0.00602 | 0.0123 | 0.00271 | 0.000490 |

At the two higher rates the queue held 128 cells after every step. Summing Python object sizes once per identity for the retained queue, cells, coefficients and associated values gave 78744 to 82076 bytes at times 0, 16, 256, 1024 and 4096. These samples exclude transient workspace and process overhead. The separate diagnostic history of eight double precision values per step took 32 and 64 MiB respectively.

Between successive compressed runs Trial 319's late relative RMS differences were 0.768 and 0.652, close to the unmerged results. The fixed queue tracks each discrete run much more closely than successive rates track each other. Refining time alone increased late compression error here, even as $\sum J/E_0$ fell to 5.20e-6.

#### 323. Does refining energetic steps recover phase?

Start each unit of Trial 321 with $m$ equal steps and a budget of current wave energy divided by $b$. Predict incident energy over $[t-L,t-L+h(1-v)]$ using the starting speed. If it exceeds the budget and $h>1/8192$, bisect recursively, advancing the first half before testing the second. Keep all reflected pieces. Compare with uniform steps of size $4096/N$ at the same accepted count $N$. Assign late samples by rounding step boundaries to the nearest sampling edge. Use Trial 321's late relative RMS and grid alignment against Trial 324.

| $m,b$ | $N$ | Adaptive raw / aligned | Uniform raw / aligned |
|---|---|---|---|
| 32, 48 | 216996 | 0.639 / 0.127 | 0.938 / 0.447 |
| 64, 96 | 414319 | 0.540 / 0.0541 | 0.762 / 0.398 |
| 128, 192 | 803513 | 0.462 / 0.103 | 0.635 / 0.338 |

The finest adaptive run peaked at 803514 queue entries. Its maximum relative balance defect at integer times was below 3.26e-14. Its best grid shift was -0.0007324. Searching one sample either side in sixteenths against the separate 128-panel GL10 reconstruction gave -0.0007095 and relative RMS 0.0367. Even the alignment diagnostic depends on timing resolution. Refinement improved the raw waveform at equal step count, but the predictor costs extra work and retained history still grows.

#### 324. Can material coordinates resolve the late wave?

Rotate the initial interval to start at the packet front at $t=0.19$, $L=1$, $v=0$. Let $u\in[0,2]$ measure initial distance from that front, $G=0.48\sin^3(5\pi u)$ for $u<0.4$ and zero thereafter. Carry the incident label derivative $J=d(t-L)/du$, initially one. The signed return is $g=G/J$. With primes denoting material derivatives, advance

$$
t'=\frac{J}{1-v},\qquad L'=vt',\qquad
v'=ft'+\frac{2G^2}{J(1+v)},\qquad
J_{\rm next}=J\frac{1+v}{1-v}.
$$

Here $f=-4(L-1)-v$. The last expression follows by differentiating $t+L$. Each circuit should have $\int J\,du=2L$ at its start and wave energy $\int G^2/J\,du$. Use Trial 321's balance with loss $\int v^2\,dt$.

```mermaid
flowchart LR
    I[Incident material panels] --> C[Integrate motion and arrival time]
    S[Starting length and speed] --> C
    C -->|Reflected label derivative| R[Next circuit]
    R --> I
    C -->|End length and speed| S
    C -->|Invert arrival time| G[Signed samples]
```

Use $k$ Gauss–Legendre nodes per panel (GL of order $k$), $n$ equal packet panels and $k-2$ equal silent panels. Iterate over the whole circuit 36 times from zero displacement and speed. Integrate interpolated slopes up to each node, including all preceding panel integrals. Require final stage change below 3e-15. Advance front time by the sum of the starting and ending lengths. For the last seven circuits, invert the integrated time polynomial by 46 bisections per query and evaluate $G$ analytically and $J$ by interpolation.

Use $(n,k)=(96,18)$ as the numerical reference for Trial 321's late window. After 2046 circuits the next front reached 4097.751534331. Maximum absolute width drift was 1.01e-15 and maximum relative balance defect 4.11e-15. Changing $n$ through 24, 48 and 96 at GL14 gave unshifted relative RMS differences of 1.25e-7, 6.57e-12 and 4.24e-14. GL22 at 96 gave 5.54e-14 and GL10 at 128 gave 2.17e-7. These measure sensitivity within one formulation. Shared errors can survive refinement. Trial 321's uniform midpoint run at 512 still differed by 0.471 before alignment and 0.258 after it.

#### 325. Can local panels preserve arrival order?

Solve one panel at a time, passing its final motion to the next. Allocate $M/k$ equal panels separately to the packet and the silent interval for $k=1,2$. Iterate stages from the incoming state to a change below 2e-17 within 30 iterations. Accumulate time by quadrature. Reconstruct the late signal by shape-preserving cubic interpolation through stage samples and zero values at packet boundaries. Compare with Trial 324 before and after advancing the computed trace by its mean delay over the last five reference fronts. This offline correction resolves fractions of a sample.

| $M$ | GL1 raw / corrected | GL2 raw / corrected | GL2 mean delay |
|---|---|---|---|
| 128 | 0.623 / 0.0376 | 0.402 / 0.0110 | 2.44e-4 |
| 256 | 0.506 / 0.00885 | 0.0800 / 0.00163 | 1.60e-5 |
| 512 | 0.432 / 0.00219 | 0.00486 / 0.000273 | 1.01e-6 |
| 2048 | 0.119 / 0.000136 | 2.47e-5 / 1.31e-5 | 3.96e-9 |

At $M=64$ GL2 balanced within 4.45e-16 relatively yet reversed time locally. The minimum endpoint value of the linear time derivative divided by its panel mean was -0.425 and successive late stage times differed by as little as -3.55e-5. Reject this reconstruction. At 128 the minimum ratio was positive at 0.0719. Positive integrated duration alone misses folds inside a panel.

#### 326. How much does higher local order cost?

Use Trial 325's local march with independently chosen packet and silent panel counts $n,s$. Stop stage iteration below 2e-16 within 50 iterations. Check the Bernstein coefficients of both incident and reflected $J$ and of the time derivative on every panel. Positive coefficients suffice for positive interpolants. All listed runs passed. Sample by Trial 324's inversion, without alignment.

| $n,s$ | Order | Nodes | Late relative RMS | Median ms |
|---|---|---|---|---|
| 90, 30 | GL4 | 480 | 3.31e-4 | 41.35 |
| 60, 20 | GL6 | 480 | 1.11e-5 | 39.34 |
| 45, 15 | GL8 | 480 | 6.54e-7 | 42.43 |
| 36, 12 | GL10 | 480 | 1.78e-7 | 47.40 |
| 48, 8 | GL10 | 560 | 2.23e-7 | 54.50 |
| 48, 16 | GL10 | 640 | 8.05e-9 | 60.59 |
| 64, 16 | GL10 | 800 | 1.24e-9 | 74.15 |

The silent region carries timing information. Doubling its panel count at 48 packet panels reduced the discrepancy by a factor of 28. Times are medians of seven C++ marches of 2046 circuits including audits and late file writes. They exclude input construction and loading, process startup, waveform reconstruction and comparison. Printed diagnostics apart from time matched across repeats. At fixed mesh the ray data take $24k(n+s)$ bytes plus 2312 bytes for the rule, panel workspace and run objects on this build. This excludes allocator overhead, other stack use and output. Reusing that mesh assumes a smooth enough return map and no accumulating cuts. These scalar cavity trials measure numerical behavior only. They do not establish a production cost for three-dimensional acoustics.

#### 327. Must panels end at force changes?

Return to Trial 310's packet and seven force changes through time 5. Use its held force plus $A\sin(13t)$ in place of Trial 324's spring and damper. Start at time zero with $n$ equal GL4 panels in each of the three intervals separated by the packet ends on $[-1,1]$. Integrate time as a stage variable. When a panel would cross a switch, find the material fraction whose recomputed left panel ends at the switch using Brent's method with tolerance 1e-15. Restrict the incident cubic $J$ to each child, reflect the left child and process the remainder with the new force. The control holds the starting force across switches. Both cut at the final time.

Compare with DOP853 restarted at each change, interpolating the past incident label and speed against reflected label by cubic splines. Halving its step cap from 0.001 to 0.0005 changed sampled states by less than 1.04e-12. Report the integrated absolute mismatch of the held force, largest timing difference over three fronts, maximum speed difference at panel ends and maximum relative defect in $E_{\rm wave}+v^2/2-\int vf\,dt=E_0$.

| $A$ | $n$ | Cut switches | Force mismatch | Front | Speed | Balance |
|---|---|---|---|---|---|---|
| 0 | 32 | Yes | 0 | 8.55e-13 | 7.96e-11 | 1.04e-11 |
| 0 | 32 | No | 0.0941 | 0.0140 | 0.0146 | 1.57e-15 |
| 0.08 | 32 | Yes | 0 | 2.74e-12 | 2.06e-10 | 6.28e-12 |
| 0.08 | 32 | No | 0.0662 | 0.0563 | 0.0193 | 1.21e-15 |
| 0.08 | 128 | Yes | 0 | 1.60e-14 | 1.73e-13 | 1.45e-15 |

The control balances the work it actually applied, even when the commanded force differs. Cutting grew the final queue from $3n+1$ to $3n+8$. Restricting a cubic preserves width under GL4 but changes the quadrature of $G^2/J$, so the cut runs can have a larger energy defect.

#### 328. Can reflected pieces share their original panel?

Keep Trial 327's cuts and restore $f=F-4(L-1)-v$. Draw 463 successive values of $F$ uniformly on $[-0.32,0.32]$ with NumPy's default generator seeded at 328. Each lasts 0.13723 time units, giving 462 changes and a terminal cut. Compare keeping all cuts with refitting each completed split parent immediately after reflection.

Project the outgoing pieces onto the parent's cubic basis by GL4 integration against the parent cardinal polynomials. Divide by the parent quadrature weights including panel length and rescale to match total width. For normalized weights $w$, parent length $d$ and child energy sum $E_c$, correct the nodal vector while holding width fixed.

$$
r=d\sum_i w_iG_i^2/J_i-E_c,\quad
a_i=-dG_i^2/J_i^2,\quad b_i=a_i-\sum_jw_ja_j,\qquad
J_i\gets J_i-rb_i/\sum_jw_jb_j^2.
$$

Stop before division when $|r|\le 2\times10^{-15} E_c$, including zero energy on silent panels. Require convergence within eight checks and positive Bernstein coefficients. A vanishing correction direction with nonzero residual or a loss of positivity would invalidate this fit.

Invert integrated time at 16384 midpoint samples per unit by nine Newton iterations. Compare against the unmerged run at each $n$ without alignment. Report peak live panel counts, maximum absolute speed difference and relative RMS differences for $g$, $p=2(1-v)g^2/(1+v)$ and power $pv$. Late covers the final 131072 samples.

| $n$ | Peak full / refitted | Speed | $g$ | Late $g$ | $p$ | $pv$ |
|---|---|---|---|---|---|---|
| 16 | 511 / 50 | 1.77e-6 | 4.55e-4 | 8.51e-4 | 5.65e-4 | 6.21e-4 |
| 32 | 559 / 97 | 5.02e-7 | 1.82e-4 | 2.98e-4 | 2.17e-4 | 2.31e-4 |
| 64 | 655 / 193 | 8.69e-8 | 4.97e-5 | 9.69e-5 | 6.47e-5 | 6.94e-5 |
| 128 | 847 / 385 | 2.23e-8 | 2.13e-5 | 3.91e-5 | 2.35e-5 | 2.48e-5 |

At 128 the 462 refits accumulated 5.61e-18 absolute energy discrepancy versus 6.84e-14 from splitting. The largest relative work defect at event checks was 1.93e-12. The unmerged 64 and 128 traces differed by 1.44e-7 in $g$. Refitting changed the waveform more than this refinement did despite close energy agreement. Neither comparison establishes absolute accuracy.

The queue returns to $3n$ panels after each completed parent if every fit succeeds. Peak storage also depends on how many changes occur within one parent. At 16 several cuts shared parents and only 456 refits were needed. A uniform bound requires bounded cuts per parent or separate control of pending pieces. The offline history for dense comparisons grows with the number of steps and is excluded from the queue counts.

#### 329. Can a scalar slit clock read the future?

On Trial 302's mapped circle take $R=0.3$, $D=2R$, $T(s)=s/(1.0225-s^2/4)$ and $g=T'$. Start at rest at $s=-0.9$. With $v=dq/dt$, $t=T(s)$ and $b(v)=0.45v+0.02v^3$, solve

$$
x=gv+y,\quad y(s)=x(s-D),\quad P'(s+R)=x(s),\qquad
0.23\,dv/dt=F-b(v)-(4.7-1/D)q-gv-2y.
$$

Use zero history and $F=4\sin^6(\pi u)$ for normalized time $u$ across $[T(-0.9),T(-0.3)]$, zero elsewhere. March three delays with $n$ GL4 panels per delay and integrate the cubic for $x$ to recover $P$. Against physical-time DOP853 restarted each delay, relative errors in delayed samples and disk boundary traces fell from 6.93e-5 and 3.33e-4 at $n=8$ to 6.37e-11 and 5.44e-9 at 128. Sample 48 angles and 1025 times on $[-0.68,0.68]$.

At 128 the oscillator energy plus $\int(x^2-y^2)\,ds-q^2/(2D)$ matched $\int v(F-b)\,dt$ within 9.19e-16 of peak energy. Replacing $y$ by $y/g$ in the force raised this defect to 0.154. Separately, Trial 302's laboratory disk balance with 128 Gauss points per axis and 8192 Simpson intervals closed within 1.26e-10 of peak storage. Signed tip work was −0.16455. The transformed wave account measures a different quantity.

Replace the drive with the same pulse on $[0.684,0.716]$. At laboratory time 0.68 and disk angle $7\pi/8$, the incoming label requires $T(\tau+r-R)=0.701329$. Pressure changed from zero to −0.663163 at 256 and −0.663159 at 512. Refinement preserves this dependence on future forcing. A causal delay on one modal clock cannot authorize that laboratory query.

#### 330. Can independent clocks resolve a triangle?

Start three oscillators at rest with masses $(0.73,1.09,0.54)$, stiffnesses $(7,10,6)$ and damping $(0.13,0.08,0.18)$. At $(0.071,0.793,1.419)$ switch on $F_i=A_i[1+0.6\sin(8t^2+3it)]$ for $i=0,1,2$ and $A=(1,-0.8,0.6)$. Connect pairs 01, 12 and 20 with respective delays $(0.174,0.261,0.348)$ and impedances $(1,0.7,1.4)$. On each incident piece $y$, send $x=\sqrt Z\,w-y$ to the opposite end after the delay and apply $\sqrt Z(y-x)$ locally. Solve implicit midpoint for speed $w$ using the panel mean force. Keep the individual reflected pieces.

For $u=j/[(i+1)m]$ use knots $3u+B_i u(u-1)$ with $B=(1.7,-1.4,2.2)$. Add quarter-second audits and local switches. Advance the earliest panel start. Optionally propagate switch times along every path and cut at arrivals. Compare duration-weighted endpoint RMS against DOP853 with alternating delayed endpoint velocities expanded back to rest. Halving its step cap from 0.008 to 0.004 changed states by less than 1.72e-13.

| $m$ | Arrival cuts | Peak queued pieces | Relative position | Relative speed | Largest onset lead (ms) |
|---|---|---|---|---|---|
| 64 | No | 846 | 0.00452 | 0.0210 | 28.89 |
| 64 | Yes | 888 | 0.00297 | 0.00860 | 0 |
| 512 | Yes | 6264 | 8.02e-5 | 2.55e-4 | 0 |

Mute one drive at a time and compare the first changed midpoint speed by panel start. All six direct arrivals missed the original grids. Without arrival cuts all six appeared early despite an energy defect of 8.09e-16 relative to peak mechanical plus queued energy. Cuts locate these fronts to the tick. The test concerns whole panels.

#### 331. How can an instantaneous spring exchange work?

Couple two grounded oscillators of masses $(0.23,0.39)$ and stiffnesses $(4.7,2.1)$ by a spring of stiffness 7.3. From rest through time 2 apply $(0.45\sin(13t),0.33\cos(8t))$ plus a step of 0.4 on the first body at 0.5. Within common blocks of length $h=1/n$ give each body its own normalized clock derivative $J\propto(1\pm v)^{-1}$ with respective signs $+,-$. For Gauss weights $w$, $W=\operatorname{diag}(w)$ and $w^TJ=1$, invert the integrated clock at shared physical nodes to interpolate local velocity by $L$. Use

$$
P=L+\mathbf1(J^TW-w^TL),\quad U=Pv,\qquad
f_{\rm local}=W^{-1}P^T W f_{\rm shared}.
$$

Integrate $U_0-U_1$ from the initial separation to evaluate equal and opposite spring forces. Solve both clocks and states together, checking positive Bernstein coefficients for $J$. The correction matches endpoint displacement and preserves constants. The weighted transpose transfers work and impulse through quadrature, with the clock factor already included in the returned load.

Against physical-time DOP853 split at the step, maximum GL4 endpoint state error fell from 7.70e-6 at $n=8$ to 8.35e-11 at 32. Relative energy defects stayed below 3.45e-15. Starting the correction from identity retained balance but gave 2.86e-6 state error at 32. Sampling force directly and multiplying by $J$ gave 9.21e-11 state error but 5.06e-11 balance error.

Adding the step on either side left all preceding complete blocks unchanged. At $n=16$ the step lies on a boundary. At 15 the earliest shared speed on the second body changed by 5.70e-7 before the first body's step within the straddling block. A simultaneous solve gives block causality only.

#### 332. Can state clocks share exact delays?

Replace edge 01 of Trial 330 by Trial 331's spring. Normalize clocks using $(1+\alpha_i v_i)^{-1}$ with $\alpha=(1,-1,0.8)$. Scatter at shared physical speeds and return the sum of spring and line loads by the weighted transpose. Repeat $n$ equal subdivisions of 0.087 for 35 periods, optionally adding every switch phase to each period. The two lines then copy Gauss samples exactly across three and four periods. Use 14 fixed iterations per block with final stage change below 2e-15. A shared adaptive stopping test had produced differences up to 1.89e-15 before the third drive could reach the pair.

At $n=2$ with GL4, muting each drive left the first changed block exactly at the expected onset for all nine source and receiver combinations with cuts. The spring joins bodies 0 and 1 immediately, so the shortest delay between that pair and body 2 is 0.261. Without cuts the three drives registered 27.5, 10 and 27 ms early by block start.

| GL4 grid | Blocks | Relative position | Relative speed |
|---|---|---|---|
| 2 without cuts | 70 | 0.00890 | 0.0148 |
| 2 with cuts | 175 | 1.60e-10 | 3.37e-10 |
| 8 with cuts | 385 | 4.45e-14 | 1.94e-13 |

Use Trial 330's reference comparison with the spring included. At 385 blocks the reference refinement changed states by up to 8.78e-14. Include both directions of each line in stored energy $\int x^2dt$ and momentum $\sqrt Z\int x\,dt$. Against drive less damping work and external impulse including grounding, normalized peak defects were below 1.83e-15 and 1.38e-15 across these runs. Exact copying depends on the repeated grid.

#### 333. What does a tip return discard?

Use 16 angular midpoints on $[0,\pi]$ with $T_j(s)=s/(1.0225-R\cos\theta_j-s^2/4)$ and $e_j=\sqrt{2/16}\sin(\theta_j/2)$. Sharing a scalar marker at $s=0.5$ would reach the last angle at 0.39728, before emission at the central angle at 0.52083. Even the direct chord arrives only at 0.80819. Instead route all returns through the tip by $y(s)=ee^Tx(s-0.6)$. This excludes shorter paths and discards every orthogonal angular component.

Use Trial 329's oscillator at each angle with $4(1+0.35\cos\theta_j)\sin^6(\pi u)$ across $[-0.5,-0.1]$ in laboratory time. Take $n$ uniform midpoint steps on $[-0.8,0.8]$, substitute $h/\Delta s_j$ for $g$ and average the delayed piecewise constant return over each receiving label interval using completed history. Against DOP853 on the label grid, relative speed error fell from 0.00536 at 64 to 2.08e-5 at 1024. A unit force on angle zero at step $n/4$ first returned in the bins containing the predicted arrivals from 0.24570 to 0.45570. Changing all drives from step $3n/4$ left earlier states and the state at that boundary identical.

At 1024 the mechanical energy with stiffness $4.7-1/D$ plus $\sum\Delta s_j(x_j^2-y_j^2)$ balanced net work within 3.49e-15 of its peak. Split the latter sum at the tip event corresponding to final laboratory time. As fractions of total emitted squared wave integral, 0.17147 was travelling inward, 0.00643 outward, 0.44557 removed by angular projection and 5.89e-6 lost to time averaging. The angular loss was still 0.44644 at 64 and reached 0.72514 for independent standard normal drives at 1024 with NumPy seed 333. Only the travelling terms represent stored waves.

#### 334. Can angular retiming preserve arrivals?

Retain all $m$ angular ports with Trial 333's clocks. Map $10m$ uniform laboratory bins on $[-2.4,2.4]$ to label intervals $I$, then onto $12m$ uniform bins $J$ of width $R/m$ centered collectively at zero. Use $B_{JI}=|I\cap J|/\sqrt{|I||J|}$ at each angle. Apply Trial 287's scaled convolution with 16 aliases and period $64m$ between $B$ and $B^T$. This open-loop test measures squared norms in label coordinates. It does not measure laboratory traction work.

At $m=8$ the undelayed finite matrix had norm 0.99919 but a coupling of 0.07187 from a later block. At 64 a unit input in bin $6m$ at angle index $m/2-1$ gave squared output 0.00229 in earlier bins. Check each pair against the nodal chord $d_{ij}=2m\sin(|\theta_i-\theta_j|/2)$ in label steps. If the first nonzero tap is $l_{ij}$, a uniform delay of at least $\max_{ij}(1+d_{ij}-l_{ij})$ covers the possible one-bin advance from overlap. The maximum reached 5.045 over $m=8,16,32,64$. Five steps still gave a coefficient of 2.06e-11 from port 41 to 32 at 64 in a bin ending 3.43e-5 before arrival. Six steps reduced pre-arrival squared output below 2e-32 for the specified impulse on all four grids.

Compare with Trial 285's stationary two-mode characteristics at $s/R+4$ using GL12 over each label interval at the angular midpoint. Relative outgoing error with six extra steps fell from 1.639 to 0.3064 over these grids, versus 0.0835 to 0.00395 without delay. The guard costs phase accuracy. Its support test permits a response within the arrival bin and applies to the tested kernels.

#### 335. What do unmatched schedules cost?

Keep Trial 332's spring pair and third oscillator on separate grids. Use delays $0.261\sqrt2$ and 0.261 seconds to body 2 from 0 and 1 respectively, rounding to femtoseconds. For duration $T$ map uniform fractions $u$ to $Tu[1\pm0.25(1-u)]$ with $16nT$ and $23nT$ panels respectively. Add local switches and optionally their arrivals after one crossing or every reachable combination of crossings, alternating groups. Advance by earliest start and queue shifted GL4 cubics.

On each receiving interval project incoming pieces $y$ onto one cubic $\Pi y$ by GL4 integration against receiving cardinal functions on each overlap. This preserves impulse. Charge $\int(y^2-(\Pi y)^2)\,dt$ as loss. Audit the two states at their respective group times with all unconsumed wave pieces. Compare endpoints with physical-time DOP853 restarted at propagated events. Reference step caps of 0.008 and 0.004 differed by at most 1.22e-13.

| Three-second run | $n$ | Panels | Peak queued pieces | Relative speed error | Loss / peak net work |
|---|---|---|---|---|---|
| Local switches only | 2 | 237 | 57 | 7.72e-6 | 2.51e-7 |
| One crossing | 2 | 243 | 59 | 7.15e-6 | 2.59e-7 |
| All crossings | 2 | 340 | 97 | 7.60e-8 | 1.18e-10 |
| One crossing | 8 | 945 | 218 | 2.71e-7 | 2.95e-9 |
| All crossings | 8 | 1042 | 246 | 1.09e-10 | 3.96e-15 |

Including loss, normalized energy and impulse defects stayed below 1.66e-15. At $n=2$ mute each drive and compare first changed state or speed blocks and both incident lines across groups. Local cuts alone led by up to 23.83 ms. Either propagation policy matched every tested first onset to the tick. First arrivals alone do not resolve later reflections.

For $n=2$ extend only the schedules and queue endpoints to 12, 48 and 96 seconds. With one crossing the peak stayed at 62 pieces. With all crossings it grew to 275, 981 and 1923. At 96 seconds the two schedules required 7497 and 149656 panels respectively. These counts exclude retained diagnostic history and give no long-run waveform or stability evidence.

#### 336. Can a fixed set of echo trains resolve recurring jumps?

For each of Trial 335's three switches at $s$ and each line delay $D$, stream cuts at $s+kD$ for $k\ge0$, alternating groups from the source group. Bracket each cut by $\pm1/(256n)$ seconds rounded down in magnitude to whole femtoseconds. This needs three pending markers per train per group. It omits paths that change lines. Keep the 14 stage iterations and allow final change below 2e-13 after the 2e-15 check failed. The largest recorded change was 4.45e-15 or less.

Measure the difference of the two incident cubic slopes across each directly excited line's cuts from $k=2$ onward. Divide by the expected jump $(-1)^{k-1}\sqrt Z F_i(s)/M_i$ and report RMS deviation from unity. Count an absent cut as zero jump. Compare duration-weighted endpoint speeds on the uncut $n=2$ grids with all crossings at $n=16$ for 12 seconds. For 48 seconds use phase $(8+3i)t$ in Trial 330's forces and compare with unbracketed straight trains at $n=8$. These are numerical comparisons within each duration.

| Seconds | Cuts at $n=2$ | Panels | Peak pieces | Relative speed | Relative jump RMS |
|---|---|---|---|---|---|
| 12 | One crossing | 945 | 62 | 2.96e-5 | 1 |
| 12 | Straight | 1156 | 67 | 1.55e-5 | 0.420 |
| 12 | Bracketed | 1596 | 96 | 1.59e-5 | 0.000628 |
| 12 | All crossings | 3018 | 275 | 1.75e-6 | 0.0732 |
| 48 | Straight | 4670 | 71 | 2.37e-5 | 0.605 |
| 48 | Bracketed | 6522 | 99 | 1.89e-5 | 0.000724 |

Bracketing improved the 138 and 609 jump estimates much more than the speeds. Muting each drive on the bracketed 12-second grid reproduced Trial 335's first onsets to the tick. The fixed marker count assumes a fixed number of switches. Repeated new switches would add trains.

#### 337. Which chord bounds a moving aperture?

Divide Trial 334's semicircle into $m$ equal apertures and each aperture into four subintervals. Use its undelayed kernel at $4m$ angles with $R=0.3$. Add cuts at 0.68, 0.684 and 0.716. For each laboratory bin let $I_a$ be its label interval at angle $a$ and $N^2$ the aperture mean of $|I_a|$. Use GL8 means on each subinterval to project onto each label bin $J$ with coefficient $\langle|I_a\cap J|\rangle/(N\sqrt{4|J|})$. Return by transpose. Compare against Trial 334's two-mode traces integrated over the aperture in label measure and divided by $N$.

For an input starting at $t$ minimize $T_b(T_a^{-1}(t)+2R\sin(|a-b|/2))$ over nine equally spaced samples including endpoints on each aperture, excluding nonpositive denominators. Clamp the front from below by $t$. Remove entries whose receiving bin ends at or before that front. For a unit impulse at 0.48 on aperture $m/2-1$, repeat with 513 samples per aperture. Verify flight time against distance between the moving endpoints at their respective events using

$$
z(s,a)=\frac{Re^{ia}-(R^2-s^2)/2}{1.0225-R\cos a-s^2/4}.
$$

The distance residual stayed below 5e-15. For $m=8,16$ the two sampled fronts agreed within 1.67e-16 and the first coefficient above 1e-13 in magnitude fell in the arrival bin at every receiver. Bin starts could lead by 0.045. This checks sampled aperture support, allowing adjacent apertures to touch.

At 16 a unit pulse on all apertures over $[0.684,0.716]$ produced a peak of 0.0201 through 0.68 before masking and zero afterward. Masking raised the largest singular value from 0.99987 to 1.05021 and relative trace error from 0.0241 to 0.0252. Using only midpoint chords for the mask raised them to 1.46579 and 0.270. A point receiver has a different arrival condition. These gains measure label norms only.

#### 338. What work accompanies time-dependent characteristic speeds?

Prescribe a one-dimensional medium with two independently transported densities $G_d$ travelling at $u+dc$ for $d=\pm1$. Set $C=t+0.08\sin(2t)$, $U=0.13t+0.06\sin(1.7t)$, $c=C'$ and $u=U'$. Conserve $G_d$ along constant $\ell_d=C-d(x-U)$. This is a chosen transport and energy law. A coordinate map alone cannot establish it for a fluid with changing material properties.

Use walls $X_L=0.04\sin(3t)$ and $X_R=0.64+0.08\sin(4t)$. At each wall let $j_i,j_o$ be the positive incoming and outgoing label rates $c-d(X'-u)$. Start empty, drive the left wall with $D=1$ over $[0.25,0.375)$ and otherwise use zero. With $r=0.08$ take $b=j_iG_i$, $a=[D-(1-r)b]/(1+r)$, $G_o=a/j_o$ and $w=a-b$. For action $A=\sum_d\int G_d^2\,d\ell_d$ in flight, the balance summed over walls is

$$
\frac{d(cA)}{dt}=c'A+\sum_{\rm walls}\left[w(D-rw)+\frac{j_i-j_o}{2}\left(\frac{a^2}{j_o}+\frac{b^2}{j_i}\right)\right].
$$

Use label secants on uniform steps, splitting at incoming piece boundaries. For step mean speed $\bar c$ charge bulk work $(\bar c-c_0)A_0+(c_1-\bar c)A_1$. Independent integration over launch times with flight roots from integrated speeds gave net port, motion and bulk work of -0.15382338, 0.16476805 and -0.00694466 by time 8, leaving 0.00400000. At 512 steps per unit the queue gave 0.00399966 with peak balance defect below 8e-15 of peak energy.

Merging each outgoing step to its mean in label measure reduces peak pieces from 8194 to 859 but costs 0.00695 in integrated variance weighted by $\bar c$. At 128 steps per unit the first echo occupied a bin starting at 1.58594 with merging and 1.59375 without, against arrival 1.59733. Even with the loss accounted for, merging can advance the return.

#### 339. Can signed packets follow the moving walls?

Carry each pulse of Trial 338 separately. Solve for both arrival edges by equating labels. Interpolate $G_o$ at $k$ Chebyshev roots in its outgoing label interval, inverting the wall label at each root to evaluate the incident polynomial and scatter. Apply the drive only on the first leg of each packet. Add signed fields before squaring on overlaps. Split work and final storage integrals at packet boundaries and use $\max(24,k)$ Gauss points per piece. Compute bulk work from $\int_0^T[c(T)-c(t)]\,dA$.

For one pulse, edge times through 24 legs agreed with independent integrated-speed roots within 1.07e-14. Against backward characteristic tracing at 512 midpoints per unit through time 8, worst relative RMS over both walls' $w,b$ fell from 4.46e-5 at $k=4$ to 2.48e-13 at 12. Only two legs overlapped at peak even through time 256, when stored energy had fallen to 1.08e-53.

Repeat the pulse every 0.5 with alternating sign through time 16. The 32 launches took 398 legs with 42 simultaneously active at peak. At $k=32$ this required 13532 scalar roots and gave worst relative RMS 1.63e-14 or less against backward tracing. Limiting each launch to 12 legs reduced the peak to 23 but gave 0.0950 worst relative RMS against unrestricted $k=64$ and an absolute work imbalance of 0.0515. Sparse drive costs do not carry over to sustained excitation.

#### 340. Can a finite aperture matrix retain its support and contract?

Start with Trial 337's aperture mask and matrix $H$. For right singular vectors $V$ with singular values $\sigma>0.9999$, subtract $1.9HV\,\mathrm{diag}(1-0.9999/\sigma)V^T$ once and restore the masked zeros. Check the result by factoring $0.999999^2 I-H^TH=LL^T$ numerically. With computed inverse $W$ of $L$, require inverse residual $s=\|I-LW\|_F<1$ and factorization residual below $[(1-s)/\|W\|_F]^2$. Pad each residual by $4N\epsilon$ times the sum of matrix order $N$ and the products of factor norms for its matrix multiplications.

| Apertures | Order | Corrected directions | Final gain | Relative trace error | Error scaling whole matrix to unit gain instead |
|---|---|---|---|---|---|
| 8 | 664 | 10 | 0.999936 | 0.07733 | 0.09088 |
| 16 | 2608 | 54 | 0.999933 | 0.02525 | 0.06465 |

Both checks passed and the future pulse gave zero through 0.68. At 16 the padded factorization residual was 1.21e-8 against a floor of 2.30e-5. Refitting only the prefix ending at 0.68 changed earlier coefficients by up to 0.000758 compared with restricting the full fit. A fixed matrix excludes future input samples, yet its construction depends on the chosen horizon.

#### 341. Can a fit leave earlier rows unchanged?

Order Trial 340's raw masked matrix by time. At each complete block of $m$ rows with $k$ input columns so far, pad previous fitted rows $P$ with zeros and factor the remaining allowance

$$
LL^T=\left(1-\frac{0.001}{1+k/(5m^2)}\right)^2 I-P^TP.
$$

For new rows $B$, compute the largest eigenpair $(\lambda,v)$ of $BL^{-T}L^{-1}B^T$ with unit $v$. While $\lambda>1$, zero forbidden entries of $G=vv^TBL^{-T}L^{-1}$ and subtract $(\lambda-0.99\sqrt\lambda)G/\|G\|_F^2$ from $B$. After at most 60 corrections recompute and scale by $\min(1,1/\sqrt\lambda)$. This bounds the added squared output by the remaining allowance while keeping earlier rows fixed.

Regenerating and fitting only through 0.68 reproduced both raw and adjusted prefixes exactly at 8 and 16 apertures. The full gains were 0.999673 and 0.999671, relative trace errors 0.07736 and 0.02676. Both passed Trial 340's residual and pulse checks. At 16 the smallest final block scale was 0.790. Fitting took 36.9 seconds on the test machine, excluding matrix generation and verification. One dense double precision Gram matrix at order 2608 takes 51.9 MiB. Storage grows quadratically and this implementation repeats a dense factorization each block. The prefix check establishes neither bounded memory nor a laboratory traction work balance.

#### 342. Does a bounded signed fit preserve echo fronts?

Run Trial 339's alternating train in steps of $1/8$. Split each outgoing label interval at incoming piece boundaries and project the signed field onto Legendre degrees zero through nine with 20 Gauss points. For width $l$ and coefficients $p_j$, the action is $l\sum_j p_j^2/(2j+1)$. Until each direction has at most $K$ pieces, replace the adjacent pair losing least action by its joint projection. Charge both projection and merging losses at the speed at step end.

At $K=32$ through time 16 the cumulative charges were 2.10e-8 and 0.000147 respectively. The work residual after both charges was below 6e-14. Worst relative RMS over both walls' $w,b$ at 512 midpoints per unit was 0.00541 against 64-node packets. Against backward tracing over $[248,256]$ it was 0.00942 at 32 and 0.000782 at 64. At 32 the two retained arrays peaked at 6144 bytes and mean advance time per 256-step block ranged from 1.04 to 1.12 ms per step, excluding trace sampling.

Omitting the launch at 24.25 left all 12416 earlier samples identical at 32. Now omit each of 48 successive launches separately, sampling incident differences at 4096 midpoints per unit before the corresponding first arrival. At 32 the right and left peaks exceeded 1e-10 in 9 and 33 cases respectively, reaching 0.00161 and 0.151. At 64 the counts were still 5 and 28. A joint polynomial can change the field ahead of the new front.

#### 343. Can a moving aperture forget old inputs?

Keep $K$ time blocks of Trial 337's projection and masked response. Track the remaining squared label allowance $A$. Before dropping the oldest block $o$, minimize its quadratic form over the expired inputs for fixed retained inputs $r$. Replace $A$ by

$$
A_{rr}-A_{ro}A_{oo}^{-1}A_{or}.
$$

Add $0.002I/K$ to surviving blocks and append an independent $0.9978I$ for the new block. Lifetime credit per input stays below one. Use Trial 341's correction with $LL^T=A$, stopping at $\lambda\le0.999$ or 60 corrections, replacing 0.99 by 0.985 and scaling finally by $\sqrt{0.999/\max(0.999,\lambda)}$. Subtract $B^TB$ for the accepted rows. Simply deleting the expired rows and columns would ignore cross terms with earlier inputs.

At 16 apertures the full masked trace error was 0.02517. With 64 and 96 blocks the truncated errors were 0.03786 and 0.02530, rising after correction to 0.03787 and 0.03166. Gains were 0.999884 and 0.999887. Both passed Trial 340's residual test, preserved all masked zeros and reproduced the prefix through 0.68 exactly. Building the full test matrices took 42.6 and 63.0 seconds.

Separately use label $t+0.2\cos(a)\sin t$ at angle $a$, step $0.48/8$, eight apertures, 48 blocks and standard normal inputs with NumPy seed 343. From 80 to 1280 steps the allowance plateaued at 1179648 bytes. The longest run took 74.6 seconds with 72.5 MB peak traced allocation and cumulative squared output at most 48.5% of input at every prefix. The difference includes unused allowance and discarded response. It gives no laboratory traction work balance.

#### 344. Can finite radial states conserve slit energy?

Use a stationary unit slit with $m$ angular midpoints, orthonormal type IV sine transform, $n=2m$ and $h=2/n$. For mode $j$ store $u$ of length $n-j$. Build orthogonal matrices $S_\pm$ by starting with the first coordinate row and successively mixing the carried row and next coordinate row with

$$
\begin{pmatrix}e&f\\f&-e\end{pmatrix},\qquad
e=(\pm1)^k\sqrt{(2k+1)/(n+k)},\qquad f=\sqrt{(n-k-1)/(n+k)}.
$$

For $k=j,\ldots,n-2$ emit the first result and carry the second. Multiply the final row by $e$ at $k=n-1$. Set $(v,z)=S_-^Tu$, $b=(-1)^jv$, $a=\sqrt{n/(n+j)}$, $\nu=j+1/2$, $d=\nu h/2$. For incident mode $i$ update

$$
x=\frac{i+[a(1-d)-1/a]b+\nu h\sqrt{n/(2j+1)}u_0}{a(1-d)+1/a},\qquad
u^+=S_+(x,z)^T,\qquad o=2a(x-b)-i.
$$

Here $(x,z)^T$ stacks the scalar and remaining coordinates. Sum $h(\|u\|^2-u_0^2/2)$ over modes. With 65536 standard normal steps at $m=16$ and NumPy seed 344, cumulative $h(\|i\|^2-\|o\|^2)/4$ tracked this store within 9.30e-13 of peak storage.

For $j=0,\ldots,3$ use $F_j(t)=\cos^6(\pi D/1.6)\cos((4+j)t+0.3j)$ for $t>1$ and $|D|\le0.8$, zero elsewhere, with $D=t-2.2$ wrapped to $[-1.3,1.3)$ modulo 2.6. Form $q=r\int_{-1}^1 P_j(s)F_j(t+rs)\,ds$, $w=q_t$, $L=q_r-q/(2r)$. Average $w\pm L$ at unit radius by six Gauss points per step through time 16. Compare storage every quarter unit with $\int_0^1[w^2+L^2+(\nu q/r)^2]\,dr/2$ summed over modes. Raising Legendre integral and radial quadrature from 96 to 144 points changed reference traces at 16 and energy by less than 4.1e-13 relatively.

From $m=8$ to 64 relative outgoing and storage errors fell from 0.0668 and 0.0672 to 0.00105 and 0.00110. At 64 the state and dense maps took 66048 and 8552960 bytes. Median time for 2048 updates was 489 ms over five runs after warmup. The largest impulse coefficient in a bin ending no later than the midpoint chord arrival was still 0.163. Energy conservation alone leaves early angular coupling.

#### 345. Can recent flights retain their own edges?

Keep Trial 342's polynomial order but propagate each signed launch separately through leg $D$. At that reflection divide the current step into four equal time cells. Reflect each old packet only on cells it covers completely. Add signed outgoing coefficients per cell and restart them at leg $D-3$. This drops partial cells and repeats the reduction every four legs. It never extends an old packet into an uncovered cell.

At $D=20$ repeat Trial 342's 48 omissions over 18 time units each. Both first arrivals crossed 1e-10 in the first eligible sample in every case. Peak incident difference in exact silent gaps was 3.11e-15 or less. Later returns survived above 1e-10 in 32 cases per wall. Worst relative RMS of the four difference traces reached 0.0613.

For actual summed outgoing field $\tilde G$ integrate the signed defect $\delta=c(a^2/j_o-j_o\tilde G^2)$ separately on each overlap interval. Use actual action flux $j_o\tilde G^2-b^2/j_i$ in Trial 339's bulk work. Removing part of a cancelling wave can increase storage.

| $D$ | Worst relative RMS over $[248,256]$ | $\int\delta$ through 256 | $\int\lvert\delta\rvert$ through 256 | Peak retained bytes |
|---|---|---|---|---|
| 20 | 0.0399 | 0.37176 | 2.25296 | 10080 |
| 32 | 0.00528 | -0.05530 | 0.21672 | 13080 |
| 48 | 0.000376 | 0.00269 | 0.01775 | 17520 |

The signed balance closed within 1.11e-12 in all three runs. Depth 32 injected net energy. At 48 the last 256 advances averaged 0.822 ms each excluding sampling and the audit. These are observed queue sizes for this drive.

#### 346. Can a finite slit filter separate storage from loss?

Take Trial 287's aperture kernel with 16 aliases, period $64m$ and $32m$ retained taps. Divide all modes by the larger of one and the peak magnitude on an $N=4096m$ frequency grid plus $\max_j\sum_k k^2|h_{jk}|(\pi/N)^2/2$. For each resulting mode $h$ approximate a complementary filter $b$ by inverse transforming $\log(1-|H|^2)$ on twice that grid, halving the zero and Nyquist terms, deleting negative times, transforming back, exponentiating and retaining the first $32m$ time taps.

Let $r_k$ be the unit impulse minus the summed autocorrelations of $h,b$ and $s=r_0-2\sum_{k>0}|r_k|$. Divide both filters by $\sqrt{1+10^{-10}+\max(0,-\min_j s_j)}$ and recompute using exact integer products over a common binary denominator. All final margins exceeded 1e-10 for $m=8,16,32$. For modal input $x$ the loss per sample before weighting by $h_{\rm step}/4=1/(4m)$ is

$$
(b*x)_t^2+s x_t^2+\sum_{k>0}|r_k|(x_t+\operatorname{sgn}(r_k)x_{t-k})^2.
$$

Expanding the squares cancels all nonzero autocorrelation lags. Storage is the sum of future squared outputs of both filters and future loss from the lag terms under zero further input. Apply the same weight and sum over modes. At 32, 8192 standard normal steps with NumPy seed 346 lost 44.6% of input squared norm cumulatively. Quarter-unit balance error stayed below 4.56e-14 of peak storage and $32m$ zero steps emptied the store. Arrays occupied 1310208 bytes including 261888 for history. Median update cost over five 512-step runs was 216 microseconds including loss and excluding storage evaluation.

Average Trial 344's smooth traces over apertures by multiplying mode $j$ by $\operatorname{sinc}((j+1/2)/(2m))$ with normalized sinc. From 8 to 32 relative outgoing error fell from 0.152 to 0.01094 and storage error from 0.230 to 0.01717. At 32 cumulative loss was 1.25% of incident squared norm. Across the three grids the largest tap in a bin ending by the nearest aperture chord was below 4e-17. At 32 the midpoint test instead found a peak of 0.237 before arrival. Four extra steps removed that lead to roundoff but raised midpoint trace error from 0.01097 to 0.796. These are stationary slit results.

#### 347. Can a joint projection protect recent fronts?

Use Trial 342's drive, steps and polynomial order. Divide each step at each wall into four equal time cells. Also split at the two edges of every scheduled pulse transported through the first $D$ legs, even for omitted pulses. On each resulting outgoing label interval project the total signed $G=a/j_o$ onto Legendre degrees zero through nine. Split quadrature at all incoming boundaries with 20 Gauss points per piece. The drive schedule and wall trajectories are known and the flight between walls exceeds one step.

For fit $P$ charge $c(t_{\rm end})\int(G-P)^2\,d\ell_o$ at step end. Orthogonality gives the action removed by the fit. This convention uses ideal action flux until the charge. Independently use Trial 345's actual flux for bulk work and integrate $\delta=cj_o(G^2-P^2)$ in time. Varying $c$ puts a different weight on each part of the step, so action projection alone does not guarantee nonnegative physical loss.

| $D$ | Worst relative RMS over $[248,256]$ | Cumulative charge through 256 | $\int\delta$ | $\int\lvert\delta\rvert$ | Peak retained bytes |
|---|---|---|---|---|---|
| 20 | 0.00532 | 0.0022521 | 0.0022487 | 0.21344 | 11024 |
| 32 | 0.000613 | 2.1234e-5 | 2.1189e-5 | 0.01807 | 14456 |
| 48 | 3.88e-5 | 1.1931e-7 | 1.1911e-7 | 0.000892 | 19032 |

Compare both walls' $w,b$ with backward tracing at 512 midpoints per unit. Without protected edges the worst relative RMS was 0.122. Both work balances closed within 2.86e-12 for the three protected runs. At 48 the last 256 advances averaged 0.832 ms excluding sampling and the independent audit.

Repeat Trial 345's 48 omissions at $D=20$. Both first arrivals crossed 1e-10 at the first eligible sample every time. Incident differences vanished in reference gaps through the tenth hit at each wall. Later gaps leaked above 1e-10 in every case, peaking at 0.0939. Once a protected edge expires, a polynomial can extend the echo across the rest of its cell.

#### 348. Can a weighted fit guarantee loss over each wall step?

Transport Trial 345's individual packets through leg $D$. For each wall step form a space $V$ from degree-nine polynomials on two equal time cells in outgoing label coordinates and the clipped shapes of recent packets with an edge inside the step. Keep omitted pulses as templates with zero physical contribution. A packet spanning the step is already polynomial there, so the sum $R$ of recent fields belongs to $V$.

Fit $G-R$ in $V$ with weight $c(t)\,d\ell_o$ and transmit $P=R+\Pi_V(G-R)$. Use 20 Gauss points per piece split at cell, packet and incoming edges, and a relative singular value cutoff of 1e-13. Since $P\in V$ and $G-P$ is orthogonal to $V$, exact projection gives

$$
\int_{\rm step}\delta\,dt=\int c(G^2-P^2)\,d\ell_o
=\int c(G-P)^2\,d\ell_o\ge0.
$$

At $D=32$ through time 256 all fits retained full column rank. The largest condition number was 34213. Independent time integration agreed with the squared residual within 2.55e-13 per wall step. No wall step fell below -1e-12, compared with 1824 for Trial 345 at the same depth with four cells. Within steps the negative part of $\delta$ still integrated to 0.04743 in magnitude.

| $D$ | Worst relative RMS over $[248,256]$ | $\int\delta$ through 256 | Peak retained bytes | Mean ms per advance over last 256 steps |
|---|---|---|---|---|
| 20 | 0.00961 | 0.008731 | 16440 | 2.25 |
| 32 | 0.00122 | 9.723e-5 | 23880 | 2.64 |
| 48 | 8.77e-5 | 6.967e-7 | 34320 | 3.56 |

Final work errors were below 4.88e-13. Timings exclude sampling and auditing.

In Trial 347's omission test at $D=20$, two left returns crossed 1e-10 early by up to 146 samples at 4096 per unit. The peak before arrival was 5.30e-10. Raising the degree to 19 with 24 Gauss points removed those threshold crossings and reduced peak gap leakage before each wall's tenth hit from 7.52e-6 to 5.50e-9. Over all 18 units the peak only fell from 0.182 to 0.151. A whole-step energy bound leaves the timing of differences within the step unconstrained.

#### 349. Can delayed label averages prevent early arrivals?

For each direction start uniform label bins of width $1/N$ at the initial emitting wall label. Accumulate each complete bin's mean from the signed incident field using Trial 338's scattering law,

$$
\bar G=\frac{N}{1.08}\left(\int D\,dt-0.92\int G_i\,d\ell_i\right).
$$

Carry unfinished integrals across steps. Read both incoming fields before writing either result. Store the mean in its original bin or shift it forward one bin in a circular array of $\lceil0.76N\rceil+3$ doubles per direction. Here 0.76 bounds the wall separation. With increasing labels, the shifted bin begins only after all its contributing events. Each reflection adds that delay.

Audit action through time 16 using six Gauss points between successive incoming and outgoing cuts. Count the raw outgoing action of unfinished bins in storage and charge $\int G^2\,d\ell_o-\bar G^2/N$ on completion. At $N=128,512,2048,8192$ both placements balanced net action within 6.51e-14. This leaves physical work with varying $c$ untested.

At each of the first 48 launches add one to the drive from a random offset until step end. Draw offsets uniformly from 0.01 to 0.10 with NumPy's default generator seeded at 349. Compare the first changed bin edge at each receiver with the exact outward and return label roots. At both 128 and 8192 every unshifted arrival was early in both directions. None was early with the shift. At 8192 the greatest round-trip lead without the shift was 0.0002815 and the greatest delay with it was 0.0002700.

Against Trial 347's late reference the worst relative RMS from 128 to 8192 fell from 0.289 to 0.0322 unshifted and from 1.079 to 0.121 shifted. At 8192 the arrays occupied 99664 bytes and shifted advances averaged 0.568 ms through 256 excluding observation and audit.

Check interference separately. At $N=512$ over $[1,1.125]$ with unit incoming density at the left wall, choosing $D=0.92\Delta\ell_i/\Delta t$ per outgoing piece cancelled the completed means exactly. With unit drive their action was 0.01237 against 0.13059 from squaring the two contributions separately. For opposite directions consider the unit-speed string $y=\sin(x-t)-\sin(x+t)$ over one period. At 4096 equally spaced points, kinetic and strain energies from integrating $y_t^2/2,y_x^2/2$ were $(2\pi,0)$ at zero time despite zero displacement and $(0,2\pi)$ at $\pi/2$ to roundoff. Opposing waves can cancel displacement while retaining energy.

#### 350. Can we transport the fronts separately from the carrier?

Use Trial 338's walls and scattering with Trial 339's alternating pulses multiplied by $\cos(\omega t)$. Start with the two strips of empty air between the walls at zero time. For each strip find the receiving times of every label edge, add the left drive edges even for omitted pulses and map the cuts to outgoing labels. Subdivide to widths at most 0.14. Project the total signed $a/j_o$ onto the first $k$ Legendre modes with $k+2$ Gauss points per piece. Keep every cut on subsequent flights. This offline sweep uses prescribed motion and drive. Whole strips can extend past the stop time.

At $\omega=0,k=6$, summing the two sweeps' peak piece counts including outgoing strips gave 87, 279, 536 and 1047 through times 16, 64, 128 and 256. The last bound gives 58648 bytes for coefficients and shared edges, excluding scratch space. Reflection time over the last 32 units averaged 0.485 ms per equivalent eighth of a unit. Clip work and storage at 256 and integrate with 32 Gauss points per piece. Including Trial 345's signed defect closed the balance within 3e-12 even though the integral of its magnitude was 2.20e-7.

Compare both walls' $w,b$ with backward tracing at 512 midpoints per unit. Worst relative RMS at $k=6$ was 1.09e-7 or less over $[0,16]$ and below 3.66e-13 over $[248,256]$. At $k=10$ omit each of the first 48 pulses separately and sample incident differences for 18 units from launch at 4096 midpoints per unit. Every first crossing of 1e-10 matched the first eligible sample at both walls. All sampled gaps between traced returns stayed exactly zero. Yet at $k=18,\omega=1024$ worst relative RMS over $[0,16]$ reached 0.908.

Instead fit each pulse's launch time offset $s-s_0$ as a function of label, composing the fit with each reflection map. Use the same polynomial rule on one interval per pulse. For pulse index $i$ starting at zero and hit number $h$ starting at one, add to the incident field on the transported support

$$
\frac{(-1)^i}{1.08}\left(\frac{-0.92}{1.08}\right)^{h-1}
\frac{ds}{dt}\cos(\omega s).
$$

Differentiate the fit and multiply by the incoming label rate. The maps are reusable across carriers. At $\omega=65536$ worst incident relative RMS on the late grid fell from 8.84e-4 to 4.67e-6 to 1.48e-8 for $k=10,16,24$. At 24 it stayed below 1.49e-8 on 8192 uniform random times in the same window with NumPy seed 350 and below 8.02e-10 at 131072 midpoints over $[15,16]$. These are point comparisons. The late regular grid alone undersamples the carrier. Building maps through 256 at 24 took 972 ms for 96684 attempted legs excluding observation. Retaining individual histories still costs more as echoes accumulate. The strip work audit does not cover these maps.

#### 351. What does a known transport map preserve?

For $h=t/(1+t)$ prescribe a monotone map and complex field

$$
X_t(u)=t+w[(1+0.5h)u+0.6h(\sqrt{1+u^2}-1)],\quad
J_t=\partial_u X_t,\qquad
F_t(X_t(u))=\frac{(1-u^2)_+^4 e^{2\pi i f u}}{\sqrt{J_t}}.
$$

The square root preserves $\int |F|^2 dx$ by change of variables. This is a chosen norm law. It differs from the launch time derivative in Trial 350. At each new grid point invert the map, linearly interpolate the previous field at the old position and multiply by $\sqrt{J_{\rm old}/J_{\rm new}}$. Use spacing $w/(pf)$, round the transported grid ends outward and set both ends to zero.

At $w=0.03,f=8$ take 256 steps of $1/8$. Compare against direct evaluation with eight Gauss points per cell. Four gave the same rounded relative field errors. At $p=16$ interpolation once from fresh final samples gave relative $L^2$ error 0.00665. Repeated interpolation gave 0.874 and lost 98.2% of squared norm. At $p=256$ repeated error fell to 0.00750 and loss to 1.48%. Dropping the curved term in direct evaluation preserved squared norm to roundoff yet gave error 0.680. In a pure translation control with $w=0.03125,p=16$ every shift aligned with the grid and repeated error matched fresh error at 0.0141.

At $p=16$ the curved case retained 617 grid points and averaged 64.7 microseconds per step. Computing the prescribed map parameters took 0.127 microseconds. For 4096 observations direct evaluation took 131 microseconds against 48 for interpolation. Checking the inverse on $128f+1$ uniformly spaced forward labels gave relative error below 1.80e-12. The test assumes the exact map is available throughout.

#### 352. How much does transverse diffraction change a moving packet?

In unit speed and density use longitudinal and transverse coordinates $s,y$ along $(0.8,0.6),(-0.6,0.8)$. Compare rigid translation ($q=0$) with paraxial spreading ($q=1/k$) using

$$
r=s-t,\quad z=w^2+iqt,\qquad
\phi=\frac{w}{k\sqrt z}\exp\left(ikr-\frac{r^2}{2(0.75)^2}-\frac{y^2}{2z}\right),\qquad
(p,u)=\Re(-\partial_t\phi,\nabla\phi).
$$

On a periodic square of side 24 evolve the same initial potential by Fourier factors $e^{-it|\xi|}$ and differentiate spectrally. The initial pressure already depends on the dispersion law. At time 8 the relative $L^2$ errors in the combined pressure and velocity agreed to the digits shown on grids of 768 and 1024 points per side.

| $(k,w)$ | Translation | Paraxial |
|---|---|---|
| $(32,0.25)$ | 0.931 | 0.0543 |
| $(64,0.25)$ | 0.669 | 0.0130 |
| $(64,0.125)$ | 1.107 | 0.0638 |

For the middle case the translated energy differed by only 0.0974% despite the field error. At $s=7$, sampling pressure at 1537 equally spaced times from 4 to 10 gave relative RMS of 0.747 and 0.711 at $y=0,0.5$ for translation and 0.00637 and 0.0111 for spreading. Median paraxial evaluation over five batches took 36.5 microseconds for 256 points and 106 ms for $768^2$ points along a line. The prepared Fourier reference took 67.2 ms for the whole coarse grid. Sparse queries benefit here. Narrowing the beam worsens the approximation even in homogeneous air.

#### 353. Can a narrow band recover the reflected wave from changing impedance?

In travel time coordinate $s\in[-0.5,0.5)$ choose $dx/ds=1+0.4\sin(2\pi s)$ and impedance $Z=e^{2gs}$ with $g=5$. Use $p=\sqrt Z(R+L)/2$ and $v=(R-L)/(2\sqrt Z)$. The two characteristic equations couple through the impedance gradient,

$$
R_t+R_s=-gL,\qquad L_t-L_s=gR.
$$

Start with $L=0$ and $R=F(s)=e^{-(s/\sigma)^2/2}\cos(2\pi ms)$ for $\sigma=0.023$. At $t=0.18$ each initial right coefficient at $k=2\pi n$ gives the pair of multipliers

$$
(\cos(\Omega t)-ikB,gB),\qquad
\Omega=\sqrt{k^2+g^2},\quad B=\sin(\Omega t)/\Omega.
$$

Compare a periodic transform of $8m$ samples with taking the real part of the propagated complex Gaussian using only $n=m+d$, $|d|\le W$, with coefficients $\sqrt{2\pi}\sigma e^{-(2\pi\sigma d)^2/2}$. Check the periodic reference independently on 1024 points for $m=40,160$ against the line solution

$$
(F(s-t),0)+\frac g2\int_{-t}^t F(s-z)
\left(-\frac{t+z}{r}J_1(gr),J_0(gr)\right)dz,\qquad r=\sqrt{t^2-z^2}.
$$

With 192 Gauss points all relative errors were below 3.06e-12. At 96 points the relative left field error exceeded 12 for $m=160$.

For $m=40,160,640,2560$ the fraction of $\int(R^2+L^2)\,ds$ in $L$ fell from 2.07e-4 to 4.83e-8. Pure translation missed all of it. Increasing $W$ from 24 to 48 reduced relative pair error from 7.27e-4 to below 5.61e-12. At 48 relative errors in $p,v$ weighted by physical distance and in $L$ over travel time were all below 3.05e-11. Median mode updates over five batches took 13.3–14.4 microseconds for 97 modes against 15.0–250 microseconds for the full real spectrum, excluding transforms and reconstruction. The fixed bandwidth relies on this envelope and constant logarithmic impedance gradient. The short run avoids appreciable wraparound.

#### 354. Can overlapping echoes share one phase?

Use Trial 350's driven cavity. On each flight fit the phase $p$ and complex envelope $u$ of $G=\Re(u e^{ip})$ separately with 24 Legendre modes, absorbing the mean sampled phase into $u$. Start with $p=\omega t$ and $u=(-1)^i/(1.08j_o)$ for launch $i$. At reflection compose both fits with the label map and multiply the envelope by $-0.92j_i/(1.08j_o)$.

At each wall group reflections by the eighth of a time unit containing the leading edge. Among outgoing legs numbered above 20, sort by the first degree phase coefficient divided by label width and pair neighbors. Require an intersection at least half as wide as the wider interval. If the sampled range of $q-p$ there is at most eight radians, replace $(p,u),(q,v)$ by $(p,u+ve^{i(q-p)})$ on the intersection. Keep the larger leg number and discard both exterior pieces.

Compare incident signals to backward tracing on Trial 350's 8192 late random times. With an experimental limit of 48 legs, mean step times over $[224,256]$ exclude observation. Counts cover the whole run through 256.

| $\omega$ | Pair rule | Merges | Peak packets | Worst relative RMS | ms per step |
|---|---|---|---|---|---|
| 1024 | Separate | 0 | 88 | 0.000517 | 1.24 |
| 1024 | Eight radians | 89 | 83 | 0.0155 | 1.68 |
| 65536 | Eight radians | 0 | 88 | 0.000526 | 1.73 |
| 65536 | Ignore phase | 277 | 66 | 0.0341 | 1.30 |

Repeat Trial 350's 48 omissions, retaining zero launches so pairing stays fixed. In both runs with merges every first crossing matched and sampled gaps stayed silent. Yet at 1024 seven omissions per wall had exactly zero difference on some eligible samples, up to 414 missing samples in one trace. At 65536 this rose to 18 per wall and 4919 samples. Intersection alone erases valid returns.

Without a leg limit the eight-radian rule at 65536 rejected all 25549 candidates and peaked at 620 packets with worst late error 1.47e-8. Keeping separate packets through 72, 96 and 128 legs gave errors 9.30e-6, 2.43e-7 and 1.48e-8 with peaks of 130, 173 and 224. This decay test gives no general cutoff or work guarantee.

#### 355. Can we integrate work without resolving every oscillation?

Audit Trial 350's separate launch maps with 24 modes through $T=16$. Use Trial 339's work and storage with Trial 345's signed defect. For each wall input including drive, actual output and final directional field, intersect every unordered pair of supports including self pairs. Integrate in time at walls and in label at storage. For amplitudes $A_i$ and launch times $s_i$, expand each square into terms

$$
(1-\tfrac12\delta_{ij}) A_i A_j
\left[\cos(\omega(s_i-s_j))+\cos(\omega(s_i+s_j))\right],\quad i\le j.
$$

Use symmetric products for mixed work terms. At nine equally spaced points on each overlap measure $D$, the maximum sum of absolute deviations of the two phases from their endpoint chords. Use $1+\lfloor\sqrt{D/L}\rfloor$ equal panels. On each panel scaled to $[-1,1]$ take the slope $b$ of each combined phase $\phi$ between the outermost of $m$ Gauss nodes. Project the weighted amplitude times $e^{i(\phi-bx)}$ onto $m$ Legendre modes there. Take the real part after applying

$$
\int_{-1}^1 P_k(x)e^{ibx}dx=2(i\,\mathrm{sgn}\,b)^k j_k(|b|),
$$

with spherical Bessel functions and the continuous limit at zero. This handles stationary differences without dividing by the phase derivative.

At $\omega=65536$ the absolute balance residual fell from 4.83e-8 to 1.87e-10 to 9.90e-13 for $(m,L)=(16,2),(24,1),(32,0.5)$. The last run integrated 48569 panels in 1.44 s. Port, motion and bulk work were -0.432171, 0.678741 and 0.103801. Subtracting the 2.95e-12 defect left 0.3503712 stored. Self pairs alone gave 0.3493719 and differences alone gave 0.3503568 despite balance residuals below 1e-12.

Check by summing fields before squaring on intervals split at every edge. Use 16 Gauss points per panel and subdivide to at most five radians by the largest absolute phase rate sampled at nine points. The five totals agreed within 1e-12 at 65536 in 10.64 s. At 1024 direct integration took 0.182 s against 0.275 s for the finest moments. Both methods reuse the same fitted maps and timings exclude their construction.

For the first stored pulse at $T=0.5$ subtract a copy shifted in phase by $d=10^{-7}(s-0.25)$ at $\omega=65536$. Integrating expanded terms separately on three panels with 32 nodes gave negative storage of -1.02e-16. Grouping the squared carrier as $2\sin^2(d/2)[1-\cos(2\omega s+d)]$ gave 2.37475e-18 within 4e-15 relative of direct integration of the factored signal on 8192 panels of order 16. Even full pair integration can lose cancellation in floating point.

#### 356. Can many beams share a Fourier band?

On a periodic square of side 24 with unit speed and density, set $H=\pi/12$, $K=244H$, $X=K+sH$, $B=yH$ and $\Omega=\sqrt{X^2+B^2}$. On integer indices $|s|\le48, |y|\le240$ sum the complex potential coefficients of Gaussian beams with transverse centers $m$ and weights $w_m$,

$$
a_{sy}=\frac{2\pi(0.75)(0.25)}{24^2K}e^{-(0.75Hs)^2/2}
\sum_m w_m e^{-[0.25H(y-m)]^2/2}.
$$

Pressure and velocity coefficients are $i(\Omega,X,B)a_{sy}e^{-it\Omega}$. In a frame translating at unit axial speed multiply by $e^{-i(\Omega-X)/8}$ per step. At time 8 restore the axial phase and measure relative Euclidean error across all three fields against the full spectrum. For equal beams at $\pm112$ the initial coefficients agreed with a $768^2$ transform within 2.16e-15 relative and 64 moving steps agreed with direct evolution within 3.06e-15.

Keep $|s|\le24$. For 4097 equally weighted centers evenly spaced from -8 to 8, $|y|\le72$ took 7105 modes with error 1.12e-5. For the distant pair at $\pm112$ that band gave 0.99994. The union of the two bands within 64 indices of each center gave 4.99e-5 with 12642 modes. Filling the gap gave 3.86e-5 with 17297 modes. Median updates over five batches of 1000 took 5.19 and 8.42 microseconds respectively, excluding projection and queries. On the filled band replacing $\Omega$ by $X+B^2/(2K)$ or $X+2XB^2/(4X^2+B^2)$ gave errors 1.69 and 0.159.

At time 4 place an equal-speed density jump from 1 to 3 at $x=4$. On the incident side add half the field mirrored about the interface with reversed normal velocity. On the other side multiply pressure by 1.5 and velocity by 0.5. For the distant pair on $768^2$ and $1152^2$ grids the full reference had zero sampled pressure and normal velocity jumps and energy agreed with incident energy within 3e-16 relative, weighting each interface trace by half. The two separate bands gave 4.99e-5 relative error in the energy norm on both grids. This prescribed plane reflection uses constant coefficients.

Weights matter even for nearby centers. Subtracting the beams at $\pm8$ left only 24.1% of their separately summed energy. At the center of $e^{iBz}-r e^{-iBz}$ the phase gradient $B(1+r)/(1-r)$ diverges as $r$ approaches one. A single local direction is unreliable near a node.

#### 357. What does automatic band selection guarantee?

Sum Trial 356's complex amplitudes before forming $M_{sy}=|\Omega a_{sy}|^2$. For each axis independently sort marginal sums in ascending order with stable ties. Discard the longest prefix costing at most $\epsilon^2\sum M/2$ and keep the Cartesian product of surviving indices. The union of discarded rows and columns costs at most $\epsilon^2\sum M$. Since $X^2+B^2=\Omega^2$ and free evolution preserves each magnitude, one selection bounds relative field error by $\epsilon$ throughout free propagation on this finite spectrum.

At $\epsilon=10^{-5}$ after 64 steps the near pair kept $y=-77$ through 77 and the distant pair kept $[-183,-42]$ and $[41,183]$. Their errors were 8.26e-6 and 8.67e-6. For 4097 nearby centers the 7104 complex amplitudes and step factors used 227328 bytes. Median projection, packing and step times over five batches were 27.7 ms, 324 microseconds and 3.42 microseconds against 25.6 microseconds per full step. Projection can dominate short runs.

Two counterexamples limit this guarantee.

- **Local pressure.** Use centers $(-134.7,-12.8,107.4)$ with weights $(1,-0.05i,5\times10^{-6})$. Global error was 8.80e-6. At $(7,7\times107.4/244)$ the reference peaked at 4.07e-6 in magnitude over 257 equally spaced times from 6 to 9. Relative pressure RMS error reached 1.04.
- **Repeated forcing.** Start with unit weighted amplitude at $(s,y)=(0,0)$. After each moving step inject $6\times10^{-6}$ in the same weighted norm at $(0,112)$ with phase advanced from time zero. Reselecting each time dropped every increment. Relative error reached 0.000384 after 64 steps and 0.001536 after 256. Cancelling the main mode after 64 steps raised relative error to one. The sum of discarded norms bounds absolute error under unitary propagation. Dividing the tolerance by the step count retained every increment in both longer runs.

#### 358. Can weak Fourier modes wait?

Apply Trial 357's selection at $10^{-5}$ and advance the selected modes every step. Keep every other amplitude in a rotating frame. At step $n$ since selection, with $\theta=(\Omega-X)/8$, read $b e^{-in\theta}$ and add forcing $f e^{in\theta}$ to $b$. Reconstruct all modes before reselection. This defers work while free propagation stays diagonal. It still stores the full spectrum.

For Trial 357's local pressure test, recover the spectrum after 48 steps and evaluate the same time series by exact phase advance. Relative RMS error fell from 1.04 for the selected modes alone to 2.53e-11. With 12288 selected modes out of 46657, amplitudes, indices and cached step factors occupied 1036434 bytes against 1493024 for direct stepping, excluding shared frequency grids. A step took 6.54 versus 22.4 microseconds, but a full pressure query took 1.67 versus 0.509 ms.

Repeat the weak injections for 4096 steps, reversing their sign on steps 1025 through 2048 and cancelling the main mode at 2112. With reselection every 64 steps the weak magnitude went from 0.006144 at 1024 to 1.62e-16 at 2048 and recovered to 0.012288 at 4096. Relative weighted field and energy errors at reselections stayed below 9e-15 against direct stepping.

Median elapsed times over five runs in ms include initialization and exclude projection and queries.

| Drive | Direct | Reselect every 64 steps | Every 512 |
| --- | ---: | ---: | ---: |
| Three beams, 4096 free steps | 94.3 | 139 | 39.2 |
| Weak injections, 4096 steps | 103 | 166 | 28.2 |

Adding a beam centered at 107.4 with weight $10^{-5}i$ to the three beams after every step required updating the entire residual. For 256 steps with reselection every 64, elapsed time rose from 13.0 ms direct to 261 ms despite relative field error below 2e-19.

#### 359. Can cell means preserve weak echoes?

Use Trial 350's launch maps with 24 coefficients. For density $A\cos(\omega s)\,ds/d\ell$, mark a packet weak when $|A|$ times the sum of absolute Legendre coefficients of $ds/d\ell$ is at most $\tau$. At each wall divide each eighth of a time unit into $m$ equal cells. Integrate arriving weak packets over clipped supports by differencing $A\sin(\omega s)/\omega$ at the edges, using the continuous limit at zero. Add the incoming cell integrals, multiply by $-0.92/1.08$ and divide by outgoing label width. Promote means above $1.25\tau$ in magnitude to constant packets and clear those cells. Reflect strong packets separately.

At $\omega=1024$ compare incident fields with backward tracing at 8192 uniform random times over $[248,256]$ using NumPy seed 350. Report the worse wall, peak array storage through time 256 and mean update time over the last 32 units excluding observation.

| Residual | Relative RMS | Peak packets | Bytes | ms per update |
| --- | ---: | ---: | ---: | ---: |
| No demotion | 3.40e-10 | 620 | 158944 | 1.85 |
| $\tau=0.01,m=16$ | 0.0110 | 67 | 20272 | 1.22 |
| $\tau=0.01,m=128$ | 0.00534 | 387 | 124224 | 1.80 |
| Same, promotion disabled | 0.00632 | 57 | 40512 | 1.17 |
| $\tau=0.001,m=16$ | 0.000932 | 82 | 23760 | 1.38 |

At $\tau=0.01,m=16$ audit Trial 338's balance through time 32. For reconstructed total outgoing density $g$ subtract the signed defect $\int c(a^2/j_o-j_o g^2)\,dt$ from supplied work. Split at packet and cell edges and use 16 Gauss points per subinterval. At $\omega=1024$ halving maximum width from $1/512$ to $1/1024$ gave the same net loss of 6.43e-5, yet 97 wall updates had defects below -1e-10. At $\omega=64$ widths $1/128$ and $1/256$ both gave **net gain** of 2.99e-4 with balance residual below 1.24e-13. Averaging only part of the field changes its interference with the rest and fails passivity.

At 1024 omit pulse zero and compare both runs at 4096 midpoints per unit through time 32. First arrivals matched the traced supports at both walls, but differences outside those supports crossed 1e-10 at time 21.3241 and peaked at 8.14e-4. Omitting pulse 40 instead gave less than 3.17e-12 outside support over this shorter echo history. First arrival alone misses the later leakage.

#### 360. When does wall motion shift pressure phase?

Trial 338 prescribes $u(t)$ independently of the walls. An open reflector in stationary air and a sealed gas have different mean flows. Use unit initial length, density, sound speed and cross section with $K=4\pi$.

For an ideal reflecting plane at $x=1+Vt$ in the prescribed transport model, launch and return times at the origin are $t-x$ and $t+x$. Fit the unwrapped phase of $e^{iK(t-x)}$ against return time for 4097 equally spaced hits from 2 to 10. The frequency ratio $(1-V)/(1+V)$ was 1.040816 for $V=-0.02$ and 0.960784 for $V=0.02$. For unit incident density magnitude the returned energy is the squared ratio times the return duration. Its change from incident energy agreed with Trial 338's motion work of 0.333061 and -0.307451 within 1.3e-14. This test prescribes the ambient air and omits piston flow.

For sealed isentropic ideal gas take $\gamma=1.4$, $\alpha=(\gamma-1)/2$, constant end speeds $V_L,V_R$, $L=1+(V_R-V_L)t$ and $\xi=(x-V_Lt)/L$. Start with affine mean velocity $V_L+\dot L\xi$, density $1/L$ and $c=L^{-\alpha}$. Linearize about that flow. For fractional density $q\cos(K\xi)$ and relative velocity $v\sin(K\xi)$ start at $(q,v)=(1,-i)$ in arbitrary small-signal units. With $h=\dot L/L$,

$$
\dot q=-Kv/L,\qquad \dot v=Kc^2q/L-hv,\qquad
E=\frac{c^2|q|^2+|v|^2}{4},\qquad
\dot E=-\frac h2(\alpha c^2|q|^2+|v|^2).
$$

Pressure amplitude $c^2q/L$ has normalized phase rate $-\mathrm{Im}(v/q)/L$ at fixed material coordinate. Compare with the instantaneous frozen frequency and separate wave work from mean compression work $\int-\dot L L^{-\gamma}/\gamma\,dt$ through time 10.

| End speeds | $c/L$ | Phase rate divided by $K$ | Wave work | Mean work |
| --- | ---: | ---: | ---: | ---: |
| 0.02, 0.02 | 1 | 1 | 0 | 0 |
| 0, -0.02 | 1.307049 | 1.306409 | 0.153525 | 0.166718 |
| 0, 0.02 | 0.803494 | 0.803972 | -0.098253 | -0.125594 |

For $\dot L\ne0$ match initial data with $z^\nu(H_\nu^{(1)}(z),\mathrm{sgn}(\dot L)cH_{\nu-1}^{(1)}(z))$ and its conjugate, where $z=Kc/(\alpha|\dot L|)$ and $\nu=1/(2\alpha)$. For translation use $e^{iKt}(1,-i)$. Doubling classical fourth-order Runge–Kutta steps from 1024 through 8192 reduced relative state error about sixteenfold each time to at most 1.19e-7. Final wave and mean work defects were below 2.33e-9 and 1e-12. Zero perturbation stayed silent even during compression. The affine initial flow excludes startup.

#### 361. Can rigid startup leave the air quiet?

Start Trial 360's sealed unit duct from rest. In the translating frame solve $p_t=-v_x$, $v_t=-p_x-\dot U$ with zero relative velocity at both ends. Set $U=0.01[R(t/T)+R((t-D)/T)]$, where $R(x)=x^4(35-84x+70x^2-20x^3)$ after clipping $x$ to $[0,1]$. Shift $v\pm p$ one cell along each characteristic, subtract the speed increment and reflect to enforce the end conditions. Use equal space and time steps $1/N$ for $N=64,128,256,512$.

At $x=1/4$ pressure and laboratory velocity stayed zero before time 0.25. Over four crossings after the ramps, pressure and relative velocity reversed sign every crossing. For odd $k/\pi$ from 1 to 1023 use $z=kT/2$, $\phi=k[t-(T+D)/2]$ and spherical Bessel function $j_3$. The reference sums velocity $A_k\cos\phi\sin(kx)$ and pressure $-A_k\sin\phi\cos(kx)$ with

$$
A_k=-\frac{4(0.02)}{k}\frac{105j_3(z)}{z^3}\cos(kD/2),\qquad E=\sum_k A_k^2/4.
$$

At $N=512$ the maximum probe error during coasting was below 1.33e-12 and absolute energy error below 3.06e-17. Relative energy $\int(p^2+v^2)\,dx/2$ tracked inertial work from $-\dot U$ and laboratory energy using $v+U$ tracked integrated $U[p(0)-p(1)]$ within 1e-15.

| Width $T$ | Delay $D$ | Peak coast pressure magnitude | Relative-frame energy |
| ---: | ---: | ---: | ---: |
| 0.25 | 0 | 0.0200 | 1.81e-4 |
| 1 | 0 | 0.0172 | 1.24e-4 |
| 2 | 0 | 0.0100 | 5.09e-5 |
| 4 | 0 | 0.000757 | 2.83e-7 |
| 8 | 0 | 0.0000689 | 2.35e-9 |
| 1 | 1 | 4.34e-18 | 2.09e-36 |

Two half ramps separated by one crossing cancel every excited odd mode through $\cos(kD/2)$. Pressure still reached 0.00859 during startup. Cancellation relies on this linear lossless duct's common travel time and symmetry.

#### 362. When can moving duct pulses share a history?

Use Trial 360's sealed affine flow with $r=\dot L=\pm0.002$. In material coordinates use travel time $\tau=\int_0^t c/L\,dt$, so $c=1-r\tau/5$, $b=c'/c$ and pressure is $c^7q$. Start with zero perturbation. At $\tau_i=i/2$ for $i=0,\ldots,511$ add $(-1)^i F^{(5)}(\xi-5/16)$ to velocity alone, where $F(z)=\cos(n\pi z)\cos^{12}(4\pi z)/(n\pi)^5$ for $|z|<1/8$ and zero elsewhere.

For this gas the half-integer Hankel solution has an exact traveling wave form. For each past kick sum the following profile into a period-two function $W$ at both centers $\tau_i\pm5/16$, merging identical centers by adding their three coefficients. With $D$ acting on the profile argument and $W_\pm=W(\tau+\xi)\pm W(\tau-\xi)$, use

$$
W_i(z)=\frac{(-1)^i}{2c_i^3}(D^2+3b_iD+3b_i^2)F(z),\qquad
q=-c^2(D^3-3bD^2+3b^2D)W_+,\qquad
v=c^3(D^3-bD^2)W_-.
$$

Expand the cosine power binomially for derivatives and project the kicks analytically onto Trial 360's modes with positive indices within 256 of $n$. Compare relative pressure and velocity trace norms at 1024 uniform random material positions and times in the first 0.48 travel units after the last kick (NumPy default generator, seed 362, times first). Errors stayed below 6.60e-11 at $n=64$ and 1.74e-8 at $n=20860$. At 16 such times project $q_k+i v_k/c$ using 65536 spatial midpoints. Maximum absolute phase errors across both rates and carriers were 2.34e-6 radians at index $n$ and 3.86e-8 at $n-2$. The high carrier's central mode fell to magnitude 0.00615. For the first 32 low-carrier kicks through $\tau=16$, integrating modal work with 256 Gauss points per interval and final energy with 4096 spatial midpoints closed the balance including kinetic jumps within 1.55e-14.

At $r=0.002$, $n=20860$ the periodic history needed eight centers (256 array bytes). Independent uniform delays in $[0,0.01]$ with seed 362 left 1024 centers (32768 bytes) and errors below 1.65e-8. Median build and 1024 field query times over seven runs were 0.101 and 1.04 ms for periodic kicks versus 0.163 and 173 ms with jitter. Exact merging depends on repeated travel phases.

#### 363. Does a small vent behave like a seal?

Use a separate spatially uniform barotropic chamber with reservoir density one, $\gamma=1.4$, neck length $\ell=0.1$, resistance $R=0.01$ and quadratic drag $K=0.5$. Start at mass $m=1$ and outward speed $u=0$. For area $A$, density $d=m/V$ and gauge pressure $p=(d^\gamma-1)/\gamma$, prescribe

$$
X=\cos(0.2t)-1,\quad V=1+0.0005[\cos(\pi\min(t,20)/20)-1]+\epsilon X,\quad
\dot m=-Au,\qquad \ell\dot u=\frac{d^{\gamma-1}-1}{\gamma-1}-(R+K|u|)u.
$$

Differentiate at $\epsilon=0$. For mass and speed derivatives $n,w$, set $B=d^{\gamma-2}/V$, $Z=n-dX$. Then $\dot n=-Aw$, $\ell\dot w=BZ-(R+2K|u|)w$ and $p_\epsilon=dBZ$. Integrate through 60 with DOP853, tolerances 1e-11 relative and 2e-14 absolute, sampling every 0.1.

| Area | Pressure at 20 | Pressure at 60 | Pressure derivative at 60 |
| ---: | ---: | ---: | ---: |
| 0 | 0.0010012 | 0.0010012 | 0.157 |
| 1e-6 | 0.0010009 | 0.0009995 | 0.155 |
| 1e-5 | 0.0009983 | 0.0009840 | 0.141 |
| 0.00025 | 0.0009293 | 0.0006211 | -0.195 |
| 0.001 | 0.0007332 | 0.0000302 | -0.963 |
| 0.004 | 0.0001974 | -0.0000188 | -1.647 |
| 0.04 | -0.0000425 | -0.00000572 | 0.0534 |

Halving the step cap from 0.2 to 0.1 changed pressure and derivative by less than 1.51e-14 and 1.88e-10. Centered differences at 1e-7 agreed within 5.35e-7. Mass, energy $V(p-d+1)/(\gamma-1)+A\ell u^2/2$ and tangent energy $(BZ^2+A\ell w^2)/2$ balanced within 2e-15, 1.19e-13 and 7.16e-11. Use input powers $-p\dot V$ and $\dot BZ^2/2-BZ(dX)^{\cdot}$ and subtract the respective drag and tangent damping powers.

Continuing at fixed volume by Radau for $\max(1000,100R/A)$ left absolute pressure below 2.38e-16 for every positive area. Linearizing at rest gives pressure per unit compression $H=s(\ell s+R)/[s(\ell s+R)+A]$. Taking $s\to0$ first gives zero, while closing first gives one. Fitting 512 samples of the periodic response at angular frequencies 0.05 and 0.2 agreed within 1.63e-11. At $A=0.004$ the gain rose from 0.148 to 2.236. This model omits spatial modes. One full Python sweep including checks took 5.27 s.

#### 364. What remains in a neck after closure?

Shift right and left pressure waves one cell per step $1/N$ in three fixed unit-speed ducts of lengths $(1,1/4,1/2)$ and areas $(1,A,1)$. Reflect at the chamber end and match the exterior load. For incident waves $a,b$ from left and right with areas $S,T$, gate conductance fraction $g\in[0,1]$ gives flow, reflected waves and loss power

$$
Q=\frac{2g(a-b)}{1/S+1/T},\qquad (a-Q/S,b+Q/T),\qquad (p_L-p_R)Q=2(1-g)(a-b)Q.
$$

Control only the chamber junction. Changing $g$ leaves neck area and stored waves intact. At $N=512$ launch $\sin^2(2\pi x)$ over the half unit adjoining the neck from either side. With both junctions open and $A=1,0.1,\ldots,10^{-5}$, first transmission at the opposite half-unit probe followed delay 0.75 and gain $4A/(1+A)^2$ in both directions.

For $A=0.01$ close abruptly from 0.25 to 0.875 during outward transmission. Flow fell from 0.01980 to zero without gate loss. Chamber excess mass 0.247525 drifted by less than 8.33e-17. Neck energy at closure was 0.003676 and outgoing pressure reached 0.01937 before reopening.

Start instead at unit chamber pressure and zero velocity. With constant $g$ decreasing from 0.1 to 0.0001, maximum departure from sealed chamber mass through time four fell from 0.00436 to 3.96e-6. For $g=R(t-0.25)-R(t-0.625)+R(t-1.25)$ with $R(x)=\sin^2[\pi\,\mathrm{clip}(4x,0,1)/2]$, doubling $N$ from 64 through 1024 reduced relative output error against averaged $N=8192$ samples from 4.73e-4 to 1.82e-6. Integrated loss approached 0.000794. Each duct's mass and total energy including escaped energy and gate loss balanced within 1e-12. The full sweep took 1.75 s. The gate models resistance without mechanical shutter work.

#### 365. Does mean pressure measure ringing?

Drive Trial 364's initially quiet ducts at $A=0.01$ by adding piston velocity $u=(2D/T)\sin^2(\pi t/T)$ to the returning wave for $0<t<T$, with stroke $D=10^{-4}$. Use fixed delays and midpoint samples at $N=256$ through time 512. For an open gate the table gives chamber mean pressure at stroke end, peak absolute mean and quarter-chamber probe pressures over the final 32 time units, all divided by $D$, and final stored energy divided by piston work.

| Duration | End mean | Late mean | Late probe | Energy fraction |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | 1 | 0.00585 | 4.65 | 0.631 |
| 8 | 0.695 | 7.91e-5 | 0.000352 | 7.81e-8 |
| 128 | -0.000979 | 1.96e-6 | 2.88e-6 | 9.59e-11 |

Sealing retained unit normalized mean and all work. The probe and exterior endpoint stayed silent before 0.25 and 1.75. Chamber and total mass defects stayed below 2.34e-16 and energy defects below 1.46e-19 including piston power $pu$ and outgoing power. For the shortest open stroke, increasing $N$ from 64 to 512 reduced relative output error against averaged $N=1024$ samples from 0.00370 to 4.35e-5.

For open-gate pressure at the neck exit per piston velocity write $C=\cos\omega$, $S=\sin\omega$, $c=\cos(\omega/4)$ and $s=\sin(\omega/4)$. Compare the distributed and compact responses

$$
H=[Cc-Ss/A+i(Sc+ACs)]^{-1},\qquad H_{\rm compact}=[1+i\omega-\omega^2/(4A)]^{-1}.
$$

At angular frequencies 0.02, 0.19665225 and 3.15154073 the respective gain pairs were 1.010 / 1.010, 5.087 / 5.014 and 70.89 / 0.00404. With $N=4$ the last 64 units of 160000-unit cosine drives of amplitude 1e-8 matched the distributed prediction within 2.36e-9 after normalization. The full sweep took 10.26 s. A short stroke can leave strong local waves after the mean relaxes. This linear piston test keeps geometry fixed and does not couple Trial 362's moving gas to Trial 363's nonlinear vent.

#### 366. How does the exterior affect a moving chamber?

Start three quiet ducts of lengths $(1,1/4,1/2)$ and areas $(1,A,1)$ with $A=0.01$, unit density and unit sound speed. Prescribe piston displacement $s=DR(t)$ with $D=0.01$, $y=\mathrm{clip}(t/2,0,1)$ and $R=y^4(35-84y+70y^2-20y^3)$. For smooth isentropic flow use

$$
z=5(c-1),\quad w_\pm=u\pm z,\quad \rho=c^5,\quad p=(c^7-1)/1.4,\quad H=z+0.1z^2+u^2/2.
$$

Transport $w_\pm$ at $u\pm c$. In chamber coordinates $x=s+(1-s)\xi$ use speeds $(u\pm c-(1-\xi)\dot s)/(1-s)$. Set $u=\dot s$ at the piston and $w_-=0$ at the outlet. At each stage retain both incident characteristics and match mass flow $F=S\rho u$ for area $S$ and head $H$ by five Newton iterations from zero velocities. Use third-order upwind-biased differences, classical RK4 with step $1/(2N)$ and $N$ intervals per initial unit length. The imaginary part for $D+i10^{-24}$ divided by $10^{-24}$ gives the stroke derivative.

Sample every 1/32 through time four. Triples below follow the moving probe at $\xi=1/4$, current chamber mean and exterior endpoint. Relative errors use time-series Euclidean norms unless stated otherwise. At $N=512$ peak absolute pressures were (0.01751, 0.01004, 0.000756). Relative changes from 256 against 512 were (3.30e-6, 2.27e-8, 4.11e-6) in pressure and (3.91e-6, 2.55e-8, 4.49e-6) in its derivative. Centered differences at $N=128$ with offset 1e-6 agreed with the derivative within 2.52e-11 relative. The complex runs took 0.165 to 2.82 s doubling $N$ from 32 to 512.

Compare Simpson integrals of $\rho$ and $\rho H-p$ in each duct against stage-integrated fluxes $F,FH$ and piston power $p\dot s$. At 512, maximum mass and energy defects were 4.32e-11 and 1.32e-11, with derivative defects 4.21e-9 and 2.68e-9. Work was 8.20e-5 and 7.51e-7 escaped. Junction mismatches in flow and head stayed below 1.4e-17 and peak Mach number was 0.111.

Subtract a run with exterior area $A$, removing the second reflection. At time four the probe difference was -0.001424 and its derivative -0.14136. Before the nominal return at 2.25 the peak pressure difference fell from 1.85e-8 to 8.63e-11 between 128 and 512. This tests feedback through ideal lossless junctions with prescribed motion. The exterior is an outgoing duct. Free-space spreading, separation at area changes, shocks and solid reaction dynamics remain untested.

#### 367. Does the wave arrive on time?

For the exact linear response per stroke let $Z$ delay by 1/4 and $r=(1-A)/(1+A)$. Expand the following causal series through $Z^{16}$ and apply them to $\dot R$.

$$
G=(1-r^2 Z^2-r Z^8+r Z^{10})^{-1},\qquad
(f,b,e)=G(1-r^2 Z^2,\ r Z^4(1-Z^2),\ (1-r^2)Z^7).
$$

The probe sums chamber waves $f,b$ delayed by 1/4 and 3/4 respectively. Integrate their sum over the preceding unit of time for the mean. The endpoint receives $e$. Probe and endpoint vanish through 0.25 and 1.75. With $A=1$ the endpoint gives the pure delay. Gauss integration of orders 7 and 12 on intervals of 1/32 balanced linear mass and energy within 5.2e-16.

At $N=512$ Trial 366's derivative at rest differed from this reference by (1.12e-6, 2.99e-9, 1.42e-6) relative. For finite motion, comparing $p/D$ to the same reference gave (3.13%, 1.20%, 1.52%) at $D=0.01$ and (3.37e-6, 1.18e-6, 2.09e-6) at $D=10^{-6}$. The moving stroke derivative itself differed from the rest derivative by (6.17%, 2.37%, 3.03%) relative to the moving result.

Check the nonlinear direct wave separately through time 1.5. Solve for emission time $\tau$ by 12 fixed-point iterations starting at $t-x_p$ and evaluate pressure with $z=\dot s(\tau)$.

$$
x_p=1/4+3s(t)/4=s(\tau)+(t-\tau)[1+1.2\dot s(\tau)].
$$

At $D=0.01$ arrival is 0.250046824. From $N=32$ to 512 the maximum absolute pressure error fell from 2.12e-6 to 8.32e-9 and derivative error from 2.13e-4 to 8.33e-7. The pressure error peaked at 0.25, still before arrival. At 512 the endpoint reached 2.76e-11 before 1.75 and 1.40e-9 at 1.75. Refinement reduces numerical precursors. The discrete march fails strict wavefront causality.

#### 368. How much air can be treated as uniform?

Replace the first length $L>D$ by uniform gas with $V=L-s$, initial mass $m=L$, density $m/V$ and Trial 366's pressure law. Keep linear delay lines of lengths $1-L,1/4,1/2$. For incident pressure $b$ at the gas and adjoining area $S$, solve at the midpoint for outward velocity $u$ and send $b+u$.

$$
\dot m=-Su,\qquad ((m/V)^{0.4}-1)/0.4=2b+u+k_g u|u|.
$$

For $L=1$ use $S=A,k_g=k$. Otherwise use $S=1,k_g=0$ and solve $(1+A)u_n+ku_n|u_n|=2(a-b_n)$ at the neck entrance for incident chamber and neck pressures $a,b_n$. Send $a-Au_n$ and $b_n+u_n$ back into their respective ducts. Match linear pressure and volume flow at the exit. Differentiate the midpoint equations and cubic interpolation at the moving probe, including the changing delay. Weight the mean by current lengths.

With $k=0.5,L=1/8$ and step 1/1024, mass and energy defects stayed below 2.76e-16 and 1.93e-13 including loss $Ak|u_n|^3$ and escape. Against step 1/4096 the largest absolute pressure and derivative differences were 8.39e-9 and 8.35e-7. Median elapsed times over five runs through time four were 16.5, 33.5 and 66.1 ms at 256, 512 and 1024 steps per unit. These timings cover different physics and sampling costs from Trial 366.

For a lossless comparison set $k=0$ at 1024 steps per unit. Each entry gives maximum absolute trace difference divided by the corresponding reference peak, in percent. Use Trial 367 for the rest derivative and Trial 366 at 512 for finite motion.

| $L$ | Rest derivative | Moving pressure | Moving stroke derivative |
| ---: | ---: | ---: | ---: |
| 1 | 46.6, 1.05, 22.2 | 46.7, 1.19, 22.2 | 46.8, 1.38, 22.5 |
| 1/8 | 3.80, 0.0549, 2.17 | 3.75, 0.361, 2.46 | 3.62, 0.705, 3.65 |
| 1/64 | 0.0726, 0.000918, 0.0435 | 1.15, 0.311, 1.69 | 2.21, 0.656, 3.34 |

Uniform gas removes $L$ from the endpoint delay even as the time step tends to zero. At angular frequency 3.15154073 the linear neck exit gains for these lengths were 0.00449, 0.703 and 69.44 against 70.89 distributed. Shortening the uniform region recovers linear travel time and resonance progressively. The remaining lines still propagate at fixed speed and omit nonlinear transport.

#### 369. What does a moving probe detect before arrival?

Perturb Trial 366 independently by replacing $s$ with $s+\epsilon q$, where $y=2\,\mathrm{clip}((t-0.6)/0.4,0,1)-1$ and $q=0.4[3/(20(8/9)^4)](1-y^2)^5$. This returns to zero displacement with peak speed one per unit perturbation. Differentiate at $\epsilon=0$ by complex step. Sample every 1/256, also recording $-w_-/2$ at the probe and piston as returning characteristics. These coincide with returning pressure only in the linear limit.

All five derivatives vanished through 0.6. Trial 367's direct-wave equation with $\tau=0.6$ predicts arrival at 0.849341754. Differentiating that equation gives a contribution from the probe moving through the existing field even before the pulse arrives. With $v=\dot s(\tau)$ and $a=\ddot s(\tau)$ this contribution is

$$
\frac{(1+0.2v)^6 a\, 0.75q(t)}{-1-0.2v+1.2(t-\tau)a}.
$$

It peaked at 0.001369 through time 1.5. After subtracting it, maximum pre-arrival response fell from 0.00265 to 5.52e-6 as $N$ doubled from 128 through 1024. Leaving a 0.02 margin reduced the latter to 1.70e-9. Relative error against the full direct derivative through 1.5 fell from 0.00425 to 1.05e-5. At 256 centered differences with offset 1e-6 agreed within 1.01e-9 relative across all channels.

At 1024 probe and endpoint pressure derivatives ranged from -1.014 to 1.023 and -0.04084 to 0.04118. Replacing the moving background by rest gave relative differences of (48.4%, 1.43%, 43.5%) in the pressure derivatives and (52.3%, 60.2%) in the two returning characteristics. Before 2.25 the latter still reached 7.65e-7 and 3.92e-7, nearly unchanged from 512. The direct-wave check ends before reflections and cannot classify these later signals by itself.

At time four the derivatives of piston work and escaped energy were -3.430e-4 and +3.156e-6. The total energy balance derivative closed within 8.93e-10. Signed changes in work include interaction with the existing wave and do not measure the energy of an isolated pulse.

#### 370. How accurately can we trace characteristic feet?

Repeat Trial 369 with step $h=1/N$. Backtrack each physical destination to the previous moving grid. For sign $\sigma=\pm1$ carry $w_\sigma$ unchanged from the foot and write $b=w_{-\sigma}$. The opposite wave changes the speed along this path. With subscripts 0 and 1 for foot and destination, use

$$
x_0=x_1-h\left[\sigma+0.6w_\sigma+0.2(b_0+b_1)
+\frac{h}{12}(a_0-a_1)\right],\qquad
a=0.8\sigma c\,\partial_x b.
$$

Here $a$ is the derivative of the ray speed along the ray. Start one grid interval upstream and iterate four times. Fit quartics on five old points centered one interval upstream where possible, keeping each stencil in its duct. Apply Trial 366's boundary conditions to the provisional destination values before estimating destination gradients and again after final interpolation.

Use $(N,7N/32,N/2)$ intervals. The neck spacing $8h/7$ leaves room for faster rays. Even so, a foot next to a boundary extended up to 0.0144 grid intervals beyond its stencil. Check each duct by Simpson integration of stored mass and energy against time integrals of $F$, $FH$ and piston power. With the original $N/4$ neck intervals at 1024 the peak neck mass derivative defect was 2.74e-4 and the total energy derivative defect was 3.50e-5 despite similar outlet traces. The wider spacing reduced these to 1.45e-11 and 1.40e-12. The largest mass derivative defect across all ducts was 7.20e-11.

Compare probe pressure derivatives with Trial 369's direct solution through 1.5. Sample at $1/\min(N,256)$. The early column gives maximum absolute error before 0.849341754 including the probe motion in the reference. Times cover one complex run through time four.

| $N$ | Relative error | Early error | Tracing (s) | Trial 369 RK4 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 8.24e-6 | 2.42e-6 | 0.55 | — |
| 256 | 6.84e-7 | 6.33e-7 | 1.40 | 1.57 |
| 512 | 3.68e-8 | 3.22e-8 | 4.45 | 3.28 |
| 1024 | 2.52e-9 | 3.64e-10 | 16.67 | 7.08 |

At 1024 the largest relative derivative difference from RK4 over all five channels was 1.07e-4 at the outlet. The two returning peaks before 2.25 persisted at 7.65e-7 and 3.92e-7. Interpolation limits onset tests. At rest with $N=256$ the outlet derivative peaked at 7.72e-15 before 2.25 but 1.63e-6 through 2.34765625, the last sample before the exact arrival at 2.35.

#### 371. Why does the return change before the pulse comes back?

An older reflected wave crosses the outgoing disturbance. Its invariant stays fixed while its arrival time changes. To isolate this effect, construct a characteristic net independently of both grid marches. Label outgoing chamber rays by piston emission time $\tau$ at spacing $1/n$ through time two. Before the first return they carry $f=2\dot s(\tau)$ with Trial 369's perturbation. Follow the reflected rays from labels through 0.6, whose incident values are unchanged.

Intersect successive segments using $\Delta x=\lambda_\pm\Delta t$ with $\lambda_+=1+0.6f+0.4b$ and $\lambda_-=-1+0.4f+0.6b$ for $b=w_-$. Average the opposite invariant across each segment. At the piston impose $f=2\dot s-b$. Use the same junction solve in a second net for the neck, interpolating its returning invariant by cubic spline onto chamber junction times. Start with zero feedback and repeat four times. At $n=2000$ the final maximum change was below 8e-18.

The first reflected ray met the pulse front near $(x,t)=(0.703589,1.296907)$. Neck feedback began at 1.500573. The pulse front reached the chamber junction at 1.591508, left the neck at 1.836782 and reached the outlet at 2.336627 using the transmitted simple wave speed in the last duct.

For arrival time $T$ at a fixed ray label, differentiate by complex step $10^{-24}$. Spline the background return $B=-b/2$ and timing derivative against background arrival time. At fixed observation time the predicted change is $-B'(t)\partial_\epsilon T$, zero before the first return. Compare with Trial 369 at 1024 on samples before 2.25.

| Observer | First return | Pulse front reflected back | Peak predicted change | Maximum absolute discrepancy |
| --- | ---: | ---: | ---: | ---: |
| Moving probe | 1.746255 | 2.331848 | 7.655e-7 | 1.93e-10 |
| Piston | 1.993990 | 2.577944 | 3.921e-7 | 2.05e-10 |

Doubling $n$ from 1000 to 2000 changed the predictions by at most 1.92e-12. At rest the timing derivative was below 5.45e-18 in magnitude. This accounts for the early signal only while the reflected labels retain their background values and the smooth rays remain ordered.

#### 372. Do acoustic null labels decouple the waves?

[Trial 302](radiation.md#302-can-a-reversing-slit-give-an-exact-work-test) maps a reversing slit conformally and [Trial 307](radiation.md#307-can-a-slit-reverse-with-varying-proper-acceleration) uses separate cone frames. Test a narrower question in one spatial dimension. If the acoustic rays are straight in new coordinates, can each tangent wave propagate by a shift and a weight alone?

Take affine expansion $x=L\xi$, $L=1+Ht$, $H=0.6$, $u=H\xi$, $\rho=L^{-1}$ and $c=L^{-1/5}$. Set $\beta=H/5$ and $s=\int_0^t c/L\,dt=(1-c)/\beta$. The acoustic null labels $\xi\mp s$ are constant along the two background ray families. At $t=1$, $s=0.747649154$.

For a Fourier perturbation proportional to $e^{ik\xi}$ with $k=\pi$, let $v,z$ denote the perturbations of velocity and $5(c-1)$. Start with $v=z=1/2$. Removing phase and common amplitude from the linearized invariants leaves

$$
v\pm z=c^3 e^{\mp iks}h_\pm,\qquad
\frac{dh_\pm}{ds}=-\frac{2\beta}{c}e^{\pm 2iks}h_\mp.
$$

Integrate by RK4 on equal steps in $s$. For an independent reference combine $z=c^{7/2}Z_{5/2}(kc/\beta)$ for $Z=J,Y$ to match the initial data, with $v=-(dz/ds+\beta z/c)/(ik)$. Compare both invariants together and pressure $c^6\Re z$ at $\xi=0$ by relative sampled norms. For $E=(|v|^2+|z|^2)/4$ check the maximum cumulative balance error divided by initial energy using Simpson integration of

$$
\frac{dE}{ds}=-\frac{H}{2c}(|v|^2+0.2|z|^2).
$$

| 2048 steps | Field error | Pressure error | Peak $\lvert v-z\rvert$ | Final energy fraction | Balance error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase alone | 0.174 | 0.103 | 0 | 1 | 0.564 |
| Phase and $c^3$ | 0.0590 | 0.0748 | 0 | 0.56893 | 1.22e-15 |
| Coupled | 2.53e-15 | 2.56e-15 | 0.06595 | 0.57271 | 6.49e-15 |

The coupled field error fell from 1.53e-7 to 9.67e-9 on refining 16 steps to 32. The weighted shift satisfies the scalar energy check yet misses the entire backward component. Straightening the rays preserves coupling in this expanding gas. This single mode tests bulk propagation without a slit, junction or reflecting boundary.

#### 373. Can one crossing integral recover the missing wave?

On a periodic right-going simple wave label the rays by $a$, with $c(a)=1+0.04\sin a$, velocity $5(c-1)$ and $x=a+(6c-5)t$. Write $F=10(c-1)$ and $J=x_a=1+0.6F't$. Through $t=2$, $J\ge0.52$. The left-going tangent invariant $b$ is transported independently. The right-going perturbation $p$ starts at zero and is driven by $b$. With $G'=c^2$ the solution is

$$
G(d)=G(a)+2c(a)^3t,\qquad b=\cos(kd),\qquad
p=-\frac{0.4F'(a)}{2Jc(a)^3}\int_a^d c(q)^2\cos(kq)\,dq .
$$

Use 1024 uniform labels on $[0,2\pi)$ and four Newton iterations from $a+2t$ on the unwrapped axis. The maximum foot residual was below 1e-14. Compare time midpoint quadrature with a Filon rule that integrates the cosine against the linear interpolant of $c^2$ between successive feet. The reference integrates the finite trigonometric expansion exactly. Errors are relative sampled norms weighted by $J$.

| $k$ | Equal steps | Midpoint error in $p$ | Filon error in $p$ | Filon error in both invariants |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 64 | 0.00146 | 1.79e-5 | 4.99e-7 |
| 64 | 16 | 18.7 | 2.99e-4 | 3.86e-7 |
| 64 | 64 | 1.24 | 2.34e-5 | 3.02e-8 |
| 64 | 1024 | 0.00261 | 6.11e-8 | 7.91e-11 |

At $k=64$ and 64 steps, computing both fields took 9.99 ms by midpoint, 8.66 ms by Filon and 5.22 ms by the exact primitive in single runs. Omitting the source entirely gave only 0.00129 combined error. The small combined error hides complete loss of the generated wave. This triangular solve relies on one constant background invariant and ordered rays.

#### 374. Does a shear wave feed back into sound?

In uniform gas with unit sound speed and mean velocity $(2y,0)$ take a Kelvin mode $e^{ik(x+ry)}$, $r=1-2t$, $0\le t\le1$. For velocity amplitudes $u,v$ and pressure amplitude $z$ integrate

$$
(\dot u,\dot v,\dot z)=(-ikz-2v,-ikrz,-ik(u+rv)),\qquad
(u,v,z)_0=(1/\sqrt2,1/\sqrt2,1)/2 .
$$

Resolve velocity along and across the wavevector as $a=(u+rv)/d$, $b=(v-ru)/d$, $d=\sqrt{1+r^2}$. Put $w=\sqrt{d/\sqrt2}$, $s=\int_0^t d\,dt$, $a\pm z=w e^{\mp iks}h_\pm$ and $B=w^2 b$. Then

$$
\dot h_\pm=\frac{e^{\pm iks}}{d^2}\left(-4B/w^3-r e^{\pm iks}h_\mp\right),\qquad
\dot B=w^3(e^{-iks}h_++e^{iks}h_-).
$$

Compare RK4 over 8192 steps at $k=\pi$ against direct DOP853 with relative tolerance 5e-14 and absolute tolerance 5e-16. Check potential vorticity $P=ikdb+2z=1$ and $E=(|u|^2+|v|^2+|z|^2)/4$ using cumulative Simpson integration of $\dot E=-\Re(\bar u v)$. Report relative field norms and peak balance defects scaled by initial energy.

| Evolution | Field error | Energy defect | Peak PV drift |
| --- | ---: | ---: | ---: |
| Freeze $h_\pm,B$ | 0.799 | 1.61e-15 | 1.96 |
| Keep acoustic coupling only | 0.779 | 2.25e-14 | 2.02 |
| Evolve $B$ without feedback | 0.697 | 1.14 | 1.70e-14 |
| Full coupling | 1.60e-14 | 6.05e-15 | 2.72e-15 |

Either scalar check alone can pass a wrong solution. Full coupling generated peak transverse velocity 0.343 and peak $|a-z|=0.493$. At $k=64\pi$ and 1024 steps the transformed field error was 4.39e-8 against 0.00309 for direct RK4. Relaxing the reference relative tolerance to 1e-12 changed the fields by 3.19e-13 at $\pi$ and 8.43e-12 at $64\pi$. Differences below that scale are unresolved.

#### 375. How far can two changes of basis separate the carrier?

Return to Trial 372 on $0\le s\le L=0.747649154$ using the unrounded endpoint $(1-1.6^{-1/5})/\beta$. Divide the two invariants by $c^3$ to get $(U,V)$ starting at $(1,0)$. For $q=2\beta/c+0.04\sin(\nu s)$ the generator is $A(k,-q)$ where

$$
A(w,r)=\begin{pmatrix}-iw&r\\r&iw\end{pmatrix},\qquad
T_\eta(x)=I\cosh(x/2)+\begin{pmatrix}0&\eta\\\bar\eta&0\end{pmatrix}\sinh(x/2).
$$

Set $\theta=\operatorname{atanh}(q/k)$, $w=\sqrt{k^2-q^2}$, $r=\theta'/2$, $\psi=\operatorname{atanh}(r/w)$. In the basis $T_i(\theta)T_{-1}(\psi)$ the generator becomes $A(\sqrt{w^2-r^2},\psi'/2)$. This requires $|q|<k$ and $|r|<w$. For step length $h$ take generators at the two Gauss nodes in increasing order. Apply the exponential of their weighted sum with weights $h(1/4\pm1/(2\sqrt3))$, then repeat with reversed weights. Transform the initial data into this basis and restore at each output.

Compare relative errors in pressure proportional to $c^9\Re(U-V)$ and the weak invariant $c^3V$. For $\nu=0$ compare with Trial 372's Bessel solution. Across 201 logarithmically spaced $k/\pi$ from 1 to 100000 with 128 intervals and interior nodes jittered uniformly by up to 0.45 steps (NumPy default generator, seed 375), maxima were 2.61e-10 and 4.69e-10 respectively. At $100000\pi$ on the uniform grid the weak error fell from 0.00113 without the basis changes to 3.47e-10 with them, taking 0.249 and 0.305 ms respectively. These are sampled errors on sparse outputs.

For $\nu=7$ and $k=1000\pi$ the 128-step weak error was 7.20e-9 against DOP853 at relative tolerance 1e-13. At $k=128\pi/L$ and $\nu=2k$ the same step count missed the resonant transfer with weak error 0.428 despite peak drift of just 3.78e-15 in $|U|^2-|V|^2$. Refining to 4096 steps reduced the weak error to 5.04e-7 and raised the median march time from 0.287 to 6.82 ms. The remaining coupling can itself oscillate on the carrier scale.

#### 376. Can potential vorticity eliminate the transverse unknown?

In Trial 374 substitute $b=(1-2z)/(ikd)$ and set $z=wY$. Derivatives in acoustic time $s$ give

$$
Y_{ss}+(k^2+Q)Y=\frac{4}{d^4w},\qquad Q=\frac{10+3r^2}{d^6},\qquad
a=\frac{iw}{k}(Y_s-rY/d^3).
$$

Evaluate $s=[D(1)-D(r)]/2$ with $D(r)=(rd+\operatorname{asinh}r)/2$. Fit degree $n$ Chebyshev polynomials in $2t-1$ by least squares on $2n+1$ Lobatto points. Fit a particular solution to the forced equation and a complex envelope $A$ to $A_{ss}-2ikA_s+QA=0$ with $A(0)=1$. Add multiples of $Ae^{-iks}$ and its conjugate to the particular solution to match initial pressure and longitudinal velocity. Recover both velocity components algebraically.

Against Trial 374's direct reference on 32769 uniform times, degree 24 gave the following relative errors. Timings are local medians. The last two columns use identical output grids, choosing the first power-of-two RK4 step count from 16 with field and $a-z$ errors at most 1e-7 and 1e-5.

| $k/\pi$ | Field | $a-z$ | Fit (ms) | Matched samples | Fit and output (ms) | Transformed RK4 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.72e-10 | 2.98e-10 | 0.284 | 65 | 0.419 | 1.85 |
| 8 | 3.25e-9 | 2.94e-7 | 0.283 | 257 | 0.462 | 7.35 |
| 16 | 4.37e-10 | 6.01e-8 | 0.292 | 513 | 0.534 | 14.8 |
| 64 | 4.96e-12 | 1.19e-9 | 0.312 | 2049 | 0.888 | 58.4 |
| 256 | 2.15e-12 | 2.07e-10 | 0.336 | 8193 | 5.25 | 239 |

At $256\pi$ the reference tolerance change shifted the field by 3.37e-11, larger than the measured discrepancy. Reconstructing all 32769 samples alone cost 21.1 to 22.0 ms across the sweep. The cheap global fit assumes known shear and phase throughout the interval. PV conservation now follows by construction.

#### 377. Can Fourier modes capture resonant transfer?

For Trial 375 take $k=N\pi/L$, $\nu=2k+\delta$, $\delta=2\pi j/L$. Remove the carrier by writing $(U,V)=(e^{-iks}H_+,e^{iks}H_-)$. The coupling $H_+'=-q e^{2iks}H_-$ now has a slowly varying term even at exact resonance. Write $H_\pm=\sum_{\ell=-m}^m H_{\pm,\ell}(s)e^{2i\ell ks}$, $R=-0.02i e^{i\delta s}$ and $q_0=2\beta/c$. With missing indices set to zero,

$$
(\partial_s+2i\ell k)H_{+,\ell}
=-\bar R H_{-,\ell}-q_0H_{-,\ell-1}-R H_{-,\ell-2}.
$$

Swap signs on the component labels, conjugate coefficients and reverse index shifts for the other right-hand side. Start with only $H_{+,0}=1$. On each iteration evaluate both sources from the previous iterate. Invert the shifted Chebyshev differentiation matrices at $n$ Lobatto nodes for nonzero modes. Integrate the zero mode from zero and adjust its constant so the mode sum starts at $(1,0)$.

Compare on 4097 uniform samples with DOP853 at relative tolerance 1e-13 and absolute tolerance 1e-15. The last column includes solving and reconstructing all samples.

| $N$ | Detuning $j$ | Nodes, cutoff, iterations | Pressure error | Weak error | Total (ms) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 128 | 0 | 12, 3, 7 | 1.50e-12 | 2.36e-13 | 1.98 |
| 1024 | 0.1 | 12, 3, 7 | 1.25e-11 | 3.06e-12 | 1.75 |
| 128 | 2 | 18, 4, 9 | 2.50e-10 | 1.34e-7 | 2.78 |
| 128 | 8 | 18, 4, 9 | 6.09e-4 | 1.17 | 2.48 |
| 128 | 8 | 52, 4, 9 | 6.30e-10 | 9.97e-10 | 5.49 |

At exact resonance in the first row the median solve alone took 0.280 ms and the solve with 129 outputs took 0.371 ms. Relaxing the reference tolerance tenfold shifted pressure and weak traces by 1.37e-11 and 1.95e-12, limiting the accuracy claim. The slow polynomials must resolve detuning. At low carrier frequency even joint refinement can fail. For $N=1$, $j=0.5$ the weak error rose from 1.06e-8 at $(12,3,7)$ to 0.0214 at $(18,4,9)$. These tests cover prescribed smooth bulk modes and establish no general convergence guarantee.

#### 378. Can samples reveal the modulation?

Give the solver $k=N\pi/L$ and point access to $q$, withholding the modulation amplitude and detuning from Trial 377. Here $\beta=0.12$, $L=(1-1.6^{-0.2})/\beta$ and $q=2\beta/(1-\beta s)+A\sin((2k+2\pi j/L)s)$. Fit real $Q$ and complex $R$ in $q=Q+2\Re(R e^{2iks})$ by real least squares with $n$ Chebyshev coefficients per real component. Try $n=10,18,32,52$ in order. With NumPy's default generator seeded at 378 per case, draw 128 uniform validation points on $[0,L]$ first, then one uniform point per equal bin in $8n$ bins for each fit. Accept the first maximum validation residual below 1e-10.

Classify as smooth if $\max |R|<10^{-10}$ on 257 uniform points. Otherwise report the change in unwrapped phase divided by $2\pi$. This estimates $j$ for a single tone. The solve uses the fitted envelopes directly in Trial 377 with $(n+4,4,9)$ and rejects $N<2n$. Against the same DOP853 reference and 4097 outputs, local median times include detection in the total. The amplitude was 0.04 except for the smooth control.

| $N$ | Detected shift | $n$ | Pressure error | Weak error | Detection (ms) | Total (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Smooth | 10 | 1.65e-12 | 2.02e-12 | 0.332 | 3.69 |
| 128 | 0 | 10 | 1.50e-12 | 2.06e-13 | 0.383 | 3.62 |
| 128 | 0.1 | 10 | 1.50e-12 | 3.87e-13 | 0.401 | 3.66 |
| 128 | -0.5 | 18 | 1.53e-12 | 9.77e-13 | 0.957 | 4.84 |
| 128 | 2 | 32 | 1.52e-12 | 1.83e-12 | 2.25 | 7.22 |
| 128 | 8 | 52 | 1.01e-10 | 6.67e-10 | 5.32 | 12.5 |
| 1024 | 0.1 | 10 | 1.25e-11 | 3.04e-12 | 0.437 | 3.00 |

At $(128,0)$ the oscillation was below 5.1e-15 at all 129 uniform output points. Assuming smooth coupling from those samples gave weak error 0.977 despite invariant drift of only 2.33e-15. With independent sampling the endpoint reflection $-V/\bar U$ of magnitude 0.01493 had absolute error 4.97e-14. The detector rejected $(128,16)$ with final validation residual 2.19 and $(1,0.5)$ for low carrier. Finite validation cannot exclude hidden bands. Phase winding can also lose meaning near envelope zeros.

#### 379. What does a moving chamber graph miss?

Use Trial 370 as a one-dimensional proxy for feedback through the piston, chamber, neck and outlet. Keep its background stroke. With Trial 369's $y$ replace the perturbation by $q=(1-y^2)^5\sin(0.2\omega y)/\omega$, $\omega=40\pi$. Trace the background once, carrying the last entry time $\tau$ along each characteristic and resetting it to the current time at inflow. Fit cubic splines in arrival time for each delay map, the background fields and the junction Jacobians from complex steps. For each directed edge use

$$
D(t)=\tau'(t)\frac{[(\lambda_\sigma-v_{\rm grid})c^2]_{\rm entry}(\tau(t))}
{[(\lambda_\sigma-v_{\rm grid})c^2]_{\rm exit}(t)},\qquad
\delta w_{\rm exit}(t)=D(t)\delta w_{\rm entry}(\tau(t)).
$$

Here $\lambda_\sigma=\sigma+0.6w_\sigma+0.4w_{-\sigma}$. At the piston emit $2\dot q-\delta w_--q\partial_x(w_++w_-)$. At each junction scatter both incoming perturbations and recurse through earlier arrivals until $\tau<0.6$. Add $0.75q\partial_x w_\sigma$ at the moving probe and $q\partial_x w_-$ at the piston before readout. Differentiate pressure and the work and escape fluxes as in Trial 370. This retains repeated boundary returns while omitting distributed conversion between opposite waves.

With 64 chamber cells, setup took 224 ms and the median evaluation of 1025 samples through time four took 2.49 ms. The outlet front from emission at 0.6 reached the two junctions and outlet at 1.591508, 1.836783 and 2.336628. The graph gave zero outlet signal before 2.336627. Compare relative trace norms against complex-step tracing with 2048 cells (60.1 s). The second row repeats the comparison for the slower original Trial 369 pulse against 1024 cells.

| Drive | Probe pressure | Outlet pressure | Probe return | Piston return | Work | Escape |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | 3.62e-5 | 2.42e-5 | 4.99e-5 | 3.25e-5 | 1.29e-6 | 2.41e-5 |
| Slow | 3.69e-4 | 3.36e-4 | 4.84e-4 | 3.63e-4 | 4.72e-9 | 2.20e-3 |

The last two columns use maximum cumulative error divided by maximum absolute reference value with 1024 flux samples per time unit. At 256 the burst errors were 0.00207 and 0.00255. Tracing at 1024 instead of 2048 changed burst outlet pressure by 3.07e-4 and escape by 4.15e-4, so smaller discrepancies do not establish accuracy. Increasing graph resolution to 256 barely changed burst trace errors. For the slow pulse the graph missed Trial 371's early return peaks of 7.65e-7 and 3.92e-7 before 2.25. A fixed background delay cannot describe how a new wave shifts an older one in flight.

#### 380. Can a closed sum reproduce the vessel channels?

This trial used the production [default vessel](../../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/scene_vessel.py), its [air column](../../../../../sensetwin/sensors/audio/pbr_engine/physics/graph/element_air_column.py) and [CUDA channels](../../../../../sensetwin/sensors/audio/pbr_engine/physics/modal_continuous_warp.py) at revision `73baf2bd`. The floor area couples to one end-corrected quarter-wave coordinate. Compiling `vessel_scene()` with `compile_assembly` gave 112 unit-mass modes, no rigid modes and maximum absolute constraint residual 1.88e-14. The isolated 507.998 Hz coordinate contributed 0.97061 to the assembled mode labelled `air:air_column` at 505.995 Hz with decay time $T_{60}=1.22449$ s. Retain the entire bank, including frequencies up to 5.56 MHz, to test the discrete recurrence. Sampling at 48 kHz cannot resolve those high frequencies.

For each mode with floor pickup $g$, set $F=48000$, $\gamma=\log(1000)/T_{60}$, $\omega=2\pi f$, $\ell=(-\gamma+i\omega)/F$, $r=\gamma/\omega$. From rest apply $u_j=g\cos(2\pi f_d j/F)/F$ for $0\le j<M$ and zero thereafter. For $z_{j+1}=e^\ell z_j+u_j$, $m=\min(n,M)$, sum both geometric series with `expm1`,

$$
z_n=\frac{g e^{\ell(n-m)}}{2F}\sum_{h=\pm 2\pi i f_d/F}
e^{h(m-1)}\frac{\exp(m(\ell-h))-1}{\exp(\ell-h)-1}.
$$

Recover $v=\Re z-r\Im z$ and scaled acceleration $a=-2r\Re z-(1-r^2)\Im z$. Project $v$ onto the air coordinate row and floor pickup. For complex radiation gain $G$ sum $\Re(G)v+\Im(G)a$ as a current pressure readout. Compare relative norms over 16384 steps with FP64 `continuous_channels_device` using the same kicks. Energy sums $[v^2+(1+r^2)(\Im z)^2]/2$ across modes.

| Drive | $M$ | Air | Floor | Pressure | Energy | Air using labelled mode alone |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Assembled resonance | 8192 | 2.97e-13 | 2.17e-13 | 1.17e-13 | 5.14e-13 | 2.14e-4 |
| 3 Hz higher | 16384 | 1.91e-13 | 1.22e-13 | 7.77e-14 | 2.54e-13 | 3.71e-4 |
| Single kick | 1 | 2.97e-13 | 9.46e-15 | 1.83e-15 | 1.03e-14 | 0.0889 |

The labelled mode's peak phase discrepancy stayed below 3.14e-13 rad. Work $\sum u_j(v_{j+1}-u_j/2)$ matched final energy plus losses during free propagation within 2.88e-13 relative to work. All measured free losses were nonnegative. At resonance the three totals were 0.017355, 0.001028 and 0.016327.

Scene setup including the isolated build took 0.997 s. Median times over seven calls were 5.65–5.80 ms for all CUDA channels on an RTX 5070 with synchronization and resident inputs, excluding host copies, and 222–299 ms for the full CPU sum. Computing only every 512th state took 0.276–0.347 ms on CPU. These timings exclude readout. Sparse evaluation assumes known forcing. This checks the existing sampled modal model and says nothing about propagation delay to a listener or additional internal duct modes.

#### 381. Can variable impedance ducts close a harmonic graph?

As a proposed extension, connect three stationary lossless one-dimensional two-ports at a common pressure node with zero summed outward flow. Use Trial 378's $L,\beta$, stretches $d=(1,0.823,1.169)$, base impedances $B=(1,1.7,0.65)$, amplitudes $A=(0,0.04,-0.05)$ and shifts $j=(0,0.1,-0.25)$. For each branch take

$$
\Omega=2\pi(128d+j)/L,\quad Z=B(1-\beta s)^4\exp[2A(\cos(\Omega s)-1)/\Omega],
\qquad p'=-ikdZQ,\quad Q'=-ikd p/Z.
$$

At $s=L$ impose $p-RQ=D$ with loads $R=(0.25,7,0.08)$ and drive $D=(1,0,0)$. For $k=N\pi/L$ and $N=127.5,127.75,128,128.25,128.5$, use Trial 378 at carrier $kd$ with $q=-(\log Z)'/2$. With $p=\sqrt Z(U-V)$ and $Q=(U+V)/\sqrt Z$, propagate initial $(1,0)$ to $(u,v)$ at the load. Map incident $(U(0),-V(L))$ to outgoing $(-V(0),U(L))$ by

$$
S_i=\frac1{\bar u}\begin{pmatrix}v&1\\ |u|^2-|v|^2&-\bar v\end{pmatrix}.
$$

Stack the blocks as $S$. Connect outgoing to incident waves through $C$ with junction $2gg^T/(g^Tg)-I$, $g_i=1/\sqrt{B_i}$, and load reflections $(R-Z(L))/(R+Z(L))$. Solve $(I-CS)a=b$ with $b$ zero at the junction and $D\sqrt{Z(L)}/(R+Z(L))$ at the loads. Reconstruct interiors using the first solution and its conjugate with components swapped.

Independently integrate both pressure and flow basis columns with DOP853 at relative and absolute tolerances 1e-13 and 1e-15. Solve directly for common pressure and three initial flows. On 257 uniform points per branch, maximum relative field errors across tones were 1.24e-11 for pressure and 1.26e-11 for flow. Relaxing tolerances by 100 at $N=128$ shifted the combined reference by 5.26e-10. Receiver load pressures had relative complex error 1.10e-11 and peak phase error 1.61e-11 rad. Summing the real parts with factors $e^{ikt}$ at 4096 equispaced times on $[0,8L)$ gave relative error 1.10e-11.

Keeping just $Sb+SCSb$ gave relative errors of 0.396–0.716 at the two receiving loads. Iterating the feedback through power 301 of $SC$ matched the full outgoing vector within 4.73e-16. The condition number of $I-SC$ ranged from 2.80 to 11.24. Maximum absolute defects in unitarity, reciprocity, flux, net load power and boundary conditions stayed below 2.45e-15. Median per-tone times were 2.60–5.23 ms to build the blocks, 0.0069–0.0184 ms to solve with cached blocks and 0.253–0.515 ms to reconstruct fields. Direct reference runs took 621–810 ms each.

Reject a block when the largest entry magnitude of $S_i^*S_i-I$ exceeds 1e-9. Replacing the oscillatory term in $q$ by $5\sin(2ks)$ at $N=128$ produced defect 2.36e-4 and stopped assembly. Passing this power check alone cannot certify phase accuracy. Five steady tones establish neither a causal broadband transient nor a moving-boundary solver. The production vessel still uses Trial 380's single air coordinate.

#### 382. Can the stationary graph carry a pulse?

Discretize Trial 381's three branches into $m(1000,823,1169)$ equal transit steps of duration $\Delta=L/(1000m)$ with midpoint impedances. From rest advance each power-normalized traveling wave by one layer per step. Between impedances $Z_l,Z_r$ scatter with

$$
r=(Z_r-Z_l)/(Z_r+Z_l),\qquad
S=\begin{pmatrix}r&\sqrt{1-r^2}\\\sqrt{1-r^2}&-r\end{pmatrix}.
$$

Use Trial 381's junction and loads with the adjacent layer impedances. At $m=1$ a unit impulse reached the receivers at samples 1823 and 2169 with pressures 0.803779 and 0.142531. The first interface returned 7.71e-5 at sample two to the source, well before the junction echo. Compare the receiver impulse transforms with direct harmonic propagation through the same layers at $N=0,0.25,0.5,1,4,16,64,127.5,128,128.5,256$. Truncating at $8,32,64,128$ times $L$ gave relative norm errors 0.185, 5.76e-4, 9.09e-7 and 4.10e-12. Long feedback tails matter even for a short drive.

Drive the first load for $0\le t<8L$ with $D=[1-(8t/L-1)^2]_+^5\cos(128\pi t/L)$. At $m=1$ convolution with the impulse matched all pressures within 4.43e-15 relative. Across refinements the discrete work $-\Delta\sum DQ_1$ matched $\Delta(\sum_{i,j}R_i Q_{ij}^2+\|x_{\rm final}\|^2)$ within 1.12e-12 relative, where $x$ collects the traveling waves.

| $m$ | Harmonic receiver error against smooth Trial 381 equations | Pulse receiver error against next refinement at common times | March (s) |
| ---: | ---: | ---: | ---: |
| 1 | 3.18e-4 | 1.82e-4 | 0.064 |
| 2 | 7.99e-5 | 4.58e-5 | 0.226 |
| 4 | 2.00e-5 | 1.15e-5 | 0.831 |
| 8 | 5.00e-6 | — | 3.315 |

The first time is a five-run median and the others are single runs. At $m=8$ the sparse matrix and one state took 1,340,420 and 382,976 bytes, excluding traces and working space. The common clock here exploits commensurate stationary transit times.

#### 383. Can moving branches balance work during a chirp?

Test a prescribed affine model on three unit intervals with common transformed time $0\le s\le4$, $C=1-\beta s$, $\beta=\pm0.04$, $r=\beta/C$. Use Trial 381's $B,R$ and define $H=B^{-1/2}\exp(dx+e\sin(4\pi x))$ with $d=(0.6,-0.8,0.35)$ and $e=(0.22,0.31,-0.2)$. The scaled pressure and velocity start at zero and satisfy

$$
z_s=-H^{-2}(H^2v)_x-rz,\qquad v_s=-z_x-5rv,\qquad p=C^6z.
$$

Match $z$ and balance $H^2v$ at the node. Set $z-RH^2v=D$ at each tip. Drive only the first with $\sin^6(\pi u)\cos(2\pi(u+5u^2))$ for $u=2s\in[0,1]$. For $(a,b)=H(z+v,z-v)/2$, apply implicit midpoint locally with step $h=1/n$, $g=(\log H)'$ at cell centers and $r$ at midstep, then shift in opposite directions by one cell and scatter at the boundaries.

$$
M=\begin{pmatrix}-3r&2r+g\\2r-g&-3r\end{pmatrix},\quad
\Delta E=-rh^2\sum[(\bar a+\bar b)^2+5(\bar a-\bar b)^2]
+h\sum_{\rm tips}(b_{\rm in}^2-a_{\rm out}^2).
$$

Here $M$ generates the local step, bars denote midpoint values and $E=h\sum(a^2+b^2)$ is scaled storage. The skew taper terms cancel in the balance. At $n=1024$ cumulative motion work and inward flux were respectively $(-0.0251583,0.0299993)$ for positive $\beta$ and $(0.0416888,-0.0119110)$ for negative $\beta$. Maximum absolute balance defect stayed below 1.61e-15. This checks the scaled system with prescribed motion. Compression can supply energy.

Compare with projected RK4 on the $z,v$ equations at 2048 intervals, time step $1/8192$, eighth-order centered differences inside and fourth-order near boundaries. Doubling from 1024 intervals changed tip traces by at most 2.17e-6 relative. For $n=128,256,512,1024$ the worst relative pressure norm across both signs and all tips fell from 0.0120 through 0.00292 and 7.26e-4 to 1.82e-4. Both receivers stayed zero through $s=2$. Omitting $g$ at the finest resolution raised the worst error to 0.0570. Three-run median marches took 10.6 ms at 128 and 172–178 ms at 1024 against 23.6–24.2 s for the fine reference. Independently moving branches with different clocks remain untested.

#### 384. Can endpoint histories recover distributed conversion?

For Trial 379's smooth, constant-area segments let $y_\sigma=\delta w_\sigma$ be the Eulerian tangent, $c=1+0.1(w_+-w_-)$ and $L_\sigma=\partial_t+\lambda_\sigma\partial_x$. Define two potentials by

$$
(P_x,Q_x)=\sum_{\nu=\pm1}(1,h_\nu)y_\nu,\quad
(P_t,Q_t)=-\sum_{\nu=\pm1}\lambda_\nu(1,h_\nu)y_\nu,\quad
h_\nu=w_\nu+2w_{-\nu}-5\nu.
$$

These differential forms are exact within each smooth segment. For weights $b_\nu=1$ or $h_\nu$, both $b_\nu$ and $\lambda_\nu b_\nu$ have equal mixed derivatives in the sense $\partial_- b_+=\partial_+ b_-$ and likewise for the flux weights. Thus they are gradients of a conserved density and flux by $L_\nu w_\nu=0$. Linearization gives the displayed compatibility. At an endpoint moving with speed $V$ integrate $-\sum_\nu(\lambda_\nu-V)(1,h_\nu)y_\nu$ from zero initial perturbation, keeping separate traces across each junction.

Along one ray $K=3w_\sigma+15\sigma$ is constant, $h_{-\sigma}-K=-10\sigma c$ and $\lambda_\sigma-\lambda_{-\sigma}=2\sigma c$. Hence $L_\sigma(Q-KP)=-20c^2 y_{-\sigma}$. Writing $G=\partial_x w_\sigma$, differentiation of the background equation gives $L_\sigma G=-(0.6G+0.4\partial_x w_{-\sigma})G$ and $L_\sigma c=-0.2c\partial_x w_{-\sigma}$. Therefore $G/c^2$ evolves with the same homogeneous rate $-0.6G$ as $y_\sigma$, whose remaining source is $-0.4G y_{-\sigma}$. Subtracting the corresponding particular solution gives the exact segment identity

$$
y_{\sigma,\rm exit}=D(t)y_{\sigma,\rm entry}(\tau)
+0.02(G/c^2)_{\rm exit}\,[\Delta Q-K\Delta P],
$$

where $D$ is Trial 379's gain and each difference subtracts the retarded entry value from the current exit value. This derivation uses the stated characteristic speeds and smooth background, with no shock crossing.

Keep Trial 379's scattering, drives and observations. Use seven arrivals comprising three forward traversals, two backward traversals with zero incoming outlet wave and two probe rays. At background resolution $m$ and tangent rate $n=16m$, integrate each last step with the degree-five interpolant through six backward samples, using zero prehistory. Interpolate delayed values on eight consecutive samples starting three before the lower bracketing index, clamped at zero. Iterate all arrivals over $[0,4]$ from zero until maximum change falls below 1e-13. The slow pulse took 15 passes and the burst 14.

| $m$ | Setup (s) | Median slow / burst solve (s) | Slow / burst outlet relative norm error against Trial 379 volume references |
| ---: | ---: | ---: | ---: |
| 64 | 0.236 | 0.045 / 0.040 | 6.25e-7 / 2.09e-5 |
| 128 | 0.503 | 0.106 / 0.103 | 5.25e-7 / 2.06e-5 |
| 256 | 1.130 | 0.346 / 0.273 | 5.20e-7 / 2.06e-5 |

At common samples before 2.25 the finest slow probe and piston returns peaked at 7.65e-7 and 3.92e-7, matching Trial 371 within 9.79e-12 and 4.55e-11 absolute. The burst outlet changed by only 4.41e-8 relative between the two finest graphs. Its work and escape discrepancies against the volume reference were 8.10e-8 and 2.78e-5 in peak-normalized maximum norm. Refinement agreement alone cannot resolve the larger reference discrepancy.

#### 385. Where do endpoint delays fail?

Trial 384 relies on source-free background invariants inside each segment. A steady taper introduces area sources. On $[0,1]$ take $A=2^{-\sin^2(2\pi(x-a))}$ on $[a,a+0.5]$ and one elsewhere. Shift $a$ from 0.125 to 0.375. For inlet Mach $m=0,0.2$ solve $Auc^5=m$, $c^2=1+0.2(m^2-u^2)$ on the subsonic branch (peak Mach 0.4371 or less). Both end states and both one-way travel times are unchanged by translation. The reflected wave nevertheless gains the round-trip phase factor $\exp[-i\omega\,0.5/(1-m^2)]$ from the extra uniform inlet length. At rest and $\omega=2\pi$ the reflection changes sign with magnitude 0.499822. A model supplied only those end states and transit times cannot distinguish the two ducts.

For reproducibility, propagate both harmonic perturbation columns of head and mass flow with $b=Ac^5$, $J=b/c$ and

$$
F'=\frac{-i\omega}{c^2-u^2}
\begin{pmatrix}-u&c^2/b\\b&-u\end{pmatrix}F,\quad
F(0)=B(1),\quad B(J)=\begin{pmatrix}1/\sqrt J&1/\sqrt J\\\sqrt J&-\sqrt J\end{pmatrix}.
$$

Convert $B(1)^{-1}F(1)$ to scattering by solving for the left-going inlet wave. DOP853 split at taper ends with relative and absolute tolerances 1e-13 and 1e-15 confirmed the reflection phase law and unchanged transmission within 1e-14 absolute at $\omega/\pi=2,7,31$. Relaxing both tolerances by 100 changed entries by at most 1.20e-10. At $m=0.2,\omega=2\pi$ pure delays missed reflection by 0.5021 and transmission by 0.1708 despite unitary scattering.

One remedy retains internal conversion. Multiply midpoint layers $B(J)\operatorname{diag}(\exp[-i\omega/(n(u\pm c))])B(J)^{-1}$ in propagation order. At $m=0.2,\omega=31\pi$ the largest absolute scattering error fell from 0.182 at 32 layers to 0.00779 at 64, 9.63e-5 at 512 and 2.40e-5 at 1024. Even the 32-layer unitarity defect was below 1.6e-15. This harmonic test measures resolution, with no timing recorded.

#### 386. Can the tangent graph run one sample at a time?

Keep Trial 384's background and cubic splines prescribed offline. Read seven past triples of emitted wave and two entry potentials from a circular buffer of $\lfloor5n/4\rfloor+4$ slots per ray. Measured delays ranged from 0.22699 to just over one. Treat negative entry times as zero history and reject any active eight-point stencil reaching the current sample or overwritten data. Require zero drive before 0.6. In the six-point integral only the current endpoint rate remains unknown. Substitute the affine scattering relations into that term, solve the resulting seven simultaneous linear equations, then store the current triples. Integrate work and escape by Simpson pairs with a backward quadratic last interval on odd samples.

Over both drives and all three resolutions, maximum absolute differences from batch stayed below 1.52e-12 for arrivals and 7.70e-13 for outputs. Cumulative flux differences stayed below 2.82e-18 on even samples and 3.19e-9 on odd samples. Predrive arrivals were zero. Interpolation left slow outlet amplitudes up to 6.83e-11 before 2.336627 at the coarsest setting and 5.48e-13 at the finest. At $n=4096$ burst work minus escape differed from independently recorded volume energy variation by at most 1.24e-11 absolute. This compares first variations against external data and supplies no independent graph storage law.

At $n=2048$ the persistent tangent arrays occupied 431,472 bytes at horizons one, two and four when discarding outputs. The separate four-unit background spline occupied 1,216,520 bytes and took 0.487 s to prepare. The batch object's direct arrays occupied 8,520,720 bytes excluding splines. These counts omit transient allocations and Python overhead. With outputs captured, streaming took 0.877–0.879 s through time four versus 0.095–0.100 s for batch evaluation. Only the tangent history is bounded by the delay window. An unknown evolving background would require its own causal update.

#### 387. Can a fitted taper retain internal reflection?

Use Trial 385's harmonic problem. Change distance to $d\xi=c\,dx/(c^2-u^2)$ and remove the common phase $\exp(i\omega\int u\,dx/(c^2-u^2))$. On each of $N$ equal physical intervals fit $r=\sqrt J$ by $r''=Vr$ with derivatives in $\xi$. For travel length $h$, endpoint values $l,b$ and travel midpoint value $m_c$, take

$$
V=\left[\frac{2}{h}\operatorname{arcosh}\frac{l+b}{2m_c}\right]^2.
$$

Use the principal branch, allowing negative $V$. Integrate both coordinates with eight-point Gauss quadrature and locate the travel midpoint by four Newton steps from the physical midpoint. For phase-stripped head and flow $(H,Q)$ propagate $Y=rH$, $Y'=r'H-i\omega Q/r$ by

$$
\binom{Y}{Y'}_{\!b}=
\begin{pmatrix}C(W)&S(W)\\WS(W)&C(W)\end{pmatrix}
\binom{Y}{Y'}_{\!l},\qquad
W=V-\omega^2,\quad C(z)=\cosh(h\sqrt z),\quad S(z)=\sinh(h\sqrt z)/\sqrt z.
$$

Use $S(0)=h$, $l'=(b-lC(V))/S(V)$ and $b'=(bC(V)-l)/S(V)$. Match head and flow across slope jumps, restore the phase and scatter as in Trial 385. For inlet Mach 0.2 at $\omega=31\pi$ and taper start 0.125 the maximum absolute scattering errors were

| $N$ | Midpoint layers | Linear radius | Fitted radius |
| ---: | ---: | ---: | ---: |
| 32 | 0.182 | 0.00283 | 0.00126 |
| 64 | 0.00779 | 0.00131 | 2.31e-7 |
| 256 | 3.89e-4 | 6.76e-5 | 2.72e-9 |
| 1024 | 2.40e-5 | 4.19e-6 | 1.11e-11 |

At 64 intervals the translation test across both Mach numbers and all three tones agreed within 1.10e-15. Median times over nine runs at $31\pi$ were 1.00 ms for setup and 0.045 ms per fitted solve. A separate comparison with both profiles cached took 0.053 ms fitted versus 0.029 ms midpoint. On Trial 381's graph use $r=1/\sqrt Z$, $d\xi=d\,ds$ and zero drift. Across five tones the two load pressures had relative norm errors 2.22e-4, 1.47e-5 and 9.33e-7 at 512, 1024 and 2048 intervals per branch. At 2048, setup took 1.22 ms and the central tone 1.15 ms. These tests cover stationary harmonic two-ports.

**Near zero frequency.** Recovering $Q=(r'Y-rY')/(i\omega)$ loses digits. At 64 intervals and $\omega=10^{-15}$ the scattering error reached 0.999 despite a unitarity defect below 5e-15. In a separate check let $D_f=(f(V)-f(W))/\omega^2$ for $f=C,S$. Evaluate by divided differences of the degree-12 Taylor polynomials in $h^2z$ with coefficients $1/(2j)!$ and $h/(2j+1)!$ respectively, including the derivative limit. For $|h^2V|,|h^2W|\le1$ use the equivalent head and flow matrix

$$
\begin{pmatrix}
1-\omega^2(lD_C+l'D_S)/b & -i\omega S(W)/(lb)\\
-i\omega[lbS(W)-(b'l-bl')D_C-(b'l'-blV)D_S] &
1-\omega^2(bD_C-b'D_S)/l
\end{pmatrix}.
$$

Errors at $\omega=10^{-6},10^{-15},0$ were 5.40e-14, 8.52e-18 and zero. The timings above exclude this correction.

#### 388. Can the background advance online too?

Replace Trial 386's prescribed splines with Trial 379's moving mesh at rate $m$. Carry each ray's entry time $\tau$ as an advected label set to the current time at inflow, initialized by negative travel time in resting gas. Every 16 tangent steps advance the mesh with the supplied piston displacement and speed. Extrapolate labels, states, spatial derivatives and junction coefficients from the latest five mesh samples by a quartic, extending the resting history backward with unit label time slope. Enforce $w_+=2V-w_-$ at the piston with the current speed $V$. Factor the direct gain by storing $(\lambda_\sigma-V)c^2 y_\sigma$ at entry and multiplying the delayed sample by $-\tau_x/c^2$ at exit, using each endpoint's own velocity. Keep Trial 386's potential histories, delay checks and simultaneous solve.

| $m$ | Persistent array bytes | Seconds through time four, slow / burst | Largest relative pressure norm error versus batch, either drive |
| ---: | ---: | ---: | ---: |
| 64 | 239,936 | 0.885 / 0.846 | 6.04e-6 |
| 128 | 474,848 | 1.719 / 1.683 | 1.34e-6 |
| 256 | 944,672 | 3.536 / 3.555 | 1.43e-7 |

At $m=128$ unique arrays held directly by the solver and mesh occupied the same bytes at times one, two and four, excluding captured outputs, temporary storage and Python overhead. Adding a second stroke of amplitude 0.001 starting at 1.375 left all samples identical through that time and changed later outputs. The maximum absolute background inventory discrepancy against integrated boundary flux across all ducts fell from 6.75e-10 to 2.50e-12 over the refinement. Predrive arrivals were zero.

At $m=256$ the burst outlet still differed from the volume reference by 2.06e-5 in relative norm. Burst work minus escape differed from the external energy variation by at most 1.24e-11 absolute. The graph retains a spatial background grid and assumes smooth motion and delays within the buffer. This test supplies the piston motion externally and checks tangent energy against a separate solver.

#### 389. How many endpoint potentials are necessary?

Generalize Trial 384 on a smooth constant-area segment. Set $q=(\gamma-1)/2$, $n=(1-q)/(2q)>0$, $r=w_+$, $s=w_-$, $u=(r+s)/2$, $c=1+q(r-s)/2>0$ and $\lambda_\pm=u\pm c$. For a density $E(r,s)$ the flux gradient $(\lambda_+ E_r,\lambda_- E_s)$ is compatible exactly when

$$
E_{rs}=n(E_s-E_r)/Z,\qquad Z=r-s+2/q.
$$

Linearizing the resulting conservation law gives a closed form
$$
\alpha=E_r y_+(dx-\lambda_+dt)+E_s y_-(dx-\lambda_-dt).
$$

Fix the value $R$ transported along a positive ray. Write $A=q(R-r)/2$, $B=1+q(R-s)/2$. For positive integer $n$ use

$$
E_R=-\frac{2}{qn}\operatorname{Res}_{\zeta=0}
\left[(1+\zeta)^n(B+A/\zeta)^n\frac{d\zeta}{\zeta}\right]
=-\frac{2}{qn}\sum_{j=0}^n\binom nj^2 A^j B^{n-j}.
$$

Substitution gives the compatibility equation by the successive coefficient ratio $(n-j)^2/(j+1)^2$. On $r=R$, $E_s=c^{n-1}$, so the ray integral of $\alpha$ is $\int 2c^n y_-\,dt$. For $G=r_x\ne0$ differentiation along the ray gives

$$
\Delta(c^n y_+/G)=-\frac{nq}{2}\int_{\rm ray}\alpha.
$$

Stokes' theorem replaces the ray integral by any path with the same endpoints enclosing a smooth region with the ray. Use the initial data and endpoint histories, integrating each moving trace with $dx=Vdt$. For $G=0$ use the homogeneous tangent equation directly. Reflection of the spatial coordinate exchanges the families with $(r,s)\mapsto(-s,-r)$. Keep separate traces at junctions. This argument excludes shocks and area sources.

**Minimum count.** The leading $R^n$ term is independent of state, leaving at most $n$ conserved forms after differentiation. To prove necessity, restrict to smooth conserved densities depending only on state, combined with coefficients depending only on the transported label. For a vector of densities write $F=E_s$, $H=E_r$. Then $F_r=H_s=n(F-H)/Z$. Matching the ray weight for every state requires $f(r)\cdot F=Z^{n-1}$ after constant rescaling.

At fixed $r$ let $f^{(k)}\cdot F$ have lowest power $Z^{n-1-k}$ with coefficient $a_k$, starting at $a_0=1$. Integrate
$$
\partial_Z(f^{(k)}\cdot H)=n f^{(k)}\cdot(H-F)/Z.
$$
The same power has coefficient $na_k/(k+1)$, with a free homogeneous term proportional to $Z^n$. Differentiate $f^{(k)}\cdot F$ in $r$ at fixed $s$ and subtract $f^{(k)}\cdot F_r$. The next lowest coefficient is
$$
a_{k+1}=\frac{n^2-(k+1)^2}{k+1}a_k.
$$
Thus the first $n$ projections have distinct lowest powers and are independent as functions of $s$ at fixed $r$. Air with $\gamma=1.4$ needs exactly two in this class. For noninteger $n$ the sequence never terminates. A local infinite series follows by taking the constant Laurent coefficient on $|A/B|<|\zeta|<1$ with $B>0$ and binomial branches there. This construction uses an annulus, without assuming a meromorphic extension through zero.

**Check.** Use $t=u+\epsilon v$, $x=u^2/2-c^2/(2q)+\epsilon w$ with $d=1/[q(1+2q)]$, $v=u^2+d(c^2-1)$ and $w=2u^3/3-2dquc^2+0.37$. Differentiate at fixed $(t,x)$ and $\epsilon=0$ to get $y_+=(w-(t+c)v)/c$, $y_-=((t-c)v-w)/c$. Here $G=-1/c$. For $(R,T)=(-0.3,0.45),(0.2,0.8),(0.55,0.63)$ follow $c=1+q(R-t)$ to time $T$. Compare the ray with the initial horizontal path followed by the vertical path at the final position.

With 48 Gauss points per leg and $n=1,2,3,4$, maximum absolute circulation was 1.10e-14 and corrected arrival error at most 4.11e-15. Omitting the integral gave peak errors from 0.0794 to 0.118. At $n=1.5$ truncating after $j=1,3,6,12$ gave errors 1.09e-3, 1.89e-7, 3.97e-11 and 1.98e-15. With 96 points and cutoff 24 all five exponents gave arrival errors below 1.75e-15. This checks the segment identity only. No timing was recorded.

#### 390. Do state potentials suffice in a variable area duct?

For smooth isentropic flow in arbitrary static area $S(x)>0$, set $h'=c^2/\rho$, $p'=c^2$, $M=S\rho u$, $H=h+u^2/2$. A local conservation law $E_t+F_x=0$ depending only on $(\rho,u,S)$ must match the independent spatial slopes in $(S\rho)_t=-M_x$, $u_t=-H_x$. Hence

$$
dF=(E_\rho/S)dM+E_u\,dH,\qquad
S^2\rho^2 F_{MM}=c^2 F_{HH}.
$$

The second equation follows from equality of mixed density derivatives. At fixed nonzero $M,H$ the ratio $S^2\rho^2/c^2=M^2/[2(H-h)c^2]$ cannot stay constant as $\rho$ varies for an open interval of heads. That would require both $c^2$ and $hc^2$ constant. Thus both second derivatives vanish on open state sets by continuity. Up to a constant flux and static density the basis of pairs is

$$
(S\rho,M),\quad (u,H),\quad (S\rho H-Sp,MH).
$$

For $p=\rho^{1.4}/1.4$, complex steps of size 1e-25 on 1024 independent local states and slopes (NumPy default generator, seed 390, uniform $\rho,u,S$ in $[0.6,1.4],[-0.7,0.7],[0.5,2]$, slopes in $[-2,2]$) gave residuals below 7.35e-15. Momentum retained $pS_x$ within 2.00e-15.

**Counterexample at rest.** Differentiate these laws and integrate $\delta E\,dx-\delta F\,dt$ on a positive ray. Take $\rho=c=1$, $r=\sqrt S=1.25-0.25\cos(2\pi x)$, $P,Q=r(\delta u\pm c\,\delta\rho/\rho)$ respectively. In $a=(x+t)/2,b=(x-t)/2$ solve the characteristic initial value problem on the unit square

$$
P_a=-(r'/r)Q,\quad Q_b=-(r'/r)P,\qquad
P(0,b)=0,\quad Q(a,0)=2r(a)^2r'(a).
$$

Along $b=0$ all three integrals vanish because $\int_0^1 Q/r\,da=\int_0^1 rQ\,da=0$. Yet $P(1,0)=-2\int_0^1 r(r')^2\,da=-5\pi^2/16$. Recover the same solution from its diagonal Cauchy data by integrating each equation from $a=b$. Both solves used integrated Legendre interpolants on 30, 46 or 62 Gauss nodes plus endpoints per axis, iterating from zero to maximum update below 2e-14. Recovered moments and exit error stayed below 1.78e-15.

**Unsteady check.** Set $S=e^{4x}, U=1/2,\rho=e^{-4Ut}$ and follow $x'=U+c$ from zero to time one. Write $B=S\rho$, $A=\sqrt{B/c}$ and $y_\pm=\delta u\pm c\,\delta\rho/\rho$. Linearization gives $(Ay_+)'=T y_-$ along the ray with $T=-2A(c-U/5)$. The three integrands are $y_-$ times $(-B,c,B(Uc-H))$. Project $T$ onto these weights by least squares with measure $t(1-t)dt$. Multiply the residual by $t(1-t)$ and normalize in ordinary $L^2$ to prescribe $y_-$. With zero initial $y_+$, 48 and 96 Gauss nodes gave moments below 5.84e-13 in magnitude and $y_+(1)=0.0060279544$. These tests rule out recovery from these conserved differences alone. They leave geometry-dependent histories and other nonlocal data open.

#### 391. When is a cubic memory kernel exact?

In Trial 387's travel coordinate remove the drift factor $e^{sD}$, where $s$ is Laplace frequency and $D=\int u\,dx/(c^2-u^2)$. Use Trial 385's basis $B(J)$ with $J=r^2$. On $0\le\xi\le h$ take $r=b(\xi+a)^2+d/(\xi+a)>0$, $a>0$, $p=1/(\xi+a)$ and $g=r'/r$. The stripped wave amplitudes satisfy $w_\pm'=\mp s w_\pm+g w_\mp$. For $\sigma=(1,-1)$ substitution using $g'=2p^2-g^2$ gives a fundamental matrix $E\operatorname{diag}(e^{-s\xi},e^{s\xi})$ with

$$
E_{ij}=\delta_{ij}+\frac{p\sigma_j+(g+p)\sigma_i}{2s}
+\frac{p(g+p)\sigma_i\sigma_j}{2s^2},\qquad \det E=1.
$$

Scale the stripped transfer by $e^{-sh}$ to get $M=E_R\operatorname{diag}(e^{-2hs},1)E_L^{-1}$. The undelayed outer product of column two of $E_R$ and row two of $E_L^{-1}$ gives coefficients $C_k$ of $s^{-k}$ for $k=1,\ldots,4$. Between the endpoint impulses at zero and $2h$ the kernel is $\sum C_k t^{k-1}/(k-1)!$. Beyond $2h$ the two polynomial pieces cancel because a nonzero polynomial tail would give a pole at zero, whereas the original finite interval ODE transfer is entire. The scattering matrix is

$$
\mathcal S=\frac{1}{M_{22}}
\begin{pmatrix}-M_{21}&e^{-s(h+D)}\\e^{-s(h-D)}&M_{12}\end{pmatrix}.
$$

There is no zero of $M_{22}$ for $\Re s\ge0$. For stripped fields $\partial_\xi\Re(H^*Q)=-\Re(s)(J|H|^2+|Q|^2/J)$ excludes nonzero outgoing waves with zero incidence. Compact support applies to the transfer kernels. Division by $M_{22}$ retains repeated reflections.

**Checks.** Set $h=1,D=0.25,a=0.5$ and $(b,d)=(0,1),(1,0),(1,1)$. Integrate the polynomial with 160 Gauss points at $\omega=0,10^{-15},10^{-6},0.3,2\pi,7\pi,31\pi$. Against direct head and flow integration by DOP853 (relative and absolute tolerances 1e-13 and 1e-15), peak entry error was below 1.12e-12 and peak unitarity defect below 3.25e-14.

For the mixed profile drive only the left input with $\sin^8(\pi(t-0.25))\cos(6\pi t)$ on $[0.25,1.25]$. Use uniform convolution weights $1/n$ with the first and last three scaled by $3/8,7/6,23/24$ inward. Solve for current outputs including the zero lag. Against a 64-unit Fourier calculation at 512 samples per unit with direct DC, relative joint output errors for $n=32,64,128,256,512$ were 2.44e-4, 1.60e-5, 1.02e-6, 6.40e-8 and 4.01e-9. Transmission was zero before time one. Excess output energy relative to input fell from 7.65e-5 to 5.01e-10, so discrete passivity remains unproved.

A ring of $2n+1$ input and output triples supports four sliding moments per channel. Remove the oldest sample, shift powers by the binomial rule, correct endpoint weights and insert the new triple. Recompute moments at each wrap. Peak difference from direct filtering stayed below 3.51e-16 with 1,656 to 24,696 bytes for ring and moments alone. No runtime was measured.

#### 392. Can ordered conversions handle general tapers?

Use Trial 391's stationary wave equations with integrable $g$. Remove free propagation from each wave and iterate the remaining coupling. Each conversion reverses direction. For ordered positions $0<t_1<\cdots<t_j<h$ the bottom row acquires the phase $e^{-2sp}$ with $p=t_j-t_{j-1}+\cdots+(-1)^{j-1}t_1$. Integrating over positions at fixed alternating sum gives

$$
K_1(p,q)=g(p),\qquad K_{j+1}(p,q)=\int_0^q g(p+y)K_j(y,p)\,dy,\qquad
I_j=\int_0^h e^{-2sp}K_j(p,h-p)\,dp.
$$

Here $p+q$ bounds the last position. Fixing the previous alternating sum $y$ puts the new conversion at $p+y$. Symmetry of the absolute product over the ordered simplex gives $|I_j|\le\|g\|_1^j/j!$ for $\Re s\ge0$. On the imaginary axis set $\alpha=1+\sum_{j\ {\rm even},j>0}I_j$, $\beta=\sum_{j\ {\rm odd}}I_j$. Then $M_{22}=\alpha,M_{21}=\beta,M_{12}=e^{-2sh}\bar\beta$. Already $I_1$ probes a Fourier component. A shifted Legendre polynomial above any fixed moment cutoff has zero moments through that cutoff but a nonzero transform at some frequencies. Finite ordinary moments therefore cannot recover general reflection.

**Resolution test.** In Trial 385's unit duct place $S=d^{-\sin^2(2\pi(x-a))}$ on $[a,a+0.5]$ with unit area elsewhere, $a=0.125,0.375$. Solve $Suc^5=m$, $c^2=1+0.2(m^2-u^2)$ on the subsonic branch, $J=Sc^4$. Build kernels on the taper alone using Gauss nodes in travel distance, integrated Legendre interpolation in the second argument and periodic continuation of this profile for the auxiliary square grid. Multiply $\beta$ by $e^{-2sa/(1-m^2)}$ and use total travel length and drift in scattering. For truncated sums multiply forward transmission by $\Delta=|\alpha|^2-|\beta|^2$ to retain the computed transfer determinant.

Compare maximum absolute scattering entry error against Trial 385's split DOP853 reference at $\omega/\pi=0,2,7,31$ and also $\omega=10^{-15}$ at the first position. The first two columns vary order at 144 nodes. The last two vary nodes at order 24.

| $(m,d)$ | Order 8 | Order 16 | 24 nodes | 48 nodes |
| --- | ---: | ---: | ---: | ---: |
| $(0,2)$ | 4.17e-8 | 6.17e-13 | 0.245 | 6.17e-13 |
| $(0.2,2)$ | 9.72e-8 | 1.24e-12 | 0.502 | 1.15e-12 |
| $(0,16)$ | 0.0186 | 5.87e-8 | 1.06 | 6.11e-13 |

For depth 16 at 144 nodes, omitting conversion missed 0.981 and first order missed 3.92. Order 24 reached 6.05e-13. Relaxing ODE tolerances by 100 changed references across cases by up to 1.20e-10. Splitting a positive determinant equally between transmissions at order eight reduced the strong case unitarity defect to 4.45e-16 or less while leaving 0.00912 error. This frequency correction supplies no causal time update.

At 48 nodes, preparation took 0.011–0.0371 s per profile. Nodes and two summed weight arrays occupied 1,152 bytes. Over 10,000 repeated Python evaluations at $31\pi$ and $a=0.125$, one frequency took 7.69–7.85 microseconds on average. These are isolated stationary two-port measurements. A graph with evolving backgrounds, junction feedback and radiation still needs a causal realization and a work check.

#### 393. Can three samples determine a cubic memory?

On Trial 387's travel grid set $v=2\xi/h-1$. Normalize the radius by its midpoint and take the reciprocal if the midpoint exceeds the endpoint mean. This reverses the sign of $g$ in Trial 391, so conjugating the transfer by $\operatorname{diag}(1,-1)$ restores the original waves. The transformed samples at $-1,0,1$ are $A-d,1,A+d$ with $A\ge1$ by convexity of the reciprocal. This lets a family with nonnegative curvature fit either sense of bending.

Set $\delta=3(A-1)$ and solve $k^2(2A+1-dk)=\delta$ with $k$ opposite in sign to $d$ (positive branch for $d=0$). Require $\delta<2A+1+|d|$ for this branch to have $|k|<1$. Starting at $\sqrt{\delta/(2A+1)}$, iterate $z\gets\sqrt{\delta/(2A+1+|d|z)}$ sixteen times for $z=|k|$. The tested residuals were below 1e-13. With $B=(d+kA)/(1+k^2/3)$ and $T=1+kv$ the interpolant is

$$
f(v)=\frac{1+B(v+kv^2+k^2v^3/3)}{T}.
$$

The numerator has derivative $BT^2$ and positive endpoints, so $f>0$. It satisfies $f''=2(k/T)^2f$ in $v$. Use Trial 391 with $p=2k/(hT)$ and $g+p=2BT/(hf)$. Integrate the cubic in shifted Legendre form using $\int_{-1}^1 P_j(v)e^{-i\omega hv}\,dv=2(-i)^j j_j(\omega h)$ with spherical Bessel functions. Restore free propagation and drift before scattering.

For smooth positive profiles on resolved cells, $k,B=O(h)$. Matching three points leaves a leading radius error proportional to $h^3(v^3-v)$, also after inversion. In the head and flow equations the coefficients depend on radius without derivatives. At fixed frequency the constant part of the propagation weight integrates this odd error to zero. Variation of the weight contributes another factor of $h$, giving local transfer error $O(h^5)$ and fourth order overall on aligned smooth pieces.

Repeat Trial 392's scattering test. Entries are peak absolute errors for cubic memory / Trial 387 on identical grids, using the through solution for Trial 387 below $10^{-10}$.

| Mach, depth | 64 cells | 128 cells | 512 cells |
| --- | ---: | ---: | ---: |
| 0, 2 | 8.30e-6 / 8.62e-7 | 4.48e-7 / 5.52e-8 | 1.68e-9 / 2.17e-10 |
| 0.2, 2 | 2.00e-5 / 6.70e-7 | 9.25e-7 / 4.19e-8 | 3.36e-9 / 1.77e-10 |
| 0, 16 | 7.27e-5 / 7.75e-6 | 3.75e-6 / 4.95e-7 | 1.38e-8 / 1.95e-9 |

Over powers of two from 8 to 2048 cells the cubic unitarity defect stayed below 1.32e-13. Yet at depth 16 the error rose from 0.0109 to 0.0149 between 16 and 32 cells. For Mach 0.2, start 0.125 and 512 cells, the shared grid took 3.42 ms. Fitting took 439 / 47.4 microseconds and evaluation at $31\pi$ took 336 / 115 microseconds (medians of seven batches of 50). The cubic fit buys finite transfer memory at higher harmonic cost.

#### 394. Does sampled cubic memory survive feedback?

Use Trial 392's unit duct at rest with depth two and start 0.125. Split into $M$ equal cells with $h=1/M$. At $n$ samples per unit, keep $2nh$ past inputs and outputs per port in a ring. Apply Trial 391's Gregory endpoint weights to Trial 393's kernels. For incident $a$ and outgoing $y$, form

$$
y+K_{22}*y=a_{\rm opposite}(t-h)+
\operatorname{diag}(-K_{21},K_{12})*a,
$$

where $K$ excludes endpoint impulses. Exchange adjacent outgoing waves as inputs and reflect the outer outputs with gains $(0.4,-0.6)$. Add $\sin^{12}(\pi t)\cos(4\pi t)$ on $[0,1)$ at the left. Solve the zero-lag terms together at each interface and separately at each end before advancing the ring.

At 1024 samples per unit integrate the smooth harmonic head and flow equations by DOP853, close the same feedback algebraically and invert the Fourier series. Increasing period from 64 to 96, cutoff from 24 to 32 cycles per unit and tightening relative and absolute tolerances from 2e-11 and 2e-13 by ten changed both outputs jointly by 2.55e-13 relative over $[0,16)$. Compare with the longer reference using relative Euclidean norms. Both marches from rest gave exact zeros before times 0.25 and 1 at left and right.

| $M$ | Linear radius | Cubic memory | Cubic memory on $[4,16)$ |
| ---: | ---: | ---: | ---: |
| 16 | 0.0251 | 5.45e-4 | 1.51e-3 |
| 32 | 0.00619 | 2.91e-5 | 8.13e-5 |
| 64 | 0.00155 | 1.78e-6 | 4.98e-6 |
| 128 | 3.86e-4 | 1.11e-7 | 3.10e-7 |

At $M=128$ the cubic march took 0.334 s for 16,384 samples with 143,360 bytes of persistent arrays. Holding $M=16$ fixed over 32 time units, errors against the same fit at $n=2048$ were 3.60e-5, 2.19e-6, 1.33e-7 and 8.16e-9 for $n=64,128,256,512$.

**Lossless failure.** At $M=16,n=256$ the outgoing energy exceeded incident energy by 1.11e-7 of drive energy through time 128 even with the lossy ends. Advance each ring basis vector one unforced step and rotate to a common slot. At $n=64,128$ the spectral radii raised to power $n$ were both about 0.5503. With hard ends $(1,1)$ the dominant poles were $-1.00005034,-1.00001231$. A unit left impulse produced peak absolute outputs of 2.56, 32.4, 737 and 13,929 in successive 1024-unit windows at $n=64$, and 1.06, 3.01, 11.0 and 35.2 at $n=128$. This sampled cubic rule is unstable under lossless feedback.

#### 395. Can sampled cones conserve work on the graph?

On Trial 382's stationary graph interpolate $r=1/\sqrt Z$ linearly in transit time between successive endpoints $l,b$. For $x=s\Delta$, Trial 387 with $V=0$ gives the exact cone admittance mapping endpoint pressures to flows into the cell,

$$
Y=\begin{pmatrix}
l^2\coth x+l(b-l)/x&-lb/\sinh x\\
-lb/\sinh x&b^2\coth x+b(l-b)/x
\end{pmatrix}.
$$

Keep the full transit delay $z^{-1}=e^{-x}$ and replace $x$ only in the explicit slope denominators by $2u$, where $u=(z-1)/(z+1)$. Then

$$
Y_{\rm sampled}=kk^T/u+u\,mm^T,\qquad
k=\sqrt{lb/2}\binom{1}{-1},\qquad m=\frac1{\sqrt2}\binom{l}{b}.
$$

Assemble these columns in $F$ with one row per pressure node, sharing the junction row. Let $S$ give signs $+1,-1$ on the respective columns. With state $h$ initially zero, node pressure $p$, load conductance $G$ (zero internally) and drive vector $D$, use

$$
(FF^T+G)p=GD-Fh,\qquad h_{\rm next}=S(h+2F^Tp).
$$

The off-diagonal terms of each column pair cancel in $FF^T$, so pressure solves locally. Expanding the square gives the change in storage $\Delta\|h\|^2/4$ per step as $\Delta p^TF(h+F^Tp)=-\Delta(D^TQ+Q^TRQ)$ with load flows $Q=G(p-D)$ restricted to the ends. Positive resistances thus dissipate energy with zero drive.

Repeat Trial 382's tones and pulse. Harmonic columns compare both receivers with the smooth Trial 381 reference. Pulse errors compare common samples with the next refinement. Times are single runs.

| Refinement | Exact cones | Sampled cones | Pulse | March (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.95e-4 | 7.43e-4 | 4.25e-4 | 0.200 |
| 2 | 1.51e-4 | 1.90e-4 | 1.09e-4 | 0.733 |
| 4 | 3.80e-5 | 4.77e-5 | 2.74e-5 | 3.15 |
| 8 | 9.51e-6 | 1.19e-5 | - | 11.0 |

Pulse work defects stayed below 3.71e-14 relative to source work. On the coarsest grid a unit impulse reached the receivers at samples 1823 and 2169 with pressures 0.803767 and 0.142540. Through $128L$ the work defect was 1.47e-13 and the receiver transform matched sampled harmonics within 4.11e-12 relative.

At refinement eight setup took 18.0 ms. The sparse update used 3,638,276 bytes and one state used 382,976 bytes. Trial 382's midpoint layers used the same state size and a smaller matrix, marched in 3.315 s and reached harmonic error 5.00e-6. Both sampled graphs converged at second order here. The cone balance covers fixed coefficients, a common transit step and resistive loads. It leaves moving geometry and radiation feedback open.

#### 396. Does conserving modal energy preserve arrival times?

Trials 396–399 isolate one stationary edge of the duct graph. Repeat Trial 394 from rest with unit length, wave speed and end impedance. Time counts transits, $n$ counts samples per transit and frequency counts cycles per transit. Unless specified, compare both outgoing waves jointly in relative Euclidean norm on $[0,16)$ against Trial 394's longer reference. Timings are single wall-clock runs. These experiments leave the production contract unchanged.

For potential $\phi$ with pressure $\phi_t$, take the interior action $\tfrac12\int A(\phi_t^2-\phi_x^2)\,dx\,dt$. Use continuous polynomials of degree $d$ on 16 equal elements with 18 Gauss points each. Diagonalize the area-weighted stiffness against the mass matrix. Store modal pressure and frequency times modal potential, omitting only the constant potential. For state $X$, endpoint pressure $p=CX$, drive $D$ and reflection gains $\rho$, use componentwise port relations

$$
y=(p-D)/(1+\rho),\qquad
\dot X=JX+C^T(p-2y),\qquad
J=\begin{pmatrix}0&-\Omega^T\\\Omega&0\end{pmatrix},
$$

where $\Omega$ maps pressure modes to their nonzero frequency products. Precompute a dense step with three-stage Gauss collocation and drive values at all three stages. The quadratic energy change equals $\sum_i b_i p_i^T(p_i-2y_i)/n$ with Gauss weights $b_i$. At $n=1024$ the residual over the run stayed below 2e-14 relative to the unweighted stage mean square drive integrated over time.

| $d$ | Pulse error | Peak right before 1 | Setup (ms) | March (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4.82e-5 | 3.96e-10 | 5.77 | 46.8 |
| 6 | 9.09e-9 | 3.64e-12 | 12.2 | 72.8 |
| 8 | 6.05e-12 | 1.97e-13 | 24.9 | 126 |

Check rigid frequencies by shooting $\theta'=\omega(A\cos^2\theta+\sin^2\theta/A)$ from zero to $j\pi$ across the duct. For $x=\omega_h/n$ the Gauss phase per step is $2\arg(1-x^2/10+i(x/2-x^3/120))$. At mode 31 and degree six, spatial error +0.01124 radians per transit fell to +0.000279 at $n=64$ through cancellation with temporal lag. At $n=128$ the combined error rose to +0.01106.

With both gains one, degree four and $n=64$, the free step had orthogonality defect 1.49e-15 in spectral norm. A unit left drive over the first step gave relative energy drift −3.01e-11 after 4096 transits (0.746 s). Yet 43% of injected energy occupied modes above Nyquist and the right output peaked at 0.485 before arrival. Doubling $n$ eliminated above-Nyquist modes but left a peak of 0.472. The spatial approximation also matters. The smooth loaded pulse at $n=64$ gave a right early peak of 3.83e-10 and error 4.72e-5 in 2.90 ms.

#### 397. Can staggered scattering remove the reflection image?

Use $m$ cells and set $w$ at each interface to the right minus left midpoint value of $\log\sqrt A$. Rotate incident waves with rows $(t,-r),(r,t)$ where $r=-\tanh w$ and $t=\sqrt{1-r^2}$. Stream one cell per step. With $m=n$ every reflected path has even lag, so the reflection spectrum repeats after $n/2$ cycles per transit. With $m=2n$, square the half-step update and retain only waves arriving at even nodes. This subspace closes after two steps. The locally uniform ends allow drive injection after the pair. Both marches store $2n$ scalars.

At $n=64$, compare unloaded scattering with the smooth pressure and flow solve every 1/16 cycle per transit. Over frequencies 24–32 the smooth peak reflection magnitude was 5.78e-4. The full-cell peak was 0.513 and the staggered peak 5.43e-4. Both impulses first returned at sample 16 and crossed at 64. Real samples force real transmission at Nyquist, so the smooth transmission's imaginary magnitude 0.002951 bounds the complex error from below. The staggered scheme reached that floor.

For a second staggered rule use $w=(\log\sqrt A)'/m$ at interior nodes, replacing the values at 0.125 and 0.625 by $-\pi^2\log(2)/(3m^2)$ and its opposite. At $n=64$ this reduced maximum reflection error through frequency 8 from 2.83e-4 to 4.36e-5 but increased it over 24–32 from 6.88e-5 to 2.08e-4.

| Loaded pulse | Error at 64 | Error at 1024 | March at 1024 (ms) |
| --- | ---: | ---: | ---: |
| Full cells | 1.41e-3 | 5.51e-6 | 67.5 |
| Staggered midpoints | 3.53e-4 | 1.38e-6 | 74.4 |
| Staggered derivative | 2.56e-4 | 9.98e-7 | 73.8 |

Across powers of two from 64 to 1024, cumulative incident minus outgoing squared norm matched final stored squared norm within 1.09e-14 of drive energy. With rigid ends at 64 and 128 both staggered rules retained unit impulse energy within 5.04e-12 after 4096 transits. Extending the parity reduction to a graph requires compatible junction timing.

#### 398. Which frequency errors come from sampling?

Solve Trial 391's smooth wave equations at $s=2\pi i k/P$ by DOP853 with relative tolerance 2e-12 and absolute tolerance 2e-14. Close the end gains algebraically. Multiply by the continuous transform of Trial 394's drive with carrier $f_c$, then sum the conjugate frequency pairs with weight $1/P$ on a 1024-sample grid per transit. For the window transform $W$ use

$$
W(s)=\int_0^1 e^{-st}\sin^{12}(\pi t)\,dt,\qquad
D(s)=\tfrac12[W(s-2\pi i f_c)+W(s+2\pi i f_c)].
$$

Expand the window into its 13 Fourier terms and integrate each exponential. At period $P=96$ and cutoff 88, the 8449 frequencies took 2.12 s and synthesis took 6–7 ms per drive. Independent pressure and flow integration with a sampled drive at period 64 and cutoffs 24 and 84 agreed within 2.55e-13 for carrier 2 and 1.21e-11 for off-grid carrier 61.37 respectively.

Hold the high-carrier calculation fixed and vary one source of error at a time.

| Change | Relative error | Interpretation |
| --- | ---: | --- |
| Period 16, 32, 48 | 2.54e-5, 2.80e-10, 7.66e-15 | Later echoes wrap into the record |
| Cutoff 64, 68, 72 inclusive | 0.129, 1.14e-5, 3.74e-9 | Removing sidebands also produces early ringing |
| Analytic drive strictly below $n/2$ for $n=64,128,160$ | 1.00, 0.130, 2.02e-12 | Band loss alone |
| Sampled drive over those same bins | 1.39, 0.185, 2.89e-12 | Sampling folds energy into retained bins |

At 64 the sampled spectrum peaked at 2.667 and the output retained 96.3% of the reference norm despite losing the carrier. Geometry can independently create large errors. At frequency 63.03 the smooth reflection magnitude was 8.08e-6. Multiplying Trial 393's continuous cubic transfers over 32, 128 and 512 cells gave absolute reflection errors 6.74e-5, 1.67e-4 and 1.37e-8. Even without time stepping, refinement was nonmonotone. Trial 394's sampled cubic march at 1024 with 256 cells gave high-carrier pulse error 4.38e-6 in 344 ms.

#### 399. Can a shifted contour recover rigid echoes?

With both gains one, undamped poles obstruct inversion on the imaginary axis. Propagate both wave columns at $s=\sigma+2\pi i k/P$ with $\sigma>0$, close the rigid ends and use Trial 398's sum multiplied by $e^{\sigma t}$. Evaluate

$$
W(s)=\frac{12!\,\pi^{12}(1-e^{-s})}{s\prod_{j=1}^6(s^2+4\pi^2j^2)}.
$$

Each extra period of wrapped signal carries a factor $e^{-\sigma P}$ while late reconstruction amplifies truncation and roundoff by $e^{\sigma t}$. For carrier 2, period 32 and cutoff 24, shifts 0.125, 0.875 and 2 gave errors 0.0191, 2.30e-10 and 0.00372. Even exact uniform-duct echo transfers at shift 2 gave error 7.46e-5 at both cutoffs 64 and 128.

Check against pressure and flow integrated backwards from unit outgoing wave and zero flow at the rigid right end. Changing $(P,\sigma,\text{cutoff})$ from $(96,0.375,40)$ to $(128,0.3125,48)$ and halving relative tolerance from 1e-13 changed the reference by 4.20e-14. At $(64,0.5,32)$ the forward solve took 336 ms and inversion 1.39 ms with error 1.26e-13. For 128 transits, $(256,0.125,24)$ took 939 ms plus 8.81 ms and agreed within 1.10e-9 with the backward solve at $(384,0.09375,32)$ for carriers 0 and 2.

The constant pressure mode contributes $D(0)/(2\int_0^1 A\,dx)$ to each outgoing wave. The drive integrals $924/4096$ and $495/4096$ give offsets 0.130510 and 0.069916. Multiplying the transformed outputs by $s=10^{-8}$ recovered the unrounded residues within 1.75e-9. Oscillations persisted around these offsets through transit 128. The contour shift weights the inversion only. Both frequency experiments require the drive in advance and establish no online feedback method for moving branches.

#### 400. Do stable fitted poles survive rigid feedback?

Fit Trial 398's unloaded scattering entries $(S_{11},S_{12},S_{22})$ at $f=0,1/8,\ldots,80$ cycles per transit, with $s=2\pi i f$. For each entry remove its front delay $\tau$ and direct term $d$ using $(\tau_{11},\tau_{12},\tau_{22})=(1/4,1,3/4)$ and $(d_{11},d_{12},d_{22})=(0,1,0)$. As a control set both triples to zero. For $j=0,\ldots,n-1$ use

$$
u_j=(j+1/2)/n,\quad
p_j=168\pi[iu_j(0.4+0.6u_j)-2.5(0.4+1.2u_j)/n],\qquad
e^{s\tau}S-d\approx\sum_j\left(\frac{r_j}{s-p_j}+\frac{\bar r_j}{s-\bar p_j}\right).
$$

Stack real and imaginary parts for least squares with relative singular value cutoff 1e-7. Restore the fronts and compare at the 640 intervening midpoints against pressure and flow integration, which agreed with training values within 1.82e-10 on the training grid. Report peak absolute entry errors and peak delayed model gain $\sigma_{\max}$ sampled every 1/32 cycle per transit.

| Order $2n$ | Control | With fronts | Gain through 80 | Gain through 256 |
| ---: | ---: | ---: | ---: | ---: |
| 96 | 1.106 | 0.0140 | 1.01236 | 1.288 |
| 192 | 1.157 | 9.69e-5 | 1.000094 | 1.032 |
| 288 | 0.0508 | 1.42e-6 | 1.00000069 | 1.025 |

At order 288 the delayed fit took 16.6 ms after the 214 ms training solve. With Trial 394's end gains and Trial 398's period 96 synthesis cut at 80, relative errors over 16 transits were 8.87e-8 and 1.75e-7 for carriers 2 and 61.37.

With rigid ends search for zeros of $F=\det(I-S)$ from $i\pi k$, $0\le k\le192$. The delayed fit gave a growing mode near $2.45\cdot10^{-7}+439.824i$ inside the band and another at $p=0.01728349+540.34938i$ outside it. At the latter, $|F|<1.06\cdot10^{-13}$ and $|S_{12}|=0.983$, so transmission $S_{12}/F$ retains the pole. Around a circle of radius $\Re(p)/2$ centered there, 256 phase increments gave winding one with sampled minimum $|F|=0.0167$.

Trial 175 also improved individual delays while independent boundary shifts spoiled work balance. Trial 209 certified positive real pressure response at the work ports. Here the corresponding test for stable power-wave scattering is contractivity, $S^*S\preceq I$ at every frequency. Stable basis poles alone leave that condition open.

#### 401. Can four radius samples give lossless compact memory?

Generalize Trials 391 and 393 on the same stationary taper. Use $M$ equal cells per transit, $h=1/M$, local coordinate $v\in[-1,1]$ and $\lambda=sh/2$. On the tapered half let $x$ measure distance from its start. Interpolate $R=(\sqrt A)^\epsilon$ at $v=\pm1,\pm1/\sqrt5$, taking $\epsilon=-1$ for positive midpoint $\cos(4\pi x)$ and $+1$ otherwise. Restore reciprocal cells by reversing both off-diagonal signs. Fit the midpoint values of $R,R',W,P$ with derivatives in $v$ using

$$
R''=2WR,\qquad P'=W,\qquad W'=2PW,\qquad C=W-P^2.
$$

Initialize from the target radius and slope, $W=R''/(2R)$ and $P=W'/(2W)$. Use five Newton steps with complex-step derivatives and a Taylor expansion of $R$ through degree 23. Through degree 43 the largest node residual for powers of two from 16 to 512 was 4.45e-16 or less. This fit depends on a regular positive interpolant. For $C=0$ it recovers the cubic kernel family.

**Compact transfer.** Put $g=R'/R$. The solution $H=(\lambda+P)e^{\lambda v}$ satisfies $H''=(\lambda^2+2W)H$. With $Q=(gH-H')/\lambda$, form waves $(H\pm Q)/2$ and a second column using the opposite exponent. At each endpoint define

$$
a=(gP-P^2-C)/2,\quad
B(\lambda)=\binom{a+g\lambda/2}{-a+(P-g/2)\lambda+\lambda^2},
\qquad L(\lambda)=\operatorname{diag}(-1,1)B(-\lambda).
$$

In the transfer scaled by $e^{-2\lambda}$ the undelayed part is $B_R L_L^T/D$ with $D=\lambda^2(\lambda^2+C)$ and endpoint subscripts right and left. Subtract the unit impulse in entry 22 by writing $B_R L_L^T-DE_{22}=\sum_{k=0}^3 N_k\lambda^k$, where $E_{ij}$ has one unit entry. Let $J$ be the four by four unit subdiagonal shift with the additional entry $J_{34}=-C$ using one-based indices. In scaled lag $\theta=2t/h$ the regular kernel is

$$
K(\theta)=[N_3,N_2,N_1-CN_3,N_0-CN_2](e^{J\theta}e_1\otimes I_2),\qquad 0<\theta<4.
$$

Add $E_{22}\delta(\theta)$ and $E_{11}\delta(\theta-4)$. The delayed column cancels the exponential-polynomial tail after 4 because the finite-interval transfer is entire. Division by the scaled 22 entry in Trial 391 still permits repeated scattering. A 48-point Gauss integral agreed with direct wave integration within 3.86e-14 at $\lambda=0.03i,0.9i,2.5i$ and within 1.78e-15 at zero and both roots for each extreme $C$ on each grid.

For each scalar input $u$ the history $X=\int_0^4 e^{J\theta}e_1u(t-h\theta/2)\,d\theta$ obeys

$$
(h/2)\dot X=JX+e_1u(t)-e^{4J}e_1u(t-2h).
$$

The integral constrains the initial state and subsequent evolution. When $C<0$, roundoff away from this history can grow at rate $2\sqrt{-C}/h$. Continuous flux conservation follows from Trial 391 for the positive radius. It gives no stability guarantee for a sampled realization, as Trial 394's rigid cubic march showed.

**Frequency checks.** Multiply continuous cell transfers, switching to direct wave integration for $|\lambda|<\max(0.03,1.5\sqrt{\max(0,\max C)})$ to avoid removable singularities. Compare left reflection against the smooth waves with free phase factored out at $56.013+j/64<72$, $j\ge0$. Tightening the smooth solve tolerance from 2e-12 to 3e-13 changed the scattering entries by less than 7.42e-13. For both loaded pulses use Trial 398's 8449 frequencies and 16-transit relative error. Times cover transfer evaluation after fitting.

| $M$ | Peak reflection error | Carrier 2 | Carrier 61.37 | Time (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.49e-4 | 3.72e-5 | 9.95e-5 | 28 |
| 32 | 3.39e-5 | 4.24e-7 | 2.84e-5 | 45 |
| 64 | 5.69e-6 | 5.10e-9 | 5.03e-6 | 80 |
| 128 | 1.14e-6 | 7.07e-11 | 8.09e-7 | 155 |
| 256 | 4.37e-9 | 1.06e-12 | 2.77e-9 | 392 |

The sampled $\|S^*S-I\|_\infty$ stayed below 2.96e-14. At 63.03 the 128 and 512 cell reflection errors were 1.01e-6 and 3.81e-11 against Trial 398's cubic errors of 1.67e-4 and 1.37e-8. Trial 397 remains a sampled conservative baseline with a measured march cost. These timings omit inversion and any online history maintenance.

#### 402. Can physical modes take over after the drive?

Use Trial 399's rigid duct and a known one-transit drive $d$ from rest. Trial 193 joined a prescribed early response to decaying sphere poles. Here compute the first transit directly and then use the rigid duct's own lossless poles. Trial 187's half-integer grid imposed a sign reversal after 32 units. The rigid frequencies follow from the taper and end conditions.

**First transit.** In distance from the taper entrance put $g(x)=-\pi\log(2)\sin(4\pi x)$. Only depths through $3/8$ can return by time one. For characteristic coordinates $0\le b\le a\le3/8$ solve the Goursat equations by 16 iterations from $m(a,b)=-g(a)/2$,

$$
p(a,b)=\int_b^a g(x-b)m(x,b)\,dx,\qquad
m(a,b)=-g(a)/2-\int_0^b g(a-y)p(a,y)\,dy.
$$

Integrate interpolating Legendre polynomials on 24 Gauss nodes per axis. The entrance reflection is $r(t)=m(t/2,t/2)$. For $0\le t<1$ set the right output to zero and sum $(r^{*j}*d)(t-j/4)$ at positive arguments for $j=1,2,3$ on the left, where $*$ denotes causal convolution. Use 24 Gauss points for the kernel powers and 200 for the drive integral. Increasing 24 to 32 changed the outputs by at most 2.54e-14. Both channels were exactly silent before their respective fronts.

**Free response.** Shoot from $U=1$ at $x=1/8$ to $5/8$ in global position with $U'=g(x-1/8)e^{2i\omega x}\bar U$. Integrate its frequency derivative alongside it. Starting at $k\pi$ for $k=1,\ldots,N$, solve $\omega_k=k\pi+\arg U$ by Newton iteration. With $U$ evaluated at the far edge, use the end pressure ratio $H$, modal mass $m_k$ and normalized endpoint vector $b_k$,

$$
H=\Re(e^{-i\omega_k}U),\qquad
m_k=\tfrac12 H^2[1-\Im(U_\omega/U)],\qquad
b_k=(1,H)^T/\sqrt{m_k}.
$$

Add $\omega_0=0$ with $b_0=(1,1)^T/\sqrt{\int A\,dx}$. For $z_k=b_{k,L}D(i\omega_k)$ from Trial 398's continuous drive transform, the two outgoing waves for $t\ge1$ are $\tfrac12\Re\sum_{k=0}^N b_k z_k e^{i\omega_k t}$. The constant terms for carriers 0 and 2 were 0.130510 and 0.069916 at both ends.

Compare at 1024 samples per transit against Trial 399's backward pressure and flow inversion with period 384, shift 0.09375, cutoff 88 and relative tolerance 2e-13. Report joint relative errors through 128 transits and the largest absolute discrepancy at the join for the high carrier.

| Positive modes | Carrier 0 | Carrier 2 | Carrier 61.37 | Join at 61.37 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 3.66e-7 | 5.92e-5 | 1.00 | 7.16e-7 |
| 32 | 3.93e-11 | 9.15e-11 | 1.00 | 7.16e-7 |
| 128 | 3.28e-11 | 3.90e-11 | 0.0985 | 0.0206 |
| 136 | 3.28e-11 | 3.90e-11 | 3.27e-6 | 1.01e-6 |
| 144 | 3.28e-11 | 3.90e-11 | 2.77e-9 | 8.44e-10 |
| 176 | 3.28e-11 | 3.90e-11 | 1.34e-9 | 7.10e-15 |

At 176 modes the high-carrier discrepancy was 6.43e-12 through 16 transits. Tightening shooting tolerance from 2e-13 to 5e-14 changed frequencies by at most 1.14e-13 and endpoint weights by at most 1.14e-14. The shifted inversion amplifies late numerical errors by up to $e^{12}$, so the 128-transit comparisons do not isolate modal truncation.

**Work and cost.** Compare sampled drive work $\int_0^1 d(d+2y_L)\,dt$ with $\sum|z_k|^2/2$. At carrier 61.37 the relative deficit fell from 0.00971 at 128 modes to 1.07e-11 at 136 despite a waveform error of 3.27e-6. With 176 modes the relative work discrepancy stayed below 1.21e-15 across all drives. After 4096 successive one-transit rotations, relative energy drift stayed below 1.12e-13 and relative state error against direct phase evaluation below 1.50e-13. Unit-modulus factors give no geometric tail bound like Trial 193's. The mode counts measure convergence for these drives only.

Building the return kernels took 1.6 ms and shooting 176 modes took 1.48 s. Per drive the first transit took 70–73 ms and free synthesis 12–13 ms. The contour reference took 47.1 s for the transfer and 14–20 ms per inversion. This split uses a fixed closure and a known end of forcing. A graph with moving branches would also need junction returns and a way to transfer stored energy as the modes change. These tests establish neither.

#### 403. Can a sliding window follow a live drive?

Trials 403–406 keep Trial 402's fixed rigid duct, initially at rest, with a prescribed left drive. Time is in one-way transits, frequency in cycles per transit and work in the same normalized port units as Trial 402. Use 1024 samples per transit unless specified. Counts $N$ exclude the retained constant mode. These sweeps test truncation on particular signals and supply no production cutoffs.

**Sliding split.** Take hops of length $H=1/2$. Within a hop let $r(s)=I_{2s}(14,14)$ using the regularized incomplete beta function. Keep the previous hop weighted by $r$ (the entire first hop at startup). Append the current hop unweighted. For current outputs add Trial 402's first-transit convolution on this pair to the free response of the state at the hop start. Sample each kernel power at step $h=1/1024$, multiply by $h$, apply order 18 Gregory endpoint corrections at its start and set its first sample to zero.

At the hop end rotate the old state by $e^{i\omega_k H}$. Starting with the second hop, weight the current half of the pair by $1-r$ to form the completed packet $p$. Add to the rotated state

$$
\Delta z_k=h b_{k,L}\sum_{j=0}^{1023}p_j e^{i\omega_k(1-jh)}.
$$

The phase measures age at transfer. The complementary share stays local for one more hop. No future samples enter the current output.

**Chirp.** Sweep linearly from 2 to 61.37 over 14 transits with cosine phase starting at zero. Apply $I_x(14,14)$ over the first and last transit with $x$ the distance to the nearer endpoint. Append two silent transits. Use Trial 399's contour inversion of the sampled drive with period 64, shift 0.5, cutoff 88 and tolerance 2e-13. Changing these to 96, 0.375, 96 and 8e-14 shifted the joint relative norm by 1.63e-13. Compare sampled work $W=h\sum d(d+2y_L)$ with final retained energy $E=\|z\|^2/2$.

| $N$ | Joint relative error | Peak absolute error at hop starts | $E/W-1$ |
| ---: | ---: | ---: | ---: |
| 128 | 1.92e-4 | 1.28e-3 | 6.78e-6 |
| 144 | 5.36e-8 | 6.45e-7 | -1.04e-10 |
| 160 | 3.15e-11 | 3.52e-10 | -4.66e-13 |
| 176 | 3.11e-13 | 4.65e-12 | -4.77e-15 |
| 208 | 2.12e-13 | 4.10e-13 | -2.66e-15 |

At 208 modes omitting endpoint corrections raised the joint error to 1.81e-7. At 176 modes shooting took 1.47 s and processing took 7.0 ms in blocks or 28.9 ms sample by sample. The sample implementation held 5,846,560 bytes of arrays including tables and matched the block outputs within 4.45e-16. Extending the sweep to 4094 transits plus two silent transits took 1.70 s in blocks with $E/W-1=2.66\times10^{-14}$.

**Arrival test.** Perturb the drive 17, 177 or 403 samples into the hop starting at time 4. All earlier samples stayed identical. For Trial 402's smooth 61.37 pulse the maximum changes before the physical left and right arrivals, respectively 1/4 and 1 transit later, were 4.44e-16 and 6.56e-12. A unit sample produced 1.28e-6 and 0.164. Dependence only on past input still permits early output.

#### 404. Which cuts need a separate echo?

**Artificial cut.** Keep the first half of Trial 402's pulse and evaluate its free right output on $[1/2,1)$, where it should vanish. At $N=176$ the hard cut gave peaks 0.00125 and 0.00183 for carriers 0 and 61.37. Multiplying by $1-r$ before transfer reduced them to 2.26e-17 and 6.59e-12. Increasing Gauss nodes from 500 to 600 changed packet transforms by less than 1.46e-14. Trial 403 keeps the complementary drive locally.

**Physical jump.** Use a unit box on $[1/4,3/8)$ or a unit-height symmetric tent on the same support. Work equals the integral of the squared drive since the first return comes later. At 32, 176 and 768 modes the missing energy fractions were 0.0501, 0.00921 and 0.00211 for the box and 0.00294, 2.29e-5 and 2.78e-7 for the tent. At 176 modes subtracting the corresponding uniform duct deficit left relative differences below 3.45e-10 for both.

For the box, keep the physical partial sum and add the omitted uniform echoes. Difference the following edge terms at the rising and falling times $q$. With age $u=t-q$, port delay $\ell=0,1$, $v=\{(u-\ell)/2\}$ the fractional part and $A=\pi^2\log^2(2)/8$, use successive terms

$$
\left\lfloor (u-\ell)/2\right\rfloor,\qquad
Au B_2(v),\qquad -A^2u^2 B_3(v)/3.
$$

The first gives right-continuous uniform echoes. The periodic Bernoulli polynomials come from expanding the phase with $\omega_n\approx n\pi+A/(n\pi)$. To avoid counting retained modes twice subtract the corresponding low sums. For $k=n\pi$, $1\le n\le N$, sum $(-1)^{n\ell}$ times $\sin(ku)/k$, $Au\cos(ku)/k^2$ and $-(Au)^2\sin(ku)/(2k^3)$ respectively. Include half the box width in the first low sum after differencing.

Compare both ports over $[1,3)$ against 768 modes with all three corrections. This is an internal convergence reference. At 176 modes joint relative error fell from 0.0957 to 9.77e-5, 1.93e-6 and 1.92e-6 as terms were added. The right peak before 1.25 fell from 0.327 to 4.59e-7 and the front rose from 0.4951 to 0.99999998. With all terms the relative errors at 64, 128 and 512 modes were 2.36e-5, 4.24e-6 and 1.25e-7.

The expansion loses accuracy as $Au/((N+1)\pi)$ grows. At 176 modes over two transits starting at 127 the corrected discrepancy was 0.000122. Starting at 4095 it reached 0.393 versus 0.156 uncorrected, with the reference itself uncertain. Explicit edge tracking also needs storage for distinct jump times and strengths as more jumps arrive.

#### 405. Can the sliding split generate energy?

Yes. Drive Trial 403 from rest with a unit sine at 87.296875 and $N=176$. At 128 and 4096 transits $W$ was -3.334 and -107.67 while $E$ after flushing one hop was 0.00502 and 0.70239. At $N=128$ and 63.296875 the work was -3.330 and -108.33. Increasing the mode count moved the failure in frequency.

**Continuous check.** Sum the work of separate sine and cosine runs. Products at lag $u$ then sum to $\cos(2\pi f u)$. Subtract the globally retained modal response from the exact local response. For Trial 402's left return kernel $K$ define

$$
F(u)=\cos(2\pi f u)\left[2K(u)-\sum_{k=0}^N b_{k,L}^2\cos(\omega_k u)\right],\qquad
J(g)=\int_0^1 F(u)g(u)\,du.
$$

For a source at hop offset $s$, a later sample in the same hop receives the full local residual. In the next hop it receives the fraction $r(s)$, or unity for the startup hop. Integrating over possible offsets gives, for $l=\max(0,H-u)$ and $a=\min(H,1-u)$,

$$
A=H+J(l),\quad B=J\left(\int_l^a r(s)\,ds\right),\quad C=J(a-l).
$$

The $H$ counts direct work. Over $m$ hops the pair work is $E_{\rm pair}+mA+(m-2)B+C$, with $E_{\rm pair}$ from Trial 402's transforms of the two time-limited tones. Grouping disjoint two-hop packets instead gives $E_{\rm pair}+mA+mC/2$ for even $m$.

Scan $N/2\pm8$ in steps of 1/64. At the minimum of $A+B$ for 176 modes, $f=87.296875$, the three terms were 0.059614, -0.086135 and -0.070369. Increasing Gauss nodes per quarter transit from 128 to 192 changed each by less than 1.14e-13 across the scan. At 128 transits the continuous work per transit was -0.0521693 versus +0.0489350 for disjoint packets. The sampled sliding result at 1024, 2048 and 4096 samples per transit approached it through -0.0520669, -0.0521181 and -0.0521437. The asymmetric cross term survives refinement. Hard packets avoid this failure here but reintroduce Trial 404's artificial cuts.

#### 406. Can symmetric windows preserve drive work?

Retain the low modes globally for the full drive. Apply matching windows to the input and output of the local residual. On each hop take $\theta(s)=\pi I_{2s}(p,p)/2$. A window $w_j$ rises as $\sin\theta$ on hop $j$ and falls as $\cos\theta$ on the next. Include partial windows at both ends so $\sum_j w_j(t)^2=1$. Multiply the exact minus retained response from $s$ to $t$ by $\sum_j w_j(t)w_j(s)$. Only lags below one transit contribute, so Trial 402 supplies the exact local part.

**Continuous work.** Stop the drive at any observation time and extend by zero. Write $Z_k(x)=b_{k,L}\int x(t)e^{-i\omega_k t}\,dt$. Each residual now pairs the same windowed drive with itself. Applying the lossless modal energy identity to each such drive and subtracting its retained energy gives

$$
W=\tfrac12\sum_{k=0}^N |Z_k(d)|^2+
\tfrac12\sum_j\sum_{k>N}|Z_k(w_jd)|^2\ge0.
$$

The second sum drops coherence between windows for omitted modes. It can absorb work even in a lossless duct. For Trial 405's 176-mode tone pair with $p=14$, integrating the window products at 64 Gauss nodes and the lag at 128 or 192 nodes per quarter gave 0.0734584 per transit over 128 transits and 0.0730913 over 4096. The sampled 128-transit pair gave 0.0734582. The 4096-transit sine alone took 4.75 s and supplied 149.69 work with only 0.70239 retained.

**Accuracy and cost.** At 176 modes the dense local operator alone held 8,388,608 bytes. For Trial 403's chirp $p=14$ gave joint relative error 1.87e-5 despite relative work agreement within 3e-15. At $p=2$ the following timings exclude mode shooting.

| $N$ | Joint relative error | Build (ms) | Process 16 transits (ms) |
| ---: | ---: | ---: | ---: |
| 176 | 4.32e-6 | 32.7 | 19.6 |
| 256 | 8.85e-7 | 39.8 | 20.8 |
| 384 | 2.19e-7 | 45.2 | 32.3 |
| 512 | 8.59e-8 | 50.7 | 34.0 |

**Sampled work.** Form the symmetric Toeplitz matrix $Q$ of one window with first column $\delta_{j0}+K_h[j]-(h/2)\sum_{k=0}^N b_{k,L}^2\cos(\omega_k jh)$ using Trial 403's weighted convolution kernel $K_h$. Its minimum eigenvalue went from -3.43e-12 at 176 modes to -1.49e-4 at 512. Clip negative eigenvalues to zero to get $Q_+$. Add the lower triangle of the windowed correction to the left return with half the diagonal, since work counts the return twice. This realizes $W=E+h\sum_j(w_jd)^TQ_+(w_jd)$ in exact arithmetic. On seven Gaussian hops (seed 406, last 83 samples zero) the absolute balance residual stayed below 2.89e-15. Projection took 173–180 ms. At $p=2$ it changed the chirp by 1.27e-14 relative to reference norm at 176 modes and 1.01e-7 at 512, leaving errors 4.32e-6 and 1.76e-7.

This construction controls sampled left drive work only. At 176 modes and $p=14$ a unit sample still produced a right peak of 0.164 before arrival, and the projection leaves that output unchanged. Neither the work identity nor these arrival tests establish two-port passivity or justify closing a graph of coupled or moving branches.

#### 407. Can a sharp echo keep its phase at late times?

Trials 407–410 are experiments on Trial 402's fixed duct from rest with a prescribed left drive. Keep Trial 403's units and sample rate. These trials change no production behavior.

**Endpoint transport.** For $k=n\pi$ above the shooting cutoff $N$, solve for the small shift $\delta=\omega-k$. On Trial 402's half-transit taper use a Riccati expansion in $z=1/(2i\omega)$,

$$
r_1=-g,\qquad r_{j+1}=r_j'+g\sum_{a=1}^{j-1}r_a r_{j-a},\qquad
r=\sum_{j=1}^Q r_j z^j,\qquad P=\int_0^{1/2}gr\,dx.
$$

Differentiate spatially by Fourier series on $4(Q+1)$ equispaced points and integrate by the periodic mean. With $r$ now evaluated at the entrance (equal at both ends) and $a=e^{i\omega/4}$, use

$$
V=e^P(1-a\bar r)/(1-|r|^2),\qquad U=V+a^5\overline{rV}.
$$

Start at $\delta=A/k$ with Trial 404's $A$. Apply three Newton updates to $\delta=\arg U$ using the frequency derivative of this expression for $U$. Trial 402 then gives the two endpoint products $G_n=b_n b_{n,L}/2$.

**Sum the box edges.** For each age $u$ subtract $(1,(-1)^n)^T\sin(ku)/k$ from $G_n\sin(\omega u)/\omega$. Restore the uniform sum as $1/2-\{(u-\ell)/2\}$ with Trial 404's port delay. Difference the two edges and add the constant mode times the box width. In each two-transit block centered at age $u_c$, keep $e^{i\delta u_c}$ intact. Expand only $e^{i\delta(u-u_c)}$ through degree eight for $n>N$. This avoids the growing age powers in Trial 404.

Fold carriers modulo $B=2048$ for inverse FFT synthesis. Evaluate through $M=B$ explicitly. Above $M$ the residual starts at order $n^{-2}$. Within each residue $s=1,\ldots,B$ sample it at ten shifted Chebyshev roots in $x=M/n$ using the residue for periodic phases. Choose weights exact on $x^j$ for $j=2,\ldots,11$ using the Hurwitz zeta sums $(M/B)^j\zeta(j,(M+s)/B)$.

**Reference.** Sum Klein–Gordon images $J_0(\sqrt{2A(u^2-j^2)})$ at integers $0\le j\le u$, even on the left and odd on the right, with half weight at zero. Replace the corresponding modes of frequency $\sqrt{k^2+2A}$ through 768 by shooting. Above 768 fit the frequency and unsigned product differences multiplied by $k^2$ in powers of $1/n$ separately modulo eight. Changing the fit from degree five on 96–512 to degree four on 128–512 and extending the residual from 32 to 128 FFT blocks changed the joint response by 1.80e-10 relative at start 4095. Both methods share the low poles.

At $N=176$ the two-transit relative error at start 4095 fell from 0.394 for Trial 404 to 0.00398 for the Klein–Gordon tail and 2.12e-5, 2.28e-9 and 5.29e-11 for $Q=2,4,8$. The last difference is below reference sensitivity. At start 1 with $Q=8$ the right peak before 1.25 was 2.52e-15 and the front was unity to rounding.

At $N=64,Q=8$ compare against $M=65536$ with twelve nodes and twelve local terms. The default discrepancy rose from 1.52e-16 at 4095 to 0.0243 at 262143. Increasing $M$ to 16384 with twelve nodes and terms reduced the latter to 7.90e-14 but still gave 2.02e-6 at 1048575. Fixed quadrature eventually misses oscillations across aliases. This calculation also needs the edge times.

#### 408. Does a positive tail recover drive work?

Stop the continuous drive at $T$. Give each additional pole its own storage with the same real left gain on injection and readout. From rest the work is

$$
W(T)=\sum_n G_{n,L}\left|\int_0^T d(t)e^{-i\omega_n t}\,dt\right|^2.
$$

Evaluate the tone integrals by shifted sinc functions. Keep 176 positive shot modes and the constant mode. All tested transport weights were positive. For Trial 405's sine at 87.296875, order eight gave 0.00525635 and 0.736355 at 128 and 4096 transits against the sliding split's -3.334 and -107.67.

Positivity alone admits a misplaced resonance. At 88.5 and 4096 transits the uniform tail gave 4194304.11, the Klein–Gordon tail 589383.57 and orders two, four and eight gave 505167.73, 504798.24 and 504798.19. At the actual first omitted frequency 88.50017465237812 the order-eight work was 4194130.64.

**Checks.** Shooting through 768 then using order eight through 524288 gave the same displayed order-eight results. Reducing the upper limit to 65536 changed the resonant work by 1.21e-6. For modes through 768 a separate 2048-function cosine projection of the operator with potential $g^2+g'$ agreed with shooting to 1.55e-8 relative in work at 4096 for these three tones and a constant drive. For the uniform tail at 87.296875, integrating the delayed echoes with the low-mode replacement agreed with the truncated spectral work within 1e-7 at six stops from 0.125 to 4096. These checks concern left work. Even the Klein–Gordon tail gave a right step peak of 2.67e-7 before arrival.

#### 409. Can a finite ring carry the live tail?

Use a two-transit real DFT at $R=1024$ samples per transit. Project out bins 0 through 176 and replace them by the shot modes with gains $c_n=b_n/\sqrt2$. For the other bins use $(1,(-1)^n)^T$ with the Nyquist gain divided by $\sqrt2$. For a hop of $H=512$ samples set $t_j=j/R$. The exact exponential update for each bin is

$$
z_n^+=e^{i\omega_n H/R}\left(z_n+c_{n,L}\sum_{j=0}^{H-1}d_j e^{-i\omega_n t_j}\right),\qquad
E=\sum_n|z_n/R|^2.
$$

Read the old state as $\Re\sum_n c_n z_n e^{i\omega_n t_j}/R$. Add the causal convolution with the response to a unit injection, halving lag zero and subtracting half the current drive on the left. This makes the sample work $d_j(d_j+2y_{L,j})/R$ equal the energy increment for exact rotations. At 88 cycles per transit the uniform upper band accumulated scaled state norm 9.81e-11 after 4096 transits. At 88.5 the norm reached 2048 from the spurious resonance.

**Dispersion.** Keep Nyquist fixed. For the other upper bins use the exact shifted hop rotation and four FFT terms $(i\delta t_j)^p/p!$, $p=0,\ldots,3$, with conjugate injection. For $\delta=A/k$ this agreed with dense evaluation within 3.68e-14 relative on five 16-transit drives. To include the first reflection set $s=-\pi^2\log(2)/k^2$, $a=e^{ik/4}$, $b=e^{5ik/4}$ and

$$
F=s(b-a),\quad \delta=A/k+\Im F,\quad
C=1+\tfrac12[\Re(s(5b-a)/4)-A/k^2],\quad
c_n=(C-\Re F,(-1)^n C)^T.
$$

At 88.5 over 4096 transits the work moved from 589380.82 with the mean shift to 505139.97 with reflection, versus 504798.29 with 768 shot modes and the mean shift above them. The reflection run took 2.01 s with $W-E=9.65\times10^{-8}$. State occupied 16400 bytes within 4515872 bytes of arrays. Processing 16 transits took 8.0–9.7 ms for Trial 403's chirp, random ternary levels held 32 samples (seed 409), Trial 405's sine and tones at modes 177 and 431.

Point sampling still leaked. Right peaks before arrival were 5.17e-5 for a unit sample and 3.45e-5 for the box. Doubling and quadrupling the rate reduced the box peak to 1.73e-5 and 8.65e-6. Shortening hops to one eighth of a transit changed these outputs by at most 1.34e-14.

#### 410. What changes with held input and mean pressure?

Hold each drive sample constant for one cell and return mean pressure over that cell. Both operations contribute $h_n=\sin(\omega_n/(2R))/(\omega_n/(2R))$ with $h_0=1$. Use Trial 409's recurrence with gains multiplied by $h_n$, including full weight at bin $R$ for its shifted physical mode. Use shooting through 176 and order-eight transport above it.

**Fold higher modes.** For $n>R$ fold modulo $2R$ onto bins $0\le k\le R$, reversing the shift sign for reflected frequencies. Sum the weighted moments of the signed shifts with Trial 407's $M=8192$ and twelve nodes. Combine both signs at zero and Nyquist with half weight each. For each bin construct four Gaussian nodes $\delta_i$ and positive left weights $w_i$ by matching

$$
\sum_i w_i\delta_i^j=\sum_{n\to k} G_{n,L} h_n^2(\pm\delta_n)^j,\qquad 0\le j<8.
$$

Scale shifts by 5000 and diagonalize the first shifted moment matrix in the metric of the unshifted matrix. Set the left gains to $\sqrt{w_i}$. Solve the first four moment equations with $G_{n,R}$ on the right and the product of left and right gains replacing $w_i$. This matches transmission for the prescribed left drive.

**Compare like inputs.** Evaluate the same held samples by geometric sums with shooting through 768 and transport through 524288. Subtract the truncated uniform result and restore the exact uniform echo work. At 4096 transits the work was

| Sine frequency | Four nodes | Held reference | Continuous sine from Trial 408 |
| ---: | ---: | ---: | ---: |
| 87.296875 | 0.719613289 | 0.719613289 | 0.736355075 |
| 88.5 | 593739.44268 | 593739.44284 | 504798.19050 |

The hold excites higher frequencies that fold onto the tone. At 88.5 the difference from the continuous sine is about 17.6%. Halving the reference cutoff changed the held result by 0.000101. Both runs had minimum prefix work zero and absolute final work defects below 7.34e-9. Setup took 17.7 ms and each run 2.74–2.89 s. State occupied 82000 bytes within 5194528 bytes of arrays.

**Arrivals and age.** Right peaks before arrival fell to 2.18e-14 for a unit cell and 2.89e-14 for the box. Both first cell means were 0.99971061. Over two transits starting at 4095, maximum box differences from the uniform-corrected held sum were 2.29e-5, 2.10e-10 and 2.04e-10 for two, four and six nodes. Halving the reference cutoff changed it by 1.77e-9. On 4096 Gaussian samples (seed 410) switching from 512-sample hops to single samples changed outputs by at most 3.85e-13. Reversing signs from index 201 left earlier outputs unchanged.

Positive weights support the exact left storage identity. Finite moment matching and the four-term FFT approximation have only been checked over the tested durations. These tests establish neither exact wavefront silence nor passivity for a coupled graph. A second drive needs its own work and cross-port checks, and moving branches still need an energy transfer rule.

#### 411. Can a fitted sine recover continuous work?

Trials 411-416 are experiments on Trial 402's duct at $R=1024$ samples per transit unless stated otherwise. They change no production behavior.

Fit a cosine and sine at frequency $f_*$ about each cell center. With $y=\pi f_*/R$ their coefficients are $(u_{j+1}+u_j)/(2\cos y)$ and $(u_{j+1}-u_j)/(2\sin y)$. For $v=\omega/(2R)$ and $s_\pm=\sin(v\pm y)/(v\pm y)$ use the readout vector

$$
g=\tfrac12\sqrt{G_{n,L}}\,(s_-+s_+,\,i(s_--s_+))^T.
$$

Inject with its conjugate transpose divided by $R$. In Trial 410's folded tail conjugate reflected gains and use three block moment orders per bin (six nodes). Pair the two coefficients with their corresponding pressure projections, taking half the same-cell impulse for the work. This computes cell work only. It requires the next endpoint and supplies no instantaneous pressure for a junction.

At 88.5 over 4096 transits the matched fit gave 504798.19058 against 504798.19050 by direct integration through mode 524288. Fitting at 88 gave 504513.20482. At 87.296875 the two fits gave 0.736355076 and 0.736936149. In all four runs minimum prefix work was zero and final absolute storage defects stayed below 1.19e-7. With 512-cell hops the state occupied 114800 bytes and runs took 4.66-5.16 s. On Gaussian data (seed 411) single-cell hops changed work per cell by at most 7.77e-16.

#### 412. Can both ports supply work?

Return to held inward flows and mean pressures. Fold the entire gain vector $v_n=h_n b_n/\sqrt2$ so each alias contributes a positive semidefinite matrix $v_nv_n^T$. Use explicit aliases through 8192 and six Gaussian nodes per residue above that cutoff. Within each bin remove right-port parity, then form an orthonormal basis $Q$ by QR on the left gain and the right-minus-left gain multiplied by $(5000\delta)^j$ for $0\le j<4$. For the signed shifts diagonalize

$$
Q^T\operatorname{diag}(\delta)Q=U\Lambda U^T,\qquad
V_{\rm new}=U^TQ^TV,\qquad V_{n,:}=v_n^T.
$$

Restore parity on output. The eight nodes matched scaled matrix moments through degree seven within 1.23e-15. State used 147600 bytes per duct. With the held 88.5 sine at both ends for 4096 transits, equal and opposite drive signs gave $W_+=0.6499880264$ and $W_-=2375018.85421$. The cross term $(W_+-W_-)/4=-593754.55105$ compared with -593754.55121 by Trial 410's uniform correction through 524288. Both minimum prefix works were zero and final absolute storage defects below 4.66e-10.

**Series test.** Join two identical ducts by opposite inward flows $q,-q$. Solve the causal convolution of $q$ with the sum of the two local self responses against the second minus first free junction pressure. Equal cell means cancel internal work. With independent exterior Gaussian flows (seed 412) over eight transits, relative pressure error against direct held convolution through 524288 was 3.29e-13 or less. A unit left cell gave a far peak below 8.61e-14 before two transits and 1.998843 at arrival. Over 128 Gaussian transits the peak junction mismatch was 2.34e-14 or less and external work minus total storage was -8.53e-14. Trial 416 checks what this held connection represents.

#### 413. Can a free pulse follow affine motion?

Apply Trial 383's scaled equations to one rigid-ended duct with $C=1-\beta s>0$, $r=\beta/C$. Release a pressure projection $a_n$ with zero velocity. For each positive mode the equations $q'=-\omega v-rq$, $v'=\omega q-5rv$ have the solution

$$
x=r/\omega,\quad F=(1+i\beta/\omega)e^{i\omega s},\qquad
(q,v)=a_n C^3\big(\Re[(1-3ix-3x^2)F],\Im F-x\Re F\big).
$$

Use $q_0=a_0 C$ and endpoint pressure $C^6\sum b_n q_n$. For a release $\cos^6(\pi x_{\rm space}/(2a))$ on $[0,a]$, $a=1/8$, project against $b_{n,L}\cos(\omega_n x_{\rm space})$. With 176 positive modes, integrate strain power $-r\sum(q^2+5v^2)$ over four transits by 512-point Gauss quadrature. For $\beta=0.04,-0.04$ the work was -0.008825825 and 0.019262461 respectively. The change in half the squared state norm agreed within 2.71e-16. Against Trial 383's wave march the worst relative endpoint error fell from 2.18e-4 at 256 cells to 3.40e-6 at 2048. Omitting the inverse-frequency mixing terms cost up to 1.23% at 1024 cells.

For a unit patch on the same interval use $a_n=b_{n,L}\sin(\omega_n a)/\omega_n$ with the zero-frequency limit. Fold the three inverse-frequency terms separately using Trial 407's uniform correction and $(N,M,\text{nodes},\text{phase terms})=(176,2048,10,9)$. Against $(768,16384,12,12)$ the relative error stayed below 1.89e-14 over two-transit windows starting at 0 and 2. The far pressure stayed below 5.61e-15 in magnitude until $s=7/8$, then reached $C^9$. At start 4094 with $\beta=-0.16/4096$ the error was 2.62e-11 versus 0.112 with the tail phase shifts suppressed. This checks free release under one prescribed affine clock. Arbitrary motion and driven moving junctions remain open.

#### 414. How long can four nodes follow a held tone?

Repeat Trial 410's held 88.5 sine with $m=177$, $S=2R$. A finite set of undamped modes away from the sampled resonance has bounded work by the geometric sum. A driven atom exactly on resonance contributes quadratically in duration $T$. Neither behavior captures the accumulating physical aliases $n=jS\pm m$. Their shifts approach $A/(\pi n)$ and their held weights approach $[S\sin(\pi m/S)/(\pi n)]^2$ in ratio. The resonant part of each geometric sum contributes a squared factor $\sin^2(\delta_n T/2)/\delta_n^2$. At density $2/S$ the leading work is therefore

$$
W(T)\sim\frac{2S\sin^2(\pi m/S)}{A^2}
\int_0^\infty\sin^2\!\left(\frac{AT}{2\pi n}\right)dn
=\frac{S\sin^2(\pi m/S)}{2A}T\approx124.259T.
$$

Here $n/T$ gives the Riemann sum variable and $\int_0^\infty(\sin u/u)^2du=\pi/2$. This growth depends on the hold and the alias alignment.

For a reference subtract the uniform sum through successive doubled cutoffs from 262144 to 2097152, restore $T^2/4$ and extrapolate away inverse third and fifth powers of the cutoff. The four-node geometric bound was 13451595. At 262144 transits the reference reached 32050703 against 5440965 with four nodes.

| Transits | Reference work | Four-node relative error magnitude | Nodes per bin tested for error below 1e-7 |
| ---: | ---: | ---: | ---: |
| 4096 | 593739.44 | 1.03e-10 | 4 |
| 65536 | 7949982.22 | 0.00465 | 8 |
| 262144 | 32050703.36 | 0.830 | 12 |
| 1048576 | 128514268.53 | 0.939 | 24 |

For the larger rules use reorthogonalized Lanczos on signed shifts starting with normalized square roots of held weights. Sum alias pairs explicitly for $1\le j<32$ and use six Gaussian nodes per sign beyond. Doubling the split changed the last work by 4.08e-5 or less. Moving from four to 24 nodes multiplies tail state per bin by six. These are geometric sum tests at selected durations, with no uniform accuracy guarantee.

#### 415. What if the drive frequency is unknown?

Interpolate each cell from $p$ consecutive samples ending $r$ samples after its left endpoint. Expand on $[-1,1]$ in Legendre polynomials by $p$-point Gaussian projection. With coefficients $c_{j\ell}$, center time $t_j$ and spherical Bessel functions $j_\ell$, the modal integral is

$$
Z_n=R^{-1}\sum_j e^{-i\omega_n t_j}\sum_{\ell=0}^{p-1}
c_{j\ell}(-i)^\ell j_\ell(\omega_n/(2R)).
$$

Measure relative error in $Z$ with squared norm $\sum G_{n,L}|Z_n|^2$ through mode 524288. Compare against exact sine integrals over 4096 transits with continuing samples at both edges. For $0\le t\le14$ use $I_{\min(1,t,14-t)}(14,14)\cos(2\pi t(2+59.37t/28))$ with Trial 403's beta taper and 16-point projection per cell. Ten points changed that reference by 2.24e-13 or less.

| Samples $p$ | Lookahead $r$ | 88.5 | 87.296875 | Chirp |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 0.0400 | 0.0238 | 0.00555 |
| 8 | 1 | 1.22e-4 | 5.88e-5 | 7.73e-7 |
| 8 | 4 | 8.31e-6 | 4.36e-6 | 5.55e-8 |
| 12 | 1 | 5.94e-6 | 2.57e-6 | 6.14e-9 |
| 12 | 6 | 3.56e-8 | 1.76e-8 | 3.99e-11 |

At 12 samples the absolute midpoint weights summed to 41.05 with one sample of lookahead versus 1.62 with six, increasing sensitivity to sample errors. At 87.296875 zero padding raised the centered error to 0.00179. Shifting the end stencils inside the record gave 6.43e-8 but required the first 12 samples at startup. This tests reconstruction of a prescribed drive. Feedback would also need a pressure projection and a way to supply the future samples.

#### 416. Does averaging commute with joining ducts?

For a duct with self impedances $L,R_d$ and transmission $T$, let $\mathcal A$ map held input to mean pressure at rate $R$. At complex frequency $s$ use

$$
s_j=s+2\pi iRj,\qquad
\mathcal A F=\sum_{j\in\mathbb Z}\left(\frac{2R\sinh(s/(2R))}{s_j}\right)^2 F(s_j).
$$

For exterior flows $(a,b)$ the two exterior pressures are $(a\mathcal A L,b\mathcal A R_d)+(-1,1)(a-b)K$. Eliminating the internal flow after averaging pairs equal mean pressures. Eliminating it at each continuous frequency enforces pressure equality throughout each cell. The two corrections are

$$
K_{\rm held}=\frac{(\mathcal A T)^2}{\mathcal A(L+R_d)},\qquad
K_{\rm continuous}=\mathcal A\!\left(\frac{T^2}{L+R_d}\right).
$$

**From rest.** Repeat Trial 412's eight-transit Gaussian case by inverse FFT on an 80-transit period with $\Re s=0.45$. Integrate the transfer equations for $|s|<80\pi$, use order-14 transport above, subtract and restore the uniform response and extrapolate the paired alias sum from 32 and 64 pairs assuming cubic inverse cutoff error. A 64-transit period at shift 0.5 with 32 pairs and order 12 changed either pressure result by less than 9.08e-13 relative. The live graph differed from the held reference by 7.11e-13 relative and from the continuous junction by 1.61e-7. Repeating each input at twice and four times the rate and averaging back reduced the latter discrepancy to 4.03e-8 and 1.01e-8 in the transform calculation.

**Near resonance.** Apply a unit left exponential from the infinite past with $s=\sigma+2\pi i f$. Compare the two exterior pressure vectors relative to the continuous junction. At $\sigma=0.5$ errors stayed below 1.01e-7 for $f=61.37,88.25,88.5,255.75,511.75,512$. At $\sigma=1/4096$ they reached 9.80%, 27.68% and 42.97% at 88.25, 255.75 and 511.75 respectively, yet stayed below 5e-14 at 88.5 and 512. Increasing from 256 to 1024 alias pairs preserved these percentages. The small shift sets an exponential memory scale of 4096 transits. This is a frequency response with prior excitation, distinct from a 4096-transit run from rest. Work balance at a held junction alone cannot certify continuous graph accuracy.

#### 417. Can pressure moments close the junction?

In Trial 416 keep the exterior holds. On each cell expand the junction flow in $\phi_l(x)=\sqrt{2l+1}P_l(x)$, $-1\le x\le1$, for $0\le l<p$. Match pressure moments $\langle P,\phi_l\rangle=\int_{-1}^1 P(x)\phi_l(x)\,dx/2$. The internal work per cell is the dot product of the flow coefficients and pressure moment mismatch divided by $R=1024$, so it vanishes even when pressure traces differ.

For each alias use $v_{jl}=\langle e^{s_j x/(2R)},\phi_l\rangle$ and $D_{ll}=(-1)^l$ for time reversal. With $H=L+R_d$, assemble

$$
M=\sum_j H(s_j)v_jv_j^T,\qquad g=\sum_j T(s_j)v_{j0}v_j,\qquad
q=(b-a)DM^{-1}g,\qquad K=g^TM^{-1}g.
$$

Here $v_j$ is a column. Subtract the uniform duct before summing and restore its contributions $H_0D$ and $T_0e_0$ to $M,g$. Use Trial 416's paired extrapolation. In its eight-transit burst from rest, relative exterior pressure error against the continuous join fell from 1.61e-7 at $p=1$ to 4.29e-13 at $p=2$. At $p=6$ internal work was 7.92e-17. Exterior work 15.885851347684 differed from stored energy by 2.01e-13 using modal projection of both ducts through 524288 with uniform tails restored.

For the unit left shifted harmonic probes at 88.25, 255.75 and 511.75, take memory $\tau=1/\Re s$. With 1024 alias pairs, peak relative pressure error at $p=6$ grew from 2.74e-9 at $\tau=4096$ to 0.200 at 65536. Even twelve moments left 6.93e-4 at 65536. Increasing to 4096 pairs reproduced that error. Work cancellation alone leaves the pressure approximation unresolved.

#### 418. Can a density replace resonant lines?

Measure work from rest up to an even stopping time $T$ for Trial 414's held sine at angular frequency $\pi m+e$, $e=2\pi K/T$ for integer $K$. Use $m=177$, $S=2048$, $p=\pi m/S$, $a=A/(\pi S)$ and $b=(\sin p/\pi)^2$. Keep Trial 410's base modes and four nodes for each nonresonant tail bin. For $n=jS+\eta m$, $\eta=\pm1$, keep the physical lines for $1\le j<J$. Approximate the remaining signed shift by $\eta a/u$ and include the first weight correction with

$$
c_\eta=-\frac{2\eta\pi^2\log(2)\sin(\pi m/4)}{\pi S A},\quad
u=j+\eta m/S+c_\eta,\quad
\ell_\eta=2[c_\eta+\eta a(\cot p-\cot(2p))/S].
$$

For a physical line of shift $\delta_n$ from $n\pi$, multiply Trial 410's held left weight by the squared geometric sum

$$
\left[\frac{\sin(\delta_n T/2)\sin(2p+2e/S)}
{S\sin((\pi(n-m)+\delta_n-e)/S)\sin((\pi(n+m)+\delta_n+e)/S)}\right]^2 .
$$

Reduce the integer phases modulo $S$ before evaluation and use limits at resonance. For each sign put $z=J-1/2+\eta m/S+c_\eta$, $y=\eta eT/2$ and $\operatorname{sinc} x=\sin(x)/x$. The effective work density and its integral are

$$
F(u)=b(1+\ell_\eta/u)\left[\frac{T}{2u}\operatorname{sinc}\left(\frac{aT}{2u}-y\right)\right]^2,\qquad
\int_z^\infty F(u)\,du=\frac{bT}{2a}\left[B(x)+\frac{2\ell_\eta}{aT}(C(x)+yB(x))\right]_{-y}^{aT/(2z)-y},
$$

$$
B(x)=\operatorname{Si}(2x)-\sin^2(x)/x,\qquad
C(x)=[\log(2|x|)+\gamma-\operatorname{Ci}(2|x|)]/2,\quad B(0)=C(0)=0.
$$

Add the midpoint Abel–Plana correction $\pi^{-1}\int_0^\infty\Im F(z+it/(2\pi))/(e^t+1)\,dt$ by 16-point Gauss–Laguerre quadrature. Apply it only for $aT/\min_\eta z^2\le5.5$ to control growth off the real axis. This empirical guard makes the required split grow as $\sqrt T$. Compare with physical resonant lines through $j=16383$, then 64-point Gaussian integration in reciprocal index with a midpoint derivative correction, and explicit nonresonant modes below $128S+R$. Both estimates share the modal transport approximation.

At $J=17$, $K=0$, relative errors stayed below 1.75e-8 at powers of two from 4096 through 8388608. At $T=2^{30}$ the guard disabled the correction. With $K=871$ near line 18 the smooth estimate missed 96.15% of the work. With $K=847$ between lines it predicted 95.91 times the reference work. Replacing the positive branch integral over 64 indices either side of the nearest predicted line (clipped at $J$) by physical lines reduced the error magnitudes to 4.82e-8 and 9.69e-5. A wider window sometimes worsened them. Moving both splits to $J=160$ enabled the correction and gave errors below 1.11e-11 for $K=0,248,250,847,871$. This estimates stopped work for specific drives. It supplies no causal junction state.

#### 419. Does elimination scale to an unequal star?

Trials 419–421 probe shifted harmonic responses with prior excitation as in Trial 416. For the star use $f=88,88.25,88.5,89,255.75,511,511.75,512$ and relative Frobenius error of the exterior impedance. Orient three Trial 416 ducts from the exterior toward a common pressure $P$. Evaluate each at $D_i s_j$ and multiply its impedance by $Z_i$, with $D=(3/4,1,5/4)$ and $Z=(1,3/2,5/8)$. For exterior flows $a_i$ eliminate the inward junction flows $q_i$ **before** applying $\mathcal A$ to the exterior map.

$$
P=\frac{\sum_i T_i a_i/R_{d,i}}{\sum_i 1/R_{d,i}},\qquad
q_i=(P-T_i a_i)/R_{d,i},\qquad
p_i=L_i a_i+T_i q_i .
$$

Folding each duct first gave peak errors of 1.42e-7 at $\tau=2$ and 59.58% at 4096. At 4096 check the central alias at 89 and 511 by integrating all three transfer matrices and solving for three exterior pressures and the shared pressure together. The matrix discrepancies were 7.60e-10 and 1.67e-8. With $a=(1,-i/4,1/2+3i/4)$ the direct solve gave $\Re(a^*p)=197.379,2869.694$. For normalized area $B_i$ and local volume flow $U_i$, 2048-point Gauss integration per segment verified

$$
\Re(a^*p)=\tau^{-1}\sum_i D_i\int_0^1
\left(B_i|p_i|^2/Z_i+Z_i|U_i|^2/B_i\right)dx
$$

within 5.35e-13 relative. This checks continuous branch power at two frequencies.

**Fold the graph.** Since $RD_i/4$ is integral, the transport phase repeats at integer aliases. Keep it fixed while interpolating the inverse-frequency terms. Starting at $j=M$, use six Gaussian nodes per sign in $M/j$ with discrete mass $1/j^2$ and restore the factor $j^2$ at evaluation. At $\tau=2^{20}$, $M=8$ gave 2.94% peak error against $M=2048$. Keep pairs 1–7, then apply the rule separately on each doubling interval from 8 to 256 and on the infinite remainder. These 87 evaluations including zero gave 5.08e-11. The reference differed by up to 2.45e-10 from paired sums extrapolated from 4096 and 8192 after uniform subtraction. Both folds share branch transport, so the smaller discrepancy measures quadrature agreement only.

#### 420. Is selective correction cheaper?

Return to Trial 417's two ducts. Write $H_j=L_j+R_{d,j}$, let $w_j^2$ include the folding and quadrature weights and use subscript $u$ for the uniform duct. Test the approximation $q_j=(T_u/H_u)/(1+A\tanh(s)/s_j)$ with the identity

$$
w_j^2 T_j^2/H_j=w_j^2 q_j(2T_j-H_j q_j)+d_j^2/H_j,\qquad d_j=w_j(T_j-H_j q_j).
$$

Correct the largest residuals first until the remaining sum of $|d_j|^2/|H_j|$ is below $10^{-12}$ times the initial exterior pressure norm divided by $\sqrt2$. This bounds the omitted correction on the chosen nodes only. Restore the uniform fold analytically. Keep $N$ explicit pairs and six Gaussian pairs for the remaining mass $1/j^2$ in $(N/j)^2$.

At each of Trial 416's six frequencies test the center and both signs of 32 angular offsets logarithmically spaced from $0.01/\tau$ to $256/\tau$. Compare unit left pressure vectors against 8192 pairs with cubic extrapolation. At $\tau=65536$, $N=16$, direct elimination took 4.41 ms versus 5.19 ms for selection over 390 probes (median of seven warm runs). Peak errors were 3.85e-13 and 9.94e-13 respectively. Direct elimination avoids sorting when all branch responses are already available.

Both methods reached 1.71e-7 at $\tau=262144$ and 2.62% at $2^{20}$. Choosing $N=\lceil 2A\tau/(2\pi R)\rceil$ places the leading tail shift below half the probe width. Direct errors at $N=49,194$ fell to 1.74e-12 and 1.02e-10 respectively. Doubling 194 and using eight Gaussian pairs changed the latter pressure by at most 1.05e-11 relative. This empirical scaling concerns shifted probes, distinct from Trial 418's finite duration rule.

#### 421. What if the delays do not align?

Repeat Trial 419 with $D=(\sqrt{1/2},1,\sqrt{3/2})$. At $\tau=2$ freezing the phase gave 44.18% peak error even at $M=2048$. Each quarter transit carries the alias phase factor $\exp(2\pi i j RD_i/4)$. Instead sum the uniform star by paths and fold only the tapered minus uniform graph at integer aliases with their actual phases.

For pressure scattering $S_{ik}=2Z_k^{-1}/\sum_l Z_l^{-1}-\delta_{ik}$ start with $\operatorname{diag} Z$. Expand $S(\operatorname{diag}(e^{-2sD})S)^n$ by counts $k_l$ of visits to each branch. Group equal counts before evaluating delays. Multiply each matrix coefficient at $(i,h)$ by $2Z_h$ and use the held-to-mean delay for $t=D_i+D_h+2\sum_l k_lD_l$,

$$
Rt=m+\theta,\quad m=\lfloor Rt\rfloor,\qquad
E(t)=e^{-sm/R}(1-\theta+\theta e^{-s/R}).
$$

At $\tau=2$ use $0\le n<44$ and 32768 residual pairs as reference. Raising depth to 60 changed the uniform map by less than 6.64e-18 relative. With 32 pairs, raw summation gave 0.00570 error versus 1.25e-9 with uniform paths restored. A separate direct sum through 65536 pairs agreed within 3.11e-11 after assigning the missing weight to the instantaneous diagonal and all returns confined to the aligned middle branch.

At $\tau=4096$ that last restoration still changed the total estimate by 1.79e-4 relative between 32768 and 65536 pairs. Holding the uniform sum fixed while refining only the taper residual changed the raw total by 1.71e-9. The long-memory uniform response remains unresolved. These stationary star tests leave general graphs and moving junctions open.

#### 422. Can two phase coordinates resolve the held star?

Use only the uniform stationary star from Trial 421. Keep Trial 419's frequencies and relative Frobenius metric through Trial 425 unless specified. Put $\sigma=1/\tau$, $s=\sigma+2\pi i f$, $R=1024$, $\alpha=s/(2\pi iR)$. For any continuous argument $u$ let $t_i=\tanh(uD_i)$, $v_i=\operatorname{sech}(uD_i)$ and $Y=\sum_i t_i/Z_i$. The exterior map is $H=\operatorname{diag}(Z_i t_i)+vv^T/Y$. Avoid diagonal cancellation near a tangent pole by computing $H_{ii}=(1+Z_i t_i\sum_{h\ne i}t_h/Z_h)/Y$.

For the held drive and mean pressure sum $H(s+2\pi i Rj)$ through $|j|\le3M$ with weight

$$
\left(\frac{\sin\pi\alpha}{\pi(j+\alpha)}\right)^2
\operatorname{sinc}^{12}((j+\alpha)/M),\qquad
\operatorname{sinc}(y)=\frac{\sin\pi y}{\pi y}.
$$

Poisson summation of the discarded window complement gives a correction only near integer sample delays. For each Trial 421 path coefficient including the instantaneous diagonal, put $m=\operatorname{round}(Rt)$, $x=Rt-m$ and add the coefficient times

$$
(\sin(\pi\alpha)/\pi)^2 e^{-sm/R}G_M(x),\qquad
G_M(x)=\frac{4\pi^2}{13!\,M}\sum_{b=0}^5(-1)^b
\binom{12}{b}(6-b-M|x|)_+^{13}.
$$

Sum aligned middle visits first with $u=e^{-2sD_2}$ and $T=S+uS_{:2}S_{2:}/(1-uS_{22})$. Use the coefficients of $T(I-\operatorname{diag}(X,0,Y')T)^{-1}$ in the two remaining round trips $X,Y'$. For powers $k,l$ use $t=D_i+D_h+2kD_1+2lD_3$ and the same $2Z_h$ factor as before. Multiply through by the determinant to recur by total degree through $k+l=N$. This costs $O(N^2)$ even when few paths satisfy $|x|<6/M$. Split fractional cycles into a 20-bit grid and remainder before multiplying by large indices.

At $\tau=2$, $(M,N)=(512,80)$ agreed with 44 path levels within 4.86e-13. At $\tau=4096$ compare against $(131072,65536)$. With that width, depths 0, 16384, 32768 and 49152 differed by 4.09e-4, 6.47e-8, 2.50e-11 and 3.49e-14 respectively. Halving the width at full depth changed the answer by 3.68e-13. Trial 421's direct sum with aligned returns restored still differed by 1.38e-8 at 8388608 pairs, worst at 512 where the matrix norm was only 0.00992. These are refinement comparisons. They leave the absolute error at long memory open.

#### 423. Can local poles recover one continuous response?

Evaluate $H(s)$ at one frequency, including individual aliases, without folding. Between consecutive distinct tangent singularities bisect $\sum_i\tan((2\pi f+x)D_i)/Z_i=0$ for 60 steps. Reduce phases about the nearest half-odd multiple of $\pi$ at 50 decimal digits before double precision arithmetic. At each root put $h_i=\sec((2\pi f+x)D_i)$, $b=h/\sqrt{\sum_i D_i h_i^2/Z_i}$ and $z=\sigma-ix$. Test

$$
H(s)\approx\operatorname{diag}Z+
\sum_{|x|\le512}bb^T\,\frac{(64/(64+z))^{16}}{z}.
$$

The filter multiplies each delayed impulse at time $t$ by the cumulative probability of a gamma distribution with shape 16 and rate 64. It suppresses the prompt term, restored separately, and is nearly one by the first return at $2\min D_i$.

For each base frequency also take the largest matrix norm found among $f+Rj$, $|j|\le65536$. Against 50-digit direct elimination, peak discrepancies over base and selected probes were 1.91e-13 at $\tau=4096$ and 1.48e-14 at 2. At 4096 the least eigenvalue of $\Re H$ exceeded 0.000190. With Trial 419's drive, $p=Ha$ and $p_i^\pm=(p_i\pm Z_i a_i)/2$, the traveling waves verified

$$
\Re(a^*p)=\sum_i
\frac{|p_i^-|^2(e^{2\sigma D_i}-1)+|p_i^+|^2(1-e^{-2\sigma D_i})}{Z_i}
$$

within 5.36e-12 relative. For 64 independent draws of three delays uniform on $[0.71,1.35]$ then $f$ uniform on $[-2^{26},2^{26}]$ (NumPy default generator, seed 423), peak matrix error was 1.26e-13. At $f=1/4$, $D=(1-10^{-9},1,1+10^{-9})$ it rose to 3.43e-11. The bracket search rejected gaps below $10^{-11}$, including ties.

#### 424. When can one asynchronous delay be summed exactly?

Return to the held fold. Keep $Z_1=1$ and let $D=(3/4+\sqrt2\,\epsilon/R,1,5/4)$. In Trial 422's formula at $s$ replace $t_1,v_1$ by zero, put $A=1+\sum_i t_i/Z_i$, $r=2/A-1$, and let $e$ select port one. Expand in returns to branch one. With Trial 421's held delay $E$, the folded map is

$$
\begin{aligned}
C_k&=\sum_{n\ge0}r^n E((2n+k)D_1),\\
H_{\rm held}&=\operatorname{diag}(1,Z_2t_2,Z_3t_3)+vv^T/A\\
&\quad+2(ev^T+ve^T)C_1/A+
(2ree^T+(1+r)vv^T/A)C_2 .
\end{aligned}
$$

For the stored ratio $RD_1=P/Q$ write $w=e^{-s/R}$ and $L(a,b,m;z,w)=\sum_{n\ge0}z^n w^{\lfloor(an+b)/m\rfloor}$. Interpolation needs just the fractional part's first moment,

$$
B_k(t)=e^{tkP/Q}L(2P,kP,Q;r e^{2tP/Q},we^{-t}),\qquad
C_k=B_k(0)+(w-1)B'_k(0).
$$

Divide $a,b$ by $m$ with quotients $p,q$, retain their remainders, replace $z$ by $zw^p$ and factor out $w^q$. For the reduced sum use the Euclidean recursion

$$
L(a,b,m;z,w)=\frac{1+(w-1)L(m,m-b+a-1,a;w,z)}{1-z},
$$

stopping at $a=0$ with $1/(1-z)$. This sums the infinite series for a represented delay. At $\epsilon=0,10^{-8},10^{-4},0.234,1/7$ and $\tau=4096,2^{20},2^{32}$ the largest change from 60 to 90 decimal digits was 5.29e-38. At 4096 direct double precision summation until $|r e^{-2sD_1}|^n\le e^{-40}$ agreed within 1.94e-9.

Independently set $RD_1=768+1/q$ for $q=1,2,8,64$. Sum the $q$ distinct aliases with weights $[\sinh(s/(2R))/(q\sinh((s+2\pi i Rj)/(2qR)))]^2$. At 60 digits the largest discrepancies were 9.19e-53 at $\tau=4096$ and 3.50e-28 at $2^{32}$. Precision agreement concerns the supplied delays. The scalar reduction relies on all other branches aligning.

At $\tau=4096$, $\epsilon=10^{-4}$, rounding delays to whole samples gave peak relative error 1.91 against the direct series. Keeping the carrier exact and rounding only alias phase increments to multiples of $1/65536$ cycle still gave 3.59%. For three triples drawn uniformly on $[0.7,1.3]$ (NumPy default generator, seed 424), the latter procedure differed by 29.2%, 5.56% and 128% from 1048576 direct pairs with missing weight assigned to $\operatorname{diag}Z$. Halving the pair count changed those references by at most 3.50e-6. A long assumed period can still displace a narrow resonance.

#### 425. What happens when tangent poles coincide?

Repeat Trial 423's continuous test. For a positive gap $(l,r)$ solve in $u=(x-l)/(r-l)$ by 56 bisections. Choose each branch's nearest tangent pole $q_i$ to the midpoint, with angle $(n_i+1/2)\pi$. Form

$$
y_i=D_i[((l-q_i)+(r-q_i))/2+(u-1/2)(r-l)].
$$

Compute the two endpoint differences separately. Solve $\sum_i\cot(y_i)/Z_i=0$ and normalize $h_i=(-1)^{n_i}(r-l)/\sin(y_i)$ as before. At a repeated pole use one residue for the tied branches $C$, zero elsewhere,

$$
G_C=\operatorname{diag}_{i\in C}(Z_i/D_i)
-\frac{cc^T}{\sum_{i\in C}1/(Z_iD_i)},\qquad
c_i=(-1)^{n_i}/D_i .
$$

Use $G_C$ in place of $bb^T$ with the same filter. Scaling by the inverse square root of the diagonal on both sides gives an orthogonal projection of rank $|C|-1$. These positive semidefinite residues retain modes with zero junction pressure that exterior flows can excite.

At $\tau=4096$ use $D=(1-h,1,1+h)$ for $h=10^{-3},10^{-6},10^{-9},10^{-12},10^{-16},10^{-24},0$ and $f=0.25,0.25001,0.251,0.4,0.75$. Peak matrix error against 50-digit elimination was below 2.67e-15 and relative power discrepancy below 1.30e-12. At equal delays and $f=0.25$ the central residue had nonzero eigenvalues 0.84241 and 1.36422. Flow $(1,-1,0)$ gave $\Re(a^*p)=10240.00020$, while flow $(1/Z_i)_i$ gave pressure $\tanh(\sigma)$ at each port.

Repeating the random probes, then setting their first two delays to one, gave peak matrix errors below 6.97e-15 and power discrepancies below 2.21e-12. The selected long-memory aliases reached 6.50e-13 matrix error. Equality here means identical computed pole positions after phase reduction. Good response accuracy at finite $\sigma$ cannot establish that every tiny splitting is resolved. These stationary uniform stars leave held folding on general graphs and moving junctions open.

#### 426. Can the correction skip unused coefficients?

Keep Trial 422's $R,s$, eight frequencies and peak relative Frobenius error through Trial 429. Times are local wall times. For the same star, sort the third branch's round-trip fractions modulo one and search circular intervals of radius $6/M$ around the negative first-branch and endpoint sum. Keep $k+l\le N$. After removing the constant matrix, each port pair needs only selected coefficients of

$$
\frac{UX+VY+WXY}{1-aX-bY+cXY},\qquad
a=T_{11},\quad b=T_{33},\quad c=ab-T_{13}T_{31}.
$$

Obtain the numerator by multiplying Trial 422's map including $2Z_h$ by the denominator after subtracting its value at the origin. The middle round trip takes two values $\pm e^{-2/\tau}$. For the negative sign convolve the numerator with inverse coefficients $a^kb^l\sum_{j=0}^{\min(k,l)}\binom{k}{j}\binom{l}{j}(1-c/(ab))^j$, retaining at most 96 terms.

For the positive sign exchange axes if necessary so $k\ge l$. Put $n=k+l+1$, $d=k-l$, $\rho=\sqrt{ab/c}$, $A=a/\rho$, $B=b/\rho$, $\theta=\arcsin(\rho\sin z)$ and $E=e^{-i\theta}$. Estimate the coefficient by

$$
\frac{A^k(-B)^l}{\pi}\Re\int
\frac{e^{i(n\theta-dz)}E}{\cos\theta}
\left(\frac{Ue^{iz}}A-\frac{Ve^{-iz}}B-\frac{WE}c\right)dz .
$$

Drop $d\ge n\rho+18(n\rho)^{1/3}$. With $v=d/n$, center the contour at $p=\arccos(\min(1,(v/\rho)\sqrt{(1-\rho^2)/(1-v^2)}))-\min(0.8,\sqrt{2(v/\rho-1)_+})$. Use $z=x-i(x-p)/2$ on a real interval about $p$ clipped to $[0,\pi]$. For $p^2\sin(p)n\rho>512$ use 64 Gauss–Legendre nodes and radius $\sqrt{128/(n\rho\sin p)}$. Otherwise use 112 nodes and radius $\sqrt{450/(n\rho\max(p,(450/(n\rho))^{1/3}))}$. These cutoffs are empirical.

At $(\tau,N,M)=(4096,65536,131072)$ the search took 0.123 s for 1179737 hits. Positive and negative coefficients took 4.08 and 0.454 s against 5.21 and 4.76 s for the dense recurrence. Peak absolute differences were 2.69e-13 and 3.73e-14 or less. Folding took another 5.61 s and changed the saved dense result by at most 4.38e-17 relatively. At $(2,80,512)$ the contour alone took 20.3 ms against 0.682 ms dense. Agreement tests coefficient extraction at fixed truncation.

#### 427. When can two delay series share a fold?

Allow an arbitrary starting offset $b/m$ and step $a/m$ in samples. For argument $x$ and rate $P$, put $w=e^{-x/P}$ and use Trial 424's Euclidean sum to compute

$$
F(x,P,a/m,b/m,r)=B(0)+(w-1)B'(0),\qquad
B(t)=e^{tb/m}L(a,b,m;r e^{ta/m},we^{-t}).
$$

For odd traversals of two delays $u,v$ in samples with return factors $1,1/2$, sum $2^{-j}F(s,R,2u,u+v+2jv,1)$ for $0\le j<80$. The held interpolation acts on the total delay. At $u=R/\sqrt2$, $v=R\sqrt{1.5}$ and $\tau=2$ the relative error against a direct $64\times64$ sum was 7.96e-13 or less. Multiplying separately folded factors gave 0.731. For $(u,v)=(768+1/13,1280+1/8)$ at $\tau=4096,2^{32}$ the shifted sum differed from a 104-alias geometric reference by at most 8.28e-25. Separate folds gave errors 3.71 and 22.0. This example relies on rapid decay in the outer index. A mixed junction can interleave the returns and give each row different coefficients.

For the actual star take $RD=(u,R,1280+1/q)$. Group aliases by $j\bmod q$. At $x_j=s+2\pi iRj$ evaluate Trial 424's matrix with $C_k=F(x_j,qR,2qu,kqu,r)$ and combine $0\le j<q$ with that trial's squared hyperbolic weights. The other branches align at rate $qR$. With $u=768+1/13$, $q=2,5,8$ and both long memories, 60-digit results agreed with full $13q$-class elimination within 3.14e-45. Eight frequencies took 0.047–0.192 s. At $q=8$ using the binary64 values of $R/\sqrt2$ and $768+10^{-8}\sqrt2$, changing from 50 to 75 digits shifted results by at most 2.06e-28. At $\tau=2$ agreement with 44 path levels was within 4.48e-13. Large common periods still make enumeration expensive.

#### 428. Which phases belong to the ports?

Label each directed wave state $h$ by its edge delay $d_h$ in samples. Let $T$ reverse each edge then scatter at each node by $2ww^T-I$, with $w$ proportional to $1/\sqrt Z$ and normalized locally. Along a spanning tree of nonzero transitions set $g_i=g_h+d_h$ from root potential zero. For alias $j$ replace the propagation factor on $h\to i$ by

$$
e^{-sd_h/R}e^{-2\pi ij(d_h+g_h-g_i)}.
$$

This diagonal change of basis removes tree phases. Multiply each resulting port entry $(i,h)$ by $e^{-2\pi ij(g_i-g_h)}$ before averaging. Measure the residual phase group by the rank of its independent radical coordinates and the period of its purely rational subgroup modulo one, using integer Hermite reduction.

Use edges $(2,0),(0,1),(0,1),(0,1),(1,3)$ with impedances $(1,1.5,0.625,1.25,0.875)$ and delays $(768,864,1024,1152,1280)+(1,3,5,7,9)/64$. Split the second edge after $380+\sqrt{13}/16$ samples with matched impedance. Its extra phase disappears because the split cannot reflect. Raising the first segment's impedance by $1/64$ restores that phase.

| Variant | Edge (rank, period) | Residual (rank, period) |
|---|---|---|
| Matched split | (1, 64) | (0, 32) |
| Mismatched split | (1, 64) | (1, 32) |
| Replace all five fractions by halves, matched | (1, 2) | (0, 1) |
| Add $(a,b,a+b,2a-b,a)$ with $(a,b)=(\sqrt2,\sqrt3)/16$, matched | (3, 64) | (2, 32) |
| Replace third and fourth edges by $(0,4),(1,5)$ and add $(\sqrt2,\sqrt3,\sqrt5,\sqrt7,\sqrt{11})/16$, matched | (6, 1) | (5, 1) |

At $\tau=2,4096$ test aliases $0$ through $63$ and $-65536,-7,65537,8388608$. Restored maps agreed with unreduced waves within 2.82e-12 and nodal pressure within 1.57e-11. The real part matched the wave Gram matrix weighted by $1-e^{-2d_h/(R\tau)}$ within 1.81e-12. For residual rank zero and period $q$, combine the weights of aliases $j,j+q$ from the $2q$-class fold with their respective port phases. The result agreed with 50-digit nodal elimination within 1.46e-12. Dropping port phases gave errors up to 934. At $f=512,\tau=4096$ the 32-class fold took 0.306 ms versus 68.4 ms for $|j|\le4096$, which still differed by 1.23e-4.

#### 429. Can a single free bridge connect four ports?

Join two pairs of leaves by a bridge of impedance $Z_b=1.5$ and delay $u$ samples. Use leaf impedances $(1,0.625,1.25,0.875)$ and delays $(768,1024,1152,1280)+m/(2q)$ with $m=(1,4,7,10)$. At each Trial 427 class $x_j$ compute Trial 422's $t,v$ separately on each side and put

$$
A=1/Z_b+\sum_i t_i/Z_i,\quad D=\operatorname{diag}(Z_i t_i)+vv^T/A,\quad
l=v/A,\quad r=2/(Z_b A)-1 .
$$

Use subscripts $L,R$ for the sides. The base matrix is $\operatorname{diag}(D_L,D_R)$. Odd crossings have upper right block $2l_Ll_R^T/Z_b$, its transpose below and zero diagonal blocks. Even positive crossings have matrix $2\operatorname{diag}(r_Rl_Ll_L^T,r_Ll_Rl_R^T)/Z_b$. For entry $(i,k)$ put $h=((m_i-m_k)\bmod 2)/2$, $P=qR$, $x=x_j$. Weight these three matrices respectively by

$$
e^{xh/P}\left(1+h(e^{-x/P}-1),\
F(x,P,2qu,qu+h,r_Lr_R),\
F(x,P,2qu,2qu+h,r_Lr_R)\right).
$$

The shift restores the alternating port sign within a class while the exponential cancels its extra carrier delay. Combine classes as in Trial 427.

For $u=864+1/13$, $q=1,4$ and $\tau=2,4096,2^{32}$ compare at 55 digits with six-node elimination over $26q$ aliases. Independently check work for drive $(1,i,-0.25,0.5-0.25i)$ by reconstructing outward edge waves $a=(p_i-dp_k)/(1-d^2)$ and $b$ with endpoints exchanged, where $d$ is the complex propagation factor. Sum $[(1-|d|^2)(|a|^2+|b|^2)+4i\Im(d)\Re(\bar a b)]/Z$ over edges, apply complex alias weights and only then take the real part.

Matrix and relative work errors stayed below 1.54e-24 and 3.76e-24. For $q=4,\tau=2^{32}$ the reduction took 0.200 s against 3.23 s including the independent work check. Setting every shift to zero gave matrix error 2.02e8. At $q=4$ with binary64 bridge delays $864+\sqrt2/16$ and $864+10^{-8}\sqrt2$, the largest change from 55 to 85 digits was 1.45e-24 or less. These precision checks cover one freely chosen bridge with periodic leaves. Multiple independent feedback phases and moving graphs remain open.

#### 430. Can two return axes separate?

Use Trial 422's star, eight frequencies and peak relative Frobenius error through Trial 431. In the matrix $T(I-\operatorname{diag}(xX,0,yY)T)^{-1}$ put $x=e^{-2D_1/\tau}$ and $y=e^{-2D_3/\tau}$. The determinant is $D(X,Y)=1-aX-bY+cXY$ with Trial 426's $a,b,c$ scaled by $x,y,xy$ respectively. For the real middle returns $\pm e^{-2/\tau}$ set

$$
h=\frac{2(a-bc)}{1+a^2-b^2-c^2},\quad
p=\frac h{1+\sqrt{1-h^2}},\quad
q=p\text{ with }a,b\text{ exchanged},\quad
v=\frac{\sqrt{(1-p^2)(1-q^2)}}{D(p,q)},\quad r=(ab-c)v^2 .
$$

The Möbius substitutions cancel both linear terms in the transformed denominator. Expanding the remaining geometric series gives

$$
B_j(p,X)=\frac{\sqrt{1-p^2}}{1-pX}
\left(\frac{X-p}{1-pX}\right)^j,\qquad
\frac1D=v\sum_{j\ge0}r^j B_j(p,X)B_j(q,Y).
$$

For these interior centers the Taylor coefficient vectors on each axis are orthonormal. Thus the relative Frobenius tail of the infinite inverse kernel after $K$ terms is exactly $|r|^K$. Multiplying by the bilinear matrix numerator shifts each axis by at most one. The tail formula applies before those shifts, finite cutoffs and held summation.

Compute centers and weights at 55 digits, then use binary64 recurrences through degree $N$ on each axis. For entry $(i,h)$ split $R(2kD_1+D_i)$ and $R(2lD_3+D_h)$ into integer and fractional parts $(m,u),(n,t)$ as in Trial 422. Multiply by $2Z_h e^{-(D_i+D_h)/\tau}e^{(u+t)/(R\tau)}e^{-2\pi i f(m+n)/R}$. For $w=e^{-s/R}$ the remaining factor is $1+(w-1)(u+t)$ below $u+t=1$ and $w[1+(w-1)(u+t-1)]$ above. Sort by $t$ and split prefix sums of the weighted right coefficients and their first moments at $1-u$. This evaluates both pieces in linear work per rank after sorting and locating splits. Restore $\operatorname{diag}Z$.

At $\tau=2$, $K=20,N=80$ took 10.7 ms across both signs and agreed with 44 path levels (93 ms) within 4.86e-13. At $\tau=4096$ compare with Trial 422's finest fold. The negative sign had $r=0.14835$ but $p,q$ near $-0.9992,-0.9987$. At $K=20$ increasing $N$ from 16384 to 32768 reduced error from 2.14e-8 to 8.31e-14 in 3.17 s for three frequencies. At the latter depth $K=15$ gave 4.46e-13 or less. The positive sign gave error 166 at both $N=128,256$ with $K=20$. Its $r=0.998919$ requires 25542 terms for a 1e-12 kernel tail, rising to 6538635 at $\tau=2^{20}$ against 15 for the negative sign.

#### 431. When do opposing delays share one phase?

Set $RD=(768+d,R,1280-d+\delta)$ with $\delta=0$ for $q=1$ and $1/q$ otherwise. Within Trial 427's class $x=x_j$, rate $P=qR$, the residual one-way phases are $z,1,z^{-1}$ with $z=e^{-2\pi i lqd}$ for alias $j+ql$. Put $t_i=e^{-xD_i}$, $X=t_1^2,Y=t_3^2$ and form Trial 422's matrix with returns $Xz^2,Yz^{-2}$. Using unscaled Trial 426 coefficients its determinant is $C-Az^2-Bz^{-2}$ with $(C,A,B)=(1+cXY,aX,bY)$. Choose the sign of $\Delta=\sqrt{C^2-4AB}$ maximizing $|C+\Delta|$. For $(p,m)=2(A,B)/(C+\Delta)$ check both moduli below one. Then

$$
\frac{\Delta}{C-Az^2-Bz^{-2}}
=\sum_{n\ge0}p^n z^{2n}+\sum_{n\ge0}m^n z^{-2n}-1 .
$$

For each numerator power $z^b$ ($b=0,\pm2$) include the endpoint power by taking $u=\{(b+4-i-h)qd\}$ with one-based ports. Put $a_\pm=\{\pm2qd\}$, $(r_+,r_-)=(p,m)$. Replace that power divided by the determinant by

$$
\frac{e^{xu/P}}{\Delta}
\left[\sum_{\pm}F(x,P,a_\pm,u,r_\pm e^{xa_\pm/P})
-1-u(e^{-x/P}-1)\right].
$$

The subtraction counts the central term once. Multiply by $2Z_h t_i t_h$, restore the diagonal and combine classes as in Trial 427.

At 55 digits test $d=1/13$, $q=1,4$, $\tau=2,4096,2^{32}$ and $d=1/257,q=1$ at the longest memory. Against full periodic nodal elimination, matrix errors stayed below 7.22e-34 and relative work errors below 1.11e-34 using Trial 423's wave losses plus $2i\Im(p_i^-\overline{p_i^+})/Z_i$ before weighting for drive $(1,-i/4,0.5+0.75i)$. At the longest memory and $q=1$ the reduction took 91 ms versus 58 ms for 13 classes and 117 ms versus 1131 ms for 257. For binary64 $d=\sqrt2/16$, both $q$ values agreed with 44 path levels within 4.47e-13 at $\tau=2$. Raising precision to 85 digits changed results by at most 1.68e-41 across all three memories.

The phase relation must hold exactly. Add $\epsilon$ samples to branch one at $d=1/13,q=1$ and keep the perturbed carrier but force opposing alias phases. Against Trial 427's exact 13-class split, $\epsilon=10^{-8},10^{-12},10^{-16}$ gave errors 8112, 0.0340 and 3.29e-6 at $\tau=2^{32}$, reproduced at 85 digits. At 4096 the largest was 6.27e-4 or less.

#### 432. Does angular energy balance certify the wave?

Switch to stationary two-dimensional scattering by two rigid unit cylinders centered at $c_i=\pm(1+g/2)$. Illuminate with $e^{-ik\hat d\cdot x}$ at direction $\alpha=0.67$ radians. Around each center use outgoing waves $a_{in}H_n(kr)e^{in\theta}$ with $H=H^{(2)}$, $|n|\le M$. In the angular Laurent basis solve $(I-G)b=s$ for $b_{in}=H'_n(k)a_{in}$. Translation from $j$ to $i$ with $c_i-c_j=L e^{i\beta}$ gives

$$
G_{in,jm}=-J'_n(k)\frac{H_{m-n}(kL)e^{i(m-n)\beta}}{H'_m(k)},\quad
G_{ii}=0,\qquad
s_{in}=-J'_n(k)e^{-ik\hat d\cdot c_i}(-i e^{-i\alpha})^n .
$$

Sample 512 angles $\phi=2\pi(l+0.37)/512$. Measure peak total normal derivative divided by $k$ on both walls. For $F(\phi)=\sum_{i,n}a_{in}i^n e^{in\phi+ikc_i\cos\phi}$ use relative vector error against a finer solve and flux defect $|P+\Re F(\alpha)|/P$ with $P$ the mean of $|F|^2$. Sweep $k=4,24$ and gaps $1,0.1,0.01$. At $k=24,g=1,M=8$ flux defect was 2.17e-16 despite far error 0.822 against $M=104$ and wall residual 1.09. The truncated system can conserve energy while missing angular content.

At $k=24,g=0.01$ refine against $M=192$. Times average ten warmed assemblies and dense solves.

| $M$ | ms | Far error | Wall residual | Flux defect |
|---|---|---|---|---|
| 104 | 11.65 | 1.62e-9 | 5.56e-5 | 5.72e-16 |
| 144 | 24.9 | 4.22e-13 | 1.15e-6 | 5.72e-16 |
| 192 | 53.39 | reference | 1.01e-8 | 3.82e-16 |

At $M=104$ reducing the gap from 1 to 0.01 raised the spectral radius of $G$ from 0.517 to 0.926. Twenty iterations of $b\gets s+Gb$ from zero gave far errors 9.85e-7 and 0.072 relative to their own dense solves. Return depth and angular resolution incur separate errors.

#### 433. Do extra centers resolve the gap?

Keep Trial 432's gap 0.01. Retain $|n|\le M-Q$ at each cylinder center and move $2Q$ modes per cylinder to its interior focus $\operatorname{sign}(c_i)\sqrt{c_i^2-1}$ with $1\le|n|\le Q$. This preserves $4M+2$ columns. Fit the total normal derivative to zero at $N$ equispaced points per wall starting at angle zero. Scale each column by its peak magnitude then to unit norm, solve least squares with relative singular cutoff 1e-13 and undo scaling. Check on 2048 points per wall offset by 0.37 of a step. A separate direct Hankel derivative check at 512 offset points differed from the recurrence by less than 2.93e-13 in three fits.

At $k=24$ compare with Trial 432's $M=192$ far field. Times are medians of three warmed assemblies and fits. The condition number uses all singular values after scaling.

| $M,Q$ | $N$ | ms | Condition number | Wall residual | Far error |
|---|---|---|---|---|---|
| 64, 0 | 512 | 52.66 | 19.1 | 0.00306 | 1.54e-4 |
| 64, 12 | 512 | 53.86 | 2.62e9 | 4.37e-7 | 3.06e-13 |
| 80, 16 | 512 | 73.7 | 6.17e12 | 1.99e-6 | 4.24e-11 |
| 80, 16 | 1024 | 138.8 | 1.13e12 | 1.98e-10 | 1.59e-13 |
| 88, 18 | 1024 | 158.3 | 2.46e13 | 5.11e-11 | 3.33e-14 |

Moving modes improved the wall fit at fixed column count but made the columns nearly dependent. Increasing order at fixed sampling even worsened the residual. Doubling sampling recovered accuracy, though the last fit retained only 350 of 354 directions. At $k=4$ the two finest fits differed by 2.56e-15 in the far field while both differed from the centered $M=104$ solve by about 3.09e-11. Centered refinement from 96 to 104 itself changed that field by 1.31e-10. These comparisons establish neither absolute accuracy nor a speed advantage over the centered solve.

#### 434. Can orthogonal traces resolve the gap?

Keep Trial 433's geometry, column budget and wall check. Measure each local angle from the ray toward the other center. Retain Fourier modes through $P=M-Q$ in the normalized outgoing derivative $b$ of Trial 432. With $z=e^{i\theta}$ append the following Möbius traces and their conjugates for $0\le j<Q$.

$$
z^{P+1}\frac{\sqrt{1-a^2}}{1-az}
\left(\frac{z-a}{1-az}\right)^j .
$$

Compute the unshifted factors by a 4096-point FFT, keep orders 0 through $E-P-1$ and orthonormalize by QR before shifting. Evaluate the resulting centered waves through order $E$ by Hankel recurrence, dividing order $n>0$ by $\prod_{r=1}^n\max(1,2(r-1)/k)$ in both numerator and wall normalization. Fit unit-norm columns as in Trial 433. At $k=24,M=64,Q=12,E=224,N=512$ the wall residual for $a=0.55,0.85,0.905$ was 1.76e-4, 1.04e-9 and 4.73e-8 respectively.

Use $a=0.85,k=24$ below. Times are medians of three warmed basis constructions, assemblies and fits including expansion back to $b$. All fits retained full rank with scaled condition number about 19.1. Far differences use orders through 80 against the centered $M=192$ reference.

| $M,Q$ | $E,N$ | ms | Wall residual | Relative far difference |
|---|---|---|---|---|
| 64, 12 | 384, 512 | 78.2 | 7.97e-10 | 9.98e-15 |
| 80, 16 | 224, 512 | 74.7 | 4.46e-10 | 1.06e-14 |
| 80, 16 | 384, 512 | 101.9 | 1.01e-12 | 1.01e-14 |
| 80, 16 | 512, 1024 | 209.7 | 6.33e-13 | 1.01e-14 |
| 88, 18 | 384, 512 | 107.8 | 1.52e-13 | 1.04e-14 |

At $E=384,N=512$ across these three column budgets and $k=4,24$, peak trace Gram defect was 6.67e-16 or less. A separate Hankel ratio recurrence reproduced peak wall residuals within 1.77e-15. At $k=4$ shifting the fit grid by 0.29 step and extending the far sum to 96 changed the far field by less than 3e-15 relatively, yet the centered $M=104$ comparison stayed near 3.09e-11. These are refinement checks. The small fitted basis still requires evaluating and projecting $2E+1$ modes per cylinder.

#### 435. Can a Gaussian shorten the held star calculation?

Return to Trial 422's eight frequencies. Replace the sinc window alone by $\exp[-\pi((j+\alpha)/M)^2]$ and sum through $|j|\le\lceil M\sqrt{B/\pi}\rceil$. In the correction use

$$
G_M(x)=\frac{2\pi}{M}\left(e^{-\pi y^2}-\pi y\operatorname{erfc}(\sqrt{\pi}y)\right),\qquad y=M|x|.
$$

The Gaussian has infinite support. Approximate the correction by keeping the nearest sample and searching Trial 426's circular intervals with radius $\sqrt{B/\pi}/M$ through degree $\lfloor\tau B/(2D_1)\rfloor$. For positive degrees require $\pi y^2+t/\tau<B$ and apply Trial 426's sparse extraction including its positive-sign cutoff. At degree zero keep the instantaneous diagonal and the aligned middle term $2Z_2T_{22}e^{-2s}$ on that port.

Measure peak relative Frobenius difference of the full matrix and peak relative difference of $o^*Hd$ for $d=(1,i,-0.5)^T$, $o=(0.5i,-1,0.75)^T$. At $(\tau,M,B)=(2,128,36)$ both agreed with 44 path levels within 5.56e-13. At $(4096,65536,20)$ compare with Trial 422's finest fold. Each frequency used 330715 aliases. Times sum search, extraction, direct summation and correction per group in one run.

| Middle sign | Selected coefficients | s | Matrix before correction | Matrix after | Scalar after |
|---|---|---|---|---|---|
| Positive | 54843 | 1.695 | 1.48e-3 | 8.62e-13 | 7.89e-13 |
| Negative | 238664 | 0.732 | 2.50e-6 | 3.47e-15 | 6.54e-15 |

For the positive group, doubling $M$ halved the selected count to 27407 but raised direct summation from 0.712 to 1.446 s. Raising $B$ from 16 to 20 to 28 at the original width gave matrix differences 5.43e-12, 8.62e-13 and 8.63e-13. At 512 Hz and $B=20$, summing real and imaginary parts separately with `math.fsum` changed the matrix by 1.00e-12 relatively and left 4.15e-13 against the reference. At $B=24$ the careful sums for $M=32768,65536,131072$ stayed within 6.15e-14 of that careful result and about 4.10e-13 from the reference. Cancellation affects the observed floor. Neither the empirical cutoffs nor this agreement bound absolute error.

#### 436. Where should image multipoles sit?

For Trial 433's right center $c=1.005$, let $\mu=\operatorname{arcosh}c$ and $a=\sqrt{c^2-1}$. Static reflection generates $p_0=c$, $p_{j+1}=c-1/(c+p_j)=a\coth((j+2)\mu)$, tending to the focus $a$. For a uniform incident gradient start with $A_0=e^{i\alpha}$ and set $A_{j+1}=-\bar A_j/(c+p_j)^2$. At $z=c+u$ on the right wall check the real part of

$$
u\left[e^{-i\alpha}-\sum_{j=0}^{J-1} A_j\left((z-p_j)^{-2}+(z+p_j)^{-2}\right)\right].
$$

On Trial 433's check grid the peak magnitude fell from 0.362 at $J=10$ to 3.81e-7 at 80 and 6.60e-15 at 200. For finite $k$ borrow only the locations. Refit the outgoing Hankel amplitudes through order $M-Q$ at the centers and orders $\pm1,\ldots,\pm Q$ at each of $\pm p_j$. At $N=512$ choose $j$ from $3,5,7,9,11,\infty$ by peak residual on 512 points per wall offset half a step. Report Trial 433's separate 2048-point check at $k=24,\alpha=0.67$. All three searches picked 7. Times are medians of three warmed runs.

| $M,Q$ | Focus residual | Selected residual | Selected rank | Selected far difference | One fit / search (ms) |
|---|---|---|---|---|---|
| 56, 8 | 5.34e-6 | 2.47e-7 | 226/226 | 1.45e-12 | 44.5 / 383 |
| 64, 12 | 4.37e-7 | 1.47e-9 | 258/258 | 9.88e-13 | 54.4 / 452 |
| 80, 16 | 1.99e-6 | 2.45e-11 | 314/322 | 3.65e-14 | 72.1 / 610 |

At $(64,12)$ selection raised the scaled condition number from 2.62e9 to 1.08e12 and worsened the far comparison from 3.06e-13. Spreading dipoles over $j=1,\ldots,12$ retained only 250 directions and gave wall residual 3.33e-9. The same search also picked 7 at incidence 1.5 radians for $(64,12)$ and at $k=12,\alpha=0.67$ for $(44,10)$. In the latter case the centered reference changed by 3.36e-13 from order 134 to 144, exceeding the selected far difference of 4.85e-14. These tests establish no universal image index.

#### 437. Which reflection blocks can be omitted?

Use Trial 432 at $k=24,g=0.01$. Reflections in $x$ and $y$ commute with the centered system. For parities $\xi,\eta\in\{-1,1\}$ project the incident wave by averaging its four reflections with weights $1,\xi,\eta,\xi\eta$. Solve only the left equations for $0\le n\le M$, skipping zero for $\eta=-1$. Substitute $b_{i,-n}=\eta b_{i,n}$ and $b_{R,n}=\xi\eta(-1)^n b_{L,n}$ before solving. Summing all four solutions preserves every retained mode.

| $M$ | Dense ms | Four blocks ms | Four blocks wall residual |
|---|---|---|---|
| 64 | 4.06 | 0.631 | 0.00239 |
| 104 | 11.50 | 1.86 | 5.56e-5 |
| 144 | 24.08 | 3.26 | 1.15e-6 |
| 192 | 54.24 | 7.19 | 1.01e-8 |

Times are medians of 11 warmed assemblies and solves including coefficient reconstruction. Relative differences from the same-order dense solve stayed below 1.40e-14 in $b$ and 6.22e-15 in the far field. The relative full equation residual stayed below 5.27e-15. Angular truncation remains visible on the walls.

At $M=192$ the two $y$-even blocks took 4.39 ms. Odd waves vanish on the axis, giving relative far difference 2.20e-15 at zero radians but 0.134, 0.745 and 0.341 at 0.01, 0.05 and 0.1 radians. The doubly even block alone took 3.45 ms and matched the projected outgoing coefficients within 1.91e-14 relatively. Its wall residual was 8.88e-9 for $\cos(kx\cos\alpha)\cos(ky\sin\alpha)$ and 0.983 for the original plane wave. Despite flux defect 8.77e-16 it carried only 32.6% of the full scattered power and differed by 0.821 in the far field. Omit a block only when the drive or the requested observable annihilates it.

#### 438. Can reflection symmetry accelerate the image fit?

Use Trial 436's image depth $a_j=c-\sinh\mu\coth((j+1)\mu)$ as the Möbius parameter in Trial 434, with $c=1+g/2$ and $\mu=\operatorname{arcosh}c$. Start with $j=7$. For each vertical parity $\eta$ fold columns $n,-n$ into their signed sum, omit zero for odd parity and keep the upper half of the local angular grid including both endpoints. Divide endpoint rows and data by $\sqrt2$ to preserve relative least-squares weights. For self and cross matrices $S,T$ in this basis, fit $S\pm T$ to $(r_L\pm r_R)/2$ with $r_i(\theta)=[s_i(\theta)+\eta s_i(-\theta)]/2$ for wall data $s_i$. Reconstruct both walls and sum all four contributions.

At $k=24,\alpha=0.67,g=0.01,E=384,N=512$ use Trial 434's checks and median of three warmed runs. The centered order 192 parity solve took 6.44 ms with wall residual 1.01e-8.

| $M,Q$ | Full / split fit (ms) | Split wall residual | Relative far difference from centered |
|---|---|---|---|
| 64, 12 | 76.9 / 32.9 | 1.06e-9 | 7.31e-15 |
| 80, 16 | 96.8 / 34.8 | 1.38e-12 | 7.08e-15 |
| 88, 18 | 108 / 38.0 | 3.01e-13 | 7.27e-15 |

Across 13 comparisons spanning gaps 0.001 to 1 and $k=4,12,24$, full and split fits differed by at most 1.68e-14 relatively in $b$ and 4.99e-15 in the far field. Sampling matters. At $(80,16)$ reducing $N$ to 320 raised the largest scaled block condition number from 18.4 to 4.20e6 and the wall residual to 3.52e-7. At 192 the full fit retained only 311 of 322 directions.

At $g=0.001$ use $(M,Q,E,N)=(80,16,768,1024)$. Compare the far field through order 80 against a finer fit $(104,24,1152,1536)$ at $a=0.94$ through order 96. Its wall residuals were 2.03e-11 and 5.12e-12 respectively. A separate Hankel ratio recurrence confirmed the trial wall peaks within 1e-12.

| Image $j$ | Wall / relative far difference at $(k,\alpha)=(24,0.67)$ | Wall / relative far difference at $(4,1.5)$ |
|---|---|---|
| 7 | 7.83e-5 / 7.13e-8 | 3.39e-4 / 5.81e-8 |
| 14 | 8.70e-8 / 7.92e-14 | 3.46e-7 / 4.19e-14 |
| 21 | 3.05e-6 / 3.97e-14 | 5.56e-9 / 4.41e-15 |
| Focus | 5.99e-4 / 6.38e-12 | 2.51e-6 / 3.96e-14 |

The image location with the smallest wall residual changed with the wave. At $k=24$ the centered order 192 solution itself differed by 4.44e-7 from the finer far field and left wall residual 0.00140. Neither a fixed image index nor agreement with a centered solve certifies convergence.

#### 439. Can receiver adjoints cover an angular interval?

For Trial 432 at $k=24,g=0.01,M=192$ factor $A=I-G$ once. Stack drives $S$ at angles $2\pi(l+0.23)/257$. Let $R$ map $b$ to the far field. Solve $A^*Z=R^*$ at selected receiver angles, then evaluate $W(Z^*S)$ for 512 held-out angles $\phi=h[2(l+0.37)/512-1]$. For $q$ Chebyshev nodes $h\cos t_j$, $t_j=\pi(j+1/2)/q$, normalize each row of $W$ from $(-1)^j\sin t_j/(\phi/h-\cos t_j)$. For the full circle also try odd $q$ and uniform nodes $2\pi j/q$ with weights $\sin(qx)/(q\sin x)$ for $x=(\phi-2\pi j/q)/2$.

Compare with $R(\phi)A^{-1}S$ at the same order. Report relative Frobenius error, maximum absolute error divided by the reference peak and worst relative column norm. Times are medians of seven warmed batches in ms for adjoint construction, weights and application.

| Half-width $h$ (rad) | Nodes | Frobenius | Peak | Worst drive | Setup / weights / apply |
|---|---|---|---|---|---|
| 0.1 | 16 | 3.20e-12 | 2.79e-12 | 2.09e-11 | 2.66 / 0.042 / 1.43 |
| 1 | 16 | 0.817 | 0.754 | 1.02 | 2.55 / 0.042 / 1.48 |
| 1 | 80 | 3.50e-15 | 4.72e-15 | 5.57e-15 | 10.8 / 0.078 / 3.81 |
| $\pi$ | 224 | 4.03e-13 | 3.33e-13 | 8.59e-13 | 31.2 / 0.922 / 9.85 |
| $\pi$ | 161 uniform | 1.52e-14 | 3.69e-14 | 2.26e-14 | 22.9 / 2.24 / 7.35 |

Common assembly and factorization took 53.7 ms and drive construction 6.92 ms. Direct solves took 29.1 ms plus 9.90–10.31 ms for receiver rows and 12.37–12.55 ms for evaluation. All 512 adjoints took 70.1–71.3 ms to build and 12.1–13.2 ms to apply with Frobenius error below 8.21e-16. Reuse depends on fixed geometry and frequency. At $h=0.1$ the 16-node error stayed near 3.20e-12 on 1025 points including endpoints. Dropping odd waves gave 0.580 on the held-out grid. These comparisons measure receiver interpolation and solve errors only.

#### 440. Can symmetric factors survive unequal radii?

At $k=24,\alpha=0.67$ keep centers $\pm1.005$ and radii $r_L=1+\epsilon,r_R=1-\epsilon$ so the gap stays 0.01. In Trial 432 evaluate $J'_n$ at the receiving $kr_i$ and normalize each outgoing mode by $H'_n(kr_i)$ at its own wall. Reflection across the horizontal axis still gives two independent systems $A_\epsilon b=s_\epsilon$. Exchanging cylinders now couples Trial 437's other two parities. Reuse the four equal-radius factors as a preconditioner in each surviving system.

$$
b_0=A_0^{-1}s_\epsilon,\qquad
b_{j+1}=b_j+A_0^{-1}(s_\epsilon-A_\epsilon b_j).
$$

At $M=104$ sweep nine equally spaced perturbations from -0.01 to 0.01. Compare with a dense solve at each radius pair. Times at $\epsilon=0.01$ include assembly and reconstruction, taking medians of 11 warmed runs. Preparing the reusable factors separately took 2.11 ms.

| Corrections | Mean / worst relative far difference | Worst relative equation residual | Worst peak wall difference | ms |
|---|---|---|---|---|
| 0 | 0.0788 / 0.147 | 0.127 | 0.292 | 1.88 |
| 4 | 3.11e-7 / 1.14e-6 | 1.04e-6 | 1.69e-6 | 2.10 |
| 8 | 9.36e-13 / 4.00e-12 | 3.65e-12 | 6.24e-12 | 2.71 |
| 32 | 1.75e-15 / 1.83e-15 | 1.49e-15 | 3.29e-15 | 5.16 |
| Direct two blocks | 1.75e-15 / 1.82e-15 | 1.51e-15 | 2.97e-15 | 4.55 |

The dense solve took 9.85 ms. Averaging the two cross operators to discard parity coupling took 2.71 ms with mean and worst relative far differences 0.0779 and 0.144. At $\epsilon=0.01$ the direct wall residual fell from 6.23e-5 to 1.33e-6 as $M$ rose to 144 even though eight corrections matched each order's far field within 4.01e-12.

The largest spectral radius of $I-A_0^{-1}A_\epsilon$ rose from 0.0465 at $\epsilon=0.01$ to 0.428, 0.955 and 1.237 at 0.08, 0.16 and 0.20. After 32 corrections the respective far differences for those last three cases were 1.23e-12, 0.151 and 807. Monitor the current equation residual and fall back to the direct two-block solve when corrections stall, diverge or cost more. The sampled perturbations establish no general safe radius range.

#### 441. Can GMRES rescue divergent corrections?

For each reflection block of Trial 440 solve $A_\epsilon P y=s_\epsilon$ from $y_0=s_\epsilon$ and recover $b=Py$. Use $P=A_0^{-1}$ or $I$. GMRES minimizes the residual over a growing Krylov space, so it can converge even when repeatedly applying the same correction amplifies error. Allow 100 steps with relative tolerance 1e-10.

At $M=104$, preparing the equal-radius factors took 2.25 ms. Times below include assembly and reconstruction, taking medians of 11 warmed runs. Far differences use the full dense solution at the same order.

| $\epsilon$ | Direct two blocks, ms | Plain GMRES steps per block / ms | Factored GMRES steps per block / ms | Relative far difference, factored GMRES / 32 fixed corrections |
|---|---|---|---|---|
| 0.01 | 4.05 | 20, 19 / 4.65 | 6, 6 / 3.62 | 9.20e-11 / 1.72e-15 |
| 0.20 | 3.39 | 19, 18 / 4.60 | 19, 19 / 7.10 | 6.10e-11 / 807 |

At 0.20 the fixed corrections took 5.02 ms. Capping factored GMRES at ten steps left relative residual 2.04e-4. Restarting every ten reached tolerance in 29 and 30 steps at 8.65 ms. Direct solution was cheaper here. On 2048 offset angles the factored solution's peak wall residual fell from 3.56e-4 to 2.96e-7 between $M=104$ and 192. Solver convergence alone leaves angular truncation unchecked.

#### 442. Can rotated pairs share a factorization?

Use Trial 432 at $k=24$ with six unit cylinders. For three pairs use center offsets $\pm1.005e^{i\theta}$ from their midpoints with $\theta=(0.13,0.65,-0.53)$ radians. Place the midpoints at $(-4,4+0.7i,0.4+6i)$ for the separated array. For a chain keep the first midpoint and step from each pair's second cylinder to the next pair's first by $2.01e^{i\beta}$ with successive angles 0.30 and -0.17. Use $\hat d_\phi\cdot c_i$ in the far phase for off-axis centers.

Write $A=D+C$ with $D$ containing the three isolated pair blocks. Factor the first block once. For each pair apply $D_j^{-1}=U_jD_1^{-1}U_j^*$ with diagonal phase $e^{-in(\theta_j-\theta_1)}$ on both cylinders. Use this right preconditioner in GMRES with relative tolerance 1e-10 and restart 80. To reduce the cost further, restrict only interpair coupling to $|n|\le p$ with selector $R$ and $C_p=RCR^*$. Solve

$$
(I+C_pRD^{-1}R^*)y=-C_pRD^{-1}s,\qquad b=D^{-1}(s+R^*y).
$$

At $M=104$ report median times from seven warmed runs including assembly and factorization. Check the full relative equation residual and relative far difference against dense LU at that order on 1024 angles.

| Array | Dense ms | Plain steps / ms | Pair steps / ms | Pair far difference | $p=48$ steps / ms | $p=48$ full residual / far difference |
|---|---|---|---|---|---|---|
| Separated | 118 | 59 / 93.4 | 25 / 70.4 | 4.90e-11 | 24 / 29.0 | 3.89e-11 / 4.93e-11 |
| Chain | 113 | 66 / 92.7 | 40 / 88.0 | 8.18e-11 | 39 / 37.6 | 0.00255 / 1.52e-4 |

The chain has narrow gaps across pair boundaries. Even $p=64$ left full residual 5.90e-4 and peak wall residual 0.00244 despite flux defect 3.89e-12. Keep those interactions resolved. Raising dense order to 144 changed the separated and chain far fields by 1.75e-9 and 3.29e-9 respectively. Peak wall residuals fell from 7.88e-5 and 1.46e-4 to 1.60e-6 and 2.95e-6.

#### 443. How far can a circle deform?

At $k=24,\alpha=0.67$ use a single rigid wall $R=1+\epsilon\cos(3\theta)$. Expand the total field in powers of $\epsilon$. For each angular mode expand $J_n(kr)$ and $H_n(kr)/H'_n(k)$ in powers of $r-1$. Starting with value and radial derivative at one and zero negative coefficients, the Bessel equation gives

$$
a_{j+2}=-\frac{(j+1)(2j+1)a_{j+1}+(j^2+k^2-n^2)a_j+k^2(2a_{j-1}+a_{j-2})}{(j+1)(j+2)}.
$$

Include the incident wave only at order zero. At order $\ell$ take the coefficient of $\epsilon^\ell$ in $(R^2\partial_r-R'\partial_\theta)u$ evaluated at $r=R$ using all known terms. Divide each Fourier component by $-k$ to obtain the new normalized outgoing coefficient since its basis has derivative $k$ at one. Multiplication by the wall harmonic shifts modes by three, so extend the incident cutoff 56 to $56+3P$ for degree $P$.

Independently fit 304 interior Hankel monopoles on the wall scaled by 0.86 about the origin. Use twice as many wall samples, uniform angles with offsets 0.11 step for sources and zero for fitting, and relative singular cutoff 1e-13. Across $\epsilon=0,0.01,0.03,0.06,0.10,0.15,0.20$ a 224-source fit at scale 0.84 agreed within 4.04e-14 in relative far norm on 512 angles. The finer fit's peak wall residual on 2048 angles offset by 0.37 step stayed below 7.49e-13.

| $\epsilon$ | Relative far difference / peak wall residual, $P=16$ | Same measures, $P=40$ |
|---|---|---|
| 0.06 | 1.37e-8 / 6.40e-7 | 1.59e-14 / 1.32e-14 |
| 0.10 | 7.94e-5 / 0.0688 | 3.36e-13 / 4.96e-8 |
| 0.15 | 0.0747 / 3583 | 5.44e-6 / 2408 |
| 0.20 | 9.33 / 3.74e7 | 0.650 / 1.92e12 |

Raising the incident cutoff to 64 still gave a wall residual near 2409 at 0.15. Check the actual deformed wall before reusing a far response for feedback. Seven warmed runs gave median setup times 5.68 and 30.3 ms for degrees 16 and 40. Evaluating degree 40 coefficients at 101 equally spaced points from -0.1 to 0.1 took 15.1 ms total, excluding field checks. One fine source fit at 0.06 took 67.3 ms.

#### 444. When does radius interpolation pay?

For Trial 440 at $M=104$ store both block solutions and LU factors at $q$ nodes $x_j=0.2\cos\theta_j$ with $\theta_j=\pi(j+1/2)/q$, $0\le j<q$. Interpolate each solution with normalized weights proportional to $(-1)^j\sin\theta_j/(\epsilon-x_j)$, returning the stored value at a node. For checked queries assemble the current equations and repeat

$$
b\gets b+A_{x_i}^{-1}(s_\epsilon-A_\epsilon b),\qquad i=\arg\min_j|\epsilon-x_j|.
$$

Accept each block at relative residual at most 1e-11. Fall back to a direct solve if it still fails after 12 corrections. Test 41 equally spaced off-node queries from -0.2 to 0.2. At the training angle 0.67 all checked queries passed without fallback. The table uses worst relative far differences against dense solutions at the same order. Times include far evaluation and use medians of seven warmed batches. Direct two-block queries took 5.75 ms each.

| Nodes | Setup ms / MiB for solutions and factors | Raw / checked far difference | Raw / checked ms per query | Raw / checked queries to recover setup |
|---|---|---|---|---|
| 12 | 40.2 / 16.1 | 0.205 / 9.15e-12 | 2.98 / 5.42 | 15 / 122 |
| 24 | 80.8 / 32.2 | 7.06e-4 / 8.33e-12 | 2.98 / 5.11 | 30 / 127 |
| 96 | 323 / 129 | 1.67e-13 / 1.67e-13 | 3.01 / 4.42 | 119 / 243 |

Compute break-even by dividing setup time by savings per query and rounding up using unrounded timings. With 96 nodes the raw solution arrays alone used 642048 bytes. Changing incidence to 0.73 without rebuilding raised their worst far difference to 1.16. The factors still apply because only the forcing changed. Checking took up to seven corrections for 96 nodes and kept the difference below 8.84e-12. With 12 nodes three of 82 blocks needed direct solves. At the original incidence and $\epsilon=-0.2$, increasing direct order from 104 to 192 changed the far field by 5.24e-8 and reduced the 2048-point wall residual from 5.13e-4 to 4.25e-7. Interpolation accuracy cannot remove this discretization error.

#### 445. Can local Taylor series follow the wall?

Trials 445–448 keep Trial 443's rigid wall, $k=24$ and incident plane wave $e^{-ik d\cdot x}$ at angle 0.67. Use its source fitting convention, compare complex fields by relative Euclidean norm on each receiver set and sample the far field at 512 angles offset by 0.37 step. The peak wall residual measures $|\partial_\nu u_{\rm total}|/k$ on 2048 staggered points. All reuse results assume this fixed drive.

At anchor $a$ freeze 288 sources at scale 0.86. Expand the Neumann matrix and forcing in $h=\epsilon-a$ through degree 14. Use the unnormalized normal $N=R e_r-R'e_\theta$ on both sides. For each source $y$ expand the entry $-N\cdot(x-y)H_1^{(2)}(k r)/r$ with $r=|x-y|$. Reuse the truncated singular value decomposition at the anchor to compute source and far coefficients

$$
u_j=A_0^\dagger\left(b_j-\sum_{\ell=1}^j A_\ell u_{j-\ell}\right),\qquad
F_j(\hat s)=\sum_m u_{jm} e^{ik\hat s\cdot y_m}.
$$

Start at zero and advance to 0.30 in steps of 0.005. Rebuild at the current shape whenever the predicted peak residual using unit normals on 384 angles offset by 0.29 step exceeds 1e-7. Rebuilds occurred at 0.05, 0.10, 0.15, 0.195, 0.235 and 0.27. The independent wall check peaked at 7.38e-8. The largest far difference against fresh 384-source fits at scale 0.88 was 2.03e-8.

At 0.15 setup took 403 ms. Seven queries through 0.18 took 221 ms with checks and 0.206 ms for far polynomials alone (medians of seven warmed runs). Over four paired runs the complete checked sweep took 4.96 s median including rebuilds, slower than 4.51 s for fresh 288-source fits with far evaluation and no extra wall check.

#### 446. Can rational continuation recover the wall field?

Apply diagonal Padé approximation to each outgoing Hankel coefficient from Trial 443 after undoing the derivative normalization. Use incident cutoff 80, retain $|n|\le80$ and set $t=\epsilon/0.2$. For the resulting degree $2d$ series $C_n(t)$ solve for degree $d$ polynomials with $Q_n(0)=1$ and $Q_n C_n-P_n=O(t^{2d+1})$. Evaluate $P_n/Q_n$.

To separate approximation error from the effect of expanding about one center, project a fresh 400-source fit at scale 0.88 onto the same modes using $c_n=\sum_m u_m J_n(k|y_m|)e^{-in\arg y_m}$. Compare far fields against the unprojected fit.

| $\epsilon$ | Far difference, $d=20$ | Far difference, $d=32$ | Peak wall residual, $d=32$ | Peak wall residual, projected fit |
|---|---|---|---|---|
| 0.15 | 7.05e-11 | 5.91e-14 | 3002 | 3002 |
| 0.20 | 1.95e-6 | 8.66e-12 | 1.00e8 | 9.98e7 |
| 0.25 | 0.00651 | 1.25e-7 | 1.56e12 | 1.86e12 |
| 0.30 | 0.168 | 2.05e-4 | 1.96e15 | 2.57e16 |

The unprojected residual stayed below 6.18e-10. At 0.20 increasing the projection cutoff from 56 to 80 raised the residual from 8.15e5 to 9.98e7. High orders can grow rapidly toward the recessed wall even when their far contributions are tiny. The rational fit also becomes sensitive. At $d=32$ the worst system condition number reached 3.22e16 and changing the incident cutoff to 84 changed the far field at 0.30 by 6.41e-5. Median setup including the series took 94.6 ms and 101 coefficient evaluations across 0.10–0.30 took 2.11 ms excluding field synthesis.

#### 447. Can source locations follow the shape?

At $\epsilon=0.20$ take 192 candidate angles at each radial scale 0.55, 0.70 and 0.84. On 288 fitting points repeatedly choose the remaining column $v$ maximizing $|b^*v|/\|v\|_2$, skipping norms below 1e-11. Project that direction out of the forcing $b$ and all columns. After 144 selections retain the angles and scales. Reposition the sources on each new scaled wall and refit strengths by least squares using the original columns for that geometry.

Independently solve the exterior single-layer equation $(-I/2+K')\sigma=-\partial_\nu u_{\rm inc}$ with kernel $G=-iH_0^{(2)}(kr)/4$ and target normal derivative $K'$. Use uniform angular quadrature with Fourier integration of the periodic logarithm and diagonal $-\kappa/(4\pi)$ before arc weighting. At 0.10, 0.15, 0.20, 0.30 and 0.40 the 384- and 512-point far fields agreed within 6.33e-14.

For eleven equally spaced shapes from 0.20 to 0.30 compare against the 512-point solution. Times include fitting and far evaluation, with medians of seven warmed batches.

| Placement | Worst far difference | Peak wall residual | Largest matrix condition number | ms per batch |
|---|---|---|---|---|
| Uniform 144, scale 0.90 | 1.61e-5 | 0.00490 | 2116 | 207.16 |
| Reused 144 | 3.69e-7 | 0.000521 | 9.94e6 | 203.19 |
| Uniform 176, scale 0.90 | 4.24e-7 | 0.000455 | 13283 | 303.93 |

Charging the full 359 ms training solve as setup gives break-even at 40 queries against 176 uniform sources and about 996 against 144 using batch averages. The latter estimate depends on a small timing difference. At 0.40 reuse gave far difference 4.67e-5 and peak residual 0.00673. Selecting afresh reduced these to 1.27e-5 and 0.00534. Check conditioning and wall accuracy as the shape departs from training.

#### 448. Can wall pressure predict both fields?

Store total pressure $p$ at 256 fixed polar angles offset by 0.27 step using 304-source fits at scale 0.86. Use Trial 444's barycentric interpolation at nodes $\epsilon_j=0.2+0.1\cos\theta_j$. Recompute wall positions $x_j$ and outward normals weighted by arc length $w_j$ at the requested shape. With zero total normal derivative, the Kirchhoff representation gives scattered far amplitude and scattered near pressure

$$
F(\hat s)=\frac{k}{4}\sum_j p_j e^{ik\hat s\cdot x_j}\hat s\cdot w_j,\qquad
u_s(z)=-\frac{ik}{4}\sum_j p_j H_1^{(2)}(k r_j)
\frac{(z-x_j)\cdot w_j}{r_j},\qquad r_j=|z-x_j|.
$$

Test 41 equally spaced off-node shapes from 0.10 to 0.30 against 408-source fits at scale 0.88. Use 32 near receivers at radius 1.42 offset by 0.26 step. The pressure column compares total wall values. It does not measure the Neumann residual of the reconstructed field.

| Nodes | Worst pressure / far / near differences | Setup ms / pressure KiB | ms per query for both fields | Queries to recover setup |
|---|---|---|---|---|
| 8 | 5.28e-4 / 3.08e-4 / 3.35e-4 | 682 / 32 | 7.25 | 10 |
| 16 | 2.78e-7 / 1.66e-7 / 1.79e-7 | 1373 / 64 | 7.54 | 20 |
| 24 | 2.42e-10 / 1.88e-10 / 1.21e-9 | 2082 / 96 | 7.53 | 31 |

Use median setup over three builds and median query cost over seven warmed batches. Break-even uses 76.46 ms for a fresh 304-source fit with both fields (median over eleven shapes). A different direct solver changes the savings. At 0.30 even uninterpolated samples from the reference fit gave near difference 1.24e-9 at 256 angles and 1.50e-13 at 512. With 512 angles, 24 nodes and 408-source training, the near difference against a 512-source fit at scale 0.90 stayed below 9.48e-11 at 0.10, 0.255, 0.29, 0.295 and 0.30. The table's timings cover only the 256-angle runs.

#### 449. Can a wall map accept new drives?

Trials 449-452 test static two-dimensional scattering at $k=24$ on $r=1+\epsilon\cos(3\theta)$. They establish no broadband, moving-wall or time-domain feedback result. Keep Trial 448's angular sampling and field reconstruction. Report relative Euclidean differences for complex fields and peak absolute normal derivative divided by $k$ for wall residuals.

Let $S$ be the boundary single layer of Trial 447 and $K'$ its principal value target normal derivative. With the same logarithmic quadrature, tabulate a dense map at each of Trial 448's shape nodes and interpolate its entries. Recompute the incident data on the requested wall.

$$
T=kS(K'-I/2)^{-1},\qquad h=-\partial_\nu u_{\rm inc}/k,\qquad
p=u_{\rm inc}+Th.
$$

Here $Th$ is scattered wall pressure. Test plane waves at 0.73, 2.41 and 5.62 radians, their combination with weights $(0.8,0.4i,-0.3+0.2i)$ and a cylindrical wave $H_0^{(2)}(k|x-(1.56,0)|)$. Compare all five drives on 41 shapes against independent 408-source fits at scale 0.88. Use 256 wall angles. Times follow Trial 448's median protocol for one plane wave, including both scattered fields in the query.

| Shape nodes | Worst wall pressure / far / near differences | Setup ms / map MiB | Query ms | Queries to recover setup |
|---|---|---|---|---|
| 8 | 2.78e-4 / 1.65e-4 / 1.82e-4 | 143 / 8 | 8.16 | 12 |
| 16 | 1.48e-7 / 9.05e-8 / 9.81e-8 | 279 / 16 | 8.27 | 24 |
| 24 | 3.65e-10 / 5.16e-11 / 3.24e-9 | 427 / 24 | 8.85 | 38 |

Break-even uses a fresh 256-point single-layer solve at 20.32 ms. Against a fresh 304-source fit at 85.40 ms the counts were 2, 4 and 6. At 24 nodes the maximum relative discrepancy between mean far power and $-(k/4)\operatorname{Im}\int\overline{Th}\,h\,ds$ was 1.97e-11.

Moving the cylindrical source to $(1.32,0)$ left only 0.02 clearance at $\epsilon=0.30$. The reference fit itself missed the prescribed normal derivative by 8.48% of its peak. Compare instead with a 2048-point single-layer solve there, Fourier sampling its pressure at the original angles. Both the 24-node map and a fresh 256-point solve gave wall and far differences of 0.0134 and 0.00838. Refining the fresh solve to 1024 points reduced these to 2.04e-5 and 7.50e-8. Shape interpolation cannot resolve missing spatial detail.

#### 450. Can two walls share one pressure map?

Set $\epsilon=0.20$, place the second wall at $(2.4+g,0)-x(\theta)$ with reversed normals and restore incidence at 0.67 radians. Let $K$ be the principal value source normal derivative layer and $C$ its interbody counterpart with source arc weights. Here the input is incident **pressure** and the output is **total pressure**. In the matched angular coordinates both bodies share $A=I/2-K$ and $P=A^{-1}$. For external traces $f_1,f_2$ solve

$$
p_1=P(f_1+Cp_2),\qquad p_2=P(f_2+Cp_1),\qquad
(I\mp PC)(p_1\pm p_2)=P(f_1\pm f_2).
$$

Add the two scattered far amplitudes with their translation phases. Check against a simultaneous least-squares fit of interior monopoles on both bodies using twice as many fitting points as sources per body. At gaps 1, 0.2, 0.1 and 0.05 a joint 1024-point single-layer solve agreed with 408 sources per body at scale 0.88 within 9.04e-14 in the far field. At gap 0.01 that solve differed by 0.00446 from its 768-point version. Use 768 monopoles per body at scale 0.94 there. Their peak wall residual was 7.45e-9 and 608 at scale 0.92 changed the far field by 5.03e-12.

| Gap | Points per body | Wall pressure difference | Far difference | Far difference omitting returns |
|---|---|---|---|---|
| 1 | 256 | 6.51e-14 | 8.93e-14 | 0.256 |
| 0.1 | 256 | 4.89e-9 | 4.95e-9 | 0.359 |
| 0.05 | 256 | 6.59e-5 | 6.95e-5 | 0.357 |
| 0.01 | 256 | 0.268 | 0.151 | 0.357 |
| 0.01 | 1024 | 0.00111 | 0.000638 | 0.357 |

At 256 points setup of $P$ took 13.67 ms. Reusing it took 18.68 ms per gap including far evaluation. Keeping $A$ instead cost 6.23 ms to prepare and 14.87 ms per gap solving directly with $A\mp C$. These are warmed medians of seven runs over gaps 0.1, 0.2, 0.5 and 1. Forming $PC$ still costs a dense matrix product at each separation.

#### 451. Can energy balance miss a wall error?

Audit the field reconstructed from Trial 448's pressure samples independently of the source fit. Maue's identity gives the scaled normal derivative of the double layer using arc derivatives and weakly singular integrals. With $\partial_s$ along the wall, measure

$$
R=\left\|k^{-1}\partial_s S\partial_s p+
k\,\nu\cdot S(\nu p)-h\right\|_\infty.
$$

Fourier resample pressure onto 512 angles offset by 0.37 step, differentiate spectrally with zero Nyquist derivative, use logarithmic quadrature for $S$ and resample the residual to 2048 angles for peak detection. On a unit circle the operator before subtracting $h$ matched eigenvalues $-i\pi k J'_m(k)H_m^{(2)\prime}(k)/2$ within 4.93e-13 for orders 0, 1, 23, 24, 32, 80, 100 and 127. One 512-point audit including assembly took 23.81 ms at $\epsilon=0.20$ (median of seven warmed runs before peak resampling).

Across 41 shapes the peak residuals for 8, 16 and 24 shape nodes were 5.10e-4, 2.46e-7 and 2.11e-9. At 0.30 independent 768- and 1024-point evaluations both gave about 2.11e-9 for 24 nodes. Training with 512 wall angles and 408 sources reduced this to about 2.5e-10.

At 0.20 add $0.01e^{100i\theta}$ to 256 pressure samples from a 512-source fit at scale 0.90. Relative far and near differences were 6.86e-15 and 1.63e-9. The relative optical theorem defect was 5.88e-16, yet the 768-point wall residual rose from 8.31e-13 to 0.0256. Reusing the original 24-node pressure table after changing incidence from 0.67 to 0.73 radians gave residual 1.05 and far difference 0.820. The fixed-drive table requires a new fit when the drive changes.

#### 452. Can finer integration resolve a narrow gap?

Keep $N$ pressure unknowns per body in Trial 450. For targets satisfying $1.2+g-x_1\le50/N$, integrate the other wall on $M$ angles starting at the same angle $2\pi(0.27)/N$. Keep ordinary $N$-point rows elsewhere. If $U$ interpolates periodic pressure from $N$ to $M$ samples, the refined row is $C_M U$. Apply this product by taking the FFT of the arc-weighted row, keeping the low modes, averaging the two coefficients at $\pm N/2$ into one Nyquist bin and applying the $N$-point inverse FFT. At $(g,N,M)=(0.01,128,512)$ the maximum entry difference from explicit interpolation was 1.42e-15.

Compare far fields with a joint 640-point single-layer solve refining every cross row with the same projection. Changing to 512 points and $3M/4$ cross samples changed the reference by at most 1.49e-13. This comparison shares quadrature. Independently check both walls with Trial 451's residual plus the other wall's differentiated double layer using 2048 staggered targets and $5M/4$ cross samples.

| Gap | $N$ / $M$ | Refined rows | Far difference ordinary / local | Local peak wall residual | Setup ms | Query ms ordinary / local / all rows |
|---|---|---|---|---|---|---|
| 0.05 | 256 / 1024 | 26 | 6.95e-5 / 3.58e-13 | 6.56e-7 | 13.08 | 19.07 / 20.98 / 35.68 |
| 0.01 | 256 / 5120 | 30 | 0.151 / 3.27e-7 | 0.00186 | 12.97 | 19.50 / 31.49 / 113.39 |
| 0.01 | 512 / 5120 | 40 | 0.0711 / 1.28e-13 | 1.32e-6 | 63.82 | 78.51 / 97.92 / 258.87 |
| 0.01 | 768 / 5120 | 48 | 0.00609 / 7.25e-14 | 9.05e-10 | 196.31 | 237.38 / 248.38 / 516.24 |

Times are single-thread warmed medians of seven runs including the coupled solve and far evaluation, excluding the audit. At gap 0.01 and $N=512$, repeating the audit with 1536 targets and 5120 cross samples gave 1.42e-6. Resolving the cross integral restored far accuracy before the pressure grid resolved the wall derivative. The row selection and sample counts are empirical for these contours and gaps.

#### 453. Can fewer pressure modes resolve the gap?

Keep Trial 452's two walls at $k=24$, gap 0.01 and incidence 0.67 radians. Concentrate oscillations near the facing tips by replacing the highest $Q$ Fourier modes on each side of zero. For $z=e^{i\theta}$ and $p=96-Q$ take $1,z,\ldots,z^p$, the following functions and all nonconstant conjugates.

$$
\phi_j=z^{p+1}\frac{\sqrt{1-a^2}}{1-az}
\left(\frac{z-a}{1-az}\right)^j,\qquad 0\le j<Q.
$$

The squared prefactor is the angular Jacobian of the Möbius map on the circle. This preserves continuous angular orthogonality while increasing angular resolution near $z=1$. Sample the 193 columns in $B$ at $N$ angles. Project Trial 450's equations with $B^*/N$ on the left and $B$ on the right, sampling the basis directly at $M=5120$ angles for Trial 452's close source rows. Solve both parity systems and reconstruct pressure. Compare with Trial 452's joint reference and evaluate the continuous expansion on the independent 2048-target, 6400-source derivative grid.

| $Q$ | $a$ | $N$ | Relative far difference | Peak wall residual |
|---|---|---|---|---|
| 0 | — | 768 | 8.34e-6 | 5.29e-3 |
| 24 | 0.85 | 512 | 2.13e-10 | 1.66e-4 |
| 24 | 0.85 | 768 | 5.78e-14 | 7.71e-10 |
| 24 | 0.94 | 768 | 0.00878 | 235 |
| 24 | 0.94 | 1792 | 4.22e-14 | 2.56e-9 |

Concentrating modes also raises the integration cost. At $a=0.85$, $Q=24$, $N=768$, reducing $M$ to 768 raised the residual to 0.0141. With full refinement setup and query including far evaluation took 93.2 and 148.2 ms against 154.4 and 215.8 ms for Trial 452 in this series. Both reduced solves together took only 1.55 ms. Spatial timings below use the same warmed seven-run median convention and exclude independent audits.

#### 454. Can the cross layer integrate its nearest singularity analytically?

For each close target in Trial 452, write $w=2.4+g-x(\theta_{\rm target})$ in complex coordinates. Find the nearby lower half-plane preimage $s$ of $w$ under $y(s)=(1+0.2\cos 3s)e^{is}$ by eight Newton steps from $-i\log(w/1.2)$. Tested roots had $|y(s)-w|<2\times10^{-15}$. For $\rho=e^{\operatorname{Im}s}$ define

$$
H=1+\rho^2-2\rho\cos(\theta-\operatorname{Re}s),\qquad
P=(1-\rho^2)/H,\qquad L=\log H.
$$

Replace the sampled pole and logarithm by their Fourier sums $P_m,L_m$ through order $m/2$ with half weight at both Nyquist endpoints. For positive order $j$ their coefficients are $e^{-ijs}$ and $-e^{-ijs}/j$, with means 1 and 0 and conjugate negative orders. With $m=N+192$, $d=y(\theta)-w$, $r=|d|$ and arc weight $\Delta\ell$, add to the ordinary weighted double layer

$$
\frac{P_m-P}{2m}+
\frac{k J_1(kr)}{4\pi}\frac{\nu\cdot d}{r}\Delta\ell\,(L_m-L).
$$

Match the first angle and project back as in Trial 452. At $g=0.0025$, $N=512$, the maximum entry difference from 20480-point integration fell from 1.17e-4 without padding to 3.45e-10 with 96 extra angles and 5.86e-14 with 192. The 42 close rows took 5.21 ms versus 84.92 ms and the whole query took 100.04 versus 179.26 ms. Both methods still gave wall residual 0.00141 on 2048 targets with 25600 close source angles. At $N=768$ the corrected residual was 4.58e-5 despite a far difference of 2.04e-11 against a 1280-point joint solve. The correction requires a resolved smooth remainder and the appropriate complex root for each close target.

#### 455. Can two spherical dipoles retain every delayed return?

Use a separate scalar test in units of radius, sound speed and characteristic impedance one. The outgoing spherical dipole has impedance $Z=s(s+1)/((s+1)^2+1)$ for Laplace variable $s$. Realize its reflection $(Z-1)/(Z+1)$ exactly in continuous time. For incident wave $a$, reflected wave $b$ and radiation output $f$,

$$
\dot x=v,\qquad \dot v=a-x-3v/2,\qquad
b=-x-v/2,\qquad f=a+b-v,\qquad
\frac{d}{dt}\left[(x+v)^2+v^2/2\right]=a^2-b^2-f^2.
$$

Use implicit midpoint with outputs at the midpoint. Start at rest and delay each reflection by two time units before it reaches the opposite end. At the first end mix the delayed return $d$ with drive $u$ by $a=Tu+Rd$, tap $e=Td-Ru$, $R=0.85$, $T=\sqrt{1-R^2}$. Each round trip multiplies the wave by $R[(Z-1)e^{-2s}/(Z+1)]^2$. Count both load energies and the squared waves in both delay buffers times the step. At 128 steps per unit an impulse first reached the radiation outputs at samples 0 and 256 and returned to the tap at 512. Impulse and seeded noise outputs agreed within 1.95e-16 in relative Euclidean norm with the discrete frequency solution using $s=2iF\tan(\omega/(2F))$ in the loads at rate $F$.

For both time trials use $u=P(t)+0.7P(q)\cos(38q^2)$, $q=(t-5.125)/2$, $P(t)=[4t(1-t)]^5$ on $[0,1]$ and zero elsewhere. Compare 128 time units against the continuous transfer sampled at rate 256 over period 2048. Doubling both changed the reference by 2.54e-14. From rate 64 to 128 the second radiation output error fell from 5.75e-4 to 1.43e-4. Tap error at 128 was 1.59e-6 versus 0.126 with only one return. Peak prefix energy defect across the tested rates was below 6.5e-16 of input energy. Streaming both loads and logging outputs at rate 256 took 1.37 µs per sample (median of seven warmed runs).

#### 456. Can a positive mixture retain the cylindrical tail?

Replace each load in Trial 455 by the outgoing cylindrical monopole $Z=K_0(s)/K_1(s)$. Its reflection $B=(Z-1)/(Z+1)$ has a continuum of decay rates. With modified Bessel functions on the positive real axis,

$$
B(s)=-\int_0^\infty\frac{x}{s+x}w(x)\,dx,\qquad
w(x)=\frac{2}{x^2[(K_0(x)-K_1(x))^2+\pi^2(I_0(x)+I_1(x))^2]}.
$$

To see why the cut suffices, write $e^s(K_1+K_0)$ as the Laplace transform in $u$ of

$$
\sqrt{1+2/u}=1+\frac1\pi\int_0^2\frac{\sqrt{(2-t)/t}}{u+t}\,dt.
$$

Writing $1/(u+t)$ as an integral of exponentials makes the transform a positive Stieltjes transform, with imaginary part opposite in sign to $\operatorname{Im}s$ off the real axis and positive values for real $s>0$. Thus the denominator has no zeros off the cut. On its upper lip at $-x$, $K_0$ continues to $K_0-i\pi I_0$ and $K_1$ to $-K_1-i\pi I_1$. Using $K_1I_0+K_0I_1=1/x$ gives $\operatorname{Im}B(-x+i0)=\pi xw(x)$. Integrating around the cut gives the formula since $B$ is bounded near zero and decays as $-1/(4s)$ at infinity. The limit $B(0)=-1$ fixes unit mass.

Apply Gauss–Legendre quadrature in $\log x$ on panels of width 4 from $-36$ to 4. Normalize the positive masses $w_j$ to sum to one. Advance $\dot y_j=x_j(a-y_j)$ by midpoint, denote midpoint values by $z_j$ and return $b=-\sum_j w_jz_j$. With $E=\sum_j w_j y_j^2/x_j$ and step $h$,

$$
a^2-b^2=\Delta E/h+\sum_jw_j[(a-z_j)^2+(z_j+b)^2].
$$

This proves passivity for any such rule. Accuracy depends on which rates it resolves. Test 2601 log-spaced frequencies from $10^{-10}$ to $10^3$ and compare the tap over $1024\le t<2048$ with exact Bessel loads under the same midpoint substitution at rate 64.

| States per load | Max absolute $B$ error | Max relative $Z$ error | Relative tap tail error | µs per sample for both loads |
|---|---|---|---|---|
| 80 | 3.24e-4 | 6.51e-4 | 6.38e-4 | 8.71 |
| 160 | 7.11e-8 | 1.42e-7 | 1.35e-7 | 8.48 |
| 200 | 1.41e-9 | 1.00e-7 | 9.20e-10 | 8.44 |
| 60, starting at $-8$ | 6.64e-4 | 0.651 | 0.0212 | 6.55 |

Times are warmed medians of seven 8192-sample runs. For 200 states the peak energy defect over 128 time units was below 4.53e-16 of input across impulse, noise and pulse tests. Separately, compare with continuous Bessel loads by Fourier inversion on $\operatorname{Re}s=20/16384$ at rate 256 and period 16384. Halving rate and period with the same total exponential damping changed the tap tail by 1.45e-11. Over all 2048 time units the first reflected wave error fell from 2.42e-4 at rate 64 to 6.04e-5 at 128. Keeping one return missed 98.9% of the tap tail in relative norm.

#### 457. What does combining the spatial methods save?

Keep Trial 453's 193 coefficients. Cache the self projection and both far projections, applying the second body's translation phase at query time. Fourier resample the basis to 192 source angles for ordinary cross rows. Where $1.2+g-x_1\le50/192$, apply Trial 454's corrected rows to the full $N$-point basis. Project all rows onto the original test functions before the parity solves.

| Gap | $N$ | $a$ | Close rows | Setup ms, direct / combined | Query ms, direct / combined | Relative far difference between methods |
|---|---|---|---|---|---|---|
| 0.01 | 768 | 0.85 | 108 | 88.24 / 137.73 | 140.38 / 48.03 | 1.08e-13 |
| 0.0025 | 1280 | 0.915 | 182 | 220.37 / 299.78 | 426.33 / 98.58 | 3.62e-13 |

Direct integration used 5120 and 20480 close source angles respectively at incidence 0.67. The first query recovered the extra setup cost in both paired runs. At gap 0.01 the held-out angles 0, 0.73 and 1.57 radians gave at most 1.74e-13 far difference from the joint reference and 1.50e-9 peak wall residual. Reducing ordinary sources to 128 and the cutoff to $35/128$ raised these maxima to 6.53e-8 and 9.80e-8. At gap 0.0025 the original $(N,a)=(768,0.85)$ gave residual 3.78e-5. Retuning both as in the table reduced it to 1.87e-8, or 1.93e-8 on the alternate 1536-target audit. These tests combine spatial approximations at one frequency. Coupling them to the scalar time experiments as a broadband moving-wall solver remains untested.

#### 458. Can three axial modes exchange energy passively?

Extend Trial 455 to degrees $\ell=0,1,2$ at each end. Use its pulse for 128 time units, drive only degree zero and set $R=0.65$. The reflection and radiation transfers are $B_\ell=N_\ell/D_\ell$ and $F_\ell=s^{\ell+1}/D_\ell$.

$$
\begin{aligned}
D&=(s+1/2,\ s^2+1.5s+1,\ s^3+3.5s^2+6s+4.5),\\
N&=(-1/2,\ -s/2-1,\ -s^2/2-3s-4.5).
\end{aligned}
$$

Solve $D_\ell(\partial_t)x_\ell=a_\ell$ by implicit midpoint. In ascending derivative order through $\ell$, the storage matrices are $1/2$, Trial 455's dipole form and $\left(\begin{smallmatrix}13.5&13.5&4.5\\13.5&15&6\\4.5&6&3.5\end{smallmatrix}\right)$. Each quadratic storage increases by the step times incident power less reflected and radiated powers.

At the three Gauss-Legendre nodes on $[-1,1]$ set $Q_{j\ell}=\sqrt{w_j/2}\,\phi_\ell(\mu_j)$ with $\phi_\ell=\sqrt{2\ell+1}P_\ell$. Launch $Qb$, delay its components by $(2,2.25,2.5)$ and apply $Q^T$ at the opposite end. Orthogonality preserves power. Unequal delays mix degrees. This is a constructed passive network with prescribed transit times. It does not solve the exterior of two spheres.

At rate 128 the impulse reached the right outputs at sample 256 and returned at 512. Impulse and noise agreed with the discrete frequency solve within 2.91e-15 relative. Including both buffers, peak cumulative energy error across tests was below 6.14e-15 of input. Against the continuous transfer at rate 256 and period 1024, right pulse error fell from 6.58e-4 at rate 64 to 4.11e-5 at 256. Tap error at 256 was 5.76e-7 versus 0.138 for one return. Doubling reference rate and period changed the combined trace by 2.26e-14. At rate 128, streaming without logging took 5.88 µs per sample over 65536 steps (median of seven warmed runs).

#### 459. What changes with the sphere pair Green function?

On two unit spheres with centers $D=4$ apart, take the first two modes of Trial 458 about axes pointing toward each other. With normalized area measures, define the one-way kernel by

$$
H(t)=3\iint\phi(\mu_y)\phi(\mu_x)^T
\frac{\delta(t-|y-x|)}{|y-x|}\,\frac{dS_x\,dS_y}{(4\pi)^2}.
$$

The path distribution on $[2,6]$ follows from the geometry. The factor three and loop $y=H*(u e_0+0.85z)$, $z=H*y$ are synthetic. This tests projected propagation without solving rigid boundary conditions. For path length $r$, integrate the following density over source distance $l$ to the receiving center from $\max(3,r-1)$ to $\min(5,r+1)$.

$$
\frac{3}{4D}\begin{pmatrix}1&U\\V&UV\end{pmatrix},\quad
U=\frac{\sqrt3(D^2+1-l^2)}{2D},\qquad
V=\frac{\sqrt3(l^2+1-r^2)(l^2+D^2-1)}{4Dl^2}.
$$

Use eight Gauss points in each variable, splitting each time cell between adjacent taps by linear weights. For tap decompositions $H_j=U_j S_j V_j^T$, Cauchy-Schwarz bounds the frequency gain by $\sqrt{\|\sum U_j S_j U_j^T\|_2\|\sum V_j S_j V_j^T\|_2}<0.828$ at rates 32, 64 and 128. This bounds the discrete loop for the chosen scaling.

Independently evaluate the continuous transfer with $s=i\omega$, $m=j_0(\omega)$ and $p=\sqrt3j_1(\omega)/\omega$ by continuity at zero.

$$
\widehat H=\frac{3e^{-sD}}D
\begin{pmatrix}
m^2&mp(s+1/D)\\
mp(s+1/D)&p^2(s^2+2s/D+2/D^2)
\end{pmatrix}.
$$

For Trial 455's pulse the forward and return errors fell from 1.87e-4 and 1.22e-4 at rate 32 to 1.18e-5 and 7.64e-6 at 128. Doubling reference rate 256 and period 512 changed each trace by less than 7.58e-14. At rate 128, giving every entry the monopole delay profile with its own static gain raised return error to 0.426. Placing all static gains at the center delay raised it to 3.77. First impulse arrivals were samples 256 and 512. Noise agreed with the same taps in frequency space within 3.94e-16. Streaming both directions took 6.18 µs per sample over 8192 steps (median of seven warmed runs).

#### 460. How important are broadband returns between lobed walls?

Use Trial 450's stationary rigid pair at gap 0.5 and incidence 0.67 radians. Solve $(A\mp C)(p_1\pm p_2)=f_1\pm f_2$ on $s=0.25+2\pi i j/64$ through angular frequency 32. Use the source normal derivative of $K_0(sr)/(2\pi)$ with logarithmic product integration on each wall. Delay the incident plane pulse $[1-(t/2-1)^2]^{12}\cos(6t)$ on $[0,4]$ by three time units at the origin. Transform with 160 Gauss points and invert at rate 32 on $[0,24)$, restoring $e^{0.25t}$.

| Approximation | Relative midpoint scattered pressure error | Midpoint from time 12 | Left tip total pressure error |
|---|---|---|---|
| Isolated walls | 0.434 | 1.165 | 0.884 |
| One cross interaction | 0.208 | 0.657 | 0.279 |

Computing 326 frequencies took 5.20 s at 128 nodes per wall and 11.95 s at 192. The midpoint and tip traces differed by 2.19e-9 and 9.22e-12. Increasing period to 96 at 128 nodes changed both by less than 1.41e-10. Independently fitting 256 interior monopoles per wall at scale 0.85 to twice as many normal constraints matched the midpoint within 7.92e-9 relative at angular frequencies 1, 4, 6, 8, 12 and 16 on the shifted line. The real-frequency flux defect there was below 6.20e-14.

At 96 nodes, flatten each cross matrix into one row. Removing each pair delay by multiplying by $e^{sr}$ reduced the singular value rank needed for 1e-8 relative Frobenius error from 36 to six. Fitting the basis on even frequencies and projecting odd matrices gave 8.73e-9 odd error after restoring delays at rank six. Projection still requires those odd matrices. Trial 462 tests prediction.

#### 461. Where does energy go under angular projection?

Replace Trial 458's three lines by a prescribed continuum $\tau=2.25+\mu/4$. For sample rate $F$, hold launches constant within a step and average arrivals over each step. With $m=F/2$, panel $j=0,\ldots,m-1$ uses $\mu=-1+2(j+r)/m$, $0\le r\le1$. Add to taps $2F+j$ and $2F+j+1$ respectively

$$
\int_0^1 (1-r,r)\,\phi(\mu)\phi(\mu)^T\,dr/m.
$$

Three Gauss points per panel integrate these degree-five polynomials exactly. The taps sum to the identity. For a separate continuous reference, expand $\phi\phi^T$ through Legendre degree four and replace each $P_n$ by $e^{-2.25i\omega}(-i)^n j_n(\omega/4)$.

Count energy still in flight. Of the arriving energy, charge the part outside the three modes to angular loss and the variance of the retained modes within each step to averaging loss. Six Gauss points in step phase integrate the squared instantaneous projection. This balance assumes discarded components never feed back. At rate 128 the pulse lost 1.03e-4 and 5.33e-7 of input respectively. Peak cumulative defect was below 5.97e-15. Impulse and pulse matched the discrete spectral solve within 1.88e-14. Using just three global Gauss rays with fractional delays changed the right impulse by 17.4% relative.

| Rate | Tap error against continuous reference | Right radiation error | µs per sample without logging |
|---|---|---|---|
| 64 | 1.34e-5 | 7.08e-4 | 4.96 |
| 128 | 3.36e-6 | 1.77e-4 | 5.18 |
| 256 | 8.41e-7 | 4.44e-5 | 5.79 |

Times are medians of seven warmed 8192-step runs. The finite history realizes the chosen angular transit and averaging rule. General exterior scattering can return energy through omitted modes.

#### 462. Can fixed distance nodes predict new cross matrices?

For Trial 460's cross layer let $W$ contain the source arc weight times the source normal dotted with the unit vector to the target, divided by $2\pi$. Interpolate only $g(z)=ze^zK_1(z)$ using cardinal polynomials $L_j$ at 22 Chebyshev roots in log distance over radii $[0.125,6]$. Cache the geometry weights and restore the exact delay for every pair.

$$
C(s,r)\approx e^{-sr}\frac{W}{r}\sum_j L_j(\log r)\,g(sr_j).
$$

At 128 nodes per wall and gaps 0.25, 0.5 and 1, the worst relative cross matrix difference from direct evaluation was 7.73e-14. Interpolating without extracting delay gave up to 1.48. Midpoint, tip and late midpoint differences stayed below 2.29e-13, 1.73e-13 and 1.07e-11 on the same grid. These measure interpolation alone. At gaps 0.16 and 0.71, 73 logarithmically spaced frequencies from 0.001 to 64 on $\operatorname{Re}s=0.05$ gave at most 1.02e-13 matrix difference.

At gap 0.5 the complex weights occupied 5.50 MiB and took 4.09 ms to prepare. Median totals from three paired runs over 326 frequencies fell from 1.145 to 0.178 s for cross assembly and from 5.009 to 4.077 s including self assembly, solves and inversion for both traces. The full calculation still evaluates dense pair delays offline. These timings establish neither a finite-state realization nor passive feedback under motion.

#### 463. Can moving patches reuse retarded times?

Trials 463–467 test separate scalar propagation and reflection problems. They leave coupled moving acoustic feedback untested. Use unit wave speed, zero initial history and relative sampled $L^2$ waveform errors unless specified otherwise.

For parallel squares of side two, average over each transverse offset $a,b$ independently with density $(2-|a|)/4$ on $[-2,2]$ and likewise for $b$. Use 12 Gauss points on each half. At reception time $t$, solve for emission time $u$ and weight the signal by $A$.

$$
(x,y,z)=(4-0.06t-0.18u,a+0.1t,b-0.08u),\quad
t-u=r=\|(x,y,z)\|,\qquad A=\frac{1}{4\pi(r-0.18x-0.08z)}.
$$

Launch $[1-(u/2-1)^2]_+^{12}\cos(6u)$, where brackets denote the positive part. At rate 64 on $[0,10)$, five Newton steps from $t-4$ agreed with the retarded quadratic root within 1.63e-15. Omitting the source Jacobian gave 0.174 error. Freezing both positions at reception gave 1.71 and produced a signal before $4/1.06$.

Fit $u$ and $A$ separately at eight Chebyshev extrema per offset over the arrivals of $u=0$ through 4. Gate each contribution to that interval. Error was 6.03e-10 versus 0.414 for fitting the weighted pulse at 16 nodes. Sampling at $(j+0.37)/128$ against spatial order 20 gave 6.14e-10 and zero before the front. Median times over five warmed runs for 640 samples were 0.58 ms setup, 66.8 ms evaluation, 127 ms Newton and 24.1 ms quadratic. The fit assumes known motion over the entire arrival interval.

#### 464. Can a short delay line retain a long tail?

Cascade two fixed scalar factors $srK_1(sr)$ at radii 0.503 and 4.673. For rate $F$, let $h=1/F$, $d=\lfloor Fr\rfloor$, $P(v)=\sqrt{v_+(v_++2r)}$. Keep the exact linear interpolation taps $F[P(v+h)-2P(v)+P(v-h)]$ at $v=kh-r$, $k=d,d+1,d+2$. For $k=d+3+j$ use

$$
-F\int_{-20}^{12} r e^{-r\lambda}I_1(r\lambda)
(1-e^{-h\lambda})^2 e^{-((d+2+j)h-r)\lambda}\,d\log\lambda .
$$

Use 18 Gauss nodes per interval of width four in log rate. Each of 144 states decays by $e^{-h\lambda}$ and receives input delayed by $d+3$ samples. At rate 128, impulse onsets were 64 and 662. Linear interpolation can start before geometric arrival. Impulse and white noise matched convolution with the full discrete taps within 7.59e-12. Median cascade cost was 4.48 µs per sample over seven runs of 8192 samples.

For Trials 464, 465 and 467 use $B(t)=[4t(1-t)]_+^5$, $q=(t-5.125)/2$ and drive $B(t)+0.7B(q)\cos(38q^2)$. Compare against shifted Laplace inversion at rate 256 and period 16384, replacing the late interval $[1024,2048)$ with independent branch cut integration over decay rates 0 to 0.1. At rates 64, 128 and 256 the cascade errors through 2048 were 0.0393, 0.00461 and 0.00264. Late errors stayed below 1.44e-9. At rate 256 with 12 nodes per interval, raising the log cutoff from -20 to -8 increased late error from 1.60e-6 to 0.0105. Retaining slow states matters even when the full trace barely changes.

#### 465. Can a moving wall preserve sharp returns and work?

In a one-dimensional scalar Dirichlet cavity set $L(s)=1+0.09\sin(1.2s)+0.06\sin(\sqrt{2}s)$. Launch at $u=s-L(s)$ and return at $t=s+L(s)$. For the signed derivative amplitudes used here, incoming $i(t)=g f(u)$ with $g=(1-L'(s))/(1+L'(s))$ and outgoing $f=i+\text{drive}$. Add a unit box on $[0.137,0.391)$ to Trial 464's drive. Source work integrates $f^2-i^2$ in time. Since $dt=du/g$, wall work integrates $(g-1)f(u)^2$ over launches reaching the wall.

Advance half a time unit at once. Split the launch history at both edges and each return, projecting onto degree five Legendre polynomials with 16 Gauss nodes per cell. Retain 2.5 time units. Through time 32, increasing rate from 8 to 64 reduced incoming error against independent characteristic backtracking from 3.06e-4 to 1.71e-9. All 32 edge times matched bracketed roots within 1.07e-14. With only the initial edges split, rate 64 gave 0.0357 error and an isolated box leaked amplitude 0.376 in the 0.1 before the second return. Splitting every return gave zero there. Setting $g=1$ gave 0.152 waveform error.

At rate 64, source work 0.821352298 and wall work -0.056057899 summed to the independently integrated final energy 0.765294399 within rounding. Peak absolute balance defect at block ends was 1.35e-10. History peaked at 164 cells. Seven warmed marches without the audit took a median 20.4 ms each. This check uses prescribed scalar wall motion.

#### 466. Does guarding retarded time make a block causal?

Repeat Trial 463 at rate 128 with $x=X(t)-S(u)$ and gain denominator $4\pi(r-xS'(u)-0.08z)$.

$$
X(t)=4-0.06t-0.16h\tanh((t-5.25)/h),\qquad
S(u)=0.18u+0.24h\tanh((u-1.9)/h).
$$

Launch $[1-(v/0.3-1)^2]_+^4\cos(24v)$ for $v=u-1.6$. On each completed block interpolate emission time and gain from six samples nearest Chebyshev extrema. Cap fitted time at $t$, then subtract $[u+r-t]_+/0.57+10^{-13}$ from it, keeping the fitted gain. The source speed stays below 0.43, so the residual increases with emission time at a rate of at least 0.57. Direct Newton times agreed with bisection within 2.63e-14.

| Width $h$ | Guarded error at order 56, 64 samples | Guarded error at order 56, 16 samples | Direct order 12 versus 56 | Direct order 44 versus 56 |
|---|---|---|---|---|
| 1 | 4.36e-4 | 1.93e-7 | 0.152 | 3.66e-6 |
| 0.055 | 0.269 | 0.00415 | 0.0894 | 2.65e-4 |

Guarded errors compare with direct evaluation at the same spatial order. For the sharper motion at order 12, guarding 64-sample blocks removed 19 early offset samples and left 36 late ones at onset. Adding $0.1[t-5.75]_+$ to $X$ left earlier blocks unchanged but altered samples through 5.75 inside the affected block by up to 1.32% of peak. The fit needs the completed receiver block and access to past source motion and signal. The largest sampled lag was 6.401 time units. Analytic histories were available here.

For that sharp case at order 12, median times over five runs for 1280 samples were 77.5 ms direct, 17.1 ms fitted and 30.3 ms guarded with blocks of 64. At 16 samples they were 70.8, 37.1 and 50.3 ms. These costs exclude spatial refinement.

#### 467. What does strict fractional delay cost?

For Trial 464's cascade set $D=\lceil Fr\rceil$, $b=D-Fr$. In sample units integrate the negative derivative of the Lagrange interpolant of input at lags $D+j$ against $(a+Fr)/\sqrt{a(a+2Fr)}$ for age $a\ge0$, evaluating the polynomial at $a-b$. On cell $k\le a-b<k+1$ use six consecutive indices starting at $\max(k-2,j_{\min})$. Strict quintics use $j_{\min}=0$, centered ones use $-3$. Integrate taps through $j=8$ in $\sqrt a$ and continue with exponential states from Trial 464 using 24 Gauss points per log interval and the polynomial derivative weights.

At rate 256 compare the first 32 time units with shifted Laplace inversion at rate 4096 and period 256. Gains are maximum sampled magnitudes of the cascade impulse FFT over this window.

| Reconstruction | First and cascade onset samples | Cascade error | Peak gain |
|---|---|---|---|
| Linear, centered | 128, 1324 | 0.00264 | 572 |
| Quintic, strict | 129, 1326 | 2.80e-6 | 555083 |
| Quintic, centered | 126, 1320 | 1.19e-8 | 966 |

The geometric cascade delay is 1325.056 samples. Centering admits early arrivals. Strict extrapolation amplifies high frequencies despite small smooth pulse error. Factoring out both travel times and testing strict quintics on local clocks gave 2.70e-7 against the delay-free reference and peak gain 26245. Both local onsets are zero. Physical transport must still restore the delays. All three quintic variants matched order-32 discrete noise convolution within 2.97e-15.

Subtract a second cascade with radii 0.50205 and 4.67395. The exact traces differ by only 8.35e-4 relative despite equal total travel time. Rounding each leg independently gave totals of 1325 and 1326 samples and relative error 95.8 in the difference. Strict fractional reconstruction gave 5.43e-4. Cancellation tests expose timing errors that individual traces can hide. These measurements establish no passivity guarantee.

#### 468. Does a characteristic mesh preserve moving wall work?

Repeat Trial 465 with a polygonal wall. Grid the interval from zero up to the first return of zero at spacing $1/F$, inserting both box edges. Map all $m$ knots forward by the return map repeatedly, so launch interval $j$ returns on interval $j+m$. Join the resulting wall hits by straight segments. In characteristic coordinates $(t-x,t+x)$ store field values at $(t_j,t_k)$ for $j\le k\le j+m$. Split each rectangle along the diagonal parallel in index space to the boundaries. For consecutive values $A,B,C$ along a horizontal then vertical leg, or in reverse axis order, add $(B-A)(C-B)/2$ to the action.

Fix zero field at the wall and the integrated drive at the source. Stationarity inside gives additive separation along characteristics. With interval widths $h_j$, the reduced march carries the outgoing integral forward unchanged.

$$
h_j f_j=h_j i_j+\int_{t_j}^{t_{j+1}}\mathrm{drive}(t)\,dt,\qquad
i_{j+m}=(h_j/h_{j+m})f_j.
$$

Use eight Gauss nodes for the drive. At rate 32 the incoming trace from explicit field differences agreed within 8.66e-15. At rate 64 the largest of 374588 interior action derivatives was 1.39e-16, rising to 0.02 after perturbing one value by 0.01.

Through time 32 compare at 2048 midpoints per unit with Trial 465's backtracking. Rates 64 and 1024 gave relative errors 0.0385 and 0.00242. Median mesh and reduced solve times over seven warmed runs were 3.18 and 24.2 ms. At 1024 source work 0.821347 and wall work -0.056058 gave stored energy 0.765289. Use the interval width ratio for $g$ in Trial 465 and integrate squared amplitudes still in flight in both directions. The peak balance defect at half-unit checks was 6.11e-14.

All tracked edges matched within 1.07e-14 and the isolated box gave zero in the 0.1 before its second return. An untracked step at 0.2 at rate 64 returned amplitude 0.172 at 2.48146 instead of starting at 2.49320. Cell means require completed intervals and this mesh assumes prescribed future motion.

#### 469. What does exact packet timing cost?

Use two lossless delays $D=(0.503,\sqrt{0.5})$ with zero history. For $x=t/0.4$ launch $B(x)$ from Trial 464, optionally adding a unit box on $[0.137,0.391)$. Denote the launch by $u$ and the outgoing waves by $y$.

$$
y(t)=\binom{u(t)}{0}+\rho
\begin{pmatrix}0.6&0.8\\0.8&-0.6\end{pmatrix}
\binom{y_1(t-D_1)}{y_2(t-D_2)}.
$$

Set $\rho=1$. Process packets by increasing $aD_1+bD_2$, merging coefficients with equal integer counts $(a,b)$ before scattering. Check against integer coefficients obtained by expanding $(1+3z,4w)^T/(1-3w+3z-25wz)$ in $w,z$ and dividing each coefficient by $5^{a+b}$. Through time 32 the relative midpoint errors at rates 64, 256 and 1024 stayed below 1.19e-15. Splitting at all translated edges and integrating with 11 and 14 Gauss nodes gave $\sum_k\int_{T-D_k}^T y_k^2\,dt$ equal to launch energy within 6.5e-15 relative. Launch ends before any return.

At $0.640\pm10^{-12}$ the second channel's box contribution went from zero to 0.8. Holding cell means and averaging the two overlapping delayed cells at rate 256 gave 0.172 on both sides and retained 97.7% of energy with the box. At horizons 32 and 128 the packet queue processed 1494 and 23251 entries with 65 and 256 pending at peak. Five warmed runs gave median scheduling times of 5.19 and 83.6 ms excluding waveform evaluation. At horizon 64 truncation after 48 traversals gave relative error 0.747 at rate 256 with the box, falling to 1.78e-5 with $\rho=0.8$.

For Trial 467's two Bessel cascades, sample the delay-free inverse transforms at rate 256 and restore the common total delay once or interpolate each leg successively. Use centered Lagrange stencils shifted inward at the start and zero through onset. Against the delayed inversion, linear interpolation gave relative difference-signal errors 0.000193 once and 0.498 twice. Quintics gave 8.94e-10 and 2.92e-6. Doubling reference rate and period to 4096 and 256 changed the difference by 7.23e-11 or less. This offline check isolates timing error. Centered interpolation needs later local samples.

#### 470. How much gain comes from the physical derivative?

For radii $a,b$ in Trial 467 remove the common delay. Write $K^*(x)=e^x K_1(x)$, $I^*(x)=e^{-x}I_1(x)$ and $J(x,y)=xyI^*(x)K^*(y)e^{-2y}$. Use the composite branch integral

$$
H(s)=s^2abK^*(as)K^*(bs)
=Cs+D-\int_0^\infty
\frac{J(a\lambda,b\lambda)+J(b\lambda,a\lambda)}{s+\lambda}\,d\lambda,
\quad C=\frac{\pi\sqrt{ab}}2,\quad D=\frac{3C}8(1/a+1/b).
$$

Use 18 Gauss nodes per width-four interval of $\log\lambda$ from -20 to 8. For the first pair $C=2.40825$. The 126 exponential states plus derivative and direct terms matched the Bessel formula within 1.10e-11 relative over 4096 logarithmic angular frequencies from 1e-6 to 2000. Integrate each completed cell using linear or quintic interpolation through its right endpoint and preceding samples, 24 Gauss nodes for the exponential contributions and endpoint differences for the derivative. For a delay of $m+r$ cells, send the first fraction $1-r$ of the integral to the cell $m$ steps later and the rest to the following cell. Divide by cell width to report means.

At rate 256 the physical peak over 8193 frequencies through Nyquist was 1937 for points and 1233 for means after multiplying by $|\sin(\theta/2)/(\theta/2)|$ at digital frequency $\theta$. Local linear and quintic peaks were 1233 and 1230. Their median costs over seven 8192-sample runs were 2.32 and 2.70 µs per sample. Both agreed with order-32 discrete noise convolution within 1.09e-14.

Compare delayed means through time 32 with endpoint differences from shifted inversion of $H(s)/s$ including the delay, treating $C$ directly at rate 8192, period 128 and shift $24/128$. Use Trial 464's drive and the tent $[1-|t-0.264|/0.127]_+$. The last column compares gains frequency by frequency with the physical mean response.

| Rate | Degree | Smooth relative error | Tent relative error | Peak gain ratio |
|---|---|---|---|---|
| 128 | 1 | 0.00361 | 0.0743 | 1.00032 |
| 128 | 5 | 1.17e-6 | 0.191 | 2.488 |
| 256 | 1 | 0.000194 | 0.0117 | 1.000034 |
| 256 | 5 | 7.91e-9 | 0.0331 | 1.14043 |

At rate 256 cell 1325 contains the front at 1325.056. Its mean becomes available at cell end. Reading it at the left edge would advance the signal. A growing peak with bandwidth follows from $Cs$, while the excess ratio depends on reconstruction and delay fraction. These scalar gains alone cannot establish feedback passivity.

#### 471. What does bounded delay storage dissipate?

Repeat Trial 469 at $\rho=1$. On every cell use $p$ orthonormal modes $\sqrt{2j+1}P_j(2v-1)$ for $0\le j<p$ and local coordinate $v\in[0,1]$. For a delay of $m+r$ cells keep $m+1$ coefficient vectors. On $[0,r)$ read lag $m+1$ at $v+1-r$, then lag $m$ at $v-r$. Project onto the receiving modes with $p$ Gauss nodes on each piece before orthogonal scattering. Sum squared projection residuals at launch and every transfer. Include the oldest partial cell in final storage.

At rate 256 through time 32 integrate relative $L^2$ errors with 11 Gauss nodes per interval split at cell boundaries and exact packet edges. Loss is a fraction of launch energy.

| Degree | Smooth error | Error with box | Loss with box | Ring bytes |
|---|---|---|---|---|
| 0 | 0.0155 | 0.0731 | 0.0230 | 2488 |
| 2 | 1.43e-6 | 0.0297 | 0.00130 | 7464 |
| 5 | 2.66e-12 | 0.0195 | 0.000469 | 14928 |

Across rates 64, 256 and 1024 the normalized sum of stored energy and numerical loss differed from one by at most 1.45e-14. Degree five at rate 256 started the box contribution in the cell beginning at 0.63671875 and gave 0.369 just before 0.640. At 1024 the error with the box fell to 0.00998 but the value just before the edge was 0.411. Reading completed history permits scheduling these delays while projection still spreads a front within cells.

At rate 256 with degree five and the box, median times over five warmed runs without trace recording or transfer loss audits were 10.5, 40.5 and 161 ms through times 8, 32 and 128. Ring storage stayed fixed. These checks isolate projection loss in a stationary network with a single launch. They leave moving, coupled acoustic feedback open.

#### 472. Can exact fronts and projected waves gain energy together?

In Trial 469 split the launch into the smooth pulse and $A e^{-\beta(t-0.137)}$ on the box interval. Transport the latter as exact packets $F$ and the former as Trial 471's Legendre approximation $S$. Clip the basis to zero in the known gaps $[0.4,D_1)$ and $[D_1+0.4,2D_1)$, rescaling it on the retained cell pieces. Recompute overlap integrals at changed cells and their delayed images. At rate 256 the degree five smooth return before 0.503 peaked at 3.37e-12 on the last 0.003 without clipping and zero with it. The packet jump at 0.640 was 0.8 for $A=1$.

Let $e$ be the smooth launch plus scattered delayed $S$ minus $S$. Write $E_T$ for Trial 469's in-flight integral and use both channels over $[0,T]$ for the inner product. Orthogonal scattering, disjoint launch and returns, and cell projection give

$$
E_T(S+F)+\|e\|^2+2\langle e,F\rangle=E_{\rm launch}.
$$

At $T=32$, split 11-node Gauss integration at packet edges, cell cuts, delayed cuts and storage limits. For $A=1,\beta=8$ at rate 256, relative $L^2$ errors against Trial 469's integer expansion were 0.00903, 8.34e-7 and 1.50e-12 for degrees zero, two and five. At degree five the mixed term in storage was 46.4% of launch energy. With $A=-2,\beta=0$, rate 64 and degree zero, the residual square and cross term were 0.03973 and -0.06435 of launch energy. Storage reached **1.02462** despite balance closing within 4e-14.

At rate 256 and degree five the smooth rings occupied 14928 bytes. Through times 8, 32 and 128 five warmed runs gave median smooth times of 12.9, 42.7 and 159 ms without recording. Packet scheduling alone took 0.377, 5.14 and 81.1 ms with 17, 65 and 256 pending at peak. The fixed ring size excludes this growing queue and offline waveform evaluation.

#### 473. What drifts on a common delay grid?

Set $h=D_1/q$ and replace $D_2$ by $ph$ in Trial 469. Start the outgoing packet coefficients at $(1,0)$ with zero past and scatter the first component from $q$ ticks ago and the second from $p$ ticks ago. The rings take $q+p$ scalars. A path using the second delay $b$ times shifts by $b(ph-D_2)$. For $(q,p)=(69,97)$ the jump at 0.640 stayed fixed but the second channel's box contribution still read 0.48 just after the exact drop to zero at 1.347106781.

At time 128 integrate relative waveform errors with 11 Gauss nodes between successive edges of either packet expansion. For the box alone at 512 integrate squared differences of the cumulative jumps directly. Times are medians of five warmed runs through 128 for coefficient generation alone and with one midpoint output per tick using the last $\lceil0.4/h\rceil$ coefficients per channel.

| $(q,p)$ | Smooth | With box | Box alone at 512 | Ticks | Coefficients (ms) | With output (ms) |
|---|---|---|---|---|---|---|
| 32, 45 | 0.152 | 0.202 | 0.565 | 8144 | 1.58 | 11.7 |
| 69, 97 | 0.00591 | 0.0350 | 0.109 | 17559 | 3.99 | 20.6 |
| 796, 1119 | 1.76e-6 | 0.000601 | 0.00188 | 202561 | 43.6 | 284 |

With the box, storage at 128 matched launch energy within 2.05e-14 relative using the modified delays. Using the original integration windows gave a deficit of 5.41e-5 for the coarsest grid. Conservation for the modified network cannot certify the original arrival times.

#### 474. Can an enriched action follow a curved wall?

Use Trial 465's exact return map $R$. For $0\le z<R(0)$ write $t_n=R^n(z)$ and $J_n=dt_n/dz$. Each return divides the Jacobian by $g$. Grid $z$ at spacing $1/F$, inserting the box edges and the preimages of 1, 5.125 and 7.125. Project with 16 Gauss nodes onto degree $p-1$ Legendre modes on each interval. For outgoing and incoming derivatives use

$$
a_{-1}=0,\qquad a_n=a_{n-1}+P[J_n\,\mathrm{drive}(t_n)],
\qquad (f,i)(t_n)=(a_n,a_{n-1})/J_n.
$$

Integrate the coefficients to form a degree $p$ field by subtracting the incoming primitive from the outgoing one on Trial 468's strip. Separate changes of characteristic coordinates cancel between the two derivatives and the area element in the action. On each reference triangle $x,y\ge0,\ x+y\le1$ test the usual nodal variations plus bubbles $xy(1-x-y)P_{p-2}$ and shared diagonal variations $y(1-x-y)P_{p-1}(y)$, where $P_j$ here denotes polynomials through degree $j$. These probe the mixed derivative and diagonal flux jump. At $p=6$ the weighted moment matrices had ranks 15 and 6. At $F=16$ ten Gauss nodes per axis after substituting $y=(1-x)v$ gave peak nodal, bubble and diagonal residuals of 5.77e-13, 7.95e-15 and 1.10e-13 or less. Perturbing one interior value by 0.01 raised them to 0.0604, 0.000821 and 0.00150.

Against Trial 465's backtracking at 65536 midpoints through time 32, $p=6$ gave relative incoming errors 2.16e-6, 3.48e-8 and 5.64e-10 at rates 16, 32 and 64. At 32 all 32 edges agreed within 1.07e-14. Omitting the box cuts gave error 0.0455 and amplitude 0.420 just before the first return. Medians over seven warmed runs were 1.10 ms to build 19 cycles and 67.6 ms to evaluate the trace by inverse mapping.

At rate 32 integrate Trial 465's work in physical time and both traveling energies in space with 12 and 16 Gauss nodes per smooth piece. Source work 0.82135230 plus wall work -0.05605790 gave energy 0.76529440, including 0.14977663 from the smooth and box cross term. Peak absolute imbalance at half-unit checks stayed below 7.93e-14. This offline test assumes known scalar motion and drive. It checks stationarity of the constructed field without establishing uniqueness.

#### 475. Can bounded segments avoid extra jumps?

Launch only Trial 469's box. Both delays exceed a half-unit block, so scatter the two previous blocks' delayed constant segments at their combined breakpoints. Identify each arrival by its original offset and two traversal counts. To retain at most $K$ segments per block, repeatedly replace the cheapest adjacent pair of widths $a,b$ and vector values $x,y$ by its weighted mean. Charge the exact energy decrease

$$
\Delta E=\frac{ab}{a+b}\|x-y\|^2.
$$

Protect the first and last segments from merging to preserve values at block boundaries. Compare the resulting trace against the integer expansion on the union of breakpoints. At time 256 the history occupied at most $2K$ segments, excluding the current block, merge heap and offline trace. Times are medians of five warmed marches without recording.

| $K$ | Peak segments before merging in one block | Relative error | Loss / launch energy | Time (ms) |
|---|---|---|---|---|
| 16 | 23 | 0.350 | 0.278 | 17.4 |
| 64 | 79 | 0.110 | 0.0330 | 63.2 |
| 128 | 148 | 0.0551 | 0.00749 | 121 |

For $K=64$ without protection, 430 jumps of norm above 1e-10 occurred outside the reference edge set, starting at time 31. With protection none did in the tested runs. The jump at 0.640 remained 0.8. Storage plus cumulative loss matched launch energy 0.254 within 1.57e-13 relative across both variants. Protection still permits erasing interior edges and changing their amplitudes.

#### 476. When is a fixed front infeasible?

In Trial 472 let $x$ be the sum of the smooth launch, scattered delayed smooth history and exact front $F$ on a cell and $P$ the clipped orthogonal projection. Keeping $F$ fixes the component $r=(I-P)F$ outside the correction space. A corrected output $y=F+S$ with $S$ in that space can satisfy $\|y\|^2\le\|x\|^2$ exactly when $B=\|x\|^2-\|r\|^2\ge0$. For feasible cells use

$$
S=\min(1,\sqrt B/\|Px\|)\,Px-PF,
$$

taking the projected term as zero if $Px=0$. For negative $B$ even $S=-PF$ injects energy. Audit the signed cell loss $\langle x-y,x+y\rangle$ with 14 Gauss nodes per piece, including all cross terms.

At $T=32$, $A=-2$ and rate 64, constant corrections with the minimum-energy fallback had 4 infeasible cells for $\beta=0$ and 69 for $\beta=8$ using a threshold of -1e-16. The worst cell losses were -0.00123 and -0.01199 of launch energy despite final storage fractions of 0.949 and 0.724. Retrying each negative budget with quadratics gave the following results with 11-node construction. Earlier corrections affect later budgets.

| Rate | $\beta$ | Cells retried | Storage / launch energy | Relative error | Preparation (ms) | March (ms) |
|---|---|---|---|---|---|---|
| 64 | 0 | 4 | 0.947 | 0.0634 | 79.8 | 43.6 |
| 64 | 8 | 104 | 0.624 | 0.300 | 79.2 | 45.5 |
| 256 | 0 | 1 | 0.995 | 0.00781 | 167 | 163 |
| 256 | 8 | 18 | 0.964 | 0.0375 | 171 | 168 |

All retries succeeded here. With 11 or 14 nodes the minimum normalized loss stayed above -6.35e-15 and the balance defect below 4.38e-14 in magnitude. Probes at offsets of $\pm10^{-12}$ reproduced the 2852 nonzero packet jumps within 8.58e-11. None coincided with a grid boundary. At rate 64 and $\beta=8$, using quadratics everywhere reduced error to 0.000190 and retained 0.999586 of launch energy. Feasibility alone permits substantial dissipation.

The adaptive runs allocated full quadratic rings (1896 and 7464 bytes), recorded output and used packet and quadrature data prepared for the entire horizon. March times are medians of five warmed runs. These tests give neither a bounded online front representation nor a passivity guarantee for moving coupled feedback.

#### 477. Can one packet be recovered in isolation?

Let $Q$ be Trial 469's lossless scatterer and $(w,z)=(e^{-sD_1},e^{-sD_2})$. The Neumann expansion of $(I-Q\,\mathrm{diag}(w,z))^{-1}$ counts traversals as a formal series. Positive delays leave finitely many terms at any finite time. It also converges for $\Re s>0$. On the imaginary axis the step is unitary and its powers do not decay, even where the inverse exists.

For the first column extract the coefficient at $(a,b)$ using $m=\min(a,b)$ and $d=|a-b|$.

$$
C_{ab}=[w^az^b]\frac{1}{1-0.6w+0.6z-wz}
=(-1)^b0.6^d P_m^{(0,d)}(-0.28),\qquad
F_{ab}=(C_{ab}+0.6C_{a,b-1},\ 0.8C_{a-1,b}).
$$

Set negative indices to zero. Run the Jacobi degree recurrence with the power folded into the seed and a shared binary exponent for consecutive terms. This needs constant scratch space per coefficient. Computing each packet separately still costs quadratic work in horizon $T$ for a fixed late window containing order $T$ packets.

Launch only $A e^{-\beta(t-0.137)}$ on $[0.137,0.391)$ with $A=-2$ and $\beta=0,8$. Through 128 all 23200 overlapping packet vectors agreed with Trial 469's integer expansion within 9.72e-16 per component. Relative midpoint error at rate 256 stayed below 1.70e-15. At time 32 the maximum jump error over 2852 edges probed at offsets $\pm10^{-12}$ was 2.17e-11 or less.

For $\beta=8$ the C++ query at 128 midpoints in $[T-0.5,T)$ took 0.653, 9.31 and 146 ms at $T=256,1024,4096$ (five warmed runs, medians). At 4096 the unscaled product gave 6591 nonfinite values among 8684 packets. The scaled vectors agreed within 8.55e-15 at 35 integer spot checks including component peaks. Separately sorting edges and integrating the summed exponential between them gave relative flight energy defects below 1.98e-12 for both launches there.

#### 478. Can adjacent packet coefficients share work?

For a point at $T$, each fixed first count $m$ admits at most one active second count $n$ because the drive lasts 0.4. Follow the largest $n$ with $mD_1+nD_2\le T$. Start at $m=0$, $n=\lfloor T/D_2\rfloor+1$ with $(u,p)=(C_{mn},C_{m-1,n})=((-0.6)^n,0)$, keeping a common binary scale. Lower $n$ until inside the time bound, emit if active, then increase $m$. Each update uses the old pair.

$$
v=\frac{5(m-n)u-3mp}{3n},\qquad
n\mapsto n-1:\ (v,u+0.6(v-p)),\qquad
m\mapsto m+1:\ \left(\frac{(34m+9-16n)u-15mp}{15(m+1)},u\right).
$$

Emit $(u+0.6v,0.8p)$ with $v=0$ for $n=0$. Stop at the diagonal, including $n=m$. Repeat with delays exchanged for $n>m$ only, emitting $(-1)^{m+n}(u-0.6p,-0.8v)$. A single sweep past the diagonal at $T=128$ gave -1.67e38 for $C_{254,0}$ instead of 4.47e-57. Two inward sweeps take linear work in $T$ and constant recurrence storage.

With Trial 469's smooth launch plus unit box, relative midpoint error through 32 at rate 256 was 5.13e-16. At 8192 active coefficients agreed with independent scattering by total traversal count to 5.24e-13 relative. Adding the unit exponential pulse with $\beta=8$ to the smooth launch instead gave Python point times of 0.866, 14.7 and 237 ms at 512, 8192 and 131072 (seven warmed runs, medians). At the last point the relative coefficient error against the same recurrence at 50 decimal digits was 5.88e-13. Computing packet ages with 80 fractional bits reduced absolute output error from 3.84e-11 to 2.91e-13. This precision check shares the recurrence and cannot independently establish stability.

#### 479. What does a finite spectrum preserve?

After launch, measure the state by $\|y\|_T^2=\sum_j\int_{T-D_j}^T |y_j(t)|^2\,dt$. For $M=(D_1+D_2)/2$ and $d=(D_1-D_2)/2$, solve $\sin(M\omega)+0.6\sin(d\omega)=0$ by 18 iterations of $x\gets k\pi-(-1)^k\arcsin(0.6\sin(dx/M))$ from $k\pi$, taking $\omega=x/M$. Normalize $v=(1,(e^{-i\omega D_1}-0.6)/0.8)$ to $\sum_j D_j|v_j|^2=1$. For launch $u$ on channel one use

$$
a_k=\overline{v_{k1}}\int_0^{0.4}u(t)e^{-i\omega_k t}\,dt,\qquad
y_N(t)=v_0a_0+2\Re\sum_{k=1}^N v_ka_ke^{i\omega_k t}.
$$

Compare with integer packets at $T=32,256$, splitting each flight at translated edges and a uniform subdivision of the longest flight into $N$ pieces. With 11 Gauss nodes per piece and a 14-node recheck at 512, relative state errors at 256 were

| Pairs | Smooth | Unit box | Sum | Omitted box energy fraction |
|---|---|---|---|---|
| 32 | 5.31e-6 | 0.120 | 0.0770 | 0.0144 |
| 128 | 2.64e-9 | 0.0613 | 0.0393 | 0.00375 |
| 512 | 1.33e-12 | 0.0307 | 0.0197 | 0.000941 |

The squared state error measures energy omitted by orthogonal projection. The retained energy $|a_0|^2+2\sum_{k=1}^N|a_k|^2$ agreed with integrated spectral energy within 5.40e-14 of launch energy. Yet at 512 pairs the second channel for the box read 0.40081 on both sides of $0.640\pm10^{-12}$ instead of 0 and 0.8. Its minimum over 1001 probes from 0.625 to 0.640 was -0.0724.

At 512 pairs, frequencies and two complex output coefficients per line occupied 20520 bytes for one launch, excluding synthesis workspace. Building all three launches took 0.335 ms and synthesizing one at 256 points starting at 256 took 3.54 ms (seven warmed runs, medians). Against 55-digit roots the maximum frequency error was 5.84e-13. For the combined launch the relative norm of retained coefficient phase errors grew from 1.52e-12 at 256 to 0.00628 at $10^{12}$. Rounding refined turns per time unit to 128 fractional bits and reducing integer-time products modulo one kept tested phase chord errors below 9.56e-16 through $10^{14}$. This corrects phase evaluation only.

#### 480. Can unitary crossings count clustered modes?

For positive delays let $U(\omega)=Q\,\mathrm{diag}(e^{-i\omega D_j})$ with fixed unitary $Q$. A simple eigenphase has slope $-\sum_jD_j|h_j|^2$ for a Euclidean unit eigenvector $h$. Thus the sum $\Phi$ of phases wrapped into $(0,2\pi]$ has downward drift and upward jumps at crossings of one. Away from endpoints the positive root count with multiplicity is

$$
N(\omega)=\frac{\Phi(\omega)-\Phi(0)+\omega\sum_jD_j}{2\pi}.
$$

Round the count and bisect each target index 57 times. Include the zero eigenspace of $I-Q$ separately. For multiplicity $r$ take the last $r$ right singular vectors of $(I-U)\,\mathrm{diag}(D_j^{-1/2})$ and multiply each by the same diagonal factor to normalize in flight.

Test $D=(0.503,\sqrt{0.5},\sqrt{3}/2)$ and $Q=I-2pp^T/9$ for $p=(1,2,2)^T$. Two modes have zero frequency. Positive counts 32, 132 and 528 through angular frequencies 100, 400 and 1600 agreed with interlacing of the zeros and poles of $\sum_j p_j^2\cot(\omega D_j/2)$. At 1600 the frequency and coefficient arrays for one real launch used 29680 bytes. Building Trial 479's three launches took 52.9 ms and synthesizing one at 256 points starting at 32 took 3.46 ms (five warmed runs, medians).

For independent packet checks at 8 and 16, scatter integer numerators with $9Q$ and divide by nine per traversal. Split flights at packet edges and subdivide the longest flight into 534 pieces at cutoff 1600. With 11 Gauss nodes and a 14-node recheck at 16, relative smooth, box and combined errors were 2.01e-11, 0.0395 and 0.0253. Squared relative errors matched omitted energy fractions within 1.34e-15. The second channel still gave -0.22229 on both sides of the first box return instead of 0 and $-4/9$.

For $D=(1,1,1+\delta)$ the double root at $2\pi$ splits. At $\delta=10^{-14}$ the computed gap was 3.55e-14. Despite boundary residuals below 5.84e-16, the absolute flight inner product of the two modes was 0.00813. Refining the secular root and singular vectors at 60 decimal digits for the same rounded delays gave gap 3.49e-14 and overlap below 2.20e-48. A small residual alone cannot certify an orthogonal basis near a cluster.

#### 481. Can a whole window share the packet scan?

For $N$ ordered samples in $[L,T)$ extend Trial 478's two scans at $T$ by copying each row state and lowering $n$ while packet time $s$ satisfies $s+0.4>L$ on that side of the diagonal. Center the block at $c=(L+T)/2$. Each packet contributes two ranges, both multiplied by its signed vector.

| Sample interval | Basis and coefficient |
|---|---|
| $[s,s+0.4)$ | Expand $[1-(5(c-s-0.2)+x)^2]^5$ in $x=5(t-c)$ |
| $[s+0.137,s+0.391)$ | Multiply $e^{-\beta(t-c)}$ by $A e^{-\beta(c-s-0.137)}$ |

Add coefficients at the first sample in each range and subtract at the first sample past it. Prefix sum once and evaluate by Horner's rule plus the exponential. The difference array needs $192(N+1)$ bytes for two channels of twelve doubles, plus $16N$ output bytes. Uniform midpoint indexing gives $O(T+H+N)$ work for $H$ packet visits. Arbitrary sorted probes use binary search for each endpoint.

For $(A,\beta)=(1,8),(-2,0)$ the half-unit blocks at rate 256 through times 32 and 128 agreed with integer packets within 1.94e-12 relative. The largest jump discrepancy across 2852 edges through 32 was 2.67e-11 at offsets $\pm10^{-12}$. Integrating on edge-split flights with 15 Gauss nodes per piece gave relative energy defects below 3.61e-13.

For $(1,8)$ compare the last 128 midpoints against independent scattering by traversal count. Splitting the half-unit window into two quarters reduces polynomial cancellation but repeats the scan. Times include the Python call to C++ and joining the two outputs for split windows (nine warmed runs, medians).

| End time | Visits in one window | Relative error, whole / split | Time in ms, whole / split |
|---|---|---|---|
| 512 | 1296 | 8.12e-12 / 6.85e-14 | 0.0865 / 0.113 |
| 8192 | 20723 | 9.02e-12 / 9.57e-13 | 1.60 / 2.26 |
| 131072 | 331680 | Finiteness only | 25.6 / 35.4 |

At 512 increasing the whole window to 131072 samples kept 1296 visits and took 9.53 ms. The scan avoids storing past packets. Repeating it for every consecutive fixed window still costs quadratic work over the full history. These trials assume stationary delays and known compact launches. They leave moving boundaries and coupled feedback open.

#### 482. Can local jumps repair a Gaussian filter?

Multiply only Trial 479's box coefficients by $\exp[-(\sigma\omega)^2/2]$. For each packet at $s$ take edges $e=s+0.137,s+0.391$ with jumps $J=F_{ab},-F_{ab}$ respectively. Add the difference between a right-continuous step and its Gaussian average, using the standard normal CDF $\Phi$.

$$
\Delta y_e(t)=J\left(\mathbf 1_{t\ge e}-\Phi((t-e)/\sigma)\right),\qquad |t-e|\le R.
$$

Use $\sigma=8/\omega_N$ and $R=8\sigma$. Compare against integer packets on Trial 479's flight grid with 128 subdivisions and 11 Gauss nodes per piece. At $T=256$ the box and combined reference energies were 0.254 and 0.61734207446. The combined launch retains the unfiltered finite smooth series. Energy defects below are signed ratios to the respective reference minus one.

| Positive modes | Relative state error, box / combined | Energy defect, box / combined |
|---|---|---|
| 32 | 1.71e-13 / 2.22e-6 | 2.95e-14 / -6.90e-8 |
| 64 | 2.74e-13 / 4.40e-8 | 4.51e-14 / 7.64e-10 |
| 128 | 4.03e-13 / 1.10e-9 | 6.35e-14 / -7.36e-12 |

At 64 modes the 14-node recheck gave 2.74e-13 and 4.40e-8 relative errors. Halving $\sigma$ at fixed $R/\sigma$ raised box error to 5.47e-6. Halving only $R$ gave 6.62e-6 after splitting also at correction endpoints. Both truncations matter.

At 128 modes the largest box jump error across 2852 edges through 32 was 4.21e-14 at offsets $\pm10^{-12}$. In channel two the sampled precursor on $[0.625,0.640)$ stayed below 1.01e-15 before the 0.8 return. Startup needs a separate check. The modal extension includes backward flights. With only forward packets the peak over 1001 points on $[0,0.136]$ was 0.00622 at 32 modes and 9.48e-7 at 64. Add the same corrections at $0.137-D_j,0.391-D_j$ with jumps $\pm Q_{jj}$ times the first coordinate vector. Both peaks fell below 9.34e-16. Here $R<2\min D_j-0.391$ excludes longer backward paths.

At 128 modes building both outputs took 0.237 ms. Evaluating 128 midpoints in the last half unit at 256 took 9.82 ms including Trial 478 scans and 35541 edge and sample pairs, versus 1.67 ms at 32 (medians of seven warmed runs). Narrowing the correction still leaves a scan over traversal counts.

#### 483. Can a late point skip distant edges?

For one box query at $T$ take $\sigma=1/(32\sqrt T)$ and $R=8.5\sigma$. Keep $\lfloor 8.5(D_1+D_2)/(2\pi\sigma)\rfloor+1$ positive modes. Use integer ticks of $10^{-30}$ with $D_2$ rounded down. For elapsed time $u$ from the box center reduce $ku$ modulo $D_1+D_2$ in ticks before evaluating the phase $2(\pi k+x)u/(D_1+D_2)$ with root shift $x$. For each launch edge $e$ search

$$
a,b\ge0,\qquad |T-e-aD_1-bD_2|\le R.
$$

Start with the two unit count vectors ordered by decreasing delay. Apply Euclidean division to their delays, carrying the same integer row operations on the vectors until the smaller remainder is at most $R$. In this unimodular basis enumerate rows crossing the strip with $0\le a\le (T-e+R)/D_1$, intersect integer column bounds and discard $b<0$. All seven benchmark searches through 131072 and 52 extra searches at offsets $i/13$ for $i=0,\ldots,12$ from 32, 128, 512 and 8192 matched brute enumeration at tick precision.

Evaluate each surviving packet independently. Set $n=a+b+1$, $d=|a-b|$, $s=1$ for $a\ge b$ and $-1$ otherwise, $\theta=\arcsin(0.6\sin z)$. For Trial 477's vector use

$$
F_{ab}=s^d\Re\int_0^\pi
\frac{e^{i(n\theta-dz)}}{\pi\cos\theta}
\begin{pmatrix}1+0.6s e^{-i(\theta+sz)}\\0.8s e^{-i(\theta-sz)}\end{pmatrix}dz.
$$

Below $n=256$ use 512 real Gauss nodes. Otherwise put $h=0.6n$, $v=d/n$ and drop $d\ge h+18h^{1/3}$. Center the contour $z=y-i(y-p)/2$ at

$$
p=\arccos\min\left(1,\frac{0.8v}{0.6\sqrt{1-v^2}}\right)-\min\left(0.8,\sqrt{2\max(0,v/0.6-1)}\right).
$$

Clip $p\pm r$ to $[0,\pi]$. For $hp^2\sin p>512$ use $r=\sqrt{128/(h\sin p)}$ and 64 nodes. Otherwise use $r=\sqrt{450/[h\max(p,(450/h)^{1/3})]}$ and 112 nodes. These empirical cuts need independent checks. Through 8192 direct traversal scattering gave maximum component discrepancies of 2.07e-13 at the benchmark points and 3.80e-14 for individual selected packets. At both edges of one large packet per horizon, checks at the edge and $\pm10^{-12}$ gave jump and right-limit errors below 4.17e-13.

| $T$ | Edges / positive modes | Full point in ms | Trial 481 call in ms | Absolute component discrepancy |
|---|---|---|---|---|
| 8192 | 264 / 4742 | 5.11 | 0.674 | 2.57e-13 |
| 32768 | 581 / 9483 | 12.1 | 2.79 | 3.49e-12 |
| 131072 | 1119 / 18966 | 24.0 | 10.8 | 9.33e-12 |
| 524288 | 2143 / 37932 | 47.8 | 43.0 | 8.86e-11 |
| 2097152 | 4369 / 75863 | 102 | 173 | 5.71e-11 |

Seven warmed runs give median times. The Python point rebuilds modes and reuses Gauss nodes. The C++ comparison times one combined midpoint in $[T-0.001,T+0.001)$ while the box reference subtracts a second smooth call. At the last horizon, search, packet integration and modal construction with synthesis separately took 2.24, 37.0 and 62.3 ms. Adding 48 contour nodes changed late packet components by at most 4.27e-13. This tests quadrature on the retained intervals only. Counts grew roughly as $\sqrt T$ for these delays. The observed crossover concerns isolated points and gives no uniform bound for other delay ratios or whole windows.

#### 484. Does compact support help with three delays?

For Trial 480's box convolve 16 centered unit-area rectangles of half-width $R/16$. Multiply the modal coefficients through angular frequency $\Omega$ by $[\sin x/x]^{16}$ with $x=\omega R/16$ and value one at zero. For $u=t-e$ inside $|u|\le R$ restore each jump with

$$
\Delta y_e=J\,\frac{\operatorname{sgn}_+(u)}{16!}
\sum_{k=0}^7(-1)^k\binom{16}{k}
\left[8(1-|u|/R)-k\right]_+^{16},
$$

where the sign at zero is positive. All tested radii are smaller than the launch offset and the gap from the box end to the shortest delay. No backward edge reaches startup. The compact spline needs corrections only within $R$ of each edge, but a finite spectrum still gives a precursor.

| $\Omega$ | $R$ | Relative flight error at 16 | Relative energy defect | Peak sampled before the first return |
|---|---|---|---|---|
| 400 | 0.032 | 4.34e-3 | -3.40e-4 | 4.84e-3 |
| 800 | 0.032 | 4.36e-6 | -1.46e-7 | 3.99e-6 |
| 1600 | 0.016 | 3.20e-6 | -7.66e-8 | 3.53e-6 |
| 1600 | 0.032 | 3.76e-13 | -5.66e-15 | 4.86e-13 |
| 1600 | 0.048 | 2.76e-13 | -4.44e-16 | 5.07e-14 |

Use Trial 480's integer reference with energy 0.254 and 14 Gauss nodes per piece after 11-node checks at 8 and 16. At $(400,0.032)$ channel two gave -0.000130 and -0.444575 at $0.640\pm10^{-12}$. The jump is already close to $-4/9$ despite the earlier leakage over 1001 probes starting at 0.625. At $(1600,0.032)$ the largest channel sum of absolute filtered coefficients above cutoff through 6400 was 1.36e-12 or less.

For 256 midpoints over the last unit at $(1600,0.032)$, doubling $T$ from 64 to 128 raised the number of local edges from 14045 to 56388 and edge and sample pairs from 216315 to 868368. Generating sorted edges by scattering successive triangular count layers costs cubic work through $T$. At 128 generation took 108 ms and playback took 167 ms including 160 ms for corrections. These five-run warmed medians exclude the spectral build. Generating paired edges for a direct prefix sum took 106 ms and playback took 1.59 ms with relative disagreement 2.23e-12. Direct accumulation was faster for this box window. These checks measure reconstruction in fixed discrete delay networks. They leave the physical accuracy of a radiation model, moving geometry and coupled feedback untested.

#### 485. What must a standing wave retain?

Fold each Trial 480 flight at a reflecting wall. With $L_j=D_j/2$ and distance $x\in[0,L_j]$ from that wall, pair $f,b=y_j(T-L_j\pm x)$ in plus and minus order. The energy density is $f^2+b^2$ and the signed flux is $f^2-b^2$. A standing mode has two temporal quadratures. Only at the wall must its two traveling values coincide at every instant.

For each simple positive root normalize $r_j\propto p_j/\sin(\omega L_j)$ so $\sum_j D_j r_j^2=1$. From the traveling coefficients $c_j$ including the positive frequency doubling, take $A=\sum_j D_j r_j e^{-i\omega L_j}c_j$. With $z_j=r_j A e^{i\omega T}$ reconstruct

$$
f,b=c_{0j}+\sum_{\omega>0}\left[\cos(\omega x)\Re z_j\mp\sin(\omega x)\Im z_j\right].
$$

Keep both zero modes in $c_0$ with $p^Tc_0=0$. The same factorization $c_j=e^{i\omega L_j}r_j A$ gives traveling synthesis one complex launch amplitude per positive root too. Changing basis alone saves no launch amplitudes. This formula assumes the tested roots avoid sine zeros.

At $T=16$ use the integer packet reference with 14 Gauss nodes per piece split at folded edges and a uniform spacing at most $3/1600$. At cutoff 1600 the peak difference from traveling synthesis was 1.74e-13 or less. Relative flight errors for smooth, box and combined launches were 2.01e-11, 0.0395 and 0.0253 in either basis. An 11-node recheck gave the same rounded errors. The box error fell from 0.158 at cutoff 100 to 0.0790 at 400 before reaching 0.0395.

Forcing $f=b$ throughout each snapshot gives zero flux. Even the least squares choice $(f+b)/2$ for both directions lost half the in-flight energy at $T=0.22$, when the pulse traveled one way. At 16 its box error was 0.575 and it lost 33.0% of the energy. Even requiring only equal directional energies per branch gives a relative error floor $\sqrt{\sum_j(\sqrt{E_{fj}}-\sqrt{E_{bj}})^2/(2E)}$ by the reverse triangle inequality, 0.155 for that box with total energy $E$.

#### 486. Can nearby returns share a contour?

Test only Trial 483's two local Gaussian edge corrections. When $qD_2\approx pD_1$, the nonnegative count pairs on a row $qa+pb=\mathrm{constant}$ advance by $(p,-q)$. Take the first Euclidean convergent $p/q$ of $D_2/D_1$ with $|\delta|=|qD_2-pD_1|\le R$. Intersect rows with the strip in integer ticks. Split at changes of $s$ and of the sign of $u=(T-e-aD_1-bD_2)/\sigma$, assigning zero to the positive side. This keeps the step discontinuity out of each interpolation interval.

On one shared contour the packet integrand advances by a constant ratio. Include the parity factor $s^d$ at the first packet and sum the phases **before integration**. For $m$ packets use

$$
r=i[(p-q)\theta-s(p+q)z]+\mathbf1_{s<0}i\pi((p+q)\bmod 2),\qquad
G=\sum_{k=0}^{m-1}e^{kr}=\frac{\operatorname{expm1}(mr)}{\operatorname{expm1}(r)}.
$$

Multiply the first integrand by $wG+w'(G'-(m-1)G/2)$ where $G'$ differentiates in $r$, $w=\mathbf1_{u\ge0}-\Phi(u)$ at the block midpoint and $w'$ is its slope per packet, $-\Phi'(u)\delta/\sigma$. Use exact endpoint weights for pairs. Reverse the sum and slope if $\Re r>0$. Reduce the imaginary increment modulo $2\pi$. For $|mr|<10^{-4}$ use $G\approx m e^{cr}(1+vr^2/2)$ and $G'-cG\approx m e^{cr}vr$ with $c=(m-1)/2$, $v=(m^2-1)/12$.

Use Trial 483's contour at midpoint counts. Discard blocks failing its live cutoff at the endpoint nearest $a=b$ and recheck the midpoint. At the far endpoint call the saddle parameter $\alpha$ and retain a group only if $h\alpha^2\sin\alpha>2048$ and $(m-1)(p+q)\le2\sqrt{h\sin\alpha}$. For $m>2$ also require $(m-1)|\delta|/\sigma\le10^{-5}$. Bisect failures down to individual packets. These guards are empirical.

Compare individual and grouped integrations with the same row search and cached nodes (seven warmed runs, medians). For detuning $\epsilon$ use $D_2=7D_1/5+\epsilon$ and $T=65536(D_1+D_2)+0.137$. Other rows use Trial 483's delays.

| Case | Edge hits | Nodes, individual / grouped | Local time in ms, individual / grouped | Peak component difference |
|---|---|---|---|---|
| $\epsilon=10^{-12}$ | 22470 | 869168 / 75632 | 258 / 28.3 | 2.31e-12 |
| $\epsilon=10^{-9}$ | 22470 | 869168 / 537584 | 239 / 194 | 3.25e-13 |
| $T=524288$ | 2143 | 82656 / 82656 | 18.7 / 26.2 | 6.08e-18 |
| $T=2097152$ | 4369 | 170656 / 112288 | 51.8 / 41.5 | 7.49e-13 |

At 524288 the guards left all retained packets separate and grouping cost extra time. Adding 48 nodes changed grouped components by at most 7.29e-13 across the table. This checks integration on the selected intervals only. Independent traversal scattering agreed within 7.95e-14 at 8192 with the original delays, at exact resonance with multiplier 8192 and at the edge and one tick either side with multiplier 4096 and detuning $10^{-12}$. The larger cases share the contour approximation with their baseline. Timings exclude modal construction and synthesis.

#### 487. Can moments replace edge and sample pairs?

For Trial 484's three delays at $(\Omega,R)=(1600,0.032)$ write the correction as a right-continuous prefix of signed jumps minus the same jumps weighted by the smooth spline CDF $C$. Keep the prefix exact in edge ordering. Approximate only $C$, obtained by subtracting Trial 484's unit correction from the step. Add the result to the filtered modal field.

Bin times from $T-1$ with width $h=R/4$ and local coordinates $x,y\in[-1,1]$ for sample and edge. For source bin $i+k$ and target bin $i$ interpolate $C(h[(x-y)/2-k])$ on a tensor grid of $n$ Chebyshev roots per axis for $-4\le k\le4$. If $B_k$ is the resulting Chebyshev coefficient matrix and $V(x)=(T_0(x),\ldots,T_{n-1}(x))^T$, the smooth sum is

$$
M_j=\sum_{e\in j} V(y_e)J_e^T,\qquad
S_i(x)=\sum_{j<i-4}\sum_{e\in j}J_e^T+V(x)^T\sum_{k=-4}^4 B_k M_{i+k}.
$$

Use edges in $[T-1-R,T+R]$ for both correction terms. Earlier jumps cancel. A direct box reference instead keeps both edges of every packet overlapping the window.

At 16 the relative flight error against integer packets fell through 3.58e-4, 1.44e-7, 2.78e-11 and 2.69e-13 for $n=4,8,12,16$ with 14 Gauss nodes per piece. Eleven nodes confirmed the last value. Across 807 interior edges at order 16, probes at offsets $\pm10^{-12}$ gave peak jump error 3.28e-14 or less and values at the edges agreed with right limits within 3.71e-13.

For 256 midpoints over the last unit, compare five warmed runs by median time in ms. Correction times reuse sorted edges and transfer matrices. Full times include scattering, sorting and all applicable setup and synthesis. Building modes and order 16 transfers separately took 52.7 and 0.172 ms.

| $T$ | Correction only, pairs / moments | Full pairs / moments / direct prefix | Relative moment result error against direct |
|---|---|---|---|
| 64 | 17.1 / 1.49 | 85.2 / 71.8 / 10.6 | 3.81e-13 |
| 128 | 48.9 / 5.34 | 177 / 132 / 67.2 | 6.07e-13 |

At 128 the peak correction difference from explicit pairs was 6.37e-15 with signed jumps and 1.75e-12 or less with componentwise absolute jumps. Cancellation affects this comparison. Moments cut correction work but still require the edges. Direct prefix accumulation remained fastest for these fixed graph box windows.

#### 488. Can scattering eigenchannels keep fixed delays?

Launch $e_1 f$ with either the smooth pulse $[1-(5t-1)^2]^5$ on $[0,0.4]$ or the unit box on $[0.137,0.391)$, zero elsewhere. Each return delays component $j$ by $d_j$ then scatters by $Q=I-2pp^T$ with $p=(1,2,2)^T/3$. With $D=\operatorname{diag}(d)$ the obstruction to independent channels is

$$
[Q,D]_{ij}=-2p_i p_j(d_j-d_i).
$$

Equal delays give exact separation. For unequal delays choose orthonormal columns $B=(b_1,b_2,p)$ by diagonalizing the compression of $D$ to the repeated $+1$ eigenspace $p^\perp$. Freeze each channel at $\tau_k=b_k^T D b_k$ and sum $b_k b_k^T e_1\lambda_k^n f(t-n\tau_k)$ over $n\ge0$ with $\lambda=(1,1,-1)$. This drops coupling to $p$. Rotating the first two columns by $\pi/4$ before taking the diagonal also drops coupling within $p^\perp$.

Compare against scattering grouped by traversal counts, merging equal delays. Measure relative flight $L^2$ error on the **physical** intervals $[T-d_j,T]$ by integrating packet overlaps with 11 Gauss nodes per smooth intersection and exact box lengths. Use conserved launch energy for the reference norm. At unit delays and $T=128$ the active amplitudes agreed within 4e-15. For $d=(1,1,1.001)$ the first two frozen delays are $1,1+0.005/9$ or, after rotation, both $1+0.0025/9$.

| $T$ | Compressed delay basis, smooth / box | Rotated basis, smooth / box |
|---|---|---|
| 2 | 0.00268 / 0.0279 | 0.00363 / 0.0483 |
| 128 | 0.00266 / 0.0300 | 0.393 / 0.497 |
| 1024 | 0.00153 / 0.0401 | 1.33 / 1.33 |
| 4096 | 0.00190 / 0.0500 | 1.17 / 0.980 |

Fourteen nodes confirmed the 1024 row. There both bases gave relative energy defects below 5e-13 despite the rotated field error. Energy conservation on the surrogate intervals of length $\tau_k$ gives no such guarantee on the physical intervals. At 4096 the smooth physical energy defect reached 1.14e-6 in magnitude.

For $d=(0.503,\sqrt{0.5},\sqrt{0.75})$ at 128 even the compressed delay basis gave errors 1.32 / 1.18 and excess energies 6.49% / 4.92%. Constructing active packets took 117 ms by traversal counts versus 0.0912 ms frozen (seven warmed runs, medians excluding overlaps). The cheaper construction lost the return timing.

#### 489. Can a small solve retain the physical delays?

At each Laplace sample solve $(I-QZ)x=b$ with $Z=\operatorname{diag}(e^{-sd_j})$. For an ordered product $Q=H_1\cdots H_r$ of Householder reflections with real normals $U=(u_1,\ldots,u_r)$, let $R$ take the strict upper triangle of $U^TU$ and half its diagonal, zero below. Expanding the product gives $Q=I-UR^{-1}U^T$. Preserve the order even for nonorthogonal normals. With $A=I-Z$ computed using $-\operatorname{expm1}(-sd_j)$, eliminate the branch amplitudes from $Ax+Ut=b$ and $Rt=U^TZx$ to obtain

$$
(R+U^TZA^{-1}U)t=U^TZA^{-1}b,\qquad x=A^{-1}(b-Ut).
$$

For one reflection this is a scalar division. Test 129 equally spaced samples from $0.01$ to $0.01+1600i$. Use Trial 488's three distinct delays with $u_1=(1,2,2)^T$ and $b=e_1$. For larger sizes restart NumPy default_rng at seed 489 per case and draw uniform delays on $[0.5,1)$, standard normal $U$, then independent standard normal real and imaginary parts of $b$. Report median ms per sweep over seven warmed runs excluding model setup.

| Branches | Reflections | Dense / reduced ms | Maximum relative difference from dense |
|---|---|---|---|
| 3 | 1 | 1.01 / 0.730 | 1.28e-14 |
| 128 | 1 | 26.9 / 1.65 | 1.45e-14 |
| 512 | 1 | 1356 / 5.02 | 1.47e-14 |
| 128 | 4 | 27.8 / 2.53 | 1.92e-14 |
| 128 | 16 | 25.4 / 4.53 | 5.81e-14 |
| 128 | 64 | 25.0 / 20.2 | 3.06e-13 |
| 128 | 128 | 25.2 / 101 | 4.61e-13 |

The reduced work scales as $O(nr^2+r^3)$ for $n$ branches and one right hand side. At full rank the extra assembly cost outweighed any savings. These times cover transformed responses only.

Near a single branch pole keep $x_k$ explicit for $k=\arg\min_j |A_{jj}|$. With $J$ the other rows, $V=U_J^TZ_J A_J^{-1}$ and $h=U_{k,:}^T$, solve

$$
\begin{pmatrix}R+VU_J&-Z_{kk}h\\h^T&A_{kk}\end{pmatrix}
\binom{t}{x_k}=\binom{Vb_J}{b_k}.
$$

Recover only $x_J$ by division. At $\Im s=2\pi/d_1$ the three-branch system had condition number 4.75. As $\Re s$ fell through $10^{-5},10^{-9},10^{-12}$ the scalar relative error against a 65-digit dense reference grew from 7.85e-12 through 3.22e-9 to 3.72e-5. Keeping the branch explicit held it below 1.2e-15. The cancellation arose in recovery of $x_1$.

At the network resonance $\omega=4.171464104266646$ solving $\sum_j u_{j1}^2\cot(\omega d_j/2)=0$, the full condition number reached 2.66e12 at $s=10^{-12}+i\omega$. Dense, scalar and explicit-branch errors were 2.71e-4, 5.06e-5 and 3.21e-4. At $s=10^{-12}$ the condition number was 3.76e12 yet scalar error was only 1.54e-16 with residual norm 2.22e-4 and solution norm 1.77e12. Keeping one branch repairs an isolated elimination singularity. It cannot remove genuine network poles.

#### 490. How many global modes connect two junctions?

Use six directed flights with $d=(0.503,\sqrt8/4,\sqrt5/4,\sqrt6/4,\sqrt{12}/4,\sqrt5/4)$. Swap arrivals 3 and 6 by $P$ before scattering with $Q=\operatorname{diag}(S,S)P$, $S=2\mathbf1\mathbf1^T/3-I_3$. Launch Trial 488's pulses on flight 1. Compute independent packet references by advancing traversal counts for the five distinct lengths and accumulating integer weights from $3Q$ with common denominator $3^n$ at traversal $n$.

For $F(\omega)=Qe^{-i\omega D}$ sum its eigenphases in $[0,2\pi)$ to get $\phi(\omega)$. Count positive crossings relative to $\epsilon=0.01$ by rounding

$$
N(\omega)=\frac{\phi(\omega)-\phi(\epsilon)+(\omega-\epsilon)\operatorname{tr} D}{2\pi}.
$$

Assume no positive crossing below $\epsilon$. Bisect each count jump 55 times on $[0,1600]$ and add the zero mode separately. For each root take the smallest right singular vector of $(I-F)D^{-1/2}$ and multiply by $D^{-1/2}$ to obtain $v$ with $v^*Dv=1$. The largest minimum singular value was 2.61e-13 or less and the minimum frequency spacing was 0.0695. This extraction assumes simple modes. A repeated crossing would require the full nullspace.

Set $a_\omega=\overline{v_1}\int f(t)e^{-i\omega t}\,dt$. Sum $a_\omega v e^{i\omega t}$ with conjugate partners for positive frequencies and count zero once. Each pair contributes $2|a_\omega|^2$ to flight energy. Compare with packets on all physical intervals at $T=6,10$, splitting at pulse edges and on a grid of spacing at most $1/535$ with 11 Gauss nodes per piece.

| Cutoff | Positive pairs | Relative flight error, smooth / box | Synthesis at 10 in ms |
|---|---|---|---|
| 100 | 60 | 1.00e-4 / 0.159 | 0.467 |
| 400 | 242 | 4.35e-8 / 0.0795 | 1.62 |
| 1600 | 969 | 2.12e-11 / 0.0395 | 5.92 |

Both horizons agreed to the figures shown. Fourteen nodes confirmed the last row at 10. Integrated squared error plus retained energy matched launch energy within 1.1e-14 relative. Ranking pairs separately by each pulse's energy within the 969 pairs and retaining zero gave 5% error or less at 6 with 19 smooth or 399 box pairs. One fewer gave 5.45% or 5.003%. Even all pairs gave about 0.22224 on flight 4 at $0.137+d_1+d_3\pm10^{-12}$ where the box changed from zero to $4/9$.

Synthesis times cover both pulses on flight 4 at 256 midpoints over the last unit with coefficients ready (five warmed runs, medians). Building the full basis took 366 ms and projecting both pulses took 0.127 ms. Packet construction grew from 2920 entries in 14.6 ms at 6 to 31075 in 156 ms at 10. Evaluating the same windows from those lists took 2.75 and 21.9 ms. Reusing the basis amortizes its cost. The pair selection test measured error only.

Finally set $d_2=d_1+\delta$. At equality the antisymmetric mode on flights 1 and 2 at $\pi/d_1$ is dark at the second junction. Its remote energy $\sum_{j=4}^6 d_j|v_j|^2$ was 3.11e-32 despite $|v_1|=0.997$. For $\delta=10^{-2},10^{-3},10^{-4}$ the nearest mode gave 8.25e-4, 7.52e-6 and 7.45e-8. A remote observation alone can miss a strongly excited part of the global state.

#### 491. Can local corrections restore sharp fronts?

Keep Trial 490's dense eigenphase count. For mode recovery rotate only flights 3 and 6 by the normalized Hadamard matrix, with sum first and difference last. This transform $H$ commutes with $D$ because the connector delays agree. Let $B$ contain the two junction indicator columns in this basis and set $a_j=1+e^{-i\omega d_j}$ except $a_6=1-e^{-i\omega d_6}$. The rotated mode satisfies $\operatorname{diag}(a)y=Bt$ and $B^Ty=3t/2$. Keep $y_k$ for the smallest $|a_k|$. With $J$ the remaining rows and $b_k$ row $k$ of $B$, take the smallest right singular vector of

$$
\begin{pmatrix}
3I_2/2-B_J^T\operatorname{diag}(a_J)^{-1}B_J&-b_k^T\\
-b_k&a_k
\end{pmatrix}.
$$

Recover $y_J$ by division and normalize $Hy$ in the flight norm. This assumes no second zero denominator. Over 970 roots including zero, the maximum Euclidean mode residual was 6.82e-13 or less and the maximum flight distance to the corresponding dense eigenspace was 1.06e-12 or less. Vector recovery fell from 5.20 to 1.71 ms with roots ready. The dense search including dense vectors took 384 ms.

Filter only the box coefficients by $[\sin u/u]^{16}$ with $u=\omega r/16$, $r=0.032$, taking unity at zero. For each packet of amplitude $p$ starting at $s$, add the following term at edge $e=s+0.137$ with $w=p$ and at $e=s+0.391$ with $w=-p$.

$$
w\left[\mathbf1_{t\ge e}-C\left(8+8(t-e)/r\right)\right].
$$

Here $C$ is the CDF of the sum of 16 independent unit uniforms, the integral of the degree-15 cardinal spline. The correction vanishes outside $|t-e|<r$. Compare relative box errors on all flights using Trial 490's quadrature at 6 and 10. Leakage is the maximum absolute corrected value at 1001 points from 0.015 to $10^{-12}$ before flight 4's first arrival.

| Cutoff | Raw | Filtered | Corrected | Corrected relative energy change | Leakage |
|---|---|---|---|---|---|
| 400 | 0.0795 | 0.0945 | 0.00463 | −3.67e-4 | 0.00484 |
| 800 | 0.0561 | 0.0925 | 5.48e-6 | −1.89e-7 | 4.23e-6 |
| 1600 | 0.0395 | 0.0925 | ≤2.97e-13 | magnitude below 1e-14 | 4.85e-13 |

At 1600 the smooth error stayed below 2.13e-11. Fourteen nodes confirmed the final row at 10. Filtering alone lost 2.06% of box energy and left about 0.222 just before the jump. The correction restored the jump to $4/9$ within 9e-15 at $10^{-12}$ after arrival. Finite cutoff still permits leakage.

Building 5510 / 60280 signed edges across all flights at 6 / 10 took 1.26 / 11.1 ms. With inputs ready, Trial 490's two-pulse window at 1600 took 12.8 / 55.4 ms corrected, 5.81 / 6.19 ms for synthesis alone and 2.71 / 20.0 ms from packets (five warmed runs, medians). Visiting individual edges dominated the later window.

#### 492. Can a dark state be released?

Set $d_2=d_1=L$. At time zero switch $Q$ to $AQA$ with $A=\operatorname{diag}(1,-1,1,1,1,1)$ while preserving the incoming state $(e_1-e_2)\sin(\pi t/L)/\sqrt L$ for $0\le t<L$. The original junction would reflect this unit-energy state locally. The switched junction couples the difference to the connector and isolates the sum. Equal delays preserve that separation. Project onto $(e_1-e_2)/\sqrt2$ and flights 3 through 6, propagate packets and lift back to six flights.

At times 1, 1.5, 6 and 10, flights 4 through 6 held 87.8%, 89.6%, 28.7% and 82.8% of launch energy. Across these times and 1.1, 2 and 4, splitting at packet ends with 10 or 14 Gauss nodes gave total energy defects below 4.3e-15 and flight errors below 8.8e-16 against six-flight propagation. Discarding the originally dark component before switching would predict silence.

Separately use the original $Q$ and solve $(I-QZ)x=e_1$ at $s=\sigma+i\pi/L$, $d_2=L+\delta$, $z_j=Z_{jj}=e^{-sd_j}$. Compute $a_{1,2}=1+z_{1,2}$ by negating expm1 at $-\sigma L$ and $-\sigma L-s\delta$. After eliminating the connector and remote loops, the junction amplitudes $t$ obey

$$
Ct=\binom{z_1x_1+z_2x_2}{0},\quad
C=\begin{pmatrix}
g&-z_6/r\\
-z_3/r&g-\sum_{j=4}^5 z_j/(1+z_j)
\end{pmatrix},\quad r=1-z_3z_6,\quad g=3/2+z_3z_6/r.
$$

The two-variable solve substitutes $x_1=(1+t_1)/a_1$ and $x_2=t_1/a_2$. To avoid cancellation in $1+t_1$, write $a_{1,2}=m\pm h$ and $x_{1,2}=p\pm q$. Keep $q$ alongside $t$, substitute $p=((Ct)_1-2hq)/(2(m-1))$ and solve $(Ct)_2=0$, $mp+hq-t_1=hp+mq=1/2$.

Against 65-digit dense solutions at $\delta=10^{-4}$, the two-variable relative state error rose from 3.14e-8 to 7.16e-5 as $\sigma$ fell from $10^{-12}$ to $10^{-15}$. Remote errors stayed below 4e-16 in both cases. The three-variable state error stayed below 5e-16 across $\delta=0,10^{-4},10^{-8},10^{-12}$ and $\sigma=10^{-5},10^{-9},10^{-12},10^{-15}$. At equality and $\sigma=10^{-15}$ both reductions worked despite a state norm of 1.41e15 and a double precision dense error of 0.0939.

At the midpoint frequency $\pi/(L+\delta/2)$ evaluate both small denominators relative to phase $\pi$. For $\sigma=10^{-12}$ and $\delta=10^{-4}$ the two errors were 6.84e-13 and 4.82e-13. At $\sigma=10^{-25}$ and $\delta=10^{-12}$ both were below 1.2e-15 despite a state norm above 2e23. Retaining the difference addresses asymmetric cancellation. The midpoint tests show no uniform advantage or guarantee against errors in the supplied frequency.

#### 493. Can one probe avoid enumerating returns?

Return to Trial 490's original delays. At either junction let $x,y$ mark traversals of its first and second loops. Eliminating the two loops gives transmission between the first loop and connector and reflection back to the connector,

$$
B=\frac{2(1+y)}{3+x+y-xy},\qquad
R=\frac{-1+x+y+3xy}{3+x+y-xy}.
$$

Let $X_j$ shift by $d_j$ and evaluate left and right factors at $(X_1,X_2)$ and $(X_4,X_5)$. The flight 1 to flight 4 response factors by connector round trips,

$$
X_1X_3\sum_{k\ge0} X_3^{2k}(B_LR_L^k)(B_RR_R^k).
$$

Generate each side by scattering a unit connector input in order of total loop count. Record the first loop output and feed the connector output into the next layer. Keep side delays through $T-0.137+0.032-d_1-(2k+1)d_3$. Include the fixed shifts in left times $a$. For each left weight $p$ multiply by the right weight sum in $(t-a-0.391,t-a-0.137]$ using sorted prefix sums. This directly evaluates the box, including the right-continuous first jump.

For the Trial 491 correction subtract the smoothed box from that prefix result. Bin signed left targets $t-a-0.137,t-a-0.391$ and right delays separately at width $r/4$. Sum source bins at least five bins earlier by prefix. For offsets −4 through 4 interpolate $C(8+8(u-v)/r)$ on 16 Chebyshev roots per coordinate within each target and source bin. Contract these nine coefficient matrices with weighted Chebyshev moments. This avoids forming every nearby edge pair.

| Probe time | Side entries | Nearby edge pairs | Direct box ms | Explicit correction ms | Moment correction ms |
|---|---|---|---|---|---|
| 16 | 2890 | 1892 | 1.62 | 2.63 | 9.60 |
| 32 | 23045 | 28425 | 6.42 | 15.2 | 52.1 |
| 64 | 183971 | 439638 | 27.2 | 148 | 222 |
| 128 | 1470164 | 6911344 | 130 | 2088 | 1909 |

Counts sum over layers and grew roughly eightfold and sixteenfold per doubling respectively. Times include layer generation (five warmed runs, medians), excluding 0.620 ms for interpolation setup and any modal synthesis. At 128 traced peak allocations were 4.90, 18.6 and 13.8 MiB in timing column order. Moments first beat explicit correction at 128 among these probes. Direct box evaluation remained cheaper.

At 6, 10, 16, 24, 32, 64 and 128 the two corrections differed by less than 1.7e-14 absolute. Adding the moment correction to filtered modes through 1600 agreed with the prefix box within 3.61e-13. Only the shorter windows had independent packet checks. At 6, 10 and 16 both prefix evaluation and sorting pairs that intersect the 256-sample window matched packets within 3.8e-15 relative. At 32 sorting 262125 window pairs took 15.2 ms versus 144 ms for repeated prefix queries. The cheapest method depends on how many samples share the work.

#### 494. How many fronts remain in flight?

Use Trial 490's box. After launch keep the value at the exit of each flight and a priority queue of future arrivals. For each arriving jump $x$, add $x$ to the exit values and schedule $(Qx)_j$ one delay $d_j$ later. To recover the field on $[T-d_j,T]$, start at the exit value and add the queued jumps in arrival order, shifting their times back by $d_j$.

Merge arrivals by launch edge and five traversal counts. At total count $n$ store integer numerators over $3^n$, starting with $\pm3$ after the first traversal. Multiply by $3Q$ at each scatter. This keeps jump arithmetic exact. Queue times and reconstructed fields use floating point. For a control change the delays to $(10,14,11,12,17,11)/20$. Merge by launch edge and elapsed ticks $k$ instead, using denominator $3^{\lfloor k/10\rfloor}$ and rescaling numerators on insertion.

| Delays | $T$ | Processed keys | Queued keys | Live jumps | Traced live MiB | March ms |
|---|---|---|---|---|---|---|
| Original | 4 | 254 | 257 | 385 | 0.0555 | 1.66 |
| Original | 8 | 6079 | 3197 | 5931 | 1.19 | 30.3 |
| Original | 16 | 180014 | 46009 | 97560 | 22.2 | 1237 |
| Original | 20 | 541214 | 109772 | 239085 | 51.8 | 4872 |
| Common tick | 20 | 733 | 34 | 150 | 0.0104 | 3.12 |
| Common tick | 128 | 5053 | 34 | 150 | 0.0171 | 27.7 |

Count nonzero flight components separately. Times here and below are medians of five warmed runs. March times include initialization and exclude field recovery and memory tracing. The common tick bounded the number of arrival slots while integer widths grew. Dropping completed events still left rapid growth for the original delays.

At 6, 10 and 16 relative flight errors against packets stayed below 9.8e-15. Flight 4 rose from zero to $4/9$ at $t_*=0.137+d_1+d_3$ with edge time error 2.22e-16. At 20 the original relative energy defect was 4.00e-15.

#### 495. Can fixed storage preserve later jumps?

For both Trial 490 pulses store $p$ orthonormal shifted Legendre coefficients per cell of width $h=0.254/n$. Offset the left and right junction grids by $0.137+d_1$ and $t_*$ modulo $h$ respectively. For a flight from grid $b$ to grid $b'$ write $(d_j+b-b')/h=m+r$ with $0\le r<1$. At destination cell $i$ project the following function of local coordinate $u$ onto the same basis,

$$
\begin{cases}
y_{i-m-1}(u+1-r),&0\le u<r,\\
y_{i-m}(u-r),&r\le u<1.
\end{cases}
$$

Integrate each piece with $p$ Gauss nodes. Add the delayed launch on flight 1 before scattering by $Q$ coefficient by coefficient. Retain $\max_j m_j+4$ cells per flight in a FIFO and advance $\min_j m_j$ cells per batch. The prescribed launch permits completing cells beyond the observation time.

At 10 compare all flights directly with packets, splitting at cell and pulse edges. At 1024 compare the smooth field with Trial 490's modes through 1600. For the box let $a,c$ be the exact launch and computed field projections onto those modes including conjugates. With energies $E=0.254$ and $E_c$, set $R=\sqrt{E-\|a\|^2}$ and $S=\sqrt{E_c-\|c\|^2}$. Orthogonality and the triangle inequality bound relative error below and above by

$$
\sqrt{(\|a-c\|^2+(R\mp S)^2)/E}.
$$

| $n,p$ | FIFO scalars per pulse | Packet error at 10, smooth / box | Smooth discrepancy at 1024 | Box bounds at 1024 | March to 1024 ms |
|---|---|---|---|---|---|
| 8, 1 | 186 | 0.217 / 0.298 | 0.930 | 0.91219–0.91229 | 39.4 |
| 8, 8 | 1488 | 2.68e-8 / 0.0730 | 1.81e-7 | 0.08923–0.08943 | 61.7 |
| 8, 12 | 2232 | 1.87e-9 / 0.0587 | 8.80e-9 | 0.06809–0.06830 | 75.2 |
| 32, 8 | 5424 | 1.18e-11 / 0.0361 | 8.15e-11 | 0.04407–0.04465 | 141 |

Times cover both pulses together, excluding setup (3.84–23.8 ms) and checks. Bounds assume accurate modes and integration. For the last row at 10 they gave 0.0266–0.0525, enclosing the packet result. At 1024 adding ten Gauss nodes per cell changed both endpoints by less than 7e-11. The smooth comparison near the modal error floor cannot resolve the true error.

At $(8,8)$ flight 4 gave zero within 5.1e-14 and then $4/9$ at $t_*\pm10^{-12}$. With both offsets zero it gave 0.211 on both sides. Even aligned grids gave about -0.0695 on both sides of $t_*+d_1$ where one extra reflection on flight 1 changes zero to $-4/27$. Alignment protected the first jump only.

#### 496. What does switching cost in a finite basis?

Repeat Trial 492 with incoming field $b\sin(kt+\phi)$, $b=(e_1-e_2)/\sqrt L$, $k=\pi/L$, and $\phi=0,\pi/2$ (node and antinode at switching). The outgoing history at age $x$ is $b\sin(kx-\phi)$ on $[0,L]$. Alternate $Q$ and $Q'=AQA$ starting with a switch at zero. The modes change from $v_j$ to $Av_j$ at unchanged frequencies $\omega_j$. Include both frequency signs and zero once. Integrating the overlap on flight 2 gives the coefficient update after elapsed time $\Delta$ in either direction,

$$
a'_i=\sum_j B_{ij}e^{i\omega_j\Delta}a_j,\qquad
B_{ij}=\delta_{ij}-2L\bar z_i z_j\operatorname{sinc}((\omega_i-\omega_j)L/2),
\quad z_j=v_{j,2}e^{-i\omega_jL/2},
$$

where $\operatorname{sinc}(u)=\sin(u)/u$. Start with the exact dark pair. Compare at time 6 against packets split at each switch, either once or at $0.73j$ for $j=0,\ldots,7$.

| Cutoff | Single switch energy loss | Single switch flight error | Eight switches energy loss | Eight switches flight error |
|---|---|---|---|---|
| 100 | 4.36e-5 / 0.0337 | 0.00661 / 0.184 | 0.0336 / 0.0888 | 0.182 / 0.290 |
| 400 | 6.79e-7 / 0.00841 | 0.000824 / 0.0917 | 0.00801 / 0.0221 | 0.0891 / 0.152 |
| 1600 | 1.07e-8 / 0.00211 | 0.000103 / 0.0459 | 0.00195 / 0.00577 | 0.0442 / 0.0765 |

Entries give node / antinode. At the node the outgoing value matches and its derivative jumps. At the antinode the value jumps by $J=b+Q'b$, with $\|J\|^2=10.6030$. Single switch losses tracked $k^2\|J\|^2/(3\pi\Omega^3)$ and $\|J\|^2/(\pi\Omega)$ within 1% at the tested cutoffs $\Omega$. The first loss equals squared flight error for one projection. With repeated switches the sum of square roots of individual losses bounds the error by unitarity between switches. At 1600 this gave 0.105 / 0.190. Raising packet quadrature from 11 to 14 nodes confirmed the repeated errors.

At 1600 the basis took 326 ms to build. The dense overlap for 1835 signed modes including zero occupied 51.4 MiB and took 88.0 ms to build. One phase advance and multiplication took 2.04 ms.

#### 497. Can a packet carry the switch mismatch?

For Trial 496's single switch remove a tapered packet from the outgoing history before projecting onto the switched modes. Let $C_{12}$ be the cumulative distribution of the sum of twelve independent uniform variables on $[0,1]$. For $0\le x<h<L$ use

$$
P(x)=J\sin(kx-\phi)C_{12}(12(1-x/h))
$$

and zero elsewhere. At zero age the residual matches the switched outgoing value and its first eleven derivatives. Propagate the packet separately with $Q'$, starting with amplitude $J$ on $[-h,0)$. A path of delay $s$ evaluates the taper and carrier at age $s-t$. Generate paths through $T+h$.

For a switched mode $v$ at $\omega$ project the history and packet by combining the two exponentials of the sine. At $\nu=\omega\pm k$ the respective factors are

$$
(v^*b)L e^{i\nu L/2}\operatorname{sinc}(\nu L/2),\qquad
(v^*J)\frac{e^{i\nu h/2}\operatorname{sinc}^{12}(\nu h/24)-1}{i\nu}.
$$

The quotient tends to $h/2$ at zero. Subtract packet coefficients $p$ from history coefficients to obtain $c$. Synthesize $c$ and add the propagated packet. Compare with direct packets at 6, splitting integration at packet edges and taper knots.

| Width | Cutoff | Node flight error | Antinode flight error |
|---|---|---|---|
| 0.064 | 400 | 5.26e-4 | 0.00233 |
| 0.064 | 1600 | 3.09e-11 | 1.50e-10 |
| 0.256 | 400 | 2.17e-10 | 2.11e-10 |
| 0.256 | 1600 | 1.30e-13 | 9.26e-14 |

Fourteen Gauss nodes confirmed the 11-node results at 1600. At width 0.256 and cutoff 400 the antinode packet alone held 1.025835 energy and its cross term with the modes was -0.963637. Including both in $\|P\|^2+\sum_j(|c_j|^2+2\Re(\bar c_j p_j))$ over signed modes matched integrated energy within 3.1e-14.

The wider taper reduced the required cutoff but increased evaluation work. With inputs ready at cutoff 400, both phases on 256 flight 4 midpoints over the last unit at 10 took 11.1 / 19.6 ms for widths 0.064 / 0.256 versus 5.24 ms for direct packets. Packet construction took 29.6 / 30.9 ms versus 27.7 ms direct. At width 0.256 the maximum sample discrepancy was below 2.68e-10. This test covers one switch only. It leaves the growing path count and the treatment of earlier packets at later switches unresolved.

#### 498. Can several pulse shapes share one front queue?

On Trial 494's graph launch a unit front on flight 1 at 0.137. For width $W=0.254$, degree $n$ and $h=W/(n+1)$, replace each resulting start $s$ of weight $p$ by the same translated cardinal spline stencil,

$$
\frac{p}{n!h^n}\sum_{i=0}^{n+1}(-1)^i\binom{n+1}{i}(t-s-ih)_+^n.
$$

Use a right-continuous step for degree zero. Fixed scattering commutes with every shift in the stencil. Queue only the starts and keep arrivals for another $W$ after exit. For flight $j$ subtract $d_j$ from the arrival times to recover start times. At 6 and 10 the retained lists matched the corresponding restrictions of the full histories.

For each knot $x$ with signed coefficient $m$, the global expansion uses prefix sums of $m(-x)^i$ through order $n$. Alternatively carry Taylor coefficients $c_i$ at successive knots. Across a gap $r$ set $c_i'=\sum_{j=i}^n\binom ji r^{j-i}c_j$, then add the new $m$ to $c_n'$. For local recovery divide each flight interval into $4(n+1)$ equal parts. Restart each part $[l,r)$ from zero using only starts in $[l-W,r)$ and their knots through $r$. This limits the distance over which cancellation errors accumulate.

Compare full-history recovery with direct packet sums of B-splines. Split at reference knots, use $n+1$ Gauss nodes per piece and divide the flight error norm by the launch norm.

| Time | Degree | Global powers | Taylor | Local Taylor |
|---|---|---|---|---|
| 10 | 0 | 4.81e-15 | 4.81e-15 | 1.08e-15 |
| 10 | 1 | 5.48e-13 | 1.91e-13 | 1.95e-14 |
| 10 | 2 | 3.73e-10 | 1.02e-11 | 4.73e-14 |
| 10 | 5 | 0.00910 | 9.61e-5 | 4.13e-13 |
| 6 | 5 | 2.69e-4 | 5.61e-6 | 2.63e-12 |

Nine nodes confirmed the degree-five trend. Local relative energy defects stayed below 9.4e-13. At $t_*\pm10^{-12}$ the box gave zero then $4/9$ on flight 4.

Timings here and in Trials 499 and 500 are local Python medians of five after warmup. At 10 / 16 the shared march took 42.0 / 522 ms and extracting 10251 / 68273 weighted starts took 12.9 / 97.7 ms. Recovering 256 points per flight took another 6.05 / 35.5 ms for degree one and 40.1 / 239 ms for degree five. The finite retention time still left 23713 queued and 7032 recent arrival groups at 16.

#### 499. Can one probe reuse side moments?

Use the rational factors $BR^k$ from Trial 493. In round-trip layer $k$ let $(x,p)$ and $(y,q)$ be the two sides' delays and weights, including $d_1+(2k+1)d_3$ in $x$. For each $x$ set $u=t-0.137-x$ and $z=(u-y)/W$. Sum $pq$ times each of Trial 498's first three shapes on $0\le z<1$. The box is one, the triangle is $1-|2z-1|$, and the quadratic is $3/4-v^2$ for $v=|3z-3/2|\le1/2$ and $(3/2-v)^2/2$ elsewhere in the support.

Sort $y$ and accumulate three prefixes of $q$, $qa$ and $qa^2$ with $a=y/W-\lfloor y/W\rfloor$. Split the window $(u-W,u]$ at the shape knots and at $W\lfloor u/W\rfloor$. Within each piece $b=z+a$ is constant. Prefix differences $M_i$ give the sums weighted by $1,z,z^2$ as

$$
M_0,\quad bM_0-M_1,\quad b^2M_0-2bM_1+M_2.
$$

This shares the side expansion and avoids listing every pair. On 256 flight 4 midpoints over the last unit at 6, 10 and 16, relative sample norms of the errors against direct packets stayed below 1.53e-14. The box jumped from zero to $4/9$ at $t_*$ and from zero to $-4/27$ at $t_*+d_1$, including the new value at each edge.

| Time | Side entries across layers | One query for all three shapes (ms) | Peak traced MiB |
|---|---|---|---|
| 16 | 2871 | 2.90 | 0.134 |
| 32 | 22973 | 10.1 | 0.537 |
| 64 | 183694 | 47.7 | 2.17 |
| 128 | 1469059 | 298 | 8.90 |

Each query rebuilt the layers. At 128 the quadratic differed from explicit summation of the same side pairs by 5.83e-16 absolute, versus 1.25e-9 using uncentered powers of $y/W$. Swapping sides kept all three errors below 1.09e-14. These long checks share the factorization and cover one sample each. The probe gives neither the full flight state nor a fixed work bound.

#### 500. Can envelope jumps handle repeated switches?

Use Trial 496's dark launch and write the field as $A(t)e^{ikt}$ with piecewise constant complex envelope. Its imaginary and real parts give the node and antinode experiments. Start with incoming envelope $c=b$. At an event combine all arriving envelope jumps into $r$ and change scattering from $Q_-$ to $Q_+$, equal between switches. The outgoing jump and incoming update are

$$
\Delta=(Q_+-Q_-)c+Q_+r,\qquad c\gets c+r.
$$

Queue $e^{-ikd_j}\Delta_j$ at delay $d_j$, using exactly $-1$ for the two equal-loop phases. Group by integer milliseconds for the switches and equal loops plus traversal counts for the three remaining distinct lengths. A coincident arrival therefore sees the new junction once. At zero $\Delta=b+Q'b$ has norm 3.25623. The node has zero value jump but derivative jump norm $k\|\Delta\|=20.3375$. Propagating only instantaneous real signal jumps would miss this release.

At $T$ reconstruct each flight by adding its pending jumps in order to $c_j$, dividing by the flight phase and shifting times back by $d_j$. Compare at 6 against packets split at every switch with 11 and 14 Gauss nodes per integration piece.

| Switch times | Arrival ties | Node / antinode flight error | March (ms) |
|---|---|---|---|
| 0 | 0 | 1.14e-13 / 8.96e-14 | 2.84 |
| $0.730j$, $0\le j<8$ | 0 | 2.24e-14 / 1.95e-14 | 6.04 |
| $0.503j$, $0\le j<5$ | 3 | 1.91e-14 / 1.86e-14 | 2.61 |

For an envelope $A$ constant on a segment of duration $h$ centered at $m$, integrate node and antinode energies with the minus and plus signs respectively,

$$
\frac h2\left(|A|^2\mp\Re(A^2e^{2ikm})\operatorname{sinc}(kh)\right).
$$

Total energy differed from unity by less than 2.17e-14 at the tested endpoints 6, 10, 16 and 20. At 20 a single switch, the fixed eight switches and continued switching every 0.730 units (28 switches) left 7356, 39803 and 55925 pending groups respectively. March times excluding reconstruction and audit were 262, 1528 and 1978 ms. The last case retained 127334 individual flight jumps. Energy balance alone cannot verify the later waveform. This recurrence exploits a shared carrier, fixed delays and known switch times.

#### 501. Can contour inversion recover a late probe?

Trials 501–503 are special controls on Trial 490's fixed two-junction network. Trials 504–506 allow arbitrary wiring within the stated propagation and junction models. All timings are local Python measurements. Repeated timings use the median of five after warmup.

Each flight carries a scalar wave along a fixed delay. Connectivity alone supplies no model for moving geometry, three-dimensional diffraction or radiation into an exterior continuum. Trials 504 and 505 use closed lossless networks. Trial 506 also tests a prescribed attenuation filter.

For flight 4 evaluate Trial 493's transfer $H$ with $X_j=e^{-sd_j}$. For the box, triangle and quadratic in Trial 499 use $h=0.254/m$ with $m=1,2,3$ and $F_m(s)=he^{-0.137s}[(1-e^{-hs})/(hs)]^m$. Also transform Trial 490's smooth pulse using $1536e^{-0.2s}j_5(z)/z^5$ with $z=-0.2is$ and spherical Bessel function $j_5$. Sum in blocks of 8192,

$$
s_k=(a+2\pi ik)/P,\qquad
y(t)\approx P^{-1}\Re\sum_{k=0}^{\lfloor P\Omega/(2\pi)\rfloor}
(2-\delta_{k0})e^{s_kt}H(s_k)F(s_k).
$$

With $P=4T$, $a=20$ and $\Omega=1600$, relative errors against packets at 256 midpoints in $[15,16]$ were 0.0471, 3.36e-4, 6.30e-6 and 2.61e-9 respectively. At $\Omega=25600$ the box still gave 0.22220 on both sides of the first front at offsets $\pm10^{-12}$, where packets gave zero and $4/9$. One four-pulse sample cost 10.8 ms at $T=16$ and 83.5 ms at 128 for $\Omega=1600$. The frequency count grew from 16298 to 130380.

Periodic repetition of the damped response adds $\sum_{j\ge1}e^{-ja}y(t+jP)$ within the first period. For the smooth pulse at 10 with $P=20$, $a=4$ and $\Omega=1600$, the first four future copies predicted 0.002952270 of bias within 2.8e-10. Keeping $P=64$ and $a=20$ through 128 amplified the past copy $e^{20}y(64)$ to about 64.7 million against a target of 0.13341. Keeping the frequency count fixed instead by scaling $\Omega=1600(16/T)$ raised the quadratic absolute error at 128 from 1.99e-7 to 4.27e-5 against Trial 499.

#### 502. Can a scalar phase give the residues?

For each side of Trial 493 with loop delays $a,b$, set $x=e^{-i\omega a}$, $y=e^{-i\omega b}$, $Z=3+x+y-xy$ and $L=\sum_jd_j/2$. With principal arguments the phase and its derivative are

$$
\phi=L\omega+\sum_{\rm sides}\arg Z,\qquad
\phi'=d_3+\sum_{\rm sides}\frac{2(a|1+y|^2+b|1+x|^2)}{|Z|^2}.
$$

Bracket $\phi=k\pi$ by $(k\pm1)\pi/L$ clipped at zero. Use 12 bisections then six Newton steps with bisection fallback. At each root the flight 4 residue is $2e^{-i\omega(d_1+d_3)}\prod_{\rm sides}[(1+y)/Z]/\phi'$. Multiply by $F_m(i\omega)$, double positive frequencies and take the real part after phase advance. This reduction assumes nonsingular side factors and the single connector.

Through 1600 the 969 positive roots plus zero agreed with Trial 490 within 9.10e-13 in frequency and 3.68e-11 in residue. Setup took 2.70 ms and one three-pulse query at 128 took 21.2 microseconds. Relative errors on Trial 501's window were 0.0471, 3.35e-4 and 6.25e-6. At 25600 they fell to 0.0113, 5.45e-6 and 6.72e-9.

For $m>1$ bound the doubled residue by $1/\sqrt{d_1d_4}$ using delay normalization. The phase correction has magnitude below $\pi$, so at most $3+L(u-\Omega)/\pi$ roots lie in $(\Omega,u]$. Integrating the decreasing transform envelope against this count bounds the absolute tail by

$$
\frac{h}{\sqrt{d_1d_4}}\left(\frac{2}{h\Omega}\right)^m
\left(3+\frac{L\Omega}{\pi(m-1)}\right).
$$

At 1600 this gives 0.0216 and 2.40e-4 for the triangle and quadratic. The box lacks this summable bound. Phase drift is separate. Against 45-digit refinement of the same truncated series with the same binary delays, box discrepancies at $1024,10^9,10^{12}$ were 1.75e-13, 2.78e-6 and 0.00149. Using exact decimal and radical delays for the reference changed the last discrepancy to 0.00165.

#### 503. Can squaring skip the projected march?

Use Trial 495 with $n=8$. Initialize both pulses through the first scattering before any return. Apply one 15-cell batch to the identity to form $A$. Store $A^{2^j}$ by squaring, apply the powers selected by the binary batch count and march the remaining cells directly.

With $p=8$ the state had 1488 entries per pulse. Fifteen matrices took 253 MiB and 1.42 s to build. Their nonzero fraction rose from 1.47% to 66.1%. At 8192 a cached query took 9.86 ms versus 373 ms marching. At 65536 building 18 powers and applying seven plus seven remaining cells took 1.70 s versus 3.01 s marching. Relative state discrepancies were below 3.73e-12.

Against packets at 10 the smooth and box relative flight errors were 2.68e-8 and 0.0730. At 65536 the smooth error against modes through 1600 was 8.67e-7 and Trial 495's box bounds were 0.103039 to 0.103063 with both 36 and 46 Gauss nodes per cell piece. Squaring preserves the projection error. Reuse requires the same linear update throughout the skipped interval.

#### 504. Can arbitrary wiring preserve repeated modes?

Represent each directed flight by one outgoing amplitude. Reverse paired ports with permutation $P$ and scatter locally with $Q=(\bigoplus_v S_v)P$. For arbitrary finite wiring, fixed positive delays $D=\operatorname{diag}(d)$ and real orthogonal memoryless junctions, $U=Qe^{-i\omega D}$ is unitary. Eigenphases decrease with frequency since $iU^*U'=D$. For their sum $\Theta$ wrapped individually into $[0,2\pi)$, count positive crossings away from endpoints by

$$
N(\omega)=\frac{\Theta(\omega)-\Theta(0^+)+\omega\operatorname{tr}D}{2\pi}.
$$

Count unit eigenvalues at zero separately and assign each $2\pi$ in the right limit. Bisect each count jump 53 times. For multiplicity $r$ take the $r$ right null vectors of $(I-U)D^{-1/2}$ as orthonormal columns of $W$ and set $V=D^{-1/2}W$. The residue of $(I-Qe^{-sD})^{-1}$ at $i\omega$ is $VV^*$ because $V^*DV=I$. Use its first column for a launch on the first flight. Group roots within 1e-10 and check nullity at 1e-11. Positive repeats were accepted only for known duplicates. Unresolved clusters still need independent checks.

Use the lexicographic edges of $K_4$ on vertices 0 through 3 followed by another $(0,1)$, with delays $\sqrt{(5,6,7,8,10,11,13)}/4$. Sort ports by vertex then edge. Take successive QR orthogonal factors of standard normal matrices of sizes 4, 4, 3, 3 from NumPy's default generator seeded with 504. These lossless mixers need not be reciprocal acoustic junctions.

Through 400 the 645 nonnegative roots took 1.59 s to recover. Check residues by averaging $z(I-Qe^{-(i\omega+z)D})^{-1}$ on 24 equally spaced points of radius the smaller of 0.02 and one fifth the minimum distinct gap. Maximum first-column discrepancy was 3.95e-14 or less. Through 15 two disconnected copies gave 48 roots at 24 frequencies. Scaling the second copy's delays by $1+10^{-6}$ gave 47 distinct frequencies, minimum gap 6.55e-7 and contour discrepancy 3.22e-10. The undriven copy stayed silent in both tests.

At 3 compare both Trial 490 pulses with 74 packet starts across all flights using 9 and 12 Gauss nodes per piece split at fronts and spaced at most $1/140$ apart. Raising the cutoff from 100 to 400 reduced relative smooth and box errors from 9.35e-5 and 0.159 to 4.30e-8 and 0.0795. Retained energy plus squared error matched launch energy within 4.45e-16 relatively. Synthesizing 256 midpoints over $[2,3]$ on the last flight at 400 took about 3.9 ms for both pulses.

#### 505. Can arbitrary wiring share a powered update?

Use Trial 504's assembly with paired edges $(0,1),(0,1),(1,2),(2,0),(2,3),(4,5)$ and one self-return at 2. Assign Trial 504's seven delays in that order. Keep incident ports in edge order. At degree $k$ use the equal-admittance pressure junction $S=2\mathbf1\mathbf1^T/k-I$ or cyclically advance the port index as a routing control. Both are lossless. Launch both pulses on the first flight from 0. Use a common grid with $h=0.254/8$, 32 cells per flight and 17 per batch. Trial 495's projection applies edge by edge before scattering, so Trial 503's powers require no special connector. This setup needs at least one full cell per delay and a launch completed before the first batch returns.

At 4.5 compare with 2691 packet starts under pressure scattering, splitting at fronts and cell edges with 12 and 15 Gauss nodes. Increasing $p$ from 2 to 4 reduced relative smooth and box errors from 0.0111 and 0.160 to 4.60e-5 and 0.105. The disconnected edge remained exactly silent.

At $p=4$ the 1664-dimensional batch matrix took 24.7 ms to form. Squaring took another 1.80 s and the 14 matrices occupied 296 MiB. At 8192 the cached jump took 11.6 ms versus 469 ms for repeated sparse multiplication and agreed within 4.85e-13 relatively. Energy losses were 3.93e-5 and 0.0367 of launch energy. For cyclic routing, summing delays by traversal counts gave an independent waveform reference through 11917 flight starts at 8192. Relative errors were 4.11e-4 and 0.173. This long waveform check covers routing alone.

#### 506. When can a nodal solve replace path doubling?

Use arbitrary paired edges with equal-admittance junctions as in Trial 505. At complex frequency $s$ give both directions of edge $e$ the same factor $z_e=(1-\eta)e^{-sd_e}/(1+\eta s/20)$. Solve $x=b+Fx$ with $F=Q\operatorname{diag}(z)$. For an edge from $i$ to $j$ let $\bar e$ denote the reverse. With $r_i$ half the degree, collect the shared junction amplitude $u_i$ by

$$
r_i u_i=\sum_{e:i\to j}z_e x_{\bar e},\qquad
x_e=\frac{b_e+u_i-z_e(b_{\bar e}+u_j)}{1-z_e^2}.
$$

Substitute the second equation into the first to solve for one unknown per vertex. This elimination relies on the shared pressure law. Alternatively initialize $y=b$, $G=F$ and repeat $y\gets y+Gy$, $G\gets G^2$ for $k$ rounds. Then $x-y=F^{2^k}x$. Choose the least $k$ with $[(1-\eta)e^{-\sigma\min d}/(1+\eta\sigma/20)]^{2^k}\le10^{-12}$ for $\sigma=\Re s>0$.

Reset NumPy's default generator to seed 506 per graph. Use complete graphs in lexicographic order or a 24-vertex ring followed by 24 chords sampled without replacement from sorted nonedges. Draw independent uniform delays on $[0.5,1]$ per edge and standard normal real and imaginary drives per direction. Sweep 129 evenly spaced angular frequencies from zero to 1600 at $\sigma=0.01$. Each entry gives milliseconds for the full sweep at $\eta=0$ and 0.2 respectively.

| Graph | Directed solve | Nodal solve | Doubling (13 / 7 rounds) |
|---|---|---|---|
| $K_4$ | 1.14 / 1.05 | 1.81 / 1.75 | 3.25 / 1.94 |
| Ring with chords | 16.0 / 15.7 | 3.29 / 3.01 | 187 / 93.7 |
| $K_{12}$ | 59.1 / 41.8 | 2.97 / 2.72 | 447 / 230 |

Maximum relative discrepancy from the directed solve was below 3.34e-13. These are frequency responses. The sweep alone supplies no transient error bound.

For lossless $K_4$ at $s=i\pi/d_1$ the directed condition number was 8.27 but the first edge denominator nearly vanished. Against 65-digit elimination the nodal relative error was 0.0820. For $|1-z_e^2|\le10^{-4}$ retain both edge unknowns and impose $x_e+z_ex_{\bar e}=b_e+u_i$ directly. The resulting six-variable solve reduced error below 1.41e-15 for real shifts 0, 1e-12 and 1e-5. At zero shift the unitary iteration had relative error one after 13 rounds. Near the genuine network pole at $s=10^{-12}$ the directed condition number reached 3.00e12 and even retaining every edge left 4.77e-5 relative error. The guard removes local division failures only.

#### 507. Can pressure elimination recover invisible cycles?

Use Trial 504's seven edges with Trial 505's equal-admittance junctions. Find frequencies and multiplicities by Trial 504 through 401 and retain frequencies through 400. At each frequency form Trial 506's homogeneous equations with $\eta=0$ and its $10^{-4}$ guard. Take the right nullspace by SVD at threshold $10^{-10}$ and reconstruct all directed amplitudes $X$ from the retained coordinates. If $D^{1/2}X=WR$ is a thin QR factorization, the full residue is $D^{-1/2}WW^*D^{-1/2}$. This normalizes the entire eigenspace even at a multiple root.

Count invisible modes by the nullity of the map from this eigenspace to sums of outgoing amplitudes at each vertex, with rank tolerance $10^{-10}$. With equal delays on the two parallel edges, opposite waves on those edges can cancel at both vertices. Setting just those delays to one gave a simple mode at $\pi$ with zero vertex sums but first diagonal residue 0.25. The guard retained four flight coordinates alongside four pressures.

| Delays | Frequencies | Modes | Invisible modes | Residue recovery alone (ms) |
|---|---:|---:|---:|---:|
| Trial 504 | 643 | 647 | 4 | 38.7 |
| Parallel pair set to one | 711 | 715 | 131 | 45.2 |
| All one | 509 | 893 | 448 | 32.1 |

Across these single runs the largest absolute residue entry discrepancy was below 1.34e-12 against directed SVD and 1.48e-10 against Trial 504's contour check. Repeating its packet comparison at time 3 and cutoff 400 gave relative errors below 4.31e-8 for the smooth pulse and 0.0796 for the box.

#### 508. Can real nodal inertia count every mode?

Keep Trial 507's junctions and equal positive delays in the two directions of each edge. Let $E,V,C$ count edges, incident vertices and connected components. The zero multiplicity is $E-V+2C$ from one constant pressure per component and $E-V+C$ independent circulations. For each edge $ij$ write $\omega d_e=n\pi+x$ using the nearest integer $n$, set $a=(-1)^n$, $b=(1,-a)^T$ and $t=-\tan(x/2)$. Add the following contribution to a real symmetric matrix $A$, accumulating both ends even for a loop.

$$
\begin{cases}
tI_2+bb^T/\sin x & |x|>0.01,\\
\begin{pmatrix}tI_2&b\\ b^T&-\sin x\end{pmatrix} & |x|\le0.01.
\end{cases}
$$

The second form adds one coordinate per guarded edge. Away from roots the number of nonnegative modes below $\omega>0$ is

$$
E-V+C+n_-(A)+\sum_e\left(n_e-\mathbf1_{\{x_e<0\ \text{or edge guarded}\}}\right).
$$

Here $n_-$ counts negative eigenvalues. Without guards the edge sum counts fixed-end modes and the nodal matrix has diagonal contributions $\cot(\omega d_e)$ and coupling $-\csc(\omega d_e)$. Its two edge eigenvalues decrease between poles, so each downward zero crossing adds its multiplicity. Just above zero the nodal matrix has one negative direction per component. Eliminating a guarded coordinate restores the ordinary edge block and contributes a negative pivot for $x>0$, which explains the offset. Across $x=0$ the augmented block stays finite and the adjusted edge count stays constant, so a genuine crossing there survives.

Bisect all positive count jumps in batches for 53 steps and group as in Trial 504. Take the eigenvectors of $A$ nearest zero in the counted multiplicity. For endpoint values $p$ use $q=b^Tp/\sin x$ or the guarded coordinate, then lift to $p-i(tp+bq)$ and normalize as in Trial 507. The table gives median milliseconds over three runs for search and basis recovery separately. The directed reference uses batched eigenphases and SVD.

| Graph and cutoff | Modes | Nodal search / recovery | Directed search / recovery |
|---|---:|---:|---:|
| Trial 507 original, 400 | 647 | 41.69 / 2.36 | 1124.30 / 16.40 |
| All one, 15 | 36 | 8.16 / 0.95 | 25.20 / 0.61 |
| Loop and two links, 15 | 14 | 4.55 / 0.47 | 2.99 / 0.09 |
| $K_8$, 15 | 113 | 24.50 / 1.53 | 2871.84 / 43.17 |

Use $(0,0),(0,1),(2,3)$ with delays $1,0.73,1$ for the loop test and Trial 506's complete graph generator for $K_8$. Also test two copies of the original through 15 with the second scaled by 1 or 1.000001 and a single graph with delays $1+j10^{-6}$ for $j=0,\ldots,6$. Maximum absolute frequency and residue entry differences were below 1.14e-13 and 2.40e-11. Guarding only exact zeros increased the all-one frequency discrepancy from 3.56e-15 or less to 2.24e-8. Many simultaneous guards can expand the solve to $V+E$.

#### 509. Do mixed junction ranks still permit sparse elimination?

For paired equal delays per edge let $P$ reverse flights, $Z=e^{-sD}$ and $S=VV^T-I$ with local blocks of $V$ equal to $\sqrt2$ times orthonormal columns. Each vertex may choose its own reflection rank. With $B=I+ZP$, solve $x=b+SZPx$ by setting $y=V^TZPx$. Then $Bx=b+Vy$ and $V^Tx=y+V^Tb$. Let $G$ retain Trial 506's guarded directions and let $F$ invert $B$ on other pairs and vanish on $G$. Solve

$$
\begin{pmatrix}V^TFV-I&V_G^T\\V_G&-B_{GG}\end{pmatrix}
\binom{y}{x_G}=\binom{V^T(I-F)b}{-b_G}.
$$

Recover the other directions from $F(b+Vy)$. Precompute sparse product indices and weights, then assemble and refactor at each frequency. For a pole freeze the guard set and call the displayed right side $f$. Lift its matrix's null basis $N$ to $X$ by homogeneous recovery. Differentiating the symmetric system gives the driven residue $X(X^TZDPX)^{-1}N^Tf$ since $B'=-ZDP$. Use ordinary transposes here.

Reset NumPy's default generator to 509 per graph. Start with a ring of $n$ vertices and draw one uniform target per vertex. For local wiring replace targets with fresh forward offsets uniform on 2 through 5 modulo $n$. Append $(0,0),(0,1)$ after these extra edges. Draw uniform delays on $[0.5,1]$, then QR factors of standard normal blocks of degree by rank in vertex order, then independent standard normal real and imaginary drives. Alternate ranks 1 and 2 starting at 1. Time nine equally spaced frequencies from 0 to 1600 at real shift 0.01. Entries give median milliseconds per frequency over five warmed sweeps using SciPy sparse LU, with factor nonzeros at 600.

| Wiring | Directed / reduced size | Directed / reduced time | Directed / reduced factor nonzeros |
|---|---:|---:|---:|
| Local, 512 vertices | 2052 / 768 | 2.90 / 1.46 | 37672 / 15286 |
| Uniform, 512 vertices | 2052 / 768 | 32.06 / 11.41 | 424823 / 168041 |
| Uniform, 256 vertices | 1028 / 384 | 5.72 / 2.00 | 111776 / 42106 |
| Same with rank half the degree rounded down | 1028 / 447 | 5.90 / 4.28 | 111421 / 85093 |

Wiring and rank both affect fill. At 32 vertices with uniform targets dense reduced solves took 0.064 ms versus 0.150 ms sparse. Across sizes 8, 32, 64, 128, 256 and 512 the maximum relative reduced discrepancy from directed sparse solves was below 5.38e-13.

For eight vertices with uniform targets at $s=i\pi/d_1$ the guard expanded 12 variables to 14 and reduced relative error against 65-digit elimination from 0.107 to 1.41e-15. At $s=10^{-12}$ retaining all directions still left 3.90e-5 error. Using Trial 504's frequencies and a 24-point contour with radius capped at one fifth of each nearest distinct gap and 0.02, the maximum relative driven residue discrepancy was below 7.79e-13 for 70 modes at 65 frequencies below 15, including six zero modes.

#### 510. Can a directed cut preserve the full phase count?

Return to Trial 504's orthogonal $Q$ and independent positive flight delays. In index order add a flight to the interior whenever its inclusion leaves the interior dependency graph acyclic, using $j\to i$ for $Q_{ij}\ne0$. Keep the remainder on the cut. Put the cut first and the $m$ interior flights in topological order. Partition $U=Qe^{-i\omega D}$ by cut and interior. The strictly lower triangular interior block makes the following solve exact at every frequency.

$$
H=(I-U_{ii})^{-1}U_{ic},\qquad K=U_{cc}+U_{ci}H,\qquad
L=\binom{I}{H},\qquad UL=\binom K H.
$$

Taking Gram matrices gives $K^*K=I$. Differentiate the last identity and multiply on the left by $(UL)^*$. The $H^*H'$ terms cancel, leaving $iK^*K'=L^*DL>0$. For $J=\operatorname{diag}(0,I_m)$, triangularity gives $\det(I-U^*J)=1$. Factoring $U-J=U(I-U^*J)$ and separately eliminating its interior gives

$$
\det U=\det(U-J)=(-1)^m\det K.
$$

Thus Trial 504's count uses wrapped phases of $K$ with the **full** $\operatorname{tr}D$. Lift a basis $Y$ of $\ker(I-K)$ to $X=LY$ and undo the port permutation after forming $X(X^*DX)^{-1}X^*$. This retains multiplicity since the interior is uniquely determined.

Through 100 Trial 504's network retained seven of 14 flights and gave 162 modes. Replacing delays with independent uniform draws on $[0.5,1]$ from NumPy's default generator seeded with 510 gave 159. Two disconnected copies through 15 gave 48 modes at 24 frequencies or 47 when the second delays were scaled by 1.000001. The second copy stayed silent. Draw 36 more delays for the following tests through 12. Use successive QR factors of standard normal matrices for the mixers. Times are single runs including search and recovery, with the full method returning the first residue column and the cut method returning all columns.

| Wiring | Cut size | Modes | Full / cut (ms) |
|---|---:|---:|---:|
| Three independent 12-flight cycles | 3 | 54 | 349 / 89.6 |
| Twelve three-port mixers in a ring, block diagonal shifted right three columns | 3 | 53 | 821 / 90.4 |
| Dense 36-port mixer | 36 | 53 | 680 / 774 |

The routing frequencies agreed with integer multiples of $2\pi$ divided by each cycle delay sum within 1.78e-15. Across all tests maximum absolute frequency and full residue entry differences against directed calculations were below 2.85e-14 and 4.58e-15. The greedy cut depends on ordering and need not be minimal. Dense self-coupling forced every flight onto the cut and erased the speed advantage.

#### 511. Can a feedback cut handle interior forcing?

Solve $(I-U)x=b$ with $U=Qe^{-sD}$. Process strongly connected components of Trial 510's graph in topological order. Within each component add incoming contributions from solved predecessors to $b$ to obtain $f$. With the local cut and interior blocks of Trial 510, triangular substitution gives

$$
g=(I-U_{ii})^{-1}f_i,\qquad
(I-K)x_c=f_c+U_{ci}g,\qquad x_i=Hx_c+g.
$$

Omitting $g$ loses sources inside the eliminated region. For closed orthogonal $Q$, the first diagonal block in component order has orthonormal rows, so its columns have no norm left to feed successors. Repeating this argument leaves independent blocks. A contractive open network can have genuine one-way coupling.

Compare the index cut with the smaller of that cut and a second greedy cut. Reserve self-loops, then recursively remove the vertex maximizing in-degree times out-degree in each nontrivial component. Try the survivors first, followed by removals in reverse order and self-loops last. Use NumPy seed 511 per case for uniform delays on $[0.5,1]$, two complex Gaussian drives, a third drive of ones on the selected interior only (first flight if empty) and five complex Gaussian observations. Trials 511 and 512 report median times over five warm sweeps divided by nine points $s=0.01+200ik$ for $k=0,\ldots,8$. Setup is timed separately.

| Network | Index / selected cut | Setup, index / selected (ms) | Dense / sparse / index / selected (ms per point) |
|---|---:|---:|---:|
| Symmetric star, hub first, 72 spokes of weight $0.9/\sqrt{72}$ | 72 / 1 | 0.72 / 16.47 | 0.082 / 0.200 / 0.120 / 0.058 |
| Eight closed 36-flight mixer rings | 3 / 3 each | 30.96 / 64.95 | 2.568 / 0.362 / 0.327 / 0.348 |
| Eight open rings in series | 3 / 3 each | 31.59 / 63.21 | 2.546 / 0.670 / 0.307 / 0.347 |

Generate successive rings as in Trial 510 with seed 511. Scale the open rings by 0.8, add 0.15 times the preceding ring's corresponding flights and randomly relabel. Maximum relative column errors against dense solves stayed below 1.28e-14 for states and selected observations, including Trial 504, a dense 72-port mixer, a 36-flight chain and five random wirings of 24 three-port mixers. Smaller cuts did not consistently shorten solves. The acyclic chain needed no cut but processing 36 singleton blocks took 0.143 ms against 0.018 ms dense.

#### 512. Does recursive separation beat cached sparse orderings?

On the symmetrized sparsity graph, start a breadth-first search at a vertex farthest from the first vertex. Choose the smallest layer leaving at most two thirds of the vertices on either side. Order the remaining components recursively before that layer, using reverse Cuthill–McKee at 48 vertices or fewer. Compare against caching the column order from SuperLU's COLAMD or minimum degree on $A^T+A$ (MMD), and against cached reverse Cuthill–McKee. Apply each permutation to both axes, reuse the verified fixed sparse storage pattern and refactor numerically at every point. Count entries of $L$ and $U$ at $k=3$.

| System | Variables / first separator | Best cached control | Setup, control / recursive (ms) | Control / recursive (ms per point) | Factor entries, control / recursive |
|---|---:|---|---:|---:|---:|
| Directed square grid | 3968 / 102 | COLAMD | 6.90 / 40.65 | 5.97 / 11.16 | 167562 / 281261 |
| Trial 509 local, 4096 vertices | 6144 / 6 | COLAMD | 8.09 / 77.48 | 8.67 / 8.90 | 127570 / 154213 |
| Trial 509 local, 512 vertices | 768 / 6 | COLAMD | 1.20 / 7.99 | 0.827 / 1.009 | 15287 / 17173 |
| Trial 509 uniform, 512 vertices | 768 / 218 | MMD | 7.19 / 5.51 | 6.23 / 10.03 | 118607 / 206791 |

Use a 32 by 32 nearest-neighbor grid with both directions, Gaussian QR mixers, uniform delays on $[0.5,1]$ and a complex Gaussian drive from seed 512. The other rows use reduced systems with full recovery. Maximum relative state error against fresh directed COLAMD solves was below 5.38e-13. On the largest local case fresh COLAMD took 10.17 ms, so caching alone explained the apparent advantage of recursive ordering. A narrow first separator did not guarantee low total fill.

#### 513. What can a recursive scattering cache reuse?

At angular frequency 7.3 give each mixer $M$ the outgoing delay matrix $D$, scattering map $T=e^{-i\omega D}M$ and energy form $G=T^*DT$. Stack two children diagonally and align matched internal outputs with their inputs. In external then internal order, the lift $P$ maps external drives to both children's inputs.

$$
P=\binom{I}{(I-T_{ii})^{-1}T_{ie}},\qquad
S=[T_{ee}\ T_{ei}]P,\qquad G_{\rm parent}=P^*GP.
$$

Join equal halves recursively across 64 copies of Trial 504's four mixers. In zero-based flight order take inputs numbered 0–3 from the previous cell and 4–7 from the next, keeping other connections local. This leaves eight inputs and eight outputs. For the rewired control permute the internal source labels in the first eight positions across cells with seed 513. Scale mixer 128 (zero-based) by $\rho=0.8$ in amplitude and $\rho^2$ in energy.

```mermaid
flowchart BT
    A[Changed mixer] --> C[Recompute parent]
    B[Cached sibling] --> C
    C -->|Scattering and energy| R[Repeat to root]
    R --> E[Port responses and energy]
    R -->|Apply stored lifts down tree| F[All flight amplitudes]
```

Times in ms are medians of five batches. Queries cover 128 real Gaussian drives from seed 513. The flat cache stores all flight responses to eight basis drives from sparse LU.

| Wiring | Peak eliminated | Tree build / update | LU setup / setup with flat cache | Ports / energy | All fields, tree / LU / flat |
|---|---:|---:|---:|---:|---:|
| Chain | 8 | 19.18 / 0.711 | 1.89 / 2.64 | 0.0034 / 0.0070 | 3.96 / 3.91 / 0.692 |
| Rewired | 254 | 44.22 / 15.00 | 5.71 / 6.47 | 0.0033 / 0.0072 | 6.30 / 9.75 / 0.695 |

For basis responses $Y$ from sparse LU and inputs $B$ at the changed mixer, check $G_{\rm root}=Y^*DY$ and $I-S^*S=(1-\rho^2)B^*B$ with global delays and $\rho=1$ before the edit. Maximum absolute field, port and loss discrepancies were below 4.36e-14, 1.83e-14 and 7.31e-14 respectively. Relative Frobenius energy error stayed below 2.66e-14. The flat cache won repeated full-field queries. The tree saved update work only on the narrow chain.

A unit-delay two-port rotation by $\theta$ at zero frequency with its second port fed back gives $S=-1$ and $G=\csc^2(\theta/2)$ for small nonzero angles. At $10^{-5}$ radians the energy reached $4\times10^{10}$ while the computed port amplitude was $-0.99999983$. Rejecting internal solves with smallest singular value below $10^{-12}$ caught $10^{-6}$ radians and zero. At zero the closed flight can sustain an arbitrary amplitude invisible to the external port. The guard detects singularity risk without recovering hidden modes.

#### 514. Can spectral partitioning recover locality after relabeling?

Weight each pair of distinct mixers by the number of connecting flights in both directions. Recursively sort by the second eigenvector of each induced graph's unnormalized Laplacian and bisect at the median until at most two mixers remain. Compare this ordering with the supplied order, shuffling mixer labels with seed 514 independently of Trial 513's rewiring. Map the same physical edit through the inverse permutation and recompute the ancestor path. Restore original input, output and field order for comparison. Times are medians of seven runs.

| Wiring | Peak eliminated, supplied / spectral | Spectral ordering / tree build (ms) | Update, supplied / spectral (ms) | Rebuild LU, flat fields and energy (ms) |
|---|---:|---:|---:|---:|
| Relabeled chain | 444 / 8 | 6.51 / 21.14 | 58.45 / 0.773 | 2.19 |
| Rewired | 254 / 244 | 6.81 / 41.77 | 14.08 / 14.47 | 6.95 |
| Rewired and relabeled | 462 / 244 | 6.71 / 42.19 | 67.51 / 13.56 | 6.35 |

Spectral ordering recovered a cheap update on the relabeled chain after setup. Random wiring kept the interfaces wide enough that rebuilding the flat cache won. Before and after the edit, maximum absolute field and port errors against fresh sparse solves stayed below 2.71e-14 and 9.54e-15, with relative Frobenius energy error below 1.81e-14. The largest port change was 0.370 on the chain and 0.173 after rewiring. These fixed-frequency tests leave frequency changes and moving geometry untested.

#### 515. Can a scattering tree recover modal residues?

Open flights 0 and 1 in Trial 504 and build Trial 513's tree at each independently counted frequency. Match the root outputs to input order. For a basis $Y$ of $\ker(I-S)$ lift the drives down the tree and undo the outgoing delay phases to get $X$. Then

$$
B=Y^*G_{\rm root}Y=X^*DX,\qquad R=XB^{-1}X^*.
$$

Use full directed SVD if an internal solve has smallest singular value below $10^{-7}$, the nullity at $10^{-10}$ disagrees with the count, or the relative Gram discrepancy or $\|(I-U)X\|_F/\|X\|_F$ exceeds $10^{-9}$. On Trial 504 at 3.13633 (rounded), the open field matched a direct solve within 8.01e-16 per entry and the port unitarity defect stayed below 2.00e-15.

For an unpaired control use seed 515 to draw six Gaussian QR mixers of order three, permute their input labels and draw independent uniform delays on $[0.5,1]$. Times in ms cover a single phase search and median recovery over five runs, including rebuilding each tree.

| Network and cutoff | Modes / frequencies | Full fallbacks | Search | Full / tree recovery |
|---|---:|---:|---:|---:|
| Trial 504, 400 | 645 / 645 | 0 | 1475 | 25.9 / 264 |
| Unpaired, 400 | 921 / 921 | 0 | 3213 | 52.6 / 730 |
| Two copies of Trial 504, 15 | 48 / 24 | 24 | 210 | 1.95 / 16.2 |

On the first two networks the largest absolute residue discrepancy was below 4.10e-13, relative Gram discrepancy below 6.64e-16 and normalized residual below 1.10e-12. Trial 504's packet check at 3 and cutoff 400 gave relative smooth and box errors below 4.31e-8 and 0.0796. Both open ports were in the first copy in the last test. The second copy had zero response to the first drive but a peak first diagonal residue of 0.258. An independent count exposes modes the ports cannot see.

#### 516. Which solver should handle local edits?

At Trial 513's fixed frequency try a dense flat cache through 96 flights. Above that use sparse LU with a flat cache unless there are at least 1200 flights, at least 192 edits and no full-field queries. In that case order mixers by reverse Cuthill–McKee and use the tree if at most 24 flights cross any prefix cut. These thresholds are empirical. On a failed dense or tree solve retry sparse LU, rejecting pivots below $10^{-12}$.

For $m=5,12,48,120$ cells shuffle mixers with seed $10516+m$, optionally permuting all internal input labels first. Use seed $10616+m$ for 32 complex Gaussian drives and five distinct mixer edits with amplitude factors uniform on $[0.7,0.95]$ and squared energy factors. Estimate time from setup, median edit and query costs, charging ordering to the tree and selection to the policy. Test 64 port and energy batches without edits or one batch per state across 256 edits with and without a field batch per state.

The policy picked the lowest estimated method in 23 of 24 cases. The exception cost 14.2% extra in the model. For the two unrewired chains below, also time the complete 256-edit sequence without fields, using seeds $20516+m$ for order and $30516+m$ for edits with replacement followed by drives. Entries are milliseconds, with actual times median over five runs.

| Cells | Policy | Estimated LU / tree | Actual LU / tree | Actual policy |
|---|---|---:|---:|---:|
| 48 | LU | 270.6 / 236.9 | 165.2 / 205.4 | 174.0 |
| 120 | Tree | 563.1 / 309.3 | 351.8 / 266.8 | 266.1 |

The estimated winner reversed at 48 cells. Against LU the complete sequences differed by at most 1.04e-13 in absolute port amplitude and 4.50e-14 in relative energy. This selector assumes reuse at one frequency. It supplies neither a modal count nor a precision check on a successful solve.

#### 517. Can elimination retain hidden modes?

Bisect the ordered flights of $A=I-U$ to leaves of at most four. At each nonroot node keep coordinates coupled to the outside in either direction. For the remaining internal block take $A_{ii}=L\Sigma V^*$, separating strong singular values above $10^{-4}$ from weak ones. With external coordinates $y$ and weak coordinates $z$ lift by

$$
x_i=-V_s\Sigma_s^{-1}L_s^*A_{ie}y+V_wz.
$$

Substitute into the external equations and carry $L_w^*A_{ie}y+\Sigma_wz=0$ to the parent. This preserves the weak equations even at zero singular value. Lift the root nullspace at tolerance $10^{-10}$ and use Trial 507's weighted QR.

| Network and cutoff | Modes / frequencies | Largest root order | Full / tree recovery (ms) |
|---|---:|---:|---:|
| Two copies, 15 | 48 / 24 | 2 | 1.84 / 39.0 |
| Second delays scaled by 1.000001, 15 | 48 / 47 | 2 | 3.98 / 78.6 |
| Permuted columns, 12 | 49 / 49 | 32 | 9.48 / 141.6 |

The last control used seed 517, twelve order-three Gaussian QR blocks, a column permutation and independent uniform delays on $[0.5,1]$. Five-run medians exclude forming $A$. Maximum absolute entry errors were below 1.12e-15 against direct recovery and 6.32e-11 against Trial 504's contour with radius limited by the nearest distinct neighbor. Wide cuts left 32 of 36 coordinates at the root.

For unit delays take $Qx=(cx_1-sx_2,-x_5,sx_1+cx_2,x_3,x_4)$ with $c=\cos\theta$, $s=\sin\theta$ and leaf limit three. At zero frequency and angles $10^{-4}$ and $10^{-5}$, eliminating $1-c$ with a $10^{-12}$ guard lost the only mode. The zero residue passes a residual test. Checking multiplicity forced direct recovery in both cases. Retaining the weak direction at $10^{-4}$ recovered both without fallback.

#### 518. Can Cayley inertia count arbitrary unitary networks?

For fixed unitary $Q$ of order $n$ and positive directed delays choose a phase $\alpha\in(-\pi,\pi)$ and form

$$
C=i[2(I+e^{i\alpha}Q)^{-1}-I],\quad
x_j=\omega d_j+\alpha,\quad H(\omega)=\operatorname{diag}(\tan(x_j/2))-C.
$$

The two Cayley transforms have a singular difference exactly when $Q-e^{i\omega D}$ is singular, by factoring the difference of inverses. Between tangent poles $H$ increases strictly. Each tangent wrap removes one positive direction per wrapping coordinate. Away from poles and roots the positive frequency count is

$$
N(\omega)=n_+(H(\omega))-n_{\ge0}(H(0))
+\sum_j\left\lfloor\frac{x_j+\pi}{2\pi}\right\rfloor .
$$

Count the nullity at zero separately at tolerance $10^{-11}$. Try $\alpha=\pi(2\operatorname{frac}(0.75+0.618033988749895k)-1)$ for integers $0\le k<8n+8$. Skip shifts with smallest singular value of $I+e^{i\alpha}Q$ below $0.1/n$. Switch shifts and use the matching baseline when any $|\cos(x_j/2)|\le0.001$. A finite shift pool can run out.

Compare full Hermitian inertia with recursive elimination of the leading half down to order eight. Add the leading positive count to that of the symmetrized Schur complement, using full inertia locally if any pivot block eigenvalue has magnitude at most $10^{-4}$. A forced tangent pole on a 16-cycle switched shifts and returned count ten. Swapping two eight-coordinate blocks forced the pivot fallback and gave eight positive directions.

| Network and cutoff | Modes / frequencies | Recursive / full inertia / eigenphase search (ms) |
|---|---:|---:|
| Trial 504, 400 | 645 / 645 | 297.8 / 241.2 / 1137.1 |
| Two copies, 15 | 48 / 24 | 81.9 / 46.9 / 177.2 |
| Scaled copy as in Trial 517, 15 | 48 / 47 | 82.5 / 46.5 / 178.1 |
| Dense complex unitary, 12 | 53 / 53 | 133.7 / 139.9 / 635.5 |
| $-I_{16}$ with unit delays, 10 | 32 / 2 | 5.95 / 4.43 / 6.20 |

Use seed 510 for successive uniform delay vectors of lengths 14 and 36 on $[0.5,1]$, then twelve real order-three QR mixers, a real order-36 mixer and a complex order-36 mixer with interleaved Gaussian parts. Test the first delays on Trial 504 and the second on three 12-cycles, the twelve mixers shifted by three columns and both dense mixers. Across all nine cases the recursive count matched eigenphases at 257 equally spaced points from 0.000013 to each cutoff. After 53 batched bisections the recursive roots agreed within 1.14e-13 and grouped multiplicities matched directed nullities at $10^{-11}$. Times are three-run medians. The Cayley matrix can be dense even for sparse wiring.

#### 519. Does successful fallback guarantee accurate ports?

At zero frequency and unit delays solve for four fields with one unit drive,

$$
(y_1,y_2)=(cy_3-sy_2,sy_3+cy_2),\qquad
(y_3,y_4)=(0.4-0.9y_1,0.9+0.4y_1).
$$

At $\theta=1.3\times10^{-6}$ Trial 516's tree switched to LU. Against an 80-digit solve with the stored binary64 coefficients the absolute port error was below 4.05e-15 and relative energy error below 4.67e-15. Regenerating only the sine and cosine at 80 digits changed $y_4$ from $-0.7003505944$ to $-0.7000000000$ and energy from $3.78855905\times10^{13}$ to $3.78698225\times10^{13}$. A cosine error of 9.26e-18 matters because the loop divides by $1-c$.

For a diagnostic write $A=I-T$, $AY=B$ for the basis drives and compute a dense approximate inverse $Z$ by sparse LU. With entrywise absolute values, $F=I+|T|$, maximum row or column nonzero count $k$ of $T$ and $\gamma=(8+16(k+2))2^{-53}$, estimate

$$
r=|B-AY|+\gamma(|B|+F|Y|),\quad
h=(|I-ZA|+\gamma|Z|F)\mathbf1,\quad M=|Z|r.
$$

Reject $\max h\ge1$. Otherwise use $E_{ij}=M_{ij}+h_i\max_l M_{lj}/(1-\max h)$ as a field error estimate. Check port rows including cache mismatch, $E/\max(1,|Y|)$ entrywise and relative Frobenius energy error. For energy include the mismatch with $Y^*DY$, both cross terms between $|Y|$ and $E$, the quadratic error and $(16n+8)2^{-53}|Y|^TD|Y|$ for $n$ flights.

A $10^{-9}$ budget accepted 0.2 radians and all eight initial Trial 516 networks with LU and tree. It rejected $10^{-5}$ and $1.3\times10^{-6}$ radians including the refreshed fallback, a singular zero angle and a field corrupted by $10^{-5}$. The 120-cell chain audit took 220–224 ms over three runs. Dense inverse storage and empirical rounding margins make this a diagnostic. Recovering lost input precision requires the original parameters.

#### 520. What does guarded modal recovery cost end to end?

Use Trial 518's full inertia search, grouping adjacent roots within $10^{-10}$ and taking each group mean. For a connected unit-delay test let $a=(x_1-x_2)/2$, $b=x_3/\sqrt2$ and $Qx=(a+b,-a+b,-x_7,(x_1+x_2)/\sqrt2,x_4,x_5,x_6)$. The antisymmetric first pair supports a zero mode invisible to the remaining coordinates.

```mermaid
flowchart TD
    A[Count crossings and group frequencies] --> B[Retain weak directions as in Trial 517]
    B --> C{Lift condition below 10000?}
    C -->|Yes| D{Correct rank and small residual?}
    C -->|No| E[Full weighted SVD]
    D -->|No| E
    D -->|Yes| F[Store full residue]
    E --> G{Correct rank and small residual?}
    G -->|Yes| F
    G -->|No| H[Reject recovery]
```

Require $\|(I-U)R\|_F<10^{-10}$ and nullity at $10^{-10}$ equal to the counted multiplicity. Also fall back on a failed tree factorization. Injecting a missing mode and a wrong residue with correct rank triggered separate fallbacks. For Trial 517's two weak rotations the lift condition triggered fallback with the lower $10^{-12}$ retention threshold. Keeping directions through $10^{-4}$ avoided both retries. All four residues matched contours within 9.24e-16 per entry.

| Network and cutoff | Modes / frequencies | Search / guarded recovery | Guarded total / direct total | Trial 504 |
|---|---:|---:|---:|---:|
| Trial 504, 400 | 645 / 645 | 247 / 529 | 771 / 272 | 1549 |
| Two copies, 15 | 48 / 24 | 47.2 / 43.8 | 91.0 / 48.8 | 216 |
| Connected, 400 | 446 / 446 | 50.6 / 152.7 | 203 / 60.4 | 519 |

Times in ms are separate three-run medians through full residue storage. The final column is a single Trial 504 run with serial phase search and first-column recovery. All listed tree recoveries passed without retry. Against Trial 504 frequencies and directed SVD there, maximum frequency and residue entry differences stayed below 1.14e-13 and 1.88e-14. The two pulses at 256 midpoints over $[2,3]$ differed by less than 9.45e-15 across all flights. Packet errors at 3 remained below 4.31e-8 and 0.0796 at cutoff 400 but reached 0.4905 and 0.4129 on the copies at cutoff 15. Agreement between solvers leaves truncation error intact.

Full inertia followed by direct weighted SVD was fastest here. Trial 516's fixed-frequency edit thresholds do not select a modal recovery method. Arbitrary wiring permits independent positive delays and fixed unitary mixers in the count. Loss, dispersive junctions and moving geometry fall outside that argument. The real pulse reconstruction also uses conjugate symmetry. Closely spaced roots within the grouping tolerance still need independent resolution.

#### 521. Where does a passive dispersive leaf store energy?

On both Trial 513 wirings keep the mixers orthogonal. For mixed input $u$, state $x$, launch $y$ and arrival $z$, use $\dot x=2u-(2+\gamma)x$, $y=u-2x$ and $z_j=e^{-sd_j}y_j$ in the Laplace domain. Set $\gamma=0.2$ and change only the first mixer's damping to 0.9. For the eight basis drives form state, loss and flight Gramians

$$
H=X^*X,\quad L=2X^*\operatorname{diag}(\gamma)X,\quad
G=Y^*\operatorname{diag}\left(\int_0^{d_j}e^{-rt}\,dt\right)Y,\qquad r=2\Re s.
$$

Apply Trial 513's lift to each form. Internal powers cancel, leaving $I-S^*S=L+r(G+H)$ at the ports. At $s=0,7.3i,0.08+7.3i,0.1+0.8i$ the largest entry defect before or after editing was 2.23e-15 or less. Omitting $H$ went undetected on the imaginary axis but gave 0.2624 on the rewired case at the last point. Against sparse LU solving jointly for arrivals and states, ports and fields agreed within 1.97e-15 and all three forms within 2.40e-14 per entry. Negative damping and a singular undamped unit loop with mixer $-1$ at zero were rejected.

| Wiring | Tree build | Tree edit | Fresh LU after edit including fields and forms |
|---|---:|---:|---:|
| Chain | 35.97–40.74 | 1.04–2.10 | 3.68–4.16 |
| Rewired | 68.79–72.92 | 20.20–23.44 | 7.24–9.00 |

Ranges span four five-run medians in ms. Tree times exclude downward field recovery. Even with this advantage the edit saved time only on the chain.

#### 522. Can contours count damped poles?

For a separate low-pass test use $A=\operatorname{diag}(g_j e^{-sd_j})$, $B=I+s\operatorname{diag}(\tau)$ and analytic $F=B-AQ$. Count zeros of $\det F$ to avoid counting filter singularities in a rational determinant. For right and left null bases $X,Y^*$ at a semisimple zero, the residue of $(I-QB^{-1}A)^{-1}=I+QF^{-1}A$ is

$$
QX(Y^*F'X)^{-1}Y^*A,\qquad F'=\operatorname{diag}(\tau)+DA Q.
$$

Search $[-1.5,0.3]+i[-0.2,15]$ in strips ending at 2.37, 5.47, 8.83, 11.88 and 15. Sample winding at spacing at most 0.012, requiring phase steps below $0.85\pi$ in magnitude. Recount the whole box at 0.003. For each strip center $c$ integrate $(s-c)^k F^{-1}ds/(2\pi i)$ for $k=0,1$ using panels of length at most 0.55, bisecting until 8 and 16 Gauss points agree within $10^{-10}$ per entry.

```mermaid
flowchart LR
    A[Strip winding] --> B{Matches zeroth moment rank?}
    B -->|Yes| C[Project first moment and polish roots]
    C --> D{Local count and nullity match group?}
    D -->|Yes| E[Check derivative pairing and recover residue]
    B -->|No| F[Reject]
    D -->|No| F
```

For moments $U\Sigma V^*,M_1$ retain singular values above $10^{-8}$ and seed with $c$ plus the eigenvalues of $U^*M_1 V\Sigma^{-1}$. Take three Newton steps using the weakest singular pair. Group within $10^{-10}$ and check winding on squares of half-width $10^{-8}$ at spacing $10^{-9}$. Require nullity at $10^{-11}$ equal to multiplicity and minimum pairing singular value above $10^{-9}$.

| Case | Count / distinct | Search / residues, ms | Peak contour difference |
|---|---:|---:|---:|
| Trial 504 | 25 / 25 | 61.3 / 1.86 | 2.45e-15 |
| Two copies | 50 / 25 | 243 / 2.79 | 2.51e-15 |
| Second delays scaled by 1.000001 | 50 / 50 | 293 / 5.63 | 4.94e-11 |
| Dense 14 | 27 / 27 | 66.7 / 1.69 | 1.96e-15 |
| Dense 36 | 70 / 70 | 617 / 15.4 | 5.99e-14 |

Use $(g,\tau)=(0.8,0.01)$ for Trial 504 and copies. For the dense cases draw successive Gaussian QR mixers then uniform delays, gains and time constants on $[0.5,1],[0.6,0.95],[0.01,0.08]$ with seed 522. Times are three-run medians. Compare full matrices on Trial 504's circles with 48 points. The scaled copies had minimum gap 2.94e-7. Sampled winding can miss turns. A single strip containing 38 roots of order-14 matrices exceeded moment rank capacity. A triangular mixer with diagonal 0.7 and upper entry 0.1 gave count two but failed recovery in $[-1,0.3]+i[-0.2,0.4]$ with the equal delays below.

For Trial 504 with unit delays, $(g,\tau)=(0.8,0.5)$ and left edge $-3.6$, raising the top from 15 to 60 in additional strips of height three increased the count from 38 to 135. Matched roots agreed with $W_k(1.6e^2\lambda(Q))-2$ within 7.12e-15 for branches $-10$ through 10. Omitting the filter derivative changed residues by up to 0.0955. Sum conjugate pairs at 256 midpoints per unit interval against the causal impulse terms $(1.6Q)^k(t-k)^{k-1}e^{-2(t-k)}/(k-1)!$ for integers $1\le k<t$. Relative norm errors on intervals starting at 1, 2 and 5 fell from 0.186, 0.0201 and 2.26e-5 to 0.0979, 0.00280 and 5.59e-8. Accurate poles still leave substantial error near first arrival.

#### 523. Can paired ports preserve weak rotations?

For Trial 519's loop keep $S=I+\Delta$ in paired input and output order. Form rotation diagonals as $-2\sin^2(\theta/2)$ in $\Delta$ and off-diagonals as $\mp\sin\theta$. Follow each paired path, summing phases with compensated precision. Change coordinates by the accumulated phases, conjugate each rotation by its input phase factors and leave only the total phase on one edge per cycle. Apply remaining phase increments with $\operatorname{expm1}(-i\phi)$ and restore physical phases on recovered fields.

Close output $p$ onto input $q$ using denominator $\mathbf1_{p\ne q}-\Delta_{pq}$. Join the surviving paths and update $\Delta$ by left path summation and right input lift. Propagate a magnitude estimate from $|\Delta|$ using absolute factors on both sides. For propagated estimate $M$, reject if the denominator magnitude is at most $10^{-6}(\mathbf1_{p\ne q}+M_{pq})$.

For a six-cell ring feed the first rotation from the previous cell's second rotation and a permuted first rotation's second output. Feed its first output and an external drive into the second rotation. Draw successive angles uniformly on $[0.8a,1.2a]$ and $[0.4,1.3]$, with output phases $(0,a^2/5)$ and $(0.13,0.2)$. Use the previous cell for both feeds at seed 523 and draw the permutation first for seeds 524–526. Compare to 80-digit assembly from the binary input angles. Measure peak absolute port error, peak field error divided entrywise by $\max(1,|y|)$ and relative Frobenius error of $Y^*Y$.

| Case | Ports | Fields | Gramian | Solve, ms |
|---|---:|---:|---:|---:|
| Trial 519, $0.2,10^{-5},1.3\times10^{-6},10^{-9},10^{-12}$ | 5.33e-15 | 5.33e-15 | 6.40e-15 | 0.182–0.234 |
| Rings at $1.3\times10^{-6},10^{-10}$ | 5.80e-16 | 2.95e-15 | 6.85e-16 | 1.38–1.54 |
| Four connected permutations | 3.38e-16 | 4.97e-16 | 4.44e-16 | 1.45–1.62 |

Times are medians of seven batches of five including the phase transformation. For the permutations use seeds 523, 527–529, $a=0.3$, first rotation phases $(0,0.1)$ and shuffle internal inputs with seed offset 100. The dense binary64 solve reached 3.77 port error on the weak rings. Three singular zero-angle controls were rejected.

Opposite phases $0.25,-0.25$ on successive second outputs of the first rotations, otherwise zero on that cycle, exposed cancellation at seed 523. Without the phase transformation a looser $10^{-12}$ guard accepted 7.29e-7 port error at $a=1.3\times10^{-6}$. The final guard rejected that solve and the transformed solve achieved 2.79e-16. For cascaded rotations $0.4,-0.4+a$ with second output fed back, even the transformed method with loose guard reached 9.75e-5 error at $10^{-6}$. The final guard rejected $a=0,10^{-6},10^{-5},10^{-4}$ and accepted $10^{-3}$ with 1.53e-10 error or less. This empirical guard depends on the original rotation parameters and pairing.

#### 524. Does passive time stepping preserve fronts?

Use Trial 521's state equation from rest with $\gamma=0.2$, $Q_{ij}=2/3-\delta_{ij}$ and delays $\sqrt{(2,3,5)}/3$. Read the last arrival and replace it before mixing with either $(4z(1-z))^3$ or a unit box for $z=4t\in[0,1]$, zero otherwise. On steps $h=1/(4n)\le\min d_j$ use eight-stage Gauss–Legendre collocation. Split delayed degree-seven polynomials at fractional cell boundaries and project by eight-point Gauss integration on each piece.

The quadratic state balance and orthogonal projection give

$$
E_{\rm in}=\|x(T)\|^2+E_{\rm flight}+2\gamma\int_0^T\|x\|^2dt+
E_{\rm out}+\sum_{\rm steps}\|(I-\Pi)y_{\rm delayed}\|_{L^2}^2,
$$

where the state integral uses stage quadrature and flight energy includes partial cells. Through $T=4$ the relative defect stayed below 2.56e-15 for powers of two through 32. Compare with 26 delayed path terms using cascaded filters integrated by DOP853 split at pulse end. Raising comparison quadrature from 14 to 21 points per piece split at steps and fronts changed relative errors by less than 8e-16.

| $n$ | Relative $L^2$ error, smooth / box | Projection loss, smooth / box | March, ms |
|---|---:|---:|---:|
| 1 | 0.00863 / 0.188 | 1.13e-5 / 0.00764 | 0.410 |
| 8 | 8.18e-6 / 0.0719 | 1.15e-11 / 0.00116 | 2.98 |
| 32 | 7.00e-8 / 0.0376 | 6.40e-16 / 0.000309 | 12.07 |

Five warmed runs gave median setup times of 0.24–0.30 ms. At $n=8$ zero damping left 0.00116 box projection loss. At 32 the box output was about $-0.1671$ on both sides of $d_3$ at offsets $\pm10^{-12}$ instead of jumping from zero to $-1/3$. Projection spreads a front within its cell. With seed 524, six Gaussian QR blocks of order three, randomly permuted inputs and uniform delays on $[0.5,1]$, the same march at $n=8$ through 64 took 82.2 ms and balanced within 6.44e-15 relatively. This checks energy only.

#### 525. Do residues predict passive modal decay?

Close Trial 521's leaves on Trial 504 with $\gamma=0.2$. Keep arrivals and states together so with $E=e^{-sD}$ the analytic system is

$$
F=\begin{pmatrix}I-EQ&2E\\-2Q&(s+2+\gamma)I\end{pmatrix},\qquad
F'=\begin{pmatrix}DEQ&-2DE\\0&I\end{pmatrix}.
$$

At the isolated filter pole $-2.2$ the minimum singular value of $F$ was 1.685. Use Trial 522's strips and search checks. For the Schur solve keep the first two arrivals and eliminate only trailing singular directions above $10^{-4}$. Lift left and right null bases and compute $R=X(Y^*F'X)^{-1}Y^*$ for $F^{-1}$. Check nullity at $10^{-10}$ and both $FR,RF$ in Frobenius norm. Independently orthonormalize the right basis and reconstruct launch, state and loss forms from Trial 521. A freely decaying mode requires $r(G+H)+L=0$.

| Box and wiring | Count / distinct | Search / full / Schur, ms | Peak Schur difference from full / contour |
|---|---:|---:|---:|
| $[-2.5,0.3]+i[-0.2,15]$, single | 32 / 32 | 291 / 6.58 / 9.00 | 7.84e-14 / 3.26e-15 |
| $[-0.5,0.3]+i[-0.2,5.47]$, twins | 32 / 16 | 460 / 10.25 / 12.48 | 2.26e-14 / 2.23e-14 |
| Same, second delays scaled by 1.000001 | 32 / 32 | 542 / 19.27 / 22.42 | 1.24e-9 / 3.26e-10 |

Three-run medians favored full recovery despite Schur orders of two or three. The scaled pair reached a minimum gap of 4.87e-8. Scaling instead by 1.00000001 triggered cluster rejection below imaginary part 2.37. Both residuals stayed below 5.06e-14 on accepted cases, yet dropping the state derivative still passed the residual tests while changing residue entries by up to 0.268. Decay imbalance relative to loss stayed below 5.82e-14 with storage and reached 0.585 without it. The decay check tests modal fields, while contours check residue normalization. Arbitrary connectivity here allows fixed wiring of these linear elements. These finite searches establish neither spectral completeness nor accuracy for moving boundaries or general dispersive media.

#### 526. Can simple poles follow changing loss?

Use Trial 525 with diagonal damping $\Gamma$. In $[-0.5,0.3]+i[-0.2,15]$ eliminate the leaf states and write $A=sI+\Gamma-2I$, $B=EQ$. With left and right minimum singular vectors $u,v$ of $P$, predict the pole shift by

$$
P=A+4I-AB,\quad P'=I+(AD-I)B,\qquad
\delta s=-\frac{u^*\delta\Gamma(I-B)v}{u^*P'v}.
$$

At the target repeat five corrections with $P$ replacing $\delta\Gamma(I-B)$ and recompute the singular vectors each time. Change all losses from zero to 0.2, then raise the first four to 0.9 on Trial 504 or the first three on Trial 524's permuted construction with seed 526. Compare with fresh reduced searches using Trial 522's strips. Both methods check full system singular values (smallest below $10^{-10}$, next above $10^{-9}$), separation above $3\times10^{-8}$, local unit windings and total winding at spacing 0.003.

| Wiring | Simple poles | Uniform change, track / fresh ms | Local change, track / fresh ms |
|---|---:|---:|---:|
| Trial 504 | 32 | 78.6 / 134.6 | 77.8 / 132.7 |
| Permuted | 40 | 149.5 / 234.1 | 143.1 / 236.2 |

Three-run medians exclude initial seeding. Tracking alone took 6.5–16.5 ms. The largest prediction error was 0.0297 or less and matched roots agreed within 1.78e-15 after correction. Duplicate and missing root controls failed the checks. In the permuted box cropped to real part above $-0.2$ and imaginary part below 0.68, the local change moved one pole out and brought in $-0.159719+0.673063i$. Independent searches counted four at both endpoints. A wider search exposed the exchange. Sampled windings and simple-root tracking give no guarantee at crossings or unresolved clusters.

#### 527. Which angle should be stored?

Rotate $(1,z)$ by $a=0.4$ and then by $-a+d$ to obtain $(p,z)$. For small nonzero $d$, solve $z=\cot(d/2)$ and evaluate $p=\cos d-z\sin d=-1$. Reject zero. Compare both rotations' four outputs and their squared norm with a 120-digit linear solve for the intended decimal parameters and separately for the stored binary parameters. Scale each field error by $\max(1,|y_{\rm ref}|)$ and use relative squared norm error.

For $d=\pm10^{-k}$, $k=3,\ldots,18$, storing $d$ separately kept both errors below 3.38e-16 in FP64 and 2.09e-7 in FP32 against both references. Median times at $10^{-6}$ were 2.24 and 2.45 µs over seven batches of 500. Direct division by $1-\cos d$ failed at $10^{-8}$ in FP64 and $10^{-6}$ in FP32.

Storing the rounded second angle instead gave the following errors even though adding the two stored angles was exact. The port remained $-1$ in both rows.

| Precision and intended $d$ | Recovered offset | Field error, stored / intended | Squared norm error, intended | First positive offset rounded away in sweep |
|---|---:|---:|---:|---:|
| FP64, 1e-16 | 1.11022e-16 | 1.53e-17 / 0.0993 | 0.189 | 1e-17 |
| FP32, 1e-6 | 1.01328e-6 | 5.26e-8 / 0.0131 | 0.0260 | 1e-8 |

#### 528. What if the two paths differ?

Insert $\operatorname{diag}(e^{-\ell-iq},1)e^{-0.25i}$ between Trial 527's rotations and apply $e^{0.25i}\operatorname{diag}(1,e^{-it})$ after them. Set $s=\sin a,c=\cos a,u=\cos d,v=\sin d,w=s^2u-scv$ and retain $t=h-\lambda s^2q$ as separate terms. For rotation matrix $R$, use

$$
M=R(d)+\operatorname{expm1}(-\ell-iq)R(d-a)
\begin{pmatrix}c&-s\\0&0\end{pmatrix},\quad
z=e^{-it}M_{21}/D,\quad p=M_{11}+M_{12}z.
$$

Expand $D=1-e^{-it}M_{22}$ before combining the linear phases. With $r(x)=e^{-ix}-1+ix$ use

$$
D=2\sin^2(d/2)+i[uh+(1-\lambda)us^2q-scvq]
-w[r(t+q)+e^{-i(t+q)}\operatorname{expm1}(-\ell)]-(u-w)r(t).
$$

Use $-2\sin^2(x/2)$ for the real part of $r$ and the series for $x-\sin x$ through degree seven. Test $d=10^{-k}$ for $k=3,6,9,12,16,20$, $h=0.2d^2$ and $(q/d,\ell/d^2,\lambda)$ equal to $(0.8,0,0),(0,0.3,0),(0.8,0,1),(0.8,0.3,1)$. Against an 80-digit six-field solve, absolute port, scaled field and relative squared norm errors stayed below 1e-13. So did $|1-|p|^2-(1-e^{-2\ell})|x_1|^2|$ for first rotation output $x$. The all-zero closure was rejected.

For the last triple at $d=10^{-9}$, compensated, ordinary exponential increments and direct matrix multiplication gave port errors 3.51e-16, 4.76e-8 and 1.82 in 14.1, 14.7 and 15.6 µs respectively using Trial 527's timing method. At $10^{-20}$ direct multiplication still balanced within 6e-41 despite port error 1.82. Even an accurate solve with $t$ rounded in advance changed the lossless compensated case's port by 1.97 there. The series assumes small phases and the paired paths must retain differential propagation.

#### 529. Which rotation chains can be fused?

Match wire labels in arbitrary node order with one driver and one consumer per internal wire. Follow chains and cycles only where both outputs feed the same next rotation and both intervening phases vanish. Reverse the angle sign and carry the swapped order through when the pair reverses. Accurately sum the signed angle terms, keep the final outgoing phases and apply Trial 523 to the reduced graph. Recover each intermediate pair from its chain input by rotating through the rounded prefix and then its summation residual. Include all original outputs in $Y$ and $Y^*Y$.

Split each rotation of angle $d$ into $0.4$ followed by the separate terms $(-0.4,d)$, reverse alternate pairs with sign correction and shuffle with seed 529. Use Trial 523's connected random cases with seeds 523, 527, 528 and 529 and its six-site ring with seed 523, weak scales $10^{-6},10^{-12},10^{-20}$ and detuning one fifth the scale squared. Each reduced from 24 rotations to 12. Across these graphs and Trial 527's two-node loops at the same scales, maximum absolute port, scaled field and relative Frobenius Gram errors against 120-digit solves were below 4.23e-16, 8.32e-16 and 7.97e-16 respectively. Seven batches of five gave median compilation times of 28.5–34.3 µs and total times of 1.54–2.38 ms on the larger graphs. Unfused closures with rounded angles rejected all three rings and loops.

For prefix $(\operatorname{fl}(\pi/2),10^{-16})$ followed by its negative plus $10^{-20}$, omitting the prefix residual gave 12247.47 instead of $-7752.53$ on the second intermediate wire while relative Gram error was only 1.21e-16. Retaining it reduced scaled field error to 1.18e-16 or less. A first-wire phase of $0.8\times10^{-9}$ at $d=10^{-9}$ blocked fusion and the remaining closure failed the guard. Ignoring that phase gave port error two. The method accepts arbitrary wiring for inspection, but only these phase-free rotation pairs admit this reduction. It cannot restore discarded angle terms or resolve every feedback loop.

#### 530. Can symbolic paths preserve phase cancellation?

In Trial 528 add a common phase $b$ to the two middle paths and set $q=x-2y$, $t=h-(1-r)s^2q-b$. After cancelling the fixed quarter-radian shifts, represent each layer as a sum of matrices times exponentials. Split $R(d)$ into its $e^{\pm id}$ terms, add exponents along each path, merge equal exponents and reduce coefficients using $c^2=1-s^2$. For each of eight remaining paths approximate $e^u\approx 1+u+\sum_{k=2}^7u^k/k!$ to degree seven, rejecting $|u|>0.01$. Collect constant and linear terms symbolically before evaluating the tails. For total map $M$ the resulting closure is

$$
D=1-M_{22}=\ell s^2+i(h+rs^2q)+\text{tail terms},\qquad
z=M_{21}/D,\quad p=M_{11}+M_{12}z.
$$

Repeat Trial 528's 24 cases with $b=y=0,r=1-\lambda$. At each scale $m=|d|$ also draw 24 cases with Python seed 530. Draw $a/1.5,x/m,y/m,b/m,h/m^2$ independently uniform on $[-1,1]$, choose $r$ uniformly from $(0,mU,V)$ with fresh draws from the same interval, choose either sign of $d$ and set $\ell=m^2|W|$ with another draw. Against 120-digit six-field solves, absolute port and scaled field errors stayed below 1.12e-15, relative squared norm error below 1.26e-15 and balance defect below 2.14e-15. Direct multiplication rejected ten random cases and reached 1.97 port error on the remaining random cases. For the last standard triple at $d=10^{-9}$ the general kernel, hand expansion and direct solve took 5.72, 2.62 and 8.81 µs including field recovery over seven batches of 500. The general kernel took 121 ms to compile initially and 55–61 ms on repeat.

With $(x,y)=(0.002,0.001)$, $b=r=0$, $a=0.4$, $h=0.2d^2$ and $\ell=0.3d^2$, the expanded expressions lost the exact cancellation $q=0$. At $d=10^{-20}$ port error reached 3.12. Supplying the shared zero directly reduced it to 3.68e-16. Small exponents alone cannot protect a much smaller difference.

#### 531. Which phases can a spanning forest remove?

For an internal edge $u\to v$ sum the stored binary products in $\phi_{uv}=\sum_j w_jt_j$ exactly as integers in units of $2^{-2148}$. Build an undirected spanning forest preferring repeated identical directed edges with equal phase. Set one potential per root to zero and enforce $H_v-H_u=\phi_{uv}$ on tree edges. Replace each phase by $\phi_{uv}+H_u-H_v$, using zero for an external sink. Restore each output at its sink with $e^{-iH_v}$ and each input column at its entry node with $e^{iH_v}$. Evaluate large phases as products of exponentials of successive binary64 parts. This preserves cycle differences and can expose phase-free pairs for Trial 529.

Add $1.3T_v-1.3T_u$ as separate terms to each original phase, with $T$ drawn uniformly from $[0.1,1]\times10^{30}$ by NumPy seed 531 and zero outside. Use Trial 529's four random graphs and three split rings with rotation fusion. Separately use dense solves for five three-channel orthogonal mixers per graph, seeds 531–534. Shuffle twelve internal and three external inputs, draw each mixer by QR of a standard normal matrix and use uniform phases on $[0,1)$. Against 150-digit solves the maximum absolute port, scaled field and relative Gram errors were below 6.14e-16, 9.03e-16 and 9.11e-16. Summing phases directly gave port errors 1.07–1.82 despite maximum entrywise unitarity defect below 8e-15. Median total times over seven batches of five were 2.36–2.86 ms for rotations and 0.289–0.472 ms for mixers.

The large signed shifts test changes of phase reference. For strictly positive phases, join the seed 531 and 532 mixer sets as disconnected components, add 1.1 to each original phase and use unit reference scale. This includes self-loops and parallel edges. Maximum field error under a complex Gaussian drive was 6.87e-16, with total time 593 µs versus 123 µs direct. The forest accepts arbitrary single-driver, single-consumer wiring. It left Trial 529's unequal paths unfused and the closure rejected both that case and the singular loop. Dropping the difference still cost two in port error.

#### 532. Can a precision selector check every field?

For $AY=B$ on the original graph, compute a separate audit solution with approximate inverse $Z$. Try binary64 then 40 and 80 decimal digits, rebuilding from the stored terms and refining once at each higher precision. For $n$ outputs use $g=(16n+32)\epsilon$ with $\epsilon=2^{-53}$ or the working multiprecision spacing. With matrix infinity norm for the inverse check and maximum entry magnitude for the residual, estimate

$$
h=\|I-ZA\|_\infty+4g\|Z\|_\infty,\qquad
e=\frac{\|Z\|_\infty}{1-h}
\left[\max|B-AY|+g(1+4\max|Y|)\right].
$$

Reject $h\ge1$. Allow $e+3\times10^{-16}|Y|$ per field for comparison and conversion. With $f=e\sqrt{\#Y}$ for the number of entries in $Y$, allow $(2\|Y\|_F+f)f+g_{64}\|Y\|_F^2$ for the Gram matrix. Add margins to differences and subtract them from reference magnitudes before scaling, retaining the unit floor for fields and requiring a positive Gram denominator. Require the audit's own maximum score below one quarter of budget. Try dense FP32, dense FP64 and Trial 529 in order, returning the first within budget on ports, fields and Gram matrix, otherwise the audit.

Use split permutations with seeds 532–547, three-site rings with seed 543 at Trial 529's scales, shuffle seed 532 and the difficult prefix from Trial 529. For $d=10^{-k}$ with $k=2,4,6,8,10,12,16,20$ also test Trial 527's loop, then add first-path phase $0.8d$, then additionally set the return phase to the stored binary64 value of $-0.8d\sin^2(0.4)+0.2d^2$.

| Budget | FP32 / FP64 / fused / audit selections | Peak port / field / Gram errors against 120 digits |
|---|---|---|
| 1e-6 | 16 / 9 / 10 / 9 | 3.65e-7 / 7.42e-7 / 5.49e-7 |
| 1e-9 | 0 / 22 / 11 / 11 | 7.14e-10 / 7.14e-10 / 7.14e-10 |

A port-only check at 1e-6 would have missed six FP32 and three FP64 failures. Corrupting only the prefix field to 12247.47 scored 2.58. The selector rejected $d=0$ and could not resolve $10^{-50}$. At 1e-6 the $10^{-20}$ ring took a median 164 ms over seven runs versus 0.781 ms for fusion alone. The rounding allowances are empirical. This is an offline diagnostic with a full solve of its own.

#### 533. Can the compiler discover a shared phase difference?

Before multiplying Trial 530's layers, group inputs whose exponent derivative columns are rational multiples across all layer terms. Exclude matrix parameters and inputs with nonlinear self-dependence. Normalize each group to relatively prime integer weights and evaluate the weighted sum exactly on the binary inputs before rounding once. Substitute this single variable throughout the layers. After multiplication extract the additive exponent terms common to all paths in the port row and restore their exponential after evaluating the kernel.

| Differential phase $q$ | Initial $(x,y,b)$ | Common phase |
|---|---|---|
| $x-2y$ | $(0.002,0.001,0)$ | $b$ |
| $3x-5y$ | $(5/4096,3/4096,0.0001)$ | $b$ |
| $2x+3y-7b$ | $(2,1,1)/4096$ | Zero |

At each of Trial 530's six scales $m$ use $(a,d,r)=(0.4,m,0)$, $h=0.2m^2$ and $\ell=0.3m^2$. Test the initial point and move $x$ by 1, 5 and 100 representable steps in either direction. Repeat the six perturbations with $(a,d,r)=(-0.73,-m,m)$. Across 234 cases against 120 digits, port and scaled field errors stayed below 8.56e-16, relative squared norm error below 1.10e-15 and balance defect below 1.56e-15. For the last perturbation per family, computing $(p,z)$ took 6.97–7.25 µs versus 5.39–5.65 µs before factoring over seven batches of 500. Median compilation over seven runs for the first family rose from 47.0 to 63.7 ms.

Without extracting the port phase, the second family's initial point at $m=10^{-20}$ gave port error 3.90e-5. Setting the common phase to $x$ in the first family broke column proportionality and gave port error 1.71. Reject nonfinite inputs, exponent or extracted phase magnitudes above 0.01 and $|D|<2^{-1022}$. These checks do not detect the shared-input failure.

#### 534. Which input should the phase difference replace?

After multiplying the layers, subtract the simplest contributing exponent by symbolic operation count from the port row alone. Restore its exponential using the original inputs. Leave the feedback row intact. Factor the imaginary exponent derivatives with respect to matrix parameters. From their factors retain homogeneous linear forms in at least two nonmatrix inputs. For each form $q$ try replacing each participating input $v$ in turn by solving

$$
v=\frac{q-q|_{v=0}}{\partial q/\partial v}.
$$

Verify the inverse substitution symbolically. Choose the lowest total exponent operation count including the unchanged option. Evaluate the chosen integer form as in Trial 533.

Repeat Trial 533's first two families with common phase $x$, first retaining $r$ and then setting $r=x$. The compiler replaced $x$ in the first sweep and $y$ in the second, preserving the separate multiplier $x$ in $xq$. Across 312 cases against 120 digits, maximum port and scaled field errors stayed below 1.38e-15, relative squared norm error below 1.17e-15 and balance defect below 2.61e-15. Trial 533 reached 1.71 port error. With the same timing method the new solves took 7.68–8.35 µs and the final family compiled in 83.7 ms.

For $q=x^2-2y$ starting at $(x,y,b)=(1/512,1/524288,0)$ with independent $r$, no eligible form was found. The 78 cases reached 0.0488 port error and 0.0937 balance defect. The operation count selects among algebraically equivalent expressions without estimating their accuracy. Trials 530, 533 and 534 cover this two-rotation feedback model. Trial 531's freedom to change the wiring does not extend these symbolic reductions to arbitrary scattering laws.

#### 535. Can polynomial division preserve a nonlinear phase?

Keep Trial 534's port phase extraction. For each multivariate factor $f$ of the imaginary exponent derivatives that uses only nonmatrix inputs, introduce $Q$ and divide every exponent $p$ by $f-Q$ in lexicographic order $(s,c,d,x,y,b,h,r,\ell,Q)$. Verify that substituting $Q=f$ in the remainder recovers $p$. Minimize the total operation count of the remainders, including the unchanged option. Evaluate the selected integer polynomial by aligning the exact binary monomials to a common power-of-two denominator and rounding their sum once.

Apply Trial 533's 78 cases per starting point with common phase $b$ and independent $r$, then set both to $x$. The last row uses only the second setting and adds products of two eligible factors from the same derivative, retaining multiplicities.

| Differential phase | Initial $(x,y,b)$ |
|---|---|
| $x^2-2y$ | $(1/512,1/524288,0)$ |
| $x^2-2y^2$ | $(\sqrt{2}/512,1/512,0)$ |
| $x^3-3yb$ | $(3/512,9/512^2,1/512)$ |
| $x^2+3yb-5b^2$ | $(3,4,3)/2048$ |
| $x^2-y^2$ | $(1,\pm1,0)/512$ |

On the first 624 cases Trial 534 reached 1.72 port error. Even after division, rounding individual monomials gave 0.323 port error despite balance defect below 1.84e-15. For the last 156 cases neither single factor won the cost comparison. Including $(x-y)(x+y)$ reduced peak port error from 0.147 to below 9.73e-16. Across all 780 cases against 120 digits, rounding once held absolute port and scaled field errors below 1.11e-15, relative squared norm error below 1.18e-15 and balance defect below 1.84e-15. With Trial 533's timing method, the first four families took 7.89–9.58 µs per $(p,z)$ and the paired case took 8.50 µs. The last compilation in each sweep took 85.9 and 107 ms respectively. The search covers one shared polynomial at a time.

#### 536. When is checking the phase worth its cost?

Use Trial 528's expanded solve with $\lambda=1-r$ and common phase $x$ restored at the port and middle fields. Compare ordinary binary64 evaluation of $q=x^2-2y$ and $q=x^2-y^2$ with adding the split-product residual of $x^2$ to the first difference and using $(x-y)(x+y)$ for the second. For the residual split $x$ with multiplier $2^{27}+1$. Try ordinary evaluation first, retry with the stable formula if the estimated error exceeds budget and reject if both fail.

With $\epsilon=2^{-53}$ allow $e=2\epsilon(x^2+|q|)$ for the first ordinary phase and add $2\epsilon y^2$ for the second. Use $2\epsilon|q|$ and $4\epsilon|q|$ respectively for stable evaluation. Set $B=|d|+|q|+\ell$, $\rho=|r|s^2$ and $Z=|z|$. Estimate denominator and feedback errors by

$$
E_D=[\rho+|d|+5(|q|+|h|+\ell+e)]e+32\epsilon(|h|+\rho|q|+B^2+\ell),
\qquad E_z=\frac{2e+32\epsilon B+ZE_D}{|D|-E_D}.
$$

Reject a nonpositive denominator. For first fields $f=c-sz,g=s+cz$ use $E_f=|s|E_z+32\epsilon(|c|+|s|Z)$ and interchange $s,c$ for $E_g$. Reuse both margins in the middle, adding $e(|f|+E_f)$ to the first. Allow $E_p=BE_z+2(1+Z+E_z)e+32\epsilon(1+BZ)$. For six fields $Y$ and margins $E$, score the maximum of $E_p$, each $E_j/\max(1,|Y_j|)$ and $(2+v)v+16\epsilon$ with $v=\|E\|_2/\|Y\|_2$.

Use Python seed 1536, looping over phases in order and $m=10^{-k}$ for $k=3,6,9,12,16,20$. Per scale draw 64 cases. Draw $x$ uniformly on $[0.001,0.004]$, set $y$ to binary64 $x^2/2$ or $x$ respectively, choose a direction and move $x$ by 0–100 representable steps uniformly. Draw $a$ uniformly on $[-1.5,1.5]$, choose $d=\pm m$, cycle $r$ through $(0,m,x,U)$ and take $h=m^2V,\ell=m^2W$ with fresh independent uniform $U,V\in[-1,1],W\in[0,1)$ each case.

| Method | Peak absolute port / scaled field / relative squared norm error against 120 digits | Median µs per six fields over seven sweeps |
|---|---|---|
| Ordinary | 0.0618 / 0.114 / 0.215 | 2.23 |
| Always stable | 8.56e-15 / 8.56e-15 / 8.89e-15 | 2.35 |
| Select at 1e-10 | 3.50e-12 / 4.03e-12 / 3.78e-12 | 9.22 |

Of 768 cases the selector kept 293 ordinary solves and retried 475, including 52 already within budget. All passed. At 1e-13 it rejected 55 cases that stable evaluation solved within budget. The estimates are empirical diagnostics. For these two phases always using the stable formula cost only 0.12 µs extra over ordinary evaluation.

#### 537. What does a known ring add to phase correction?

At six sites apply $\operatorname{diag}(e^{-iq_j},e^{-ib_j})R(\theta_j)$ to two incoming channels. Connect the first channels in site order around a ring. With NumPy default generator seeds 537–544 permute the second channels and cut the permutation before the first site and a uniformly chosen other position to form two driven paths. Draw six $x_j$ uniformly on $[0.001,0.004]$, set $y_j$ to binary64 $x_j^2/2$, then draw $b_j$ uniformly on $[0,1)$ and $\theta_j/d$ on $[0.5,1.5)$. Evaluate $q_j=x_j^2-2y_j$ directly or by rounding the exact rational difference once. Use $d=10^{-k}$ for $k=3,6,9,11,12,16,20$.

Write the twelve equations including the two drive columns as $A=I-P+\Delta$, with $P$ selecting the wired inputs. For incoming selectors $u,v$, set $t=\operatorname{expm1}(-iq)$ and accumulate the first channel correction as

$$
\Delta_1=[2\sin^2(\theta/2)(1+t)-t]u+(1+t)\sin(\theta)v.
$$

Replace the first ring row and column by their respective ring sums divided by $d$, computing these sums from $\Delta$ alone since $I-P$ cancels. At their intersection use the ring block sum divided by $d^2$. Solve for both drives, divide the first unknown by $d$ and add it to the other five ring unknowns. Compare the resulting field matrix $Y$ and its Gram matrix $Y^*Y$ with 120-digit solves.

| Method at $d=10^{-20}$ | Peak absolute port / scaled internal field / relative Frobenius Gram error | Peak entrywise unitarity defect | Median µs |
|---|---|---|---|
| Dense, direct phase | 2.35 / 5.26e18 / 2.74e37 | 1.87 | 25.3 |
| Dense, exact difference | 2.48e-15 / 2.08e3 / 3.59e6 | 3.55e-15 | 49.0 |
| Ring sums, direct phase | 1.79 / 4.58e18 / 2.08e37 | 4.44e-16 | 34.3 |
| Ring sums, exact difference | 3.60e-16 / 3.48e-16 / 5.41e-16 | 6.66e-16 | 65.6 |

Times include phase evaluation for seed 544 over seven batches of 100 with one OpenBLAS thread. Across all 56 rings the combined method kept port, field and Gram errors below 7.43e-16, 6.90e-16 and 1.01e-15 respectively, with unitarity defect below 1.45e-15. Either correction alone could leave large field errors despite accurate port balance.

As a control at $d=0.4$ shuffle the twelve outputs and two drives until the sites are connected and both drives feed sites. Both dense methods kept port, field and Gram errors below 6.15e-16 across eight seeds. The reduction assumes a known ring and coupling scale. The shuffled control tests dense solves only and gives no procedure for finding weak modes on arbitrary wiring.

#### 538. Can wiring reveal the cycles to scale?

Use Trial 537's six sites with adjacent channel pairs. With NumPy default generator seed 538 permute twelve outputs and two drives as sources for twelve inputs and two exits. Keep connected sites with both exits fed by sites. Trace each exit back to its drive and trace the remaining cycles starting at the smallest unused channel. Keep the first eight wirings per class in draw order. The classes are zero cycles, one, several disjoint in sites and several with at least two sharing a site.

For each accepted wiring draw twelve $x$, six $b$ and six $\theta/d$ in that order from Trial 537's distributions using a separate generator seeded 1538. Reuse its seven $d$ values. Round $x^2-\operatorname{fl}(x^2)$ once from exact rationals on all channels, then repeat with $b$ on each second channel. For Trials 538-541 compare against 120 digits using peak absolute port error, peak field error divided entrywise by $\max(1,|Y_{\rm ref}|)$, relative Frobenius Gram error and largest entry of $|P^*P-I|$ for port response $P$.

Apply Trial 537's row and column sums to each cycle with divisor $\max\theta$. Separate the pure sine term from its phase correction. In the cycle block accumulate positive sine contributions as $K$ and use $K-K^T$ for the signed sum. On the 224 mixed cases all four errors stayed below 2.11e-15. With small phases throughout, dense solves exceeded 1e-10 field error in 128 of 224 cases and cycle sums in nine. Three of the nine had site-disjoint cycles and six had linked cycles.

| Small phases throughout | Peak port / field / Gram error | Peak power defect | Median µs |
|---|---|---|---|
| Cycle sums | 1.60e-7 / 1.35e-6 / 1.60e-7 | 3.21e-7 | 116 |
| Solve rounded system at 50 digits | 1.14e-9 / 2.46e-7 / 2.29e-9 | 2.29e-9 | 11973 |
| Also assemble at 50 digits from binary64 sine, cosine deficit and phase increment | 1.87e-10 / 1.01e-7 / 3.74e-10 | 3.75e-10 | 21655 |

Time zero-based wiring 22 with equally spaced $x$ including both endpoints and all angles 1e-11 over seven batches of 100 binary64 or five extended solves. Dense took 54.8 µs. Even the last row missed the field target on wiring 25 at $d=10^{-3},10^{-6}$. Keeping the same phase increments but deriving both $\sin\theta=2h/(1+h^2)$ and $1-\cos\theta=2h^2/(1+h^2)$ at 50 digits from one binary64 $h=\tan(\theta/2)$ held all four errors below 2.30e-15 across the 224 small-phase cases. Independent rounding of rotation coefficients matters even before the solve.

#### 539. When can a detected null space be treated as exact?

For NumPy seeds 539-546 start with the identity rows in zero-based order $(0,1,3,2,5,4,8,9,6,7)$ and negate rows 2 and 4. Conjugate by $Q$ built from identity by applying $\mathbf1\mathbf1^T/2-I_4$ eight times to the first four rows selected by fresh permutations of the eight internal indices. Call the result $B$. Rotate output pairs $(0,8),(1,9)$ then multiply internal rows by $e^{-iq}$. Draw the two angles divided by $d$ then eight phases divided by $d^2$ uniformly on $[0.5,1.5)$, reusing draws over Trial 538's scales. Close the eight internal channels on themselves and drive the other two.

Use left and right singular bases of $I-B_{ii}$ with cutoff $8\cdot2^{-52}\sigma_{\max}$. For this orthogonal base the two fixed directions have zero port coupling by norm conservation. Zero the corresponding rows and columns of the transformed base residual and divide those rows and columns of the perturbed system by the largest angle. For the perturbation apply the rotation and phase increments to $BV$ after replacing its fixed columns by $V_0$, the right null vectors padded with port zeros. Forming the increment before projection lets roundoff in the nominally zero port coupling enter twice-scaled entries.

Across 56 cases dense and ordinary projected solves reached 0.544 and 0.570 port error. Enforcing $BV_0=V_0$ kept port, field, Gram and power errors below 5.73e-16, 6.79e-14, 4.33e-15 and 8.89e-16. Median times for seed 546 at $d=10^{-20}$ over seven batches of 100 were 25.1, 64.6 and 62.5 µs respectively, with detection alone at 15.5 µs.

For a control use one reflection on the first four rows and attenuate the two fixed directions by $1-\ell$ before conjugation, with $\ell=2^{-k}$ for $k=46,48,49,50,51$. Use seed 546's angles and phases at $d=10^{-10}$. At $k=49$ the cutoff erased real loss. Port error reached 0.604 and field error 1.36e5 despite 2.22e-16 unitarity defect. With internal field $U$ and $H=Q_{i,0:2}^TU$, the defect in $P^*P+\ell(2-\ell)H^*H=I$ reached 1.65e5. Detecting on the ideal base and carrying the loss separately through rotation and phase held field error below 6.64e-12 and power defect below 2.23e-16 across all five controls. A small singular value alone cannot establish an exact identity.

#### 540. Can a weak field leak between drives?

Draw a standard normal $4\times4$ matrix $X$ with NumPy seeds 540-547. At Trial 538's scales set $D=\operatorname{diag}(\sqrt d,d,d,d^2)$, $F=XD$, $G=\operatorname{diag}(1,1,0,1)$ and

$$
W=\begin{pmatrix}0&0\\1&0\\0&0.7\\1&-1.7\end{pmatrix},\qquad
K=\begin{pmatrix}FGF^T&FW\\W^TF^T&0\end{pmatrix}.
$$

Close the first four channels of $(I+iK)^{-1}(I-iK)$ on themselves. With internal fields $U$ put $Z=F^TU$. Then

$$
(iG+WW^T)Z=-iW,\qquad P=I-2iW^TZ,\qquad X^TU=D^{-1}Z.
$$

Row three forces the second row of $W^TZ$ to be $(0,-i)$. Thus the second drive has exactly zero response on rows one, two and four of $Z$. Solve on these rows for drive one using only column one of $W$, keep the zeros and recover row three from the constraint. A spurious fourth-row coefficient for drive two grows as $d^{-2}$ against a field of order $d^{-1}$.

| At $d=10^{-20}$ | Peak port / field / Gram error | Peak power defect | Median µs |
|---|---|---|---|
| Dense feedback | 7.39 / 4.47 / 1 | 39.8 | 38.1 |
| QR of $F$ in descending column norm order, retain triangular factor and normalize its rows | 6.89e-16 / 5.52e5 / 5.12e-15 | 8.88e-16 | 37.3 |
| Solve directly for $Z$ | 4.44e-16 / 3.94e5 / 2.47e-15 | 8.88e-16 | 19.3 |
| Enforce the drive constraint | 2.00e-16 / 1.02e-14 / 2.26e-15 | 2.22e-16 | 45.9 |

Time seed 547 as in Trial 539. Across all 56 cases the constrained solve kept field error below 1.40e-14. The full Gram norm weights the larger drive heavily. The elimination depends on the exact missing diagonal term and the single nonzero coupling in that row.

#### 541. Which cycles need a coupled solve?

Use only Trial 538's small phases. In binary64 split $x$ with $h=(2^{27}+1)x$, $a=h-(h-x)$ and $b=x-a$. The residual $((a^2-\operatorname{fl}(x^2))+2ab)+b^2$ matched the once-rounded rational difference on all 2688 inputs below. Without shared sites use cycle sums and two binary64 residual corrections. Otherwise order each cycle and exit path backwards, with phase then rotation at each channel. Let $B$ mark path membership including cycles and set $T_{ij}=\operatorname{sign}(j-i)/2$ within each ordered path and zero across paths.

Use rotation blocks $2\tan(\theta/2)R(\pi/2)$ and phase entries $-2i\tan(q/2)$ in $K$. Compute

$$
F=(I-KT)^{-1}KB,\qquad M=B^TF,\qquad L=(B+TF+F/2)_{\rm phase}.
$$

Replace $M$ by $(M-M^*)/2$ initially and after each elimination. While the largest cycle-block magnitude exceeds one quarter of the largest cycle-to-path magnitude, eliminate the one or two cycle indices of that maximum by a Schur complement, updating $L$ by the same substitution. For remaining amplitudes $z$ solve $(Mz)_c=0$ and $z_p-(Mz)_p/2=D$ with $D$ routing drives to exit paths. Divide each row and matching column by the larger of its row maximum magnitude and the square root of its diagonal magnitude, scaling the right side and recovery $Y=Lz$ accordingly.

| Wiring sample over seven scales | Peak port / field / Gram error | Peak power defect |
|---|---|---|
| Trial 538, 224 cases | 1.12e-13 / 1.12e-13 / 1.13e-13 | 2.24e-13 |
| Seed 541, 64 connected wirings | 4.49e-14 / 2.83e-13 / 4.35e-14 | 8.97e-14 |
| Seed 5411, 128 connected wirings with linked cycles | 1.78e-15 / 4.06e-10 / 7.06e-15 | 3.44e-15 |

For each fresh sample use one generator, drawing Trial 538's parameters after each accepted permutation. Always eliminating every cycle on the original sample gave 0.996 peak port error. Stopping at the ratio threshold but using the coupled solve everywhere still missed 1e-10 field error three times. With the two branches only linked stress wiring 71 at $d=10^{-6}$ missed that target, despite 3.33e-16 power defect. The threshold is empirical. At $d=10^{-11}$ median times over five batches of 100 were 99-111 µs on original wirings 2, 5 and 23 and 251-331 µs on 22 and 25. Dense solves with rational phase evaluation took 52-61 µs on those five wirings.

#### 542. Which zeros survive a change of basis?

Use Trial 540 with $0.7$ replaced throughout by $a$ and $G_{33}=t$. Also test $G=\operatorname{diag}(1,1,a,a+t)$ with rows of $W$ equal to $(1,0),(1,0),(1,1),(-1,1)$ and swap entries two and four of $D$. For $R=I$ and $R=I-vv^T/15$, $v=(1,2,3,4)^T$, compute

$$
A=\begin{pmatrix}iRGR^T&RW\\-W^TR^T&I\end{pmatrix},\quad
B=\binom{0}{iI},\quad C=(R^T\ \ 0),\quad Z=CA^{-1}B.
$$

Recover $P,U$ as in Trial 540. A missing perfect matching in the pattern of $A$ bordered by column $B_k$, row $C_j$ and a zero corner proves $Z_{jk}=0$ for invertible $A$. Mixing hides all four zeros of the first family at $t=0$. The second family's two zeros already escape matching in the original basis. Instead solve symbolically with a common denominator and expand the projected numerators. Compare masking the numerical solve at identically zero numerators with evaluating the generated rational expressions directly in binary64.

Use $a=0.7$ on the original seeds and draw $a$ uniformly on $[0.5,1.5]$ after $X$ on seeds 5960–5967. Use $d=10^{-k}$ for $k=3,6,9,11,12,16,20$ and specialize $t=0$ before generation or retain $t$ and evaluate at $2^{-66}$. Trials 542–545 use Trial 538's scores and a field threshold of 1e-10. Convert the 120-digit reference to complex binary64 before scoring, including the separately computed reference Gram here. Later trials form both Grams after conversion. Tiny differences and zeros therefore measure agreement with rounded values.

Across 896 evaluations the generated expressions kept peak port, field, Gram and power errors below 4.48e-16, 1.62e-14, 3.17e-15 and 8.89e-16. With mixing and tiny $t$, even the symbolic mask missed the field threshold in 94 of 112 first-family cases and 93 of 112 second-family cases. Setting $t$ to zero in the generated solution gave up to 4.52 field error. Median setup over seven runs took 2.15–3.01 ms for matching and 4.86–24.0 ms for symbolic generation. Generated solves took 10.2–23.4 µs on each sweep's last case over seven batches of 100.

#### 543. Can a singleton cycle prevent cancellation?

On Trial 541's linked wiring 71 at $d=10^{-6}$, recovery of channel 2 for drive two added terms near $\pm4.32\times10^6$ (zero-based channels). Find the first one-channel cycle whose site partner belongs to a cycle. Eliminate this pair first if its coupling magnitude exceeds every cycle diagonal magnitude, then resume Trial 541. This reduced the largest term to about 0.0623. Separately trace dependencies from each output to both inputs of its site and recursively to their sources. Set each recovered field to zero for drives outside this closure. Both drives reached channel 2 here, so only the pivot change explains the improvement to 3.65e-16 field error.

Repeat Trial 541's three samples and draw linked wirings as there with seeds 543, 5431 and 5432 (128, 192 and 128 wirings). Add $k=5,7$ for these three and $k=8$ for the last two. Across 5920 cases peak port, field, Gram and power errors were 1.12e-13, 1.12e-13, 1.13e-13 and 2.24e-13. Unreachable reference entries stayed below 7.41e-122. On wiring 71 at $k=3,6,11$ combined setup took 16.7 µs and solves 164–202 µs versus 201–209 µs for Trial 541 and 55–57 µs dense (medians of five batches of 100).

#### 544. Can wiring alone choose the pivots?

Cache Trial 541's layout. Label each shared site by the other cycle and the sign of the local rotation coupling. Pick the first cycle with exactly one distinct such label and eliminate that pair. If none qualifies and three cycles remain, choose the first pair in lexicographic order with a nonempty, single-sign coupling. Repeat on the remaining original site links until neither rule applies. Cache these indices and use Trial 541's Schur updates and scaled finish without Trial 543's mask. Compare with dynamic magnitude selection and with retaining all cycles.

| Linked cases | Peak field error, static / dynamic / retained | Static power defect |
|---|---|---|
| Seed 5411, 896 | 1.84e-11 / 4.06e-10 / 7.96e-5 | 3.55e-15 |
| Seed 544, 64 new wirings, 448 | 6.75e-13 / 3.05e-14 / 1.15e-7 | 1.33e-15 |
| Seed 5411 wirings, redraw only $x,\theta/d$ with seed 1544 at $k=3,6,11,20$, 512 | 6.53e-12 / 1.87e-9 / 2.07e-5 | 1.78e-14 |

At $k=11$ on seed 5411 wirings 0, 11, 43 and 71, static setup took 53–111 µs and solves 61–86 µs versus 63–141 µs dynamic with cached layout (seven batches of 200, medians).

On wirings 43, 73 and 116 set all angle multipliers to one or move each one binary64 step toward its original value before scaling. Across seven scales all three methods missed the field threshold 15 times in 42 cases, reaching 1.27e6 field error despite power defect below 2.47e-13. Adding all 128 wirings with equal angles at $k=3,6,11$ gave 32 static misses in 426 evaluations including repeats. Eight misses had no oppositely oriented site pair between distinct paths or cycles. That test would miss necessary fallbacks. Repeating the direct reference solve at 60 digits kept field differences below 7.01e-46 after conversion.

#### 545. How much does fixed-point recovery cost?

Use Python integers with **192 fractional bits** for the direct feedback solve. Inputs, Trial 541's phase residuals and returned fields use FP64. With $w$ mapping inputs to sources, $j'$ the partner of channel $j$ and the last two rows of $Y$ fixed to the drive identity, solve

$$
Y_j-e^{-iq_j}\left(\cos\theta\,Y_{w(j)}-(-1)^j\sin\theta\,Y_{w(j')}\right)=0.
$$

Truncate angles to the fixed grid. Accumulate cosine and sine Taylor terms through degrees 18 and 19 or stop when the cosine term reaches one grid unit in magnitude or less. Round products and quotients down to the grid. Use sparse Gaussian elimination with partial pivoting by the sum of absolute real and imaginary parts.

| Seed 5411 stress sample | Static FP64 field misses | Peak fixed-point field difference | Peak fixed-point power defect |
|---|---|---|---|
| Equal angles, 384 | 17 | 1.23e-32 | 2.22e-16 |
| Move each scaled angle one step toward its original angle, 384 | 19 | 8.60e-36 | 2.22e-16 |
| Trial 544's 42 cases with perturbations before scaling or equality | 15 | 6.22e-31 | 2.22e-16 |

Use $k=3,6,11$ for the first two rows. Across all rows fixed-point port and Gram differences stayed below 4.21e-47 and 1.60e-37 after conversion. Equal angles at $k=3$ on wirings 43, 73 and 116 took 154–187 µs versus 47–53 µs for cached static FP64 (medians of five batches of 30). These small-angle tests establish neither a minimum precision nor a bound for larger angles.

#### 546. Can one moving angle anchor all six rotations?

For fixed wiring and phases in Trial 545, tabulate the determinant and 24 Cramer numerators at all $3^6$ combinations of zero and signed quarter turns using 384 fractional bits. Multiply $1-\prod_{\rm cycle} w_j$ over cycles of signed phase weights $w_j$ for the determinant. Multiply by each drive path product for its numerator, using zero where no path exists. Each site contributes only constant, cosine and sine terms because the two-row rotation has unit determinant. For samples $a,b,c$ at $0,+\pi/2,-\pi/2$, the coefficients after clearing $1+u^2$ for $u=\tan(\theta/2)$ are $(a,b-c,b+c-a)$.

Choose site zero as anchor, $h=\tan(\theta_0/2)$. Substitute $u_j=(h+z_j)/(1-hz_j)$ with $z_j=\tan((\theta_j-\theta_0)/2)$ for the other sites and clear squared denominators. Contract the resulting $3^5\times13\times25$ coefficients in complex binary64 and divide by the common determinant. Use Trial 538's scores against the rounded 120-digit solution here and in Trial 547.

On seed 5411's 128 linked wirings use $d=10^{-k}$ for $k=3,6,11$, adding $9,12,16,20$ on wirings 43, 73 and 116. Equal angles and one step toward $rd$ after scaling ($r$ the original multipliers) gave peak field error 7.11e-16 in 792 cases. On those three wirings also step before scaling or replace only the first post-scaling angle by $d+2^p\operatorname{ulp}(d)$ for $p=16,24,32,40,48$. The latter broke the anchor in 30 of 105 cases, reaching 1449.3 field error and 0.98 power defect.

Switching to site one kept field error below 2.20e-12 across 609 cases on the three wirings. Include the above controls plus signed offsets toward $rd$, independent uniform offsets within the same radius (NumPy default seed 546 plus wiring index), and a common positive offset followed by one step toward $rd$. Use the seven scales in increasing $k$ and offset exponents $1,8,16,24,32,40,48$. This gives no general anchor selection rule.

At $k=3$ setup cost 78.6–88.1 ms. Median evaluation took 25.8–28.4 µs versus 164–216 µs for Trial 545 over five batches of 100 uniform perturbations at $p=32$. Setup needs roughly 420–623 calls to pay back while wiring and phases stay fixed.

#### 547. Can the solve choose its own precision?

After Trial 545's forward elimination, estimate amplification backwards from the upper triangle $U$ in unscaled units. Set drive bounds to zero and use real and imaginary component norms for complex entries.

$$
g_j=\frac{1+\sum_{\ell>j}\|U_{j\ell}\|_1g_\ell}{\|U_{jj}\|_\infty},\qquad
b=44+\lceil\log_2\max_j g_j\rceil+\lceil\log_2\max(1,\max|Y|)\rceil.
$$

Start at 128 fractional bits. If $b$ exceeds precision, retry at $b$ rounded up to a multiple of 32 with minimum 192. Request 256 for division by zero and restart at 320 if the retry falls short. Also carry the selected precision forward within each sequence.

Draw 32 linked wirings each with seeds 547 and 1547 as in Trial 541. For $k=3,6,11,20$ use equal angles, one and two successive steps toward $rd$, then $rd$. Add seed 5411 wirings 43, 73 and 116. Repeat the latter and seed 1547 with every $x$ one step above $2^{-9}$. In 1632 solves, fixed 128, 192 and 256 bits missed 1e-10 field accuracy 141, 18 and zero times. Both adaptive runs kept field error below 6.76e-14 and power defect below 2.23e-16. On seed 1547 the respective fixed costs were 142, 169 and 190 µs versus 227 µs restarting and 183 µs carrying precision (medians of seven full passes per solve).

For the first two one-step changes in each sequence, flag a possible field change above 1e-10 when $2^{b-44}\max_j\operatorname{ulp}(\theta_j)\ge2^{-34}$. This caught all 34 such changes among 816 reference pairs and raised 542 false alarms. More arithmetic precision cannot remove sensitivity to changes in the physical inputs.

#### 548. When does motion invalidate inverse reuse?

Give each of $n=64,256,512$ synthetic bodies one unknown. For distance $r_{ij}$ and graph degree $D$ set

$$
K_{ij}=\frac{\cos(9r_{ij})}{(1+r_{ij})\sqrt D}\ \text{on edges, zero elsewhere},\qquad
(I+iK)Y=B=(e_1,e_2),\qquad P=2Y-B.
$$

Compare the complete graph and a separate sparse model joining circular offsets $\pm1,\pm2$. Real symmetry makes $P^*P=I$ in exact arithmetic. This checks power at each frozen configuration. It says nothing about work during motion or whether either graph represents acoustic radiation.

Reset NumPy's default generator to seed 548 per sequence. Start uniformly in the unit cube. For 12 frames sample $m=0,1,n/8,n$ distinct movers per frame at a fixed count and add independent uniform displacements in $[-0.05,0.05]$ per coordinate. With mover columns $E$ of the identity and changed matrix rows $H$ halved in mover columns, update the dense inverse by Woodbury for $\Delta A=EH+H^TE^T$. Reuse unchanged frames and rebuild the inverse when all move.

| 512 bodies, ms per frame | Initial inverse | One mover | 64 movers | All move |
|---|---|---|---|---|
| Complete, fresh / cached | 45.4–46.4 | 25.99 / 2.97 | 26.37 / 16.88 | 26.13 / 46.31 |
| Sparse, fresh / cached | 28.9–30.9 | 0.51 / 2.82 | 0.65 / 12.67 | 0.58 / 30.45 |

Medians of five sequence means include assembly or update and port recovery. Fresh solves use NumPy dense or SciPy sparse direct solves for two drives. All four Trial 538 scores stayed below 1.56e-15 against each graph's own fresh solve. Cheap sparse solves offer no accuracy evidence for dropping edges from the complete graph.

#### 549. Can a real solve handle motion of every body?

Use Trial 548's complete graph with $K$ multiplied by gain $s$. Assemble pair distances once per unordered pair when all move, or refresh mover rows and columns. For each drive use real conjugate gradients starting from the previous $Z$ (initially zero).

$$
(I+K^2)Z=B,\qquad Y=Z-iKZ.
$$

Apply $K$ twice per iteration. Stop at recursive residual norm below 1e-13 or 32 iterations per drive. With $s=1$ compare against SciPy's complex symmetric direct solve **using the same assembly**. Times in ms are sums of component medians over five 12-frame runs, excluding reference checks and port conversion.

| Bodies / movers | Assembly | Assembly + CG | Assembly + direct |
|---|---|---|---|
| 256 / 256 | 0.48 | 1.25 | 2.45 |
| 512 / 1 | 0.06 | 2.65 | 9.46 |
| 512 / 64 | 0.54 | 3.20 | 9.79 |
| 512 / 512 | 2.43 | 5.13 | 11.66 |

With all bodies moving for 128 frames at unit gain, the largest residual stayed below 1.01e-13 at both sizes. At 512 bodies and $s=10$ the 32-step cap gave residual 0.0713 and power defect 0.00416 over 12 frames. Even $s=2$ reached 8.33e-8 residual.

Raise the cap to 256 and require recomputed column residual norms below 1e-12. The following single-run means include assembly and this check. Move every body for 48 frames at unit gain through 512 bodies and 12 frames otherwise. Cold starts reset $Z$ every frame.

| Bodies / gain | Warm / cold ms | Peak warm / cold iterations |
|---|---|---|
| 256 / 1 | 1.48 / 1.49 | 25 / 26 |
| 512 / 1 | 5.25 / 5.38 | 31 / 33 |
| 512 / 2 | 7.31 / 7.48 | 56 / 57 |
| 512 / 4 | 11.12 / 11.84 | 99 / 100 |
| 512 / 10 | 19.82 / 19.89 | 194 / 194 |
| 1024 / 1 | 40.49 / 39.27 | 41 / 43 |

Checked warm results against Trial 548's dense solve kept port, field, Gram and power scores below 3.79e-14. Warm starts saved few iterations and sometimes cost more. These synthetic timings depend on coupling strength and the real symmetric kernel. They establish no production runtime or moving-boundary energy guarantee.

#### 550. How much does relative geometry save for moving lines?

Place pairs of parallel unit-half-length lines along $x$ at the corners of a cube of side 12 in lexicographic order. Offset the second center of each pair along $x$ by alternately 2.05 and 5. Give each line $n$ equally spaced sources on $[-1,1]$ with normalized uniform weights drawn on $[0.5,1.5]$ (NumPy default generator, seed 550). With seed 1550 choose distinct movers each of 12 frames. Reset their centers and axes to base plus uniform component offsets within 0.01 and 0.1 respectively, then normalize axes. Keep other poses.

For each changed unordered pair use center difference $d=c_i-c_j$ and axes $u_i,u_j$. Contract the kernel with both weight vectors to form the symmetric impedance $Z$.

$$
r^2=d^Td+x^2+y^2+2d^T(xu_i-yu_j)-2xyu_i^Tu_j,\qquad
H(r)=\frac{\sin(kr)+i\cos(kr)}{kr}.
$$

Keep full real self terms with the sinc limit at zero and omit imaginary self terms. Full relative assembly at $n=64$ agreed with Cartesian distances within 1.95e-15 per entry. For center distances at least 3 replace each line by $q$ Gauss-Legendre nodes matching its first $q$ Legendre moments. For node $t$ with quadrature weight $a$, use weight $a\sum_{\ell<q}(\ell+1/2)P_\ell(t)\sum_j w_jP_\ell(x_j)$.

Solve $(I+Z)Y=B=(e_1,e_2)$ and return $P=2Y-B$. Compare peak entry errors to full assembly and check $P^*P+4Y^*\Re(Z_{\rm full})Y-I$. Times are medians of five frame means including geometry, assembly and solve, excluding setup. Both paths reuse unchanged pairs.

| $n,k$, movers | $q$ | Full / reduced ms | Port error | Power defect |
|---|---|---|---|---|
| 64, 2, 1 | 12 | 1.340 / 0.131 | 7.11e-12 | 2.28e-13 |
| 64, 2, 4 | 12 | 4.824 / 0.274 | 7.11e-12 | 2.30e-13 |
| 64, 2, 16 | 12 | 10.228 / 0.514 | 7.08e-12 | 2.34e-13 |
| 64, 10, 16 | 12 | 10.887 / 0.577 | 1.55e-5 | 3.48e-9 |
| 64, 10, 16 | 24 | 10.887 / 2.337 | 1.70e-11 | 3.55e-15 |
| 14, 2, 1 | 12 | 0.105 / 0.116 | 5.40e-11 | 1.62e-12 |

At $n=64,k=2$ with all moving, reduced geometry took 0.025 ms and kernel evaluation 0.456 ms. Reducing even the closest pairs cut total time to 0.302 ms but raised port error to 9.56e-5 despite a 2.10e-11 power defect. The speedup measures fewer kernel samples. Each pose is a frozen transfer.

#### 551. When does mixed precision need a complex residual?

Return to Trial 549's synthetic real symmetric $K$, separate from the line impedance. Form one triangle of $M=I+K^2$ by symmetric rank update, factor by Cholesky and solve $MZ=B$. Mixed precision forms, factors and solves in single precision, accumulating corrections to $Z$ in double precision using $B-Z-K(KZ)$. Require maximum column residual norm below 1e-12 within six checks. Recover $Y=Z-iKZ$.

Move every body for 24 frames after initialization. Medians of five run means in ms per frame include assembly, recovery and residual checks. Compare to the dense NumPy solution outside timing.

| Bodies / gain | Warm CG | Complex symmetric direct | Double Cholesky | Mixed | Peak corrections |
|---|---|---|---|---|---|
| 256 / 1 | 1.43 | 2.77 | 1.19 | 1.04 | 1 |
| 256 / 10 | 5.35 | 2.63 | 1.14 | 1.07 | 2 |
| 512 / 1 | 7.27 | 12.18 | 6.77 | 5.51 | 1 |
| 512 / 4 | 12.14 | 12.22 | 6.77 | 5.74 | 2 |
| 512 / 10 | 21.17 | 12.06 | 6.62 | 5.72 | 2 |

Across gains 1, 4 and 10 the four Trial 538 scores stayed below 3.52e-13. At 512 bodies over the initial pose and 12 moves, double Cholesky missed tolerance on all 13 poses at gain 200. Mixed passed there but failed all 13 at both 500 and 1000. Complex direct passed through 1000.

Since $M=(I+iK)^*(I+iK)$ squares the condition number, also test refining $Y$ directly. Recompute $R=B-(I+iK)Y$ in double precision and add $(I-iK)M^{-1}R$ using the same single precision factors separately on real and imaginary parts. Allow ten checks. At gains 500 and 1000 this took up to six and eight corrections, averaging 4.95 and 6.10 ms per solve excluding assembly. Residuals passed but relative Gram errors reached 1.09e-12 and 1.19e-12 against complex direct. Two poses failed at 2000. Both the residual and the check budget changed.

#### 552. Does causal propagation recover moving wall work?

Use a separate smooth one-dimensional isentropic Euler cavity with $p=\rho^3/3$, initially at rest with unit density on $[0,1]$. In dimensionless time let $S(a,w)=\sin^4(\pi(t-a)/w)$ on $[a,a+w]$ and zero elsewhere. Let $R(a)=z^3(10-15z+6z^2)$ for $z$ clipped from $4(t-a)$ to $[0,1]$. Integrate the prescribed wall velocities.

$$
v_L=0.004S(0,0.5)-0.006S(3.1,1.7),\qquad
v_R=0.009[R(0.625)-R(1.625)]-0.007S(4.7,1.5).
$$

For inward signs $D_L=1,D_R=-1$, the outgoing invariant $q_i=\rho_i-1+D_iv_i$ travels at $D_i(1+q_i)$. For arrival at wall $j$ solve for launch time $s$ and reflect.

$$
(t-s)(1+q_i(s))=D_i[x_j(t)-x_i(s)],\qquad
q_j(t)=q_i(s)+2D_jv_j(t).
$$

March to 8 in half-unit blocks with cubic splines over the preceding two units and zero prehistory. Use five Newton steps from $t-1$ and check that the derivative of the left side minus the right side with respect to $s$ is negative, the absolute residual is below 1e-11 and the launch lies inside history. Every half unit independently reconstruct both invariants $a,b$ by interpolating their characteristic positions onto $2F+1$ uniform spatial points for rate $F$. Recover $\rho=1+(a+b)/2,u=(a-b)/2$. Use Simpson integration in space for storage and in time for work.

$$
e=\rho u^2/2+\rho^3/6,\quad h=e-\rho/2+1/3,\quad
W[f]=\int_0^t\sum_i D_iv_i f_i\,dt,\quad
\int e\,dx-1/6=W[p],\quad \int h\,dx=W[p-1/3].
$$

At $F=16384$ final pressure work was -0.002637073583 and gauge work was 7.542641707e-5. Peak mass, total energy and excess energy discrepancies were 8.87e-14, 3.03e-14 and 5.55e-17. Using fixed-surface flux $W[p-1/3+h]$ omits the moving boundary sweep and missed excess storage by up to 1.25e-6.

Independently trace launches at 0.125 and 0.375. Intersect speed 1.001 with $x_R=1+0.009(t-0.75)$, then return at speed magnitude 0.984 to $x_L(0.5)$. The predicted echo crossings of $q_L=-0.016$ at 2.1452963973 and 2.3991649848 agreed within 1.78e-15 before rounding.

| $F$ | Median march ms over five runs | Relative wall density perturbation error vs 16384 | Peak echo time error | Peak excess mismatch |
|---|---|---|---|---|
| 64 | 18.34 | 1.61e-4 | 2.71e-6 | 7.18e-9 |
| 256 | 21.62 | 4.53e-7 | 9.44e-9 | 4.15e-12 |
| 1024 | 30.45 | 3.62e-9 | 5.61e-11 | 9.83e-15 |
| 2048 | 42.75 | 2.55e-10 | 3.32e-12 | 1.38e-15 |

Holding propagation speed magnitude at one at $F=1024$ gave 0.200 relative density perturbation error and 2.05e-6 excess mismatch. This work check assumes smooth characteristics and prescribed impermeable walls. It does not validate the frozen line model.

#### 553. Can a smooth cutoff preserve complex feedback?

Translate Trial 550's second 64-source line along $x$ from 2.88 to 3.12 in steps of 0.001, replacing 3 by $3\pm10^{-7}$. Keep axes fixed. Compare switching to reduced pairs at center distance 3 with blending full to reduced impedance over $[2.9,3.1]$ using $t^2(3-2t)$ for $t=(r_{\rm center}-2.9)/0.2$. Solve $(I+gZ)Y=B$ directly. With $G=4g\Re(Z_{\rm full})$, measure field error by the square root of the peak entry magnitude of $\Delta Y^*G\Delta Y$ and power defect by the peak of $P^*P+Y^*GY-I$.

At $g=10$ compare peak port error and the change in port error across the central pair of poses. Times include pair updates, solve and port recovery, as medians of five trajectory means. Full evaluation took 954 and 733 µs per pose for $k=2$ and 10.

| $k,q$ | Hard / smooth µs | Hard / smooth port error | Hard / smooth crossing error change | Smooth field / power errors |
|---|---|---|---|---|
| 2, 8 | 108 / 141 | 7.15e-8 / 5.76e-8 | 7.08e-8 / 8.82e-14 | 1.87e-7 / 5.48e-8 |
| 2, 12 | 122 / 160 | 2.31e-10 / 1.39e-10 | 2.31e-10 / 2.22e-16 | 3.61e-10 / 1.05e-11 |
| 10, 12 | 139 / 180 | 9.18e-5 / 8.88e-5 | 9.17e-5 / 1.61e-10 | 1.24e-4 / 7.83e-5 |
| 10, 24 | 236 / 277 | 7.00e-11 / 6.93e-11 | 7.00e-11 / 2.22e-16 | 1.09e-10 / 9.47e-11 |

At $k=10$ the full port change across the central poses was 3.07e-9. Blending suppressed the jump even at order 12, while accurate transfer required higher order. Across gains 1, 10 and 100 the full system's maximum condition number was 1.463. This tests a cutoff crossing in well-conditioned frozen systems. High gain alone supplied little conditioning stress.

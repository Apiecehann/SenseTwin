# Complex radiation contract

One-sentence responsibility: define the one complex radiation gain a modal bank carries, the apertures that produce it from a radiating surface, and how both compilers and the render kernels read it.

```mermaid
flowchart LR
  S[radiating surface · mode shape] --> A[physics/radiation.py<br/>Rayleigh aperture]
  A --> C[complex g per coordinate]
  C --> G[graph assemble<br/>Σ φ_im g_i]
  C --> P[panel bodies<br/>g_i · √m_i]
  G --> B[ModalBank.radiation_gain]
  P --> B
  B --> R[Re g · velocity + Im g · acceleration/omega]
  B --> D[R = 4π|g|²/Z0 → eta → RT60]
```

## One complex value per mode

`ModalBank.radiation_gain` is the one-metre pressure per unit modal velocity as a complex value. Its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel:

\[
p_m(t)=\operatorname{Re}(g_m)\,v_m(t)
+\operatorname{Im}(g_m)\,a_m(t)/\omega_m .
\]

A real gain is the legacy velocity-only readout; it is not a special case in the kernel. A signed gain is valid: the sign belongs to the mode's radiation, not to the pickup. `ModalBank.gain_rad` and `quadrature_gain` are read-only real and imaginary views for old callers.

## The aperture

`physics/radiation.py` owns the aperture classes and is imported by both compilers, so the scattering surface is described once. A rectangular surface projects each mass-normalized mode shape to the one-metre microphone:

\[
g_i(\omega)=\rho_0 f\int_S \phi_i(\mathbf{x})\,
\frac{e^{-jk(R(\mathbf{x})-1)}}{R(\mathbf{x})}\,dS,
\qquad R=\lvert \mathbf{r}_0-\mathbf{x}\rvert .
\]

The integral is evaluated on an adaptive Gauss–Legendre grid whose order follows \(k\) times the surface span. The common 90-degree far-field phase is dropped, so a compact source stays in phase with the velocity readout; the propagation phase across the surface is what makes the gain complex. The integral replaces the scalar \(\sigma(ka)\) amplitude, so a mode whose net volume velocity cancels radiates far less than an independent-lobe estimate.

The same integral over a curved surface describes a wall or a bowl. `physics/radiation.py` supplies the quadrature nodes of a cylinder's lateral surface and of a spherical cap, so a shell element only states its mode shapes and its receiver direction.

The mode shape itself lives in `modal/shapes.py` (panel, beam, disk and one-dimensional cosine) and `modal/shell.py` (cylinder and cap lobes). A graph element and the legacy compiler call the same function, so a radiating face has one shape definition; `radiation.py` owns only the integral and its quadrature.

Which surface a mode radiates from is stated once in `physics/faces.py`: a face is a kind, a geometry, a one-metre receiver and the mode index on it, and it builds one aperture. The receiver conventions therefore live in the same place as the faces that use them — a wall is listened to broadside at mid-height, a cap off its axis, and a bench off its normal. `PlateAperture` measures the retarded distance from the receiver, so an off-axis face is a configuration of the same integral rather than a second aperture.

## Panel bodies

A body whose modes are rectangular panel modes (`flat_plate`, `flat_table`, `isotropic_plate`, `orthotropic_plate`) radiates through the same aperture. The two compilers differ only in how a modal mass is stored:

- the graph assembly holds mass-normalized coordinates, so it stores the aperture value directly;
- the legacy compiler holds physical modal inertia, so it stores the aperture value scaled by \(\sqrt{m_i}\), which is the pressure per unit physical modal velocity.

Both then use the same damping relation, which is what makes the radiation resistance and the radiated pressure two uses of one number rather than two models.

The legacy area-efficiency normalization is gone for these shapes. It divided every gain by the square root of the summed radiated share, so a panel's loudness depended on how many of its modes were excited. Radiation now only adds to the modal loss factor, so the radiated share is bounded per mode by construction and no global normalization is needed.

## Curved shells

An open cylinder and a spherical cap reuse the aperture integral on their own surface. A wall's ring family is \(\cos(n\theta)\) on the lateral surface and its longitudinal family adds the first axial half-wave; a cap carries the same two families over its curved area plus a breathing mode whose normal displacement is uniform.

The one-metre receiver sits at a fixed direction in the element frame, which is the element's only directivity choice: a wall is listened to broadside at mid-height, and a cap is listened to off its axis. The offset is not cosmetic. Every \(\cos(n\theta)\) lobe integrates to exactly zero when the receiver lies on an axisymmetric body's axis, at any frequency, so an axial receiver would report that a bowl hardly radiates. Off the axis the same integral returns the mode's true multipole strength: very small in the compact limit, growing with \(k\) until the lobes radiate in their own right.

## The open mouth

An open pipe's quarter-wave mode radiates from its mouth. The mode puts the mouth at its velocity maximum, so the mouth moves as a piston whose phase is the mode's own phase: a strike leaves the mode ringing with a definite phase, and the radiated pressure inherits it. That is why the mouth needs no separate travelling-wave model — the standing wave is the mode, and the aperture only has to say that the mouth is the radiating surface.

A sealed cavity has no radiating surface at all: its walls belong to the panels and shell that enclose it, and those already carry their own apertures. Its gain is therefore exactly zero by construction, not an approximation.

A neck is two mouths. When both open into the field, the plug takes `(-1, 1)`: equal and opposite volume velocities, so the mouths cancel into a dipole that radiates roughly \(kL\) weaker than a single mouth and leads it by a quarter cycle. When one side faces a cavity that the graph already models, the plug takes `(0, 1)` and radiates as a monopole from its open mouth only. The two mouths are separate faces of one aperture, so the delay between them is the retarded phase, not a hand-set sign.

## Assembly and damping

`graph/assemble.py` evaluates each participating coordinate's aperture at the assembled mode frequency and sums

\[
g_m=\sum_i \phi_{im}g_i(\omega_m).
\]

A single panel therefore keeps one gain per mode; a multi-panel assembly can cancel or reinforce. The radiation damping is derived from the same value,

\[
R_{\mathrm{rad},m}=4\pi\lvert g_m\rvert^2/Z_0,
\qquad
\eta_m=\eta_{\mathrm{struct},m}
+\frac{R_{\mathrm{rad},m}}{2\pi f_m m_m},
\]

so the radiated share can never exceed the modal damping budget. The aperture's absolute scale is pinned by the piston limit and the rendered regression.

## Adding radiated pressures

Every pressure that belongs to one source is added as a complex number. A magnitude sum is only correct where the sources are independent or where the summed quantity is a power; the table lists every such site.

| Sum | Rule | Where |
|---|---|---|
| Two drives on one surface | phasors | the bench shared by two seated bodies, `impact/stages.py` |
| A body and its mount | phasors | the pluck's own panel and its bench path, `render/joint` |
| Independent pore jets | power | `VolumeRadiator.puff_pa_per_n`, `math.hypot` |
| Independent sliding mechanisms | power | `p_tang` and `p_norm`, which merge the edge and rolling paths |
| An interface-coupling calibration | power | the slide plan's structural share |
| A passivity bound | power | the box lid's Cauchy–Schwarz scale |

The sliding texture and the pore jet are random processes: a roughness patch and a pore exhaust have no phase to carry, so their contributions are calibrated as powers at the same one-metre reference. A passivity bound is also phase-free by construction. Every other sum in the plan compilers is complex.

### The slide share is a coupling calibration, not a gain

The slide plan's structural share comes from `panel_radiation`, which is not a second radiation model for the receiver's modes. It answers a different question: how much of the interface work reaches the radiating face at all. The receiver's modal pressure already uses the bank's complex gain, and its RT60 already includes that gain's radiation loss.

Reading the modal damping ratio \(R_{\mathrm{rad}}/(R_{\mathrm{rad}}+R_{\mathrm{struct}})\) in place of the coupling efficiency therefore corrects nothing. On the guided-slide cases it is ten to twenty times larger, which lifts the calibrated pressure by about \(3.6\) and spends up to `18.5%` of the friction credit as sound where the previous calibration spent about `1%`. The two quantities are different, so the share stays on its own calibration.

### The doubled bench

A body that rests on a bench carries the bench's modes in its own bank, so two seated bodies both carry the same surface. When both are excited by one impact those two drives are one source and must be summed as phasors:

\[
p_{\mathrm{bench},m}=p_a\frac{g_a}{m_a}+p_b\frac{g_b}{m_b}.
\]

`impact/stages.py` carries that sum on the first bank and clears the second, so the surface renders once. A pickup is real, so the fold is only possible while the two banks describe the bench with the same phase; a phase difference is rejected instead of silently dropped.

The bench's own modal gain still comes from the legacy area-efficiency estimate, like the other body families the legacy compiler owns. Moving it onto the aperture is a separate change: on the panel axis a symmetric bench loses every even mode, so the bench would sound different rather than only more coherent.

### The pluck's mount

A plucked cantilever radiates from its own bending modes and, through the root force, from the bench it is clamped to. Both paths are driven by the same modal velocity, so they are one source: `render/joint` sums the bank's gain and the mount's pressure as complex numbers and reads the sum on the sine and cosine channels.

The mount's level stays on its power calibration, because that calibration is the interface-coupling estimate and not an aperture magnitude. Its phase is the bench's own aperture phase at each modal frequency, which is what makes the two paths addable. When the observation gives the specimen's dimensions, its base is a second such face and adds the same way.

## Coverage

| Radiator | Compiler | Aperture |
|---|---|---|
| `plate` (rectangular) | graph | `PlateAperture` |
| `plate` (circular) | graph | `CircularPlateAperture` |
| `wall` | graph | `PresetAperture` |
| `beam` | graph | `PlateAperture` |
| `rod` | graph | `PlateAperture` |
| `thick_plate` | graph | `PlateAperture` |
| `solid` block | graph | `PlateAperture` piston |
| `solid` sphere | graph | `CircularPlateAperture` piston |
| `shell` (open cylinder) | graph | `SurfaceAperture` on the wall |
| `cap` (spherical bowl) | graph | `SurfaceAperture` on the cap |
| `air_column` (open pipe) | graph | `CircularPlateAperture` piston at the mouth |
| `duct` (neck or soundhole) | graph | `SurfaceAperture` at its two mouths |
| panel body (`flat_plate`, `flat_table`, `*_plate`) | shape | `PlateAperture` |
| other body families: block, box, shell, bowl, mouth, pad | shape | area-efficiency fallback |
| bench modes carried in a body bank (`table`) | shape | area-efficiency fallback |
| `porous`, `layer` | graph | fallback |
| `air_volume` (sealed cavity) | graph | no radiating surface; gain is exactly zero |

`tests/sensors/pbr_engine/test_radiation_coverage.py` pins the element table: a new element either gets an aperture or is added to the documented fallback list. The panel-body row is pinned by `test_radiation_math.py`, which compares a compiled panel bank with an independent Rayleigh quadrature. `test_radiation_surfaces.py` does the same for a cylinder wall and a cap, and pins the on-axis ring null that sets the cap's receiver direction. `test_air_radiation.py` pins the open mouth as a piston at the pipe's own quarter-wave frequency.

The same coverage for the legacy compiler's mode labels lives in `physics/body/families.py`. It also states which families can take the exact integral and which can only claim a statistical magnitude; [the exact-integral target](radiation_exact.md) records that contract and what still blocks it.

## Boundaries and failure modes

- **Panel shapes only.** A body whose modes are not rectangular panel modes keeps the area-efficiency estimate. A body that mixes families keeps the fallback for the whole bank, so a bank never mixes the two rules within one panel family.
- **Compact assembly.** Panel apertures share the local one-metre microphone; cross-panel propagation delay needs a receiver pose that the element vocabulary does not carry yet.
- **Even modes.** A symmetric panel's antisymmetric mode has zero net volume velocity, so its aperture integral is exactly zero at every frequency on the panel axis. That is the intended physical result, not a missing mode: the mode radiates as a multipole that does not reach the on-axis microphone.
- **Degenerate modes.** A repeated eigenvalue leaves the mode basis inside the subspace non-unique, so the per-mode complex gain can rotate within it. The total radiated power is the stable quantity; a symmetric assembly must not assume a unique per-mode phase.
- **Signed gains.** The native kernel accepts a negative real or imaginary gain. The old non-negative validation was a velocity-only convention, not a physical constraint.
- **A face without a bank.** The pluck's mount and base are non-resonant faces with no modal bank, so their level comes from the interface-coupling estimate and the aperture supplies only the phase. A synthetic click built directly in a render kernel (`_seated_face`) has neither a bank nor an aperture and stays an energy-consistent monopole.

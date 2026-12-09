# Complex radiation contract

One-sentence responsibility: define the one complex radiation gain that a modal bank carries, how a plate surface produces it from a Rayleigh integral, and how the render kernels read it.

```mermaid
flowchart LR
  G[geometry · mode shape · solid angle] --> A[PlateAperture<br/>Rayleigh integral]
  A --> C[complex g per coordinate]
  C --> S[assemble: Σ φ_im g_i]
  S --> B[ModalBank.radiation_gain]
  B --> R[Re g · velocity + Im g · acceleration/omega]
  S --> D[R = 4π|g|²/Z0 → eta → RT60]
```

## One complex value per mode

`ModalBank.radiation_gain` is the one-metre pressure per unit modal velocity as a complex value. Its real part is the velocity-channel gain and its imaginary part the acceleration/omega channel:

\[
p_m(t)=\operatorname{Re}(g_m)\,v_m(t)
+\operatorname{Im}(g_m)\,a_m(t)/\omega_m .
\]

A real gain is the legacy velocity-only readout; it is not a special case in the kernel. A signed gain is valid: the sign belongs to the mode's radiation, not to the pickup. `ModalBank.gain_rad` and `quadrature_gain` are read-only real and imaginary views for old callers.

## Plate aperture

A rectangular plate element projects each mass-normalized mode shape to the one-metre microphone:

\[
g_i(\omega)=\rho_0 f\int_S \phi_i(\mathbf{x})\,
\frac{e^{-jk(R(\mathbf{x})-1)}}{R(\mathbf{x})}\,dS,
\qquad R=\lvert \mathbf{r}_0-\mathbf{x}\rvert .
\]

`graph/aperture.py` evaluates the integral on an adaptive Gauss–Legendre grid. The common 90-degree far-field phase is dropped, so a compact source at low \(kL\) stays in phase with the legacy model; the propagation phase across the plate is what makes the gain complex. The integral replaces the old scalar \(\sigma(ka)\) amplitude, so a mode whose net volume velocity cancels radiates much less at low frequency than an independent-lobe estimate.

## Assembly and damping

`graph/assemble.py` evaluates each participating coordinate's aperture at the assembled mode frequency and sums

\[
g_m=\sum_i \phi_{im}g_i(\omega_m).
\]

A single plate therefore keeps one gain per mode; a multi-panel assembly can cancel or reinforce. The radiation damping is derived from the same value,

\[
R_{\mathrm{rad},m}=4\pi\lvert g_m\rvert^2/Z_0,
\qquad
\eta_m=\eta_{\mathrm{struct},m}
+\frac{R_{\mathrm{rad},m}}{2\pi f_m m_m},
\]

so the radiated share can never exceed the modal damping budget. The graph uses \(4\pi\) for every assembled mode; the aperture's absolute scale is pinned by the piston limit and the rendered regression.

## Coverage

| Element | Aperture | Notes |
|---|---|---|
| `plate` (rectangular) | `PlateAperture` | mode-shape Rayleigh integral |
| `plate` (circular) | `CircularPlateAperture` | axisymmetric Bessel-family shapes |
| `wall` | `PresetAperture` | reuses the legacy complex wall aperture |
| `beam` | `PlateAperture` | 1-D bending/axial shape over the face |
| `rod` | `PlateAperture` | four bending modes and one axial mode |
| `thick_plate` | `PlateAperture` | tread bending and surface-wave shapes |
| `solid` (block) | `PlateAperture` | lumped uniform piston |
| `solid` (sphere) | `CircularPlateAperture` | lumped uniform piston |
| `porous`, `layer`, `shell`, `cap`, air elements | fallback | diagonal radiation resistance until a shape-specific aperture lands |

`tests/sensors/pbr_engine/test_radiation_coverage.py` pins this table: a new element either gets an aperture or is added to the documented fallback list.

## Boundaries and failure modes

- **Plate elements only for now.** A non-plate element has no aperture and keeps the diagonal power fallback. A mixed assembly sums the aperture coordinates and the fallback coordinates in the same complex modal gain; the fallback contributes zero phase.
- **Compact assembly.** Panel apertures share the local one-metre microphone; cross-panel propagation delay needs a receiver pose that the element vocabulary does not carry yet.
- **Even modes.** A simply supported mode with an even order has zero net low-frequency volume velocity, so its aperture gain can be many orders below the odd modes. That is the intended physical result, not a missing mode; the mode still radiates through its local lobes at high \(kL\).
- **Degenerate modes.** A repeated eigenvalue leaves the mode basis inside the subspace non-unique, so the per-mode complex gain can rotate within it. The total radiated power is the stable quantity; a symmetric assembly must not assume a unique per-mode phase.
- **Signed gains.** The native kernel accepts a negative real or imaginary gain. The old non-negative validation was a velocity-only convention, not a physical constraint.

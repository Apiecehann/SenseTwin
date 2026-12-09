# The exact-integral target

One-sentence responsibility: state the model the legacy compiler moves to when every mode's gain is its true Rayleigh integral, which families can supply it today, and what still blocks the switch.

```mermaid
flowchart TD
  M[legacy mode] --> Q{is the radiating<br/>shape tracked?}
  Q -->|yes| C["coherent<br/>pickup = the same shape at the contact<br/>gain = Rayleigh integral<br/>loss from 4π|g|²/Z0"]
  Q -->|no| D["diffuse<br/>magnitude = area-efficiency estimate<br/>phase = independent realization"]
  C --> G[one complex gain per mode]
  D --> G
  G --> B[ModalBank.radiation_gain]
  B --> R[Re g · velocity + Im g · acceleration/ω]
```

## The criterion

The gain stage owns the radiation, so the split is decided by one question: does the compiler track the mode's radiating surface shape?

- **Coherent**: yes. One shape supplies the pickup (its value at the contact) and the gain (its Rayleigh integral), so the mode's pressure is the exact integral of the motion that excited it.
- **Diffuse**: no. The compiler knows a frequency and a modal mass but not the displacement field. Its magnitude stays on the area-efficiency estimate, and it must not borrow the aperture's phase, because no shape was integrated to produce that phase.

The split is not about the pickup's statistics alone. A coherent family may still carry an approximate contact coupling; what makes it coherent is that the same shape is integrated for the pressure.

## The family contract

`physics/body/families.py` is the machine-readable copy of this table. `test_body_family_coverage.py` fails when the compiler emits a label the table does not resolve, so the migration cannot silently skip a family.

| Family labels | Face | Class |
|---|---|---|
| `plate`, `plate_<mn>`, `table`, `plate_11`, `cavity` | rectangular panel | coherent |
| `shell`, `axial_shell`, `wall_junction` | cylinder wall | coherent |
| `axisymmetric` | spherical cap | coherent |
| `floor` | circular plate | coherent |
| `air_column` | mouth piston | coherent |
| `support_heave` | rigid piston | coherent |
| `support_rock` | rigid tilt | coherent |
| `frame`, `tread_bend` | one-dimensional cosine | coherent |
| `rod_bend` | rod cosine | coherent |
| `rod_axial` | rod piston | coherent |
| `bending` | clamped-free beam | coherent |
| `contact_compliance` | contact-patch piston | coherent |
| `bend`, `axial`, `torsion`, `weyl` | none tracked | diffuse |
| `spheroidal` | none tracked | diffuse |
| `surface_wave` | none tracked | diffuse |
| `compression`, `pad_shear` | none | diffuse |

## The exact contract

For a coherent family the three uses of one mode are one number:

\[
g=\rho_0 f\int_S\phi\,e^{-jk(R-1)}/R\,dS,\qquad
R_{\mathrm{rad}}=4\pi\lvert g\rvert^2/Z_0,\qquad
\eta_m=\eta_{\mathrm{struct},m}+R_{\mathrm{rad}}/(2\pi f_m m_m).
\]

The pickup is the same \(\phi\) evaluated at the contact, so `pickup · g / m` is the modal pressure for a unit impulse. Two legacy conventions do not survive: the global `pressure_norm`, and the participation weights inside the gain. They partition excitation and radiation in the statistical model and would double-count once the gain is the integral.

The pickup's `0.5·sqrt(weight·m/local_mass)` factor is the engine's excitation scaling, not the radiation model. It is shared by every family and can stay until the excitation model is rewritten; what must not stay is a gain that encodes the same statistical partition the pickup already carries.

## What blocks the switch

- **The shell and cap high-order balance.** With the exact gain and the true lobe pickup, a struck bowl moves from `1.8 kHz` to `10.1 kHz` spectral centroid and `+11 dB` RMS, and a dish to `6.6–6.7 kHz`. The bowl's `n=6` ring already sits at `9.7 kHz`, and a point contact on the symmetry axis couples to every lobe peak (`cos(nθ_s)=1`). The exact integral then gives each lobe its full multipole radiation. This is the model's answer for a point contact, not an arithmetic error; before it can become the reference it needs either a finite-contact (patch) pickup or a measured high-frequency loss anchor.
- **The bulk block and sphere have no shape.** Substituting a piston face raises the block by `+28 dB`, which shows the assumption is wrong rather than the level. They need a real standing-wave shape or a separate incoherent render path before the exact integral can claim them.
- **The absolute reference.** Once the pickup is the shape, the coherent pressure is physical, but the fluid, granular and sliding paths were calibrated against the legacy statistical modal level. A single global microphone gain cannot preserve that mix, so the re-record needs one loudness reference for the whole engine.
- **Already migrated.** Panels, the bench and the box lid already run on the exact integral; their movement was measured and accepted in the earlier panel migration. The bench listens off its normal so its even modes survive; see [complex radiation](radiation.md).

## The migration checklist

1. Annotate every compiled mode with its face from `families.py` (`ModeRow.face`), with the gain stages still reading the legacy path. The golden must stay bit-identical at this step.
2. Replace the plate-only and area-efficiency gain stages with one face-driven stage.
3. Give each coherent family a pickup that is the same shape the aperture integrates.
4. Remove `pressure_norm` from the coherent path.
5. Give the diffuse families the independent-realization gain; they must not receive the aperture phase.
6. Run `scripts/acoustic_shift.py`, decide the re-record from the measured movement, then record the new golden.

## Tools left for the migration

- `physics/body/families.py` — the family table and its two model classes.
- `tests/sensors/pbr_engine/test_body_family_coverage.py` — keeps the table and the compiler's emitted labels in step, and pins the diffuse phase as a unit realization.
- `physics/faces.py` — the shared face vocabulary, the off-axis receiver, and `diffuse_rotation`.
- `scripts/acoustic_shift.py` — the per-canary peak, RMS and centroid movement against the stored golden.

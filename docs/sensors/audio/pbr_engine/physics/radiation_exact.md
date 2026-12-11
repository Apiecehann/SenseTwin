# The one acoustic assumption

One-sentence responsibility: state the single acoustic model every voice in the engine uses, the inputs that are allowed to be measured rather than modelled, and the audit that removes every second assumption so the golden can validate a formula rather than a mixture of assumptions.

```mermaid
flowchart TD
  subgraph SRC["one source convention — physical SI"]
    C["contact force / impulse"]
    T["tangential friction work"]
    V["volume motion / pore flow"]
    F["fluid bubble / jet"]
    R["grain collision"]
  end
  subgraph OP["one radiation operator A1"]
    S["surface normal velocity<br/>or volume velocity"]
    E["second side<br/>+ its environment"]
    A["Rayleigh integral<br/>g = rho0 omega/(4 pi) integral phi exp(-jk(R-1))/R dS"]
    P["1 m pressure<br/>p = Re g v + Im g a / omega"]
  end
  C --> S
  T --> S
  V --> S
  F --> S
  R --> S
  S --> A --> P
  P --> M["GLOBAL_MIC_GAIN<br/>the one D/A conversion"]
  M --> O["48 kHz pressure"]
  O --> G["golden + independent integral<br/>+ cross-path consistency"]
  G -.->|"a mismatch is formula or data"| A1["A1 is the only model"]
```

## Why one assumption

If one part of the engine predicts a one-metre pressure from the Rayleigh integral and another part predicts the same kind of quantity from an area-efficiency estimate or a fitted microphone gain, then a golden comparison cannot tell a formula error from the assumption that produced the number. A single assumption makes the residual attributable: the golden and the independent solutions differ only because the formula or the measured input is wrong.

The engine therefore uses one model for every voice, not one model per family or per mechanism.

## The model

1. **One pressure operator.** Every one-metre pressure is
   \(p=\operatorname{Re}(g)v+\operatorname{Im}(g)a/\omega\) with
   \(g=\tfrac{\rho_0\omega}{4\pi}\int_S\phi\,e^{-jk(R-1)}/R\,dS=\tfrac{\rho_0 f}{2}\int_S\phi\,e^{-jk(R-1)}/R\,dS\), evaluated on the true radiating surface with the face's receiver direction and, where the face has a second side, on that side at its own retarded distance.
2. **One modal normalization.** Each mode states its generalized coordinate, numeric modal inertia and SI unit through `ComponentModel.modal_inertia` or `CompiledAssembly.mode_inertia`. The existing length-referred mechanical coordinates use m and kg, and a duct uses volume displacement \(Q\) in m³ with kg/m⁴. Aperture gains are scaled once to that coordinate; no family renormalizes its own gain or hides a non-kg quantity in a `modal_mass_kg` name.
3. **One source convention.** A contact is a force on the surface, friction is a tangential force, and a fluid, pore or granular event is a volume or surface normal velocity. Source amplitudes are physical (N, N·s, m³/s), never a fitted pressure.
4. **One loss derivation.** \(R_{\mathrm{rad}}=4\pi\,\overline{\lvert g_m\rvert^2}/Z_0\), where \(\overline{|g_m|^2}\) is the far-field solid-angle mean of the coherently summed component gains, with \(\eta=\eta_{\mathrm{struct}}+R_{\mathrm{rad}}/(2\pi f m)\). Body and graph paths use this same directional mean, never receiver pressure squared. A live one-sided aperture is evaluated over the full sphere; only an aperture that cannot be retargeted keeps the documented receiving-value fallback. There is no second radiated-share normalization.
5. **One receiver convention.** `RECEIVER_DISTANCE_M = 1` m, free field, direction defined by the face. Every pressure-per-force formula carries this distance explicitly, for example \(p/F=\rho_0A/(4\pi m\,\mathrm{RECEIVER\_DISTANCE\_M})\); it is a fixed engine constant, not a new public API. A side's environment is a boundary condition of that face — a rigid plane in contact images it, a cavity suppresses it — not a per-path gain or solid-angle factor.
6. **One unit conversion.** `GLOBAL_MIC_GAIN` converts pascal at the one-metre microphone to digital full scale. It is the only free level, and every voice shares it.

A measured material property, a measured source spectrum, a measured boundary condition and a single global calibration of the conversion are inputs to this model, not alternative models. A number that rescales a predicted pressure until it matches a recording is a second assumption and is removed.

## Allowed inputs

`physics/assumption_audit.py` is the machine-readable register. Each entry states the role and why it is not a second assumption: the one unit conversion, a physical time constant, a simulation-side rate, measured material data, a measured source spectrum and measured control inputs. A new free number must be registered there with a role and a provenance, or the guard test fails.

## The audit

`tests/sensors/pbr_engine/test_single_assumption.py` scans the engine for the tokens that identify a removed second radiation assumption. Every stage has landed, so `MIGRATION_ALLOWLIST` and the scan are empty: the two-class split, the fallback gain, its normalization, the port mask, the wall normalization, the area-efficiency estimate and the slide pressure calibration are gone. Phase-free processes (pore jets, fluid shear/bubble streams, granular beds, fracture cascades) are registered separately in `STATISTICAL_SOURCES`: they are a statistical source class at the same one-metre receiver, not a second radiation operator, because the engine does not solve the Navier-Stokes or contact equations at the vortex, bubble or grain scale. Only independently scheduled random events use independent phase expectations and add expected powers; tracks sharing one event retain coherent phase and add as waveforms. The source scheduler owns this distinction, not a per-sample RSS rule.

## Migration stages

| Stage | Change | Result |
|---|---|---|
| S0 | Register the assumption and the second assumptions still present. | A new second assumption cannot be added silently; the golden is untouched. |
| S1 (landed) | Every code path in the body compiler carries a physical face and the one aperture gain; the two-class split, the fallback gain, the port mask and the wall normalization are gone. The kernel is the free-field \(4\pi\) one, not the baffled \(2\pi\) Rayleigh form. | The modal pressure is one formula for every family. |
| S2 (done) | Contact, direct wave, volume sources, slide and joint sources are expressed as physical sources through the same operator. The slide edge/rolling share, the joint mount, the joint mechanism, the granular bed, the patch and the captive paths all read the receiver aperture on the one free-field 4 pi scale. | The direct, pore and skin field names are physical amplitudes, not fitted gains. Fluid voice gains are the S3 target. |
| S3 (landed) | Fluid, granular and soft sources keep their statistical nature: pore jets, fluid shear/bubble streams, granular beds and fracture cascades are registered phase-free sources at the same one-metre receiver. | These sources cannot be resolved from Navier-Stokes or contact equations, so they are a statistical class, like a porous layer, not a second radiation model. |
| S4 (landed) | `golden_v4.npz` is recorded from the unified surface paths and verified by the independent face quadratics, cross-path tests and the v3 movement ledger. | The golden validates the one formula; the fluid/granular statistical sources are outside the ten canaries. |
| S5 (landed) | A thin face carries a second side and one environment per side; the kernel sums the sides, the power is a solid-angle mean in the far field, and a face without a back keeps its exact arithmetic. A compiled face states an environment where the object's role fixes it: an enclosed panel states the cavity behind it, and the table object states `free`, because its legs are support junctions rather than a baffle and both faces of its top see open air. | The operator can express the \(2\pi\) image and the free dipole without a global constant; the assignment is a statement about the object, not an inference from its geometry. |

The full-space pressure scale \(\rho_0\omega/(4\pi)\) and full-space power credit \(Z_0/(4\pi)\) use the same \(4\pi\) convention. An authored event's credited work is \(\sum_iP_i/f_s+\sum_jE_j\), where discrete impacts contribute energy and sustained/continuous tracks contribute power divided by sample rate. Budget, gain, float32 conversion, finite-value checking and final clipping share one public group/assembly/timeline pipeline, including the direct public `group_impact` entry.

The solid angle is part of the operator, not a calibration. A face that is not mounted in an infinite rigid plane radiates into full space, so its one-metre pressure is the \(4\pi\) integral; the \(2\pi\) Rayleigh form is the half-space special case, which the `blocked` environment now states explicitly as an image source. Using \(2\pi\) pressure with \(4\pi\lvert g\rvert^2/Z_0\) damping was the one place where the operator was not self-consistent; the environment resolves it per side instead of per engine.

A resolved surface that cannot be given a defensible physical shape is modelled as a physical basis or source, or removed; it is not kept as an independent magnitude with a unit phase. A phase-free process is registered in `STATISTICAL_SOURCES` with its reason instead of being forced into a per-event model the engine cannot solve.

## Golden policy

The stored golden is a regression pin, not an anchor for the assumptions. It is recorded after the stages that feed its canaries have landed; the previous golden is a movement reference only. The conversion stays at its recorded value; when the operator changes, every voice moves by the same formula, and the canaries that the change does not touch stay within 0.02 dB of `golden_v3`. A later recalibration against a measured reference must scale every canary by the same factor; a per-path rescale is not allowed.

Formula validation does not rely on the golden alone. Each face family has an independent dense quadrature, and equivalent physical paths must agree: the same contact work through an impact, a slide or a joint, and the same volume source through a direct and a dipole path.

## Tools

- `physics/assumption_audit.py` — the allowed inputs, the removed second assumptions and the statistical-source registry.
- `tests/sensors/pbr_engine/test_single_assumption.py` — the guard and the single registered conversion.
- `tests/sensors/pbr_engine/test_body_gains.py` — a compiled bank against an independent quadrature for every face family.
- `tests/sensors/pbr_engine/test_two_sided_radiation.py` — the second side, the environments, the solid-angle weights and the far-field power.
- `scripts/acoustic_shift.py` — per-canary peak, RMS and centroid movement before a re-record.
- `scripts/acoustic_golden.py` — record or check the canary baseline.


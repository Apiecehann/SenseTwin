# The one acoustic assumption

One-sentence responsibility: state the single acoustic model every voice in the engine uses, the inputs that are allowed to be measured rather than modelled, and the audit that removes every second assumption so regression can validate a formula rather than a mixture of assumptions while listener evaluation remains independent of the one-metre reference.

```mermaid
flowchart TD
  subgraph SRC["one source convention — physical SI"]
    C["contact force / impulse"]
    T["tangential friction work"]
    V["volume motion / pore flow"]
    F["fluid bubble / jet"]
    R["grain collision"]
    ANCHOR["required physical source anchors"]
  end
  subgraph OP["one retargetable radiation operator A1"]
    S["surface normal velocity<br/>or volume velocity"]
    E["second side<br/>+ its environment"]
    A["Rayleigh integral<br/>true source-to-receiver geometry"]
    P["p = Re g v + Im g a / omega"]
  end
  C --> S
  T --> S
  V --> S
  F --> S
  R --> S
  S --> A --> P
  E --> A
  F --> ANCHOR
  R --> ANCHOR
  ANCHOR --> P
  P --> LISTEN["true microphone poses<br/>static retarget or per-sample native input"]
  LISTEN --> M["GLOBAL_MIC_GAIN<br/>the one D/A conversion"]
  M --> O["48 kHz listener pressure"]
  A --> REF["1m reference gain<br/>independent source-domain power + regression"]
  REF --> META["budget metadata"]
  REF --> G["golden_v10 unchanged reference<br/>double equivalence + independent integral"]
  O -.->|"a reference mismatch is formula or data"| A1["A1 is the only model"]
```

## Why one assumption

If one part of the engine predicts a one-metre pressure from the Rayleigh integral and another part predicts the same kind of quantity from an area-efficiency estimate or a fitted microphone gain, then a golden comparison cannot tell a formula error from the assumption that produced the number. A single assumption makes the residual attributable: the golden and the independent solutions differ only because the formula or the measured input is wrong.

The engine therefore uses one model for every voice, not one model per family or per mechanism.

## The model

1. **One pressure operator.** Every resolved modal surface uses
   \(p=\operatorname{Re}(g)v+\operatorname{Im}(g)a/\omega\), with
   \(g=\tfrac{\rho_0\omega}{4\pi}\int_S\phi\,e^{-jkR}/R\,dS=\tfrac{\rho_0 f}{2}\int_S\phi\,e^{-jkR}/R\,dS\), evaluated on the true radiating surface at the actual receiver position and, where the face has a second side, on that side at its own retarded distance. The historical formula factors out the one-metre propagation term to write \(e^{-jk(R-1)}/R\); that is a reference normalization, not an intermediate listener signal. Direct and compact sources use the same geometry through source strength, \(1/R\) amplitude and \(R/c_0\) delay.
2. **One modal normalization.** Each mode states its generalized coordinate, numeric modal inertia and SI unit through `ComponentModel.modal_inertia` or `CompiledAssembly.mode_inertia`. The existing length-referred mechanical coordinates use m and kg, and a duct uses volume displacement \(Q\) in m³ with kg/m⁴. Aperture gains are scaled once to that coordinate; no family renormalizes its own gain or hides a non-kg quantity in a `modal_mass_kg` name.
3. **One source convention.** A contact is a force on the surface, friction is a tangential force, and a fluid, pore or granular event is a volume or surface normal velocity. Source amplitudes are physical (N, N·s, m³/s), never a fitted pressure.
4. **One loss derivation.** \(R_{\mathrm{rad}}=4\pi\,\overline{\lvert g_m\rvert^2}/Z_0\), where \(\overline{|g_m|^2}\) is the far-field solid-angle mean of the coherently summed component gains, with \(\eta=\eta_{\mathrm{struct}}+R_{\mathrm{rad}}/(2\pi f m)\). Body and graph paths use this same directional mean, never reference or microphone pressure squared. A live one-sided aperture is evaluated over the full sphere; only an aperture that cannot be retargeted keeps the documented receiving-value fallback for source-domain damping. There is no second radiated-share normalization.
5. **One reference convention and independent listener geometry.** `RECEIVER_DISTANCE_M = 1` m, free field, direction defined by the face, remains the legacy source-domain reference. Every reference pressure-per-force formula carries this distance explicitly, for example \(p/F=\rho_0A/(4\pi m\,\mathrm{RECEIVER\_DISTANCE\_M})\); it is a fixed engine constant, not a listener pose or a new public API. Listener pressure is evaluated directly at true microphone poses. Resolved modal surfaces and compact sources share the standard moving-receiver equation \(R=\lVert x_s(\tau)-x_r(t)\rVert\), \(\tau=t-R/c_0\), with endpoint-clamped source sampling and explicit non-convergence errors; a negative emission time clamps only the source pose, while the receiver remains at its current absolute time. The fixed-point fallback brackets distance with the source-only speed bound \(V_s<c_0\); receiver speed does not enter the bracket or rejection condition. A positive distance root remains valid when \(R>c_0t\). Within each channel, Python serially materializes listener/context/cache-dependent inputs and submits them through the generic synchronous `sdt_pbr_run_jobs` ABI, the sole production export. Static microphones supply one fixed retargeted gain per mode with internal stride `0`, while moving microphones supply per-sample gain tracks with internal stride equal to the sample count; oneTBB tasks never call Python. A side's environment is a boundary condition of that face — a rigid plane in contact images it, a cavity suppresses it — not a per-path gain or solid-angle factor.
6. **One unit conversion.** `GLOBAL_MIC_GAIN` converts pascal at each output receiver to digital full scale. It is the only free level, and every voice shares it. The one-metre render and listener render are separate outputs of the same source model, not successive stages.

A measured material property, a measured source spectrum, a measured boundary condition and a single global calibration of the conversion are inputs to this model, not alternative models. A number that rescales a predicted pressure until it matches a recording is a second assumption and is removed.

## Allowed inputs

`physics/assumption_audit.py` is the machine-readable register. Each entry states the role and why it is not a second assumption: the one unit conversion, a physical time constant, a simulation-side rate, measured material data, a measured source spectrum and measured control inputs. A new free number must be registered there with a role and a provenance, or the guard test fails.

## The audit

`tests/sensors/pbr_engine/test_single_assumption.py` is the guard for the radiation-assumption contract. The removed second assumptions include the two-class split, the fallback gain, its normalization, the port mask, the wall normalization, the area-efficiency estimate and the slide pressure calibration. Phase-free processes (pore jets, fluid shear/bubble streams, granular beds, fracture cascades) are registered separately in `STATISTICAL_SOURCES`: they are a statistical source class, not a second radiation operator, because the engine does not solve the Navier-Stokes or contact equations at the vortex, bubble or grain scale. Their source-domain amplitudes retain the one-metre reference for budget/regression, while listener projection requires declared physical anchors. Only independently scheduled random events use independent phase expectations and add expected powers; tracks sharing one event retain coherent phase and add as waveforms. The source scheduler owns this distinction, not a per-sample RSS rule.

## Migration stages

| Stage | Change | Result |
|---|---|---|
| S0 | Register the assumption and the second assumptions still present. | A new second assumption cannot be added silently; the golden is untouched. |
| S1 (landed) | Every code path in the body compiler carries a physical face and the one aperture gain; the two-class split, the fallback gain, the port mask and the wall normalization are gone. The kernel is the free-field \(4\pi\) one, not the baffled \(2\pi\) Rayleigh form. | The modal pressure is one formula for every family. |
| S2 (done) | Contact, direct wave, volume sources, slide and joint sources are expressed as physical sources through the same operator. The slide edge/rolling share, the joint mount, the joint mechanism, the granular bed, the patch and the captive paths all read the receiver aperture on the one free-field 4 pi scale. | The direct, pore and skin field names are physical amplitudes, not fitted gains. Fluid voice gains are the S3 target. |
| S3 (landed) | Fluid, granular and soft sources keep their statistical nature: pore jets, fluid shear/bubble streams, granular beds and fracture cascades are registered phase-free sources using the same one-metre source-domain reference. | These sources cannot be resolved from Navier-Stokes or contact equations, so they are a statistical class, like a porous layer, not a second radiation model. Spatial listener projection requires physical anchors and is covered by the separate stage-3 plan below. |
| S4 (landed) | `golden_v4.npz` is recorded from the unified surface paths and verified by the independent face quadratics, cross-path tests and the v3 movement ledger. | The golden validates the one formula; the fluid/granular statistical sources are outside the ten canaries. |
| S5 (landed) | A thin face carries a second side and one environment per side; the kernel sums the sides, the power is a solid-angle mean in the far field, and a face without a back keeps its exact arithmetic. A compiled face states an environment where the object's role fixes it: an enclosed panel states the cavity behind it, and the table object states `free`, because its legs are support junctions rather than a baffle and both faces of its top see open air. | The operator can express the \(2\pi\) image and the free dipole without a global constant; the assignment is a statement about the object, not an inference from its geometry. |
| Stage-3 spatial listener | Resolved modal surfaces retarget directly to true microphone poses. Within each channel, Python serially materializes fixed gains with internal stride `0` for static microphones and per-sample gain tracks with internal sample-count stride for moving microphones before submitting `sdt_pbr_run_jobs`; oneTBB tasks never call Python. Direct/compact sources use true source-to-microphone geometry, and statistical sources require anchors. | Listener audio is independent of the one-metre waveform. The generic native ABI and oneTBB dispatch are implemented; see [recorded acceptance](../regression.md#onetbb-refactor-recorded-acceptance) and canonical [verification status](../regression.md#verification-status). |

The full-space pressure scale \(\rho_0\omega/(4\pi)\) and full-space power credit \(Z_0/(4\pi)\) use the same \(4\pi\) convention. An authored event's credited work is \(\sum_iP_i/f_s+\sum_jE_j\), where discrete impacts contribute energy and sustained/continuous tracks contribute power divided by sample rate. Source-domain budget accounting and listener output are independent. Public group/assembly/timeline paths apply gain, float32 conversion, finite-value checking and final clipping to their own outputs; each listener channel uses its own energy/credit check with the same limiter.

The solid angle is part of the operator, not a calibration. A face that is not mounted in an infinite rigid plane radiates into full space, so its reference and listener pressures use the \(4\pi\) operator at their respective receiver positions; the \(2\pi\) Rayleigh form is the half-space special case, which the `blocked` environment states explicitly as an image source. Using \(2\pi\) pressure with \(4\pi\lvert g\rvert^2/Z_0\) damping was the one place where the operator was not self-consistent; the environment resolves it per side instead of per engine.

A resolved surface that cannot be given a defensible physical shape is modelled as a physical basis or source, or removed; it is not kept as an independent magnitude with a unit phase. A phase-free process is registered in `STATISTICAL_SOURCES` with its reason instead of being forced into a per-event model the engine cannot solve.

## Golden policy

The stored `golden_v10` is a regression pin, not an anchor for the assumptions. The spatial-listener work itself did not re-record it; later reviewed physics corrections measured the movement from v9 before upgrading. The conversion stays at its recorded value; when the operator changes, every voice moves by the same formula, and untouched canaries must remain unchanged. A later recalibration against a measured reference must scale every canary by the same factor; a per-path rescale is not allowed.

Formula validation does not rely on the golden alone. Each face family has an independent dense quadrature, and equivalent physical paths must agree: the same contact work through an impact, a slide or a joint, and the same volume source through a direct and a dipole path. The spatial listener is omnidirectional and free field: it adds no room reverb, occlusion or absorption, leaves the online Log-Mel algorithm unchanged and gives `RobotSourceSlot` no sounding path. The real desktop 562 Hz load-removal measurement remains pending by user decision.

## Tools

- `physics/assumption_audit.py` — the allowed inputs, the removed second assumptions and the statistical-source registry.
- `tests/sensors/pbr_engine/test_single_assumption.py` — the guard and the single registered conversion.
- `tests/sensors/pbr_engine/test_body_gains.py` — a compiled bank against an independent quadrature for every face family.
- `tests/sensors/pbr_engine/test_two_sided_radiation.py` — the second side, the environments, the solid-angle weights and the far-field power.
- `scripts/acoustic_shift.py` — per-canary peak, RMS and centroid movement before a re-record.
- `scripts/acoustic_golden.py` — record or check the canary baseline.

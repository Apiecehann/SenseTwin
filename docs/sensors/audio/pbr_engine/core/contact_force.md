# Measured contact preload

## Interval loads

The full-spectrum contract separates equilibrium evidence from time-integrated loads. For each one-way pair and original physical interval $I$, resolve traction $\mathbf t$ on side A in one frame about a fixed point $O$. Match the measured linear impulse (N s) and angular impulse (N m s).

$$
\int_I\int_{\Omega_c(t)}\mathbf t\,dA\,dt=\mathbf J_N,\qquad
\int_I\int_{\Omega_c(t)}(\mathbf x-O)\times\mathbf t\,dA\,dt+
\mathbf K_{\rm couple}=\mathbf K_{N,O}.
$$

Count any independent couple once. Sum subdivisions before comparison. Preserve the application region, event times, coordinate transforms and provenance of estimated distributions. These constraints leave local traction and work underdetermined. The [local solve](../physics/coupled_evolution.md#distributed-contact) must also satisfy the constitutive law. Report both impulse residuals and reject incompatible trials while keeping the original one-way input. Standalone and two-way cases solve each reaction once without imposing a duplicate measured load.

### Distributed trial evidence

```mermaid
flowchart LR
    P[Material overlap and candidate motion] --> C[Local elastic and sliding histories]
    H[Committed material paths] -->|replay on refined cells| C
    C --> Q[Weighted forces, work and heat]
    Q --> G{Energy and optional measured wrench checks}
    G -->|pass| T[Reversible candidate]
    G -->|fail| H
    T -->|accept| H
```

The standalone physics trial follows a rectangular material chart shared by a pair. Preserve its identity across contact record renumbering. Replay immutable motion on the overlap when the mesh or footprint changes. New area begins without shear memory. Removing loaded area or changing partners requires a resolved unloading trajectory first. A zero-pressure edge carries zero recoverable energy, since the two elastic shear stresses are bounded separately by pressure times their directional friction coefficients. Sliding converts only irreversible travel into heat.

Each interval supplies polynomial material motion, a fixed orthonormal contact frame and a relative velocity map for all generalized coordinates. Linear unilateral compression and two independent elastic sliders describe an orthotropic interface. Partition time at polynomial contact roots and slider transitions, then integrate smooth pieces by Gaussian quadrature. Transpose the same relative map for generalized loading. Refine the material cells against changes in local impulses, work and storage. The caller must seed the chart finely enough to expose geometric features and refine the supplied motion and force sampling for the desired structural response.

The same time samples provide Legendre moments of generalized force over the whole trial for structural projection. The projection order controls quadrature on each smooth piece. Split trials at the required projection boundaries and check convergence separately for nonpolynomial response kernels. Root isolation covers the supplied polynomial motion. Events missing from that representation require a refined motion proposal.

For measured trials, compare the resulting traction moments with the signed pair totals about the world origin. Record independent couple work separately using its conjugate angular motion. The coordinator owns the motion iteration, the separate couple energy balance and reversible publication. The standalone trial verifies a candidate distribution and cannot infer the missing geometry or identify a unique distribution from load evidence alone.

## Static evidence

One-sentence responsibility: define the engine-independent evidence contract for static contact loads measured before an impact, without importing Newton, physics or render.

```mermaid
flowchart LR
    RAW["Newton raw contact snapshot"] --> ADAPT["audio adapter<br/>contact manifold → support port"]
    ADAPT --> PRE["MeasuredContactPreload<br/>port loads · window · provenance"]
    PRE --> OBS["CausalSceneObservation.group_preloads"]
    OBS --> GATE{"complete measured evidence?"}
    GATE -->|"yes"| USE["measured preloads"]
    USE --> DIAG["external force and moment residual diagnostics"]
    GATE -->|"no"| REJECT["reject sustained-contact group"]
```

## Purpose

A sustained contact's tangent stiffness depends on its static normal load, not on the strike impulse that follows. `MeasuredContactPreload` carries stable pre-impact load evidence derived from Newton's solved contacts. It is required for sustained-contact group compilation in both authored and automatic modes. Missing evidence rejects that group; analytic statics is removed. Telemetry without sustained-contact evidence remains on the two-body path.

The contract names support ports rather than Newton shapes. The audio producer owns the geometric association between one or more contact-manifold points and a scene's physical support port; core only declares the resulting evidence. The legacy adapter supports the authored port vocabulary. Automatic mapping is narrower: rigid point and area contacts only, with line/ring auto mapping explicitly unsupported.

## Contract roles

A measured preload statement identifies the support port pair each load belongs to, the window's integrated wrench and duration, and the provenance needed to trace it back to the simulation capture. Captured samples are instantaneous forces in N and moments in N·m; integration over actual control durations gives N·s and N·m·s, and division by total window duration gives the average force in N and moment in N·m used by group physics.

The statement is immutable evidence. Core does not solve contact equilibrium, infer missing loads, classify a strike, or decide modal stiffness from it.

## Coverage is all-or-none

When a group supplies measured preload evidence, the evidence must cover every load-carrying support contact in that group. Unknown ports, duplicate entries, non-finite or non-positive supporting loads, and incomplete coverage are invalid. A partial measurement is never completed with analytic values, because that would mix two physical sources without saying which contact was observed.

There is no analytic fallback. Missing measured evidence rejects a sustained-contact group rather than deriving reactions from member weights and declared boundary loads.

### Automatic-mode evidence

Automatic mode requires a coherent preload window for every event it renders with sustained contacts. A window is one uninterrupted run of complete control-step captures for the same world and contact state, ending no later than the event time. Every port-pair load in that window comes from the same capture interval, and its event-time `GroupObject` poses come from the event's own sampled frame. Missing captures, mixed windows and incomplete contact coverage are errors rather than invitations to extrapolate or blend sources.

The portable artifact stores the raw control-step contacts and both pose associations; the window is derived after world selection. `capture_sequence` may jump by many solver substeps between control steps without creating a capture gap, while `sample_index` and control-end time must remain consecutive. Window publication is atomic: if any required contact is absent, unresolved or unsupported in any selected capture, no partial set of preloads is emitted.

The producer aggregates Newton manifold points by canonical port pair and preserves the measured force and moment resultants. Captured wrenches are instantaneous solved samples, not control-duration impulses; a window summary must not reinterpret one sample as acting for the whole control step. Window continuity uses each following capture's own duration: `after.time_s == before.time_s + after.duration_s`, so variable-duration batches remain contiguous. The production solver's contact force and moment are referred to the contact midpoint; no COM moment translation is applied. It does not rebalance resultants against weight, scale them to a target load, or move load between contacts. Object-object holds and external kinematic support contacts both require provenance and window coverage, but have different roles: internal member-member preloads set junction stiffness only, while external-support reactions alone enter group equilibrium. Ignored ground and transient collisions participate in neither. Residuals use external reactions only and remain diagnostics, never correction inputs.

```mermaid
flowchart LR
    CAP["complete control-step captures<br/>instantaneous solved wrenches"] --> WIN["coherent pre-event window"]
    POSE["control-step end poses<br/>sampled for the event"] --> FRAME["event-time GroupObject frame"]
    WIN --> LOAD["measured pair wrenches<br/>no redistribution"]
    LOAD --> OBS["automatic observation"]
    FRAME --> OBS
    OBS --> USE["internal loads → junction stiffness"]
    OBS --> EQUIL["external reactions → group equilibrium"]
    EQUIL --> DIAG["external force/moment residual diagnostics"]
```

## Residuals diagnose model mismatch

Group statics compares the measured resultant force and moment with the resultant expected from member weights and declared boundary loads, using the complete three-dimensional `contact − external` wrench. The residual is reported as a diagnostic: it can expose an unmodelled external load, an incorrect contact-to-port association, a capture outside the stable window, or solver noise. Grounded groups lack a complete external free-body boundary, so their zero residual placeholders are marked unevaluated rather than balanced.

A residual does not authorize statics to rescale or redistribute the measured loads. The measured loads remain the stiffness inputs, while the residual states how far the observed contact state is from the declared free-body model.

## Boundaries and failure modes

- A measured preload is not a `ContactRecord` and carries no strike impulse or pulse shape.
- The producer selects a stable pre-impact window; a transient contact peak is not static preload evidence. Automatic windows use control-step captures rather than the legacy solver-substep ring.
- Automatic mode has no analytic fallback and never redistributes Newton loads; incomplete evidence is an error. Internal member-member resultants are stiffness inputs, not external reactions, and only external-support resultants enter equilibrium residuals.
- The contract has no Newton dependency and no knowledge of CUDA, Warp, solver substeps or body-pose capture.
- A measurement whose group, interval or support-port identities do not match the authored contact set is rejected.
- The formal desktop 562 Hz load-removal measurement remains pending; this contract does not claim that measurement or change its status.

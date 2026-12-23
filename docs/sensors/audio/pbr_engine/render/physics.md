# Rendering physics

## Continuous propagation target

For a fixed linear segment $\dot x=Ax+Bu$, differentiate $e^{-As}x(t+s)$ and integrate over $0\le s\le h$ to obtain

$$
x(t+h)=e^{Ah}x(t)+\int_0^h e^{A(h-s)}Bu(t+s)\,ds.
$$

Only zero input permits unconditional free advancement. For a held input the integral is $h\varphi_1(Ah)Bu$, where $\varphi_1(z)=\sum_{k\ge0}z^k/(k+1)!$ also covers singular generators. For piecewise smooth known loads split at changes and refine Gauss quadrature within segments. For feedback solve unknown port forces together with the response at the same nodes. Subdivide or use a joint implicit solve if coupling prevents convergence.

$$
(\Phi_2,d_2)\circ(\Phi_1,d_1)=(\Phi_2\Phi_1,\Phi_2d_1+d_2).
$$

Compose the state transition $\Phi$ and forced increment $d$ in time order when skipping unrequested windows. At a nonlinear event restore the last valid state and resolve the transition. Expand requested pressure from saved modal and filter states, preserving moving emission positions, in-flight arrivals, texture history and the Mel overlap. A fixed tail duration cannot establish silence. Compare delayed and moving-source windows against complete chronological rendering, including an intervening input and long quiet decay.

## Regression units

```mermaid
flowchart LR
    Pressure[Physical pressure in Pa] --> Samples[Unclipped float32 Pa]
    Samples --> Energy[Acoustic energy and credit checks]
    Samples --> Levels[Legacy listening gain for headroom and dBFS]
    Pressure --> Playback[Legacy listening gain before float32 rounding]
    Playback --> Golden[Historical PCM comparison]
```

Physical energy integrates squared pressure directly. Historical listening tests use 0.186 full scale per pascal. Apply this scale before testing headroom and before selecting active frames. The exact playback baseline requires the original rounding order. Compare its samples using pressure before conversion, and independently verify the delivered pressure against that same signal rounded to float32.

## Particle sources

```mermaid
flowchart LR
    P[PBF relative motion and impulse] --> W[Wall collision and shear]
    P --> F[Surface splash and flow]
    F --> B[Entrained bubbles share splash work]
    G[Wall contacts] --> S[Representative grain statistics]
    G --> D[Resolved bead impacts and rolling]
    W & F & B & S & D --> C[Independent reference fit within observed ranges]
    C --> E[Seeded excitations and carried pressure tails]
    E --> R[Signed one metre pressure]
    R --> A[Realized radiated energy]
    C --> N[Nominal yields by event]
    E --> N
```

For each interval use mean relative velocity during impulse transfer. Dissipative normal and tangential work come from opposing impulse projections. Rolling uses separately measured resisting angular impulse and angular velocity. A shared loss bound rejects duplicate work. Slosh follows successive wall and surface transfers as the liquid reverses direction. It has no extra energy source. Split measured surface impact loss by the fraction of crossing volume entrained as air, a modeling assumption that requires validation.

Pool work at a common time before sampling. Keep physical grain radius independent of solver parcel size. For each mechanism, independent observations supply the acoustic yield, events per joule and paired distributions of ringing frequency and duration. Resolved impacts emit one pulse per collision. Other processes use Poisson counts. Each active batch distributes its nominal radiation yield over the scheduled excitations. A zero count excites nothing. The pressure of every tail retains its sign and timing across calls. For a compact one-metre source, integrate the square of the sum over the emitted samples and multiply by \(4\pi/(Z_0 f_s)\) to obtain joules. This includes interference within the realization. Count the result once before receiver propagation, including blocks with tails alone. The event history gives nominal yields separately. It cannot establish measured radiation, mechanical storage, or a closed work balance for these empirical models.

The model uses empirical bubble spectra because [Langlois et al.](https://research.cs.cornell.edu/Sound/bubbles/bubbles.pdf) show geometry-dependent departures from isolated spherical resonance. [Farin et al.](https://www.ipgp.fr/~mangeney/farin-etal-jgr-2018.pdf) motivate separating normal grain motion from shear. Neither study supplies a calibration for these systems. Independent recording identifiers and observed operating ranges are necessary checks. The caller must verify recording independence and matching fluid, wall, geometry and contact regime. No real acoustic validation is implied.

This file records the formulas used by `render/` when it turns compiled plans and observations into pressure. The renderer is a synthesis layer: it does not re-derive contact laws, but it does apply radiation, gating and reduced-mass transfer. Code is authoritative for every discrete filter and branch.

## Signed work on a shared modal bank

The isolated CPU reference measures work for sources acting on one physical bank. It runs outside live rendering. A source contributes signed work \(\sum_m F_{s,m}\Delta q_m\) during each held interval. Opposing forces can exchange work through an already moving bank even when their sum vanishes.

```mermaid
flowchart LR
  F[Generalized forces by source] --> S[Sum by mode and divide by modal mass]
  S --> A[Advance common state once per interval]
  Q[Prior displacement and velocity] --> A
  A -->|Common displacement increments| W[Accumulate work by source]
  F --> W
  A --> E[Bank storage, radiation and internal loss]
  A -->|Carry state through every interval including silence| Q
  E --> B[Check balance at every prefix]
  W --> B
```

Each window starts its cumulative ledgers at zero. Relative to opening storage, the storage change plus modal radiation and internal loss equals the sum of source work within numerical error. Radiation belongs to the bank and enters this balance once. A silent span applies zero force for its full duration, allowing storage to decay before the next drive.

## Direct listener pressure

For microphone \(k\), resolved modal pressure is calculated at that microphone's true world pose:

\[
p_k[n]=\sum_m\left(\operatorname{Re}g_{m,k}[n]\,v_m[n]
+\operatorname{Im}g_{m,k}[n]\,a_m[n]/\omega_m\right).
\]

For a moving microphone, \(g_{m,k}[n]\) is the complex Rayleigh projection recomputed from the resolved surface and the microphone pose at sample \(n\). A static microphone uses one fixed retargeted gain per mode. Within each channel, Python materializes both forms serially, resolving listener `ContextVar`, registered-source and component-cache dependencies before native submission. Fixed gains retain stride `0` and sample tracks retain sample-count stride as internal layouts. The generic synchronous `sdt_pbr_run_jobs` ABI executes listener and bank work; TBB tasks consume prepared native inputs and never call Python. Prepared bilateral-friction banks may reuse component projections within their prepared render's lifetime without changing those layouts.

A direct or compact source is evaluated from its source strength and the standard moving-receiver geometry:

\[
p_k(t)=\frac{A(t-R_k/c_0)}{R_k},\qquad
R_k(t)=\lVert\mathbf x_s(\tau)-\mathbf r_k(t)\rVert,\quad
\tau=t-R_k/c_0.
\]

The source is sampled at \(\tau\), while the microphone is sampled at the current time \(t\). Negative \(\tau\) clamps only the source position track; compact strength outside its recorded interval is zero. The shared solver's bisection fallback uses \(D_{\rm now}/(1\pm V_s/c_0)\) with source-only \(V_s<c_0\), so a fast receiver is not rejected for source supersonicity.

The physical renderer returns finite float32 sound pressure in pascals for both reference and microphone channels. Peaks above one pascal survive unchanged. The one-metre reference supports independent source diagnostics. Each listener uses its own geometry. Automatic pairwise audio uses the object-level modal ledger and needs no reference render for microphone readout.

```mermaid
flowchart LR
    Source[Source mechanics and energy accounting] --> Reference[One-metre reference pressure]
    Source --> Receiver[Pressure at microphone pose]
    Receiver --> Samples[Unclipped pressure in Pa]
    Reference --> Samples
    Samples --> Acquisition[Microphone acquisition]
    Samples --> Playback[Optional playback gain and PCM clipping]
```

## Modal pressure

For a compiled bank the pressure is the modal superposition

\[
p[n]=\sum_m\left(\operatorname{Re}g_m\,v_m[n]
+\operatorname{Im}g_m\,a_m[n]/\omega_m\right),
\]

where \(v_m[n]\) is the modal velocity, \(a_m[n]\) the modal acceleration
and \(g_{m,k}[n]\) the complex radiation gain at microphone \(k\). On the native pole state
\(z=re+j\,im\) the two channels are \(v=re-q\,im\) and
\(a/\omega=-2q\,re-(1-q^2)im\) with \(q=\gamma/\omega\), so a real \(g_m\) is
the legacy velocity-only readout and a complex \(g_m\) carries the coherent
surface phase. Rigid impacts add the native Hertz/Hunt–Crossley pulse and the
early panel-front terms from `physics/impact`; joint mechanisms add local
rubbing and panel radiation.

## Native block execution

The final native dispatcher partitions independent modal work into fixed \(K=8\) mode blocks; the final block contains the remainder. A block owns private double-precision state and readout partials; jobs within a wave do not share mutable audio or energy buffers. The compiled scheduler width is \(P=8\), and scratch admission limits a wave to

\[
B=\min(8,\mathit{remaining\_blocks},\mathit{scratch\_admission}).
\]

For microphone channel \(k\), each block \(b\) contributes a partial \(p_{b,k}[n]\). The committed result is the ascending-index sum

\[
p_k[n]=\sum_{b=0}^{N_b-1}p_{b,k}[n],
\]

so task completion order cannot change accumulation order. Energy, summary and checkpoint jobs use the same ordered partial/commit policy over their respective scalar outputs. The default scratch budget is 256 MiB; when admission is insufficient, the dispatcher takes a deterministic serial fallback rather than changing the mathematical result.

This is a double-precision mathematical-equivalence policy, not a bitwise requirement: serial, scheduled and fallback results must satisfy analytic/reference tolerances and physical invariants. Ordinary canaries separately use the current pinned golden as an exact regression gate. The synchronous batch publishes no audio, energy, summary or checkpoint result if any descriptor fails, and the lowest failing descriptor index wins. Python has already serialized listener/source materialization within each channel before submission, and native tasks never call Python.

## Group render

A group plan carries one contact set per interval group, and its pressure is the linear sum of their complete, unfinalized modal superpositions,

\[
p[n]=\sum_g\sum_m\left(\operatorname{Re}g_m^{g}\,v_m^{g}[n]
+\operatorname{Im}g_m^{g}\,a_m^{g}[n]/\omega_m^{g}\right).
\]

Each prepared group contributes an ordered bank job reading the shared compact pulse and derivative tables through the generic native batch; the unprepared Python path retains its existing quadrature evaluation. An event whose two ports are in one group drives the signed difference of the pair rows; an event split across two groups drives each side with its own sign. A group with no in-band mode has an empty modal sum. That silence suppresses only the group's modal pressure, not the event's direct radiation.

The direct term is a property of the contact and its force history, not of the bank reading it, so it is evaluated once over the clip's events rather than once per group. It therefore remains present when every group bank is silent. Per-event collision inputs come from both endpoint ports' element materials and dimensions, `GroupObject` mass, curvature and static flag; an unsupported capability raises explicitly instead of inferring a contact shape.

## Automatic-contact observations

Render consumes the automatic producer's observation through the same group and event boundaries; it does not classify Newton contacts or reconstruct contact evidence. On the legacy hold/preload path, object-object holds and external-support evidence select sustained contact sets, coherent measured preloads select their static loads, and event-time sampled `GroupObject` frames place ports and radiating faces for interval-group compilation. The pairwise path instead compiles each measured impact as an isolated event-time graph and each friction producer segment as a frozen bilateral graph. A member pose sample comes from its event's control-step end state, separately from the pre-step pose association of solved contact evidence. When an impact falls between captured frames, render interpolates that event-time sequence: position is linear and rotation follows the shortest-arc SLERP. Pairwise friction supplies explicit member pose tracks for its producer segment, which update radiation geometry while measured traction and the frozen graph's modal traction maps remain in the same assembly/group frame.

For \(F\) ordered frames and \(B\) group members, one event-time lookup costs \(O(\log F)+O(B)\). An exact sampled time returns the captured frame unchanged. Otherwise the adjacent frames are located by binary search, the fraction is computed on the absolute capture clock, and each matching member is rebuilt with interpolated pose while retaining its physical metadata. Frames must contain the same members; duplicate exact samples and events outside the captured interval are rejected. An absent rotation is treated as identity only for interpolation, so a member can acquire orientation between a pose without rotation and one with rotation. This interpolation changes event placement only: it does not move pre-step contact evidence, retime events or interpolate friction producer tracks.

```mermaid
flowchart LR
    EVENT["measured impact time"] --> EXACT{"exact captured frame?"}
    EXACT -->|"yes"| SAME["captured event-time frame"]
    EXACT -->|"no"| BRACKET["binary-search adjacent frames<br/>O(log F)"]
    BRACKET --> POSE["matching members<br/>linear position + shortest-arc SLERP<br/>O(B)"]
    POSE --> GRAPH["isolated event-time impact graph"]
    SAME --> GRAPH
    EVIDENCE["pre-step solved-contact evidence"] --> CONTACT["contact geometry and preload<br/>unchanged"]
    FRICTION["explicit friction pose tracks"] --> RADIATION["friction radiation geometry<br/>unchanged"]
```

```mermaid
flowchart LR
    AUTO["automatic producer<br/>holds · supports · preloads · event-time frames"] --> OBS["core observation"]
    OBS --> GROUP["legacy interval-group compilation"]
    OBS --> EVENT["legacy transient event path"]
    OBS --> PAIR["pairwise isolated impact and segment graphs"]
    GROUP --> MODAL["legacy complete-clip modal sum"]
    PAIR --> LEDGER["object/modal-group energy ledger"]
    EVENT --> DIRECT["legacy direct radiation once"]
    MODAL --> BUDGET["Legacy signed sum and pressure diagnostics"]
    DIRECT --> BUDGET
    LEDGER --> PRESSURE["pose-aware modal pressure"]
    PRESSURE --> MIC["microphone pure readout"]
    LEDGER --> META["modal_energy per owner"]
    click OBS href="../core/README.md"
    click GROUP href="../physics/contact_groups.md"
    click PAIR href="../physics/contact_groups.md#pairwise-continuous-friction"
    click LEDGER href="README.md#automatic-pairwise-modal-energy-ledger"
```

Automatic mode supplies measured loads directly from instantaneous solved-wrench samples: there is no analytic statics fallback, no control-duration impulse reinterpretation and no redistribution of Newton wrenches. Internal member-member preloads set junction stiffness only; external-support reactions alone enter equilibrium residuals. Residuals diagnose mismatch without changing the drive. Rigid point/area contacts are the only automatic mapping; line/ring auto mapping, dynamic robot reaction and soft/VBD contacts are unsupported. Transient collisions never enter static pre-resolution. The [automatic contact model](../physics/contact_groups.md#automatic-production-contact-model) owns production rules.

The CPU end-to-end test carries synthetic control-step captures through runtime save, artifact load, automatic application and the legacy group renderer for both a member-member hold and an external-support side-load case. It checks finite float32 pressure and the legacy final pressure budget; it is not verification of the modal ledger. The [current verification layers](../regression.md#verification-layers) own automated checks, and the pending physical 562 Hz load-removal measurement remains separate.

## Legacy interval boundaries and complete-clip summing

Legacy hold start and end times partition the clip into half-open intervals. An event at a boundary belongs to the interval beginning there. Each interval group renders a complete, unfinalized clip; the renderer sums those buffers sample by sample, preserving the old group's decaying tail alongside the new group's excitation. No interval group applies gain, float32 conversion, finite-value rejection or normalized PCM clipping.

```mermaid
flowchart LR
    OLD["old interval group<br/>complete unfinalized clip"] --> SUM["samplewise linear group sum<br/>no per-interval limiting"]
    NEW["new interval group<br/>complete unfinalized clip"] --> SUM
    EV["boundary event"] -->|"belongs to new interval"| NEW
    SUM --> DIRECT["+ direct radiation once per clip"]
    DIRECT --> BUDGET["Report contact credit and energy"]
    BUDGET --> FINAL["Finite float32 pressure in Pa"]
```

The shared group, assembly and timeline finalizer counts continuous friction work and discrete impact energy once. It reports contact credit using the full-space factor

\[
\mathrm{credit}_i=\frac{Z_0}{4\pi}P_i+
\frac{Z_0f_s}{4\pi}\sum_jE_j\delta_{ij},
\qquad
\mathrm{credited\_work\_j}=\frac{\sum_iP_i}{f_s}+\sum_jE_j,
\]

and converts the independent one-metre reference pressure samples to joules with \(4\pi\sum p_{1m}^2/(Z_0f_s)\). Listener energy and input credit are diagnostics. The group switch transfers no modal state between intervals. Summing complete clips keeps the old tail audible.

## Object-level modal energy ledger

The automatic pairwise path accounts for energy at each independent radiating modal owner. For owner \(o\), signed port work changes modal vibration energy, while radiation resistance and physical damping remove energy:

\[
\frac{dE_{\mathrm{vib},o}}{dt}=P_{\mathrm{port},o}-P_{\mathrm{rad},o}-P_{\mathrm{loss},o},
\qquad
P_{\mathrm{rad},o}=\sum_m R_{\mathrm{rad},om}v_{om}^2.
\]

Integrate radiative and material loss power separately. A bilateral contact applies opposite forces. Its two work contributions depend on the respective displacements and can have different magnitudes or the same sign. Contacts sharing one group share one owner ledger. A shared bench has one ledger. The uncalibrated direct friction branch is unsupported.

Automatic friction may decompose a shared frozen bank into per-source forced modal states \(u\), evaluate source-specific pose/readout gains, and sum the resulting pressures coherently. The energy audit still aggregates \(u\) by stable bank identity using the frozen radiation resistance and damping. If pose-dependent far-field resistance is introduced later, the ledger must model branch-specific resistance and cross-terms rather than silently reusing the frozen-resistance audit.

### Physical direct impact radiation

Prescribed loads drive modal motion and direct pressure without a modal reservation. For a compact direct source the full-space emission over the observed samples is

\[
D=\frac{4\pi}{Z_0 f_s}\sum_n p_{1m}[n]^2.
\]

A prescribed event owns its direct emission separately. Generated events share a check only within the same collision pool. Overlapping direct contributions to one owner in that pool sum before squaring. The microphone still hears the signed sum across all sources. The [benchmark](README.md#sonic-collide-setup-and-full-render-benchmark) evaluates direct emission separately from the mechanical solution.

The owner balance and its streaming totals cover modal motion alone. Pressure measures direct emission but supplies no independent measurement of work into the direct source. The direct emission report and the generated collision check use the same integrated energy once each.

At a group switch, the old bank retains its modal state and continues decaying, while the new bank starts with zero modal state. Cumulative radiated and loss energy are not transferred to a new graph or reset: they remain attached to the stable physical member identity across switches and recontacts. Render reports these quantities as `modal_energy` per object, keyed by its stable modal owner.

The forced native bank uses the exact zero-order-hold transition for each modal displacement/velocity pair. For one step, with \(u=Q/m\),

\[
q_{n+1}=A_{00}q_n+A_{01}v_n+B_0u_n,\qquad
v_{n+1}=A_{10}q_n+A_{11}v_n+B_1u_n,
\]

\[
W_n=m u_n(q_{n+1}-q_n),\qquad
E_{\mathrm{vib},n}=\tfrac12m(v_n^2+\omega^2q_n^2).
\]

Radiated and nonradiative increments are \(R_{\mathrm{rad}}\int v^2dt\) and \((2m\gamma-R_{\mathrm{rad}})\int v^2dt\). The speed integral is evaluated analytically from a positive semidefinite factor of the forced quadratic, avoiding cancellation in the raw displacement/velocity coefficients. A streaming summary keeps only modal state, cumulative scalars and worst-case diagnostics; sorted cumulative-work checkpoints attribute collision intervals without full-clip work arrays. Production audits cover nonzero forcing plus a tail bounded by two RT60 periods of the slowest mode. Propagation windows use a separate conservative \(D_{\max}/c_0\) margin and never shorten that modal tail.

Object-level audits aggregate one stable bank as ordered sparse drive intervals. A silent gap allocates no zero-filled dense drive and contributes no forcing scan, but it is not discarded: the interval evaluator advances the same terminal displacement/velocity state through the gap and carries that state, cumulative work, radiated energy, loss and diagnostics into the next interval. Equivalent native sparse descriptors preserve this handoff. No interval starts again from zero state except the first, and audit results remain the sum of one continuous trajectory rather than the sum of independently restarted segment audits. Dense zero-filled and sparse interval execution must agree on signed work, input, radiated and loss energy, maximum work ratio and the two-RT60 tail within the documented double-precision parity tolerance.

### Window and state continuity

A streaming render window is half-open in absolute sample time. If window \(w\) starts at \(s_w\), pre-roll reconstructs receiver/source history from \(s_w-h_w\), while modal displacement and velocity enter from the preceding window's terminal state. The emitted core is \([s_w,\min(s_w+c_w,N))\); pre-roll samples are never emitted twice. The final output length is exactly \(N\), so any decay tail after \(N\) is discarded rather than extending the declared clip.

The state checksum hashes stable bank identities and their ordered terminal displacement/velocity values. It changes with the physical state trajectory and is reported with window count and PCM identity; it is not a hash of the whole observation or a replacement for artifact provenance. Energy summaries use cumulative cursor differences, so a window reports only newly accumulated work/radiation/loss instead of recounting earlier windows.

Forced impacts use an absent seating track as the unit-seating sentinel; an explicit track is accepted only when it is unit. This preserves the forced dynamics without allocating a clip-length all-ones seating buffer.

The native forced bank is the production authority for forced-ZOH validation and coefficients. CPU coefficient generation is an explicit accelerator/reference path, and Warp consumes those coefficients without an implicit host synchronization. CPU and native reject non-finite modal inputs, forcing and initial state; derived angular frequency, damping, resistance and every generated coefficient must also be finite. Warp checks every supplied coefficient plus forcing and initial state without a host readback, and reports device-side validation failures at its existing synchronized consumption boundary (`to_host`), leaving channel launch asynchronous and transfer-free.

For a generated collision, sum the positive part of each owner's net signed modal work attributable to that collision and add its direct self-energy. Reject a total above the collision supply. A prescribed pulse can influence the trajectory on which a generated strike does work, but its work stays outside the generated allowance.

Microphone pressure remains the direct modal superposition at each true microphone pose. It does not feed back into the ledger, receive listener credit or invoke a budget-only one-metre reference render. Both reference and listener readouts preserve physical pressure. The [render contract](README.md#automatic-pairwise-modal-energy-ledger) owns the boundary, and the [physics contract](../physics/README.md#modal-group-energy-ownership) owns bank ownership and radiation resistance.

## Continuous bilateral friction

For pair source \(i\), the measured tangential impulse over one control interval gives the traction \(F_i=J_{t,i}/\Delta t\), and its dissipated work gives \(P_i=W_i/\Delta t\). Each observation source is one producer segment identified by `(source_id, segment_id)` and selects or compiles its own frozen graph. The two SI material priors, together with measured normal load and slip, set finite tangential stiffness and damping for that contact graph. Measured traction, load, slip and power tracks drive the realization; the priors do not replace those tracks with \(\mu Nv\).

An isolated source plan keeps authored holds source-oriented: matching is by unordered port pair, but the retained hold is rewritten to the source's `port_a`/`port_b` order and its normal is reversed when necessary because a contact normal drives `port_b`. A missing authored normal uses the source normal, which is already source-oriented. Contact geometry comes from the shared world/body-local contact-position adapter, so either legal geometry representation supplies the same group-space preload position.

The traction is applied to both vector contact ports. Within one group the generalized drive is the difference of the two projections, \(B_aF_i-B_bF_i\); across groups each side receives its own opposite-signed projection. The modal equations remain

\[
\ddot q_m+2\gamma_m\dot q_m+\omega_m^2q_m=Q_{i,m}[n],
\qquad
Q_{i,m}[n]=\sum_p B_{p,m}\,F_{i,p}[n].
\]

The frozen segment graph's eigenmodes carry the response through its boundary and edge coordinates. Measured traction and the graph's modal traction maps are consumed in the same frozen assembly/group frame before projection onto those modes. Explicit member pose tracks update radiation geometry without recompiling the graph, rotating traction into a member-local frame, or reducing traction to a radiation-only effect. Pressure uses the same complex velocity/acceleration readout as other modal sources. Same-owner structural branches are coherent; independent owners combine pressure according to their source coherence. The automatic pairwise path explicitly rejects `friction_direct`; impact direct radiation remains under its separate existing event-cluster allowance.

### Component radiation reuse

For source \(i\), component \(c\) contributes its full coordinate Rayleigh projection \(G_{c,k}[n,f]\) through the assembled mode block \(R_{c,fm}\). For a static listener, the fixed-geometry readout applies a retained-window gate \(a_i[n]\), which is one inside the source's local active-plus-decay output window and zero outside it:

\[
g_{m,k}[n]=a_i[n]\sum_{c,f}R_{c,fm}\,G_{c,k}[n,f].
\]

Each `PreparedFrictionRender` owns a component cache keyed by immutable authored component identity, the exact frequency array and exact local receiver coordinates, with aperture object identity as the fallback. Cached projections are read-only and retained by strong references for that prepared render's lifetime; there is no global or cross-render cache. With a static listener and fixed components, \(G_{c,k}\) is computed once and its fixed modal readout is reused only where \(a_i[n]=1\). A mixed group caches its static components while moving components evaluate retarded `gain_track` over the same retained local window. A moving microphone keeps per-sample evaluation because every component's local receiver coordinates change; its window includes the output tail and at most \(D_{\max}/c_0\) earlier retarded pose history rather than full-clip geometry.

The native continuous recurrence begins at the first active drive sample: all earlier drive samples and the initial oscillator state are zero, so skipping that prefix leaves the retained samples unchanged. Production reference, moving-listener and static-listener renders retain the RT60 decay tail; fixed static-listener readout is reused across that local output window. Explicit full-track diagnostic helpers retain the earlier active-span gate. Sliced per-sample gains use the sliced sample count as their stride, while fixed gains retain stride `0`.

This fixed-geometry reuse changes neither the native stride contract nor the zero gains outside the active span. The cache stores radiation projections only, never forces, modal state, pressure or events. Silent component apertures return correctly shaped zero static and track projections. The [render contract](README.md#component-radiation-cache) owns the lifetime and channel boundary, and the [physics contract](../physics/README.md#component-radiation-caching) owns projection identity.

On the legacy/statistical pressure-budget path, the source's credited work is \(\sum_n P_i[n]/f_s\), counted once across both bodies and all of its branches. Per-source listener geometry credit is summed before the shared finalizer; the bilateral response never creates a second energy allowance. Automatic pairwise sources instead update their modal owners' signed-work, vibration, radiated and loss ledger and create no listener credit or budget-only reference render.

### Material-pair pressure calibration and allowance

The geometry cache retains material-pair geometry. Physics compiles the slide plan for each measured run using its friction coefficient and load. The plan supplies pressure calibration and click and structural power shares. The run's measured power modulates only its own emission.

For pair \(i\), let \(c_{\mathrm{pair},i}\) be the compiled pressure calibration in \(\mathrm{Pa}/\sqrt{\mathrm{W}}\), and let \(s_{\mathrm{click},i}\) and \(s_{\mathrm{struct},i}\) be its click and structural power shares. The texture branch has pressure calibration

\[
c_{\mathrm{tex},i}=c_{\mathrm{pair},i}
\sqrt{(1-s_{\mathrm{click},i})(1-s_{\mathrm{struct},i})},
\qquad
\eta_{\mathrm{tex},i}=\frac{4\pi c_{\mathrm{tex},i}^2}{Z_0},
\]

where \(Z_0=\rho_0c_0\). The expected radiation for an active fragment with measured work \(W\) is \(\eta_{\mathrm{tex},i} W\).

For one realization, integrate only the owned source samples of each fragment at one metre. Filter context supplies random stations for convolution and carries no work or emission. [Receiver projection](README.md#non-periodic-statistical-texture) preserves delayed pressure after the source stops.

\[
R_{\mathrm{tex},i}=\frac{4\pi}{Z_0f_s}
\sum_n p_{1m,i}[n]^2.
\]

At each fragment prefix, check that the emitted energy fits the captured work over that prefix within numerical tolerance. Exceeding the plan's expected yield alone is possible for an individual realization. Receiver projections and their channel-averaged squared pressures are separate diagnostics.

### Statistical friction ledger and activity

For each stable pair and segment, accumulate active captured work, full measured work, expected radiation and realized emission. The mechanical loss and balance residual are unknown for a statistical pressure source. A difference between measured work and emitted energy cannot distinguish unmodeled storage from dissipation.

The statistical activity mask requires positive traction magnitude and sufficient sampled power, normal load and slip. Inactive rows add no held samples. The [render contract](README.md#statistical-friction-energy-and-activity) covers active-window diagnostics and the separate treatment of mechanical friction.

## Rigid contact pulse

The Python modal path excites each bank with a half-sine contact force over \(N=\lceil\tau_cf_s\rceil\) samples,

\[
u[i]=\sin\left(\frac{\pi(i+1/2)}{N}\right),
\qquad
J=\sqrt{2mE}.
\]

The impulse is clipped so the modal kinetic energy cannot exceed the event work. Each mode responds with the damped-velocity Green function

\[
h(t)=e^{-\gamma t}\left(\cos\omega t-\frac{\gamma}{\omega}\sin\omega t\right),
\qquad
\gamma=\frac{\ln1000}{T_{60}},
\]

and the direct compression wave is the normalized derivative of \(u\) scaled by

\[
\sqrt{\frac{f_sEZ_0T}{4\pi}},
\qquad
T=\frac{4ZZ_0}{(Z+Z_0)^2},\quad Z=\sqrt{\rho E_c}.
\]

## Spring latch

A moving piston face of area \(A\) radiates as a compact free-field source,

\[
p(t)=\frac{\rho_0 A}{4\pi r}a(t),
\]

with \(r=1\) m for the legacy source-domain reference and the true source-to-microphone distance for listener pressure. The face acceleration is obtained from the observed travel speed through a first-order mechanical dashpot with resistance \(R=\sqrt{mk}+c_d\),

\[
a[n]=\alpha a[n-1]+(1-\alpha)f_s\left(v[n]-v[n-1]\right),
\qquad
\alpha=e^{-R/(mf_s)}.
\]

The lid-bearing rotation is converted to tangential speed \(v_t=r_b\dot\theta\) and rendered with the compliant-rubbing kernel.

## LuGre friction

The joint LuGre kernel carries one bristle state \(z\) for the entire body. Slip and preload are interval values held constant through each sample. Refinement preserves both imposed guide travel and normal impulse, including the time of a separation. The guide and body advance together at the same internal rate.

```mermaid
flowchart LR
    D[Held guide and preload] --> C[SDT LuGre contact]
    C -->|Dynamic force| M[Full modal bank]
    M -->|Velocity and energy| C
    M --> H[Radiation highpass]
    H --> A[Lowpass before decimation]
    A --> O[Mount velocity at output rate]
```

The ordinary SDT step applies when the fastest mode has at least twelve samples per cycle. Otherwise the voice uses the smallest integer subdivision giving at least 96 steps per fastest cycle. At that resolution the SDT force coefficient's sinc factor differs from unity by at most \((2\pi/96)^2/6 < 0.001\). The body retains its actual frequencies. The bridge rejects rates that overflow the step count or make the slowest modal angle too small for the double-precision cosine recurrence. This bound controls modal sampling only. It cannot certify nonlinear stick-slip convergence or energy balance.

The refined voice filters only the measured velocity before downsampling. Its causal 48th-order Butterworth response has a corner at 42% of the output rate, at least 72 dB attenuation from output Nyquist and frequency-dependent group delay. It emits one value at each interval end. Each batch job restores the shared SDT rate before the next voice.

The sliding branch of the friction law is

\[
F=\sigma_0z+\sigma_1\dot z+\sigma_2v,
\qquad
\dot z=v-\sigma_0\frac{|v|}{g(v)}z,
\]

with the Stribeck curve \(g(v)=F_c+(F_s-F_c)e^{-(v/v_s)^2}\). The load channel is first modulated by the roughness preload

\[
F_N[n]=F_{N,0}[n]\max\left(0,1+\sqrt{\frac{s}{r}}\,\tilde r[n]\right),
\]

where \(s=\sqrt{r\,r_q}\) is the summit spacing, \(r_q\) the surface roughness and \(\tilde r\) the band-limited patch excitation. For a cork seal the roughness is divided by \(\sqrt{2\pi r_n/s}\) because independent cells add in variance around the neck.

## Cork pop

The released air column is a Helmholtz resonator with

\[
f_0=\frac{c_0}{2\pi}\sqrt{\frac{A}{L V}},
\qquad
A=\pi r_n^2,\quad L=L_n+1.7r_n.
\]

The pressure pulse is a decaying sinusoid \(e^{-\lambda t}\sin(2\pi f_0t)\) with

\[
\lambda=\pi f_0\left(\frac{ka^2}{2}+\frac{\sqrt{1.5\times10^{-5}/(\pi f_0)}}{r_n}+\frac{v_{\mathrm{jet}}}{c_0}\right),
\]

where \(ka=2\pi f_0r_n/c_0\) and \(v_{\mathrm{jet}}=\sqrt{2E_{\mathrm{air}}/(\rho_0AL)}\). The pulse amplitude is normalised by

\[
N=\frac{(2\pi f_0)^2}{4\lambda\left(\lambda^2+(2\pi f_0)^2\right)},
\]

and the initial compression front is transmitted with the area-change coefficient \(4\sigma/(1+\sigma)^2\), \(\sigma=A/A_{\mathrm{cavity}}\).

## Seated parts

At a seated stop the opposite impulse transfers only the reduced-mass share

\[
T=\frac{4mM}{(m+M)^2}
\]

into the housing, with the remainder retained by the moving part. The same factor is used for mortise stops, spring-latch seats and interference plugs. A moving piston face in a baffle is averaged over its retarded wave and its acoustic work is subtracted before the residual is handed to the flexural modes.

## Joint fixture and pluck

A seated face of dimensions \(L,W,h\) has the fundamental bending frequency

\[
f_b=\frac{\pi c_f}{2}\left(L^{-2}+W^{-2}\right),
\qquad
c_f=\frac{c h}{\sqrt{12(1-\nu^2)}}.
\]

The modal mass is \(\rho LWh/4\), the radiation resistance is \(R_{\mathrm{rad}}=Z_0A\kappa^2/(1+\kappa^2)\) with \(A=LW/4\), and the intrinsic resistance is \(R_{\mathrm{int}}=2\pi f_bm\eta(f)\). The ring decay rate is \(\gamma=(R_{\mathrm{rad}}+R_{\mathrm{int}}+R_d+2m/T_{\mathrm{relax}})/(2m)\).

A plucked cantilever uses the clamped-free roots. With \(\lambda_n=L\sqrt{\omega_n/(h c/\sqrt{12})}\), the root transfer ratio is

\[
r_n=\frac{4(\sinh\lambda_n-\sin\lambda_n)}{\lambda_n(\cosh\lambda_n+\cos\lambda_n)},
\]

so the root loss is \((m\omega_nr_n)^2/Z_{\mathrm{bench}}\) with \(Z_{\mathrm{bench}}=8\rho_{\mathrm{bench}}hc_{f,\mathrm{bench}}\). The static tip stiffness is \(k=EW h^3/(4L^3)\), and the release impulse is \(F=\sqrt{2kE}\).

A fixture bank loaded by a joint uses the Hertz tangent stiffness

\[
k_t=\left(6E^{*2}Rmg\right)^{1/3}
\]

and adds the mounting impedance \(Z/(1+(2\pi fZ/k_t)^2)\) to the modal damping, with \(Z=8\rho hc_f\). This is the single-load reference. Sustained-contact groups require complete Newton-derived measured pre-loads and report force/moment residuals; analytic statics and load redistribution are removed. The formal measurement of how removing a desktop load changes the 562 Hz decay remains pending.

A metered joint radiates through its housing face. The face area is \(A=2(LW+d(L+W))\), its gauge is \(h=\min(d,m/(\rho A))\), and its fundamental is \(f_b=\pi c_f(L^{-2}+W^{-2})/2\). The housing and slide use the same tangential work partition between bristle release, sliding loss and material damping. A fraction of stored strain alone cannot specify the fraction of total sliding work available for vibration.

Equal and opposite traction launches waves into both stocks. Under the local plane-wave approximation the power delivered to each side varies with its specific admittance. The moving panel therefore receives \(Z_\mathrm{wall}/(Z_\mathrm{moving}+Z_\mathrm{wall})\) of the available interfacial work, with \(Z=\rho c\). The remainder leaves through the support. The plate work share and aperture efficiency apply to the moving panel share. This split assumes equal contact area and neglects reflected waves.

## Sliding contact

The loaded summit has Hertz radius

\[
a=\left(\frac{3FR}{4E^*}\right)^{1/3},
\]

and the renewal corner is \(v_s=\sqrt{gL}\), \(f_c=\min(8500, v_s/(2\pi\sqrt{r^2+(2a)^2}))\), where \(r\) is the combined roughness and \(L\) the receiver span.

The radiated pressure amplitude is

\[
p_t=\sqrt{\frac{Z_0W\varepsilon}{4\pi}},
\]

where \(W\) is the transmitted work, \(\varepsilon\) the radiating fraction (reduced by porosity, raised for an open frame), and \(Z_0=\rho_0c_0\). Receiver modes use \(R_{\mathrm{rad}}=Z_0A\kappa^2/(1+\kappa^2)\) and the plate work share \(\beta_p=Z_p/(Z_p+k_d)\).

The elastic share of the stick-slip work is

\[
r=\sqrt{\frac{\mu_{\mathrm{slip}}}{\mu_{\mathrm{stick}}}},\qquad
e=\frac{1-r^2}{1-r^2+2r}e^{-\pi\eta}.
\]

A free block's top-face traction is filtered by the footprint \(\mathrm{sinc}(k_xL/2)\mathrm{sinc}(k_yW/2)\) and by the wobble \(\sqrt{s^2+h^2(k_x^2+k_y^2)/8}\).

## Panel radiation

An edge, joint, granular or captive path needs the fraction of a vibrating face's stored energy that leaves as sound. The renderer compiles the face as a flat-table modal bank and reads `physics/slide/fields.aperture_radiation`: each mode's aperture gain gives \(R_{\mathrm{rad}}=4\pi|g|^2/Z_0\), its structural loss gives \(R_{\mathrm{struct}}=2\pi f m\eta_{\mathrm{struct}}\), and the modes are weighted by the contact-corner patch filter. The old area-efficiency formula and its `panel_radiation` helper are gone, so these paths share the modal bank's own gain and loss instead of a second radiation estimate.

## Fluid basin

The basin voice derives its scales from surface tension \(\sigma\), density \(\rho\), kinematic viscosity \(\nu\), and gravity \(g\):

\[
r_c=\sqrt{\frac{\sigma}{\rho g}},
\qquad
Oh=\frac{\mu}{\sqrt{\rho\sigma r_c}}.
\]

The code evaluates a relative Ohnesorge number referenced to water; the physical form above is the one the scaling represents. The cavity radius is

\[
s=r_c\,\mathrm{clip}(Oh^{0.6},0.45,3.8)
\left(\frac{p_0}{p_0+\rho gH}\right)^{1/4.2},
\]

where \(H\) is the jet fall height; the entrained band is \(0.27s\) to \(1.38s\), the radius exponent is \(1+1.2/(1+0.5Oh)\), and the rise scale is \(0.30/(1+0.55Oh)\).

A cavity of radius \(r\) rings at the Minnaert frequency

\[
f_0=\frac{1}{2\pi r}\sqrt{\frac{3\gamma p_0}{\rho}},
\qquad \gamma=1.4,\quad p_0=101325\ \mathrm{Pa}.
\]

Its three loss channels are

\[
\Gamma_{\mathrm{rad}}=\frac{\omega^2r}{2c_\ell},\qquad
\Gamma_{\mathrm{th}}=0.4\frac{\sqrt{2.2\times10^{-5}\omega/2}}{r},\qquad
\Gamma_{\mathrm{visc}}=\frac{2\nu}{r^2},
\]

with \(c_\ell=1480\) m/s, and the emitted amplitude is proportional to \(r^{3/2}\sqrt{P}\sqrt{\Gamma_{\mathrm{rad}}/(\Gamma_{\mathrm{rad}}+\Gamma_{\mathrm{th}}+\Gamma_{\mathrm{visc}})}\). A surface pop reuses the Minnaert law with \(r=r_c\) multiplied by 1.5 for a creamy or enclosed surface and 0.76 otherwise, then by \(\max(1,(\nu_{\mathrm{cSt}}/3)^{0.28})\).

A filling vessel is a quarter-wave air column,

\[
f=\frac{c_0}{4(H(1-\mathrm{fill})+0.61R)},
\]

smoothed by the one-pole factor \(e^{-\pi c_0/(4(H+0.61R)Qf_s)}\). Liquid–wall transmission is

\[
z=\sqrt{\rho K},\qquad
T=\frac{4zZ_0}{(z+Z_0)^2},
\]

and a hemispherical radiator carries \(p=\sqrt{Z_0T/(4\pi)}\sqrt{P}\).

Film drainage detaches Rayleigh–Plateau drops of radius \(r_d=1.89r_t\) from a thread of radius \(r_t\). With \(Oh=\nu\sqrt{\rho/(\sigma r_t)}\), the pinch time is \(t_p=\sqrt{\rho r_t^3/\sigma}(1+3Oh)\), the drop work is \(W=\rho(4\pi r_d^3/3)gH\), and the capillary-wave band is centred on \(f_{\mathrm{cap}}=\sqrt{\sigma/(\rho r_t^3)}/(2\pi)\).

The diffuse bed is band-limited to \(120\) Hz and to \(650\) or \(850\) Hz scaled by \(\sqrt{2m}\), where \(m=1/(1+Oh)\) is the mobility. Slosh coupling is \(\sqrt{1-\mathrm{cup\_mix}+\mathrm{cup\_mix}\,w^2}\), and an object drop is attenuated by \(e^{-\pi d/R}\).

The shear and bubble voices are phase-free statistical sources. The SDT flow and bubble stream carries the spectrum, and `SHEAR_SOURCE_AMP`/`BUBBLE_SOURCE_AMP` set its source strength; they are not per-voice microphone gains. The engine does not resolve individual vortices or bubbles, so their source-domain amplitude uses the one-metre reference for budget and regression, in the same class as a porous layer. Listener projection instead starts from a required physical anchor and the true microphone pose. Each statistical source draws its phase before superposition. Shared events preserve their coherent response. The renderer adds signed pressure, including cancellation, across granular, liquid, slide and joint tracks. Independent zero-mean sources add in power only in expectation. The reference report integrates the realized sum separately from receiver measurements. Credit estimates for continuous and discrete work have no influence on synthesis.

## Soft deformation and fracture

The soft families use the plate bending speed \(c_f=hc/\sqrt{12(1-\nu^2)}\) and the shear speed \(c_s=c/\sqrt{2(1+\nu)}\). An open-cell foam has the local corner

\[
f_p=\sqrt{\left(\frac{c}{4L}\right)^2+
\left(\frac{1.51\times10^{-5}}{\pi h_t^2}\right)^2},
\]

where \(L\) is the stock span and \(h_t\) the throat. A fabric loop uses \(c_s/(2\pi\sqrt{Whs})\), a thin elastomer uses \(c/(4\sqrt{dh})\), and a membrane uses \(c/(4L)\).

For a compliant skin the radiated efficiency before the plate share is

\[
\eta=\frac{(1-e^{-\pi\eta_{\mathrm{mat}}})(1-\phi)}{3},
\qquad
p=\sqrt{\frac{Z_0\eta f_s}{4\pi}}\,y,
\]

where \(y\) is the outgoing wave in square-root joules. Distributed textures use the same pressure conversion with their own material and geometry efficiencies.

When a compliant skin backs onto a wall, split the excitation by the point-mobility share \(Z_{\mathrm{skin}}/(Z_{\mathrm{skin}}+Z_{\mathrm{wall}})\) before synthesis. The wall receives that fraction of the drive energy and the skin receives the remainder. Reference and spatial readouts share this partition. A split wooden stock divides crack energy equally between bulk bending and the fibre cascade in the absence of measured partition data. Fragment contacts send the direct transmission fraction to air once and split the remaining work between fragment and fixture.

A released strip radiates bending modes

\[
f_n=\frac{\beta_n^2c_f}{2\pi L^2},
\qquad
w_n=\left(\frac{f_1}{f_n}\right)^{0.65},
\]

with \(\beta=(3.142,5.22,7.30,9.39)\). Shell buckling stores \(W=\tfrac12D(0.30)^2\) per crease, \(D=Eh^3/(12(1-\nu^2))\). Avalanche energy is accumulated in joules, \(m[n]=\sqrt{f_s\sum J}\), and paper crease efficiency compares bending work density \(D/(2R^2)\) with fracture energy \(G_c\):

\[
\eta_{\mathrm{bend}}=\frac{D/(2R^2)}{D/(2R^2)+G_c}.
\]

The sheet gauge is \(h=0.080/\rho\) when no through-thickness dimension is resolved. For adhesive peel and other non-paper sheet avalanches, authored geometry supplies the radiation dimensions rather than a fixed dimensionless area. The two largest finite positive specimen dimensions, or the authored `deforming_surface` dimensions when specimen dimensions are absent, give \(A\); their square root gives \(L=\sqrt A\). With bending speed \(c_b=\sqrt{E/[\rho(1-\nu^2)]}\) and gauge \(h\), the sheet corner is

\[
f_{\mathrm{sheet}}=
\frac{1}{2\pi\left(L^2/(\pi^2c_bh)+L/c_0\right)}.
\]

The quarter-\(ka\) free-field piston resistance and the effective modal mass are

\[
R_{\mathrm{rad}}=
\frac{Z_0A(ka)^2}{4(1+(ka)^2)},\qquad
k=\frac{2\pi f_{\mathrm{sheet}}}{c_0},\qquad
m_{\mathrm{sheet}}=\frac{\rho Ah}{4},
\]

so the radiated fraction is

\[
\eta_{\mathrm{sheet}}=
\frac{R_{\mathrm{rad}}}
{R_{\mathrm{rad}}+2\pi f_{\mathrm{sheet}}m_{\mathrm{sheet}}\eta_{\mathrm{mat}}}.
\]

An absent or invalid sheet area or gauge gives \(\eta_{\mathrm{sheet}}=0\). Larger authored area lowers the corner and raises the radiated fraction; changing sheet thickness changes both the mechanical time and intrinsic loss.

### Causal packets and shared motion

```mermaid
flowchart LR
    P[Measured work] --> S[Accumulated deformation]
    T[Seeded arrivals and marks] --> S
    S -->|Surface crossings or cell ruptures| F
    P -->|Dough or wet shear| F
    P -->|Foam flow| D[Relaxing envelope and passive bandpass]
    D --> A
    S -->|Snaps or skin| F[Compact emitter delay line]
    P -->|Bed| F
    E[Sheet fracture] --> F
    F -->|Departing wave| A[Compact pressure]
    S -->|Fixture share| M[Shared velocity at contact]
    H[Fragment pulse] --> M
    M -->|Outgoing waves| R[Reflected energy]
    M -->|Velocity jumps| B[Fixture modes]
    B -->|Opening velocity| M
```

The continuous avalanche drive divides measured work between micro-snaps and an independent bed. Their work shares satisfy

\[
0.9+0.316^2=0.999856\le1,
\]

where the first term funds snap storage and the second funds the continuous bed. Each active sample adds its own work. A Poisson arrival releases a fraction of the accumulated snap storage, with the squared lognormal mark as the integrated release rate. The remainder waits for later arrivals. Discrete fracture energies are summed at each sample before forming the square-root macro drive. Splitting coincident records of the same packet leaves that drive unchanged. For compliant rubbing the signed spatial crossings select the time and polarity of a release from accumulated work. The skin and fixture receive their shares of the same packet.

Fabric, yarn, rope, hook-and-loop fasteners, cardboard folds and board scraping use the same signed renewal rule. The board draws from its own scrape work. Only the timing and sign of a net crossing matter, so even an unusually early crossing can spend at most the work since the last release. Separate strip releases still follow fracture events.

In crisp fruit, a cell cluster releases accumulated work at a seeded rupture. Wet shear receives continuous work with seeded polarity. Their respective shares \(0.96^2 + 0.28^2 = 1\) feed different material bands on one pending wave.

For dough and wet shear each draw supplies only the polarity of a packet funded by the current sample. Foam flow drives a relaxing envelope instead. Its amplitude takes a seeded polarity before entering the material bandpass. Both the envelope filter and the Butterworth bandpass have at most unit gain, so even a drive truncated at any sample cannot emit more than its input energy. The foam continues through quiet decay. Fabric, yarn, rope, fasteners, dough and wet shear radiate during active work. Cardboard folds and board scraping retain their finite tails.

Each packet-driven compact filter has one delay line in square-root energy units. A fixed spectral impulse and its orthogonal delayed component span the possible release directions. For an incoming signed packet of magnitude \(a\), the preferred direction follows its polarity. When this opposes an existing component of magnitude \(b\), rotate toward the delayed component by \(\arctan(b/a)\), choosing the polarity that reinforces that component. This empirical phase choice keeps an arbitrarily small excitation from reversing a finite wave. For the resulting unit direction \(h\) and pending wave \(x\), the forward jump \(d\) satisfies \(d^2+2d\,h^\top x=a^2\). Only the head sample departs each step. Overlapping packets change the same pending wave before emission and the tail decays through silence. The squared delay-line state represents pending output before radiation efficiency, without identifying a physical elastic store.

At the fixture pickup, use mass coordinates in which a projected velocity \(v\) carries kinetic energy \(v^2\). Each signed incident wave \(a_i\) couples through a dimensionless inertia ratio \(z_i\). The Hertz envelope distributes fragment inertia and work over the contact duration. The empirical rubbing contact matches the pickup inertia at rest and couples in proportion to its incident share of the combined incident and opening kinetic energy. For a simultaneous contact the common midpoint velocity, outgoing waves and jumps obey

\[
\bar v=\frac{v+\sum_i\sqrt{z_i}a_i}{1+\sum_i z_i},\qquad
b_i=a_i-2\sqrt{z_i}\bar v,\qquad
\Delta v_i=\sqrt{z_i}(a_i+b_i).
\]

Thus each contribution does signed work \(2\bar v\Delta v_i=a_i^2-b_i^2\). Carry free vibration between arrivals, including quiet gaps. The incident packets determine the jumps before any pressure readout or audit. The fixture projects the combined motion through one signed complex radiation gain per mode for reference and listener output. The audit retains the separate inputs for attribution.

### Auditing a soft realization

An optional replay starts a resolved, isolated observation at rest. It follows the same seeded synthesis before propagation and integrates energy on the CPU. Its explicit check can reject the realization without changing the render.

```mermaid
flowchart LR
    W[Deformation and fracture work] --> P[Available work by source and sample]
    C[Signed compact pressure by emitter] --> E[Outgoing energy]
    I[Rubbing and impact impulses] --> M[Common fixture and individual fragment states]
    M --> B[Modal balance by bank]
    M --> J[Signed work by input]
    J & E & P --> A[Passivity at every prefix]
```

Integrate each compact emitter as in [particle sources](#particle-sources). Keep coherent terms on the same surface together. Cutting stock and the board have independent supplies. Board release uses event work and scraping uses auxiliary work. Exclude unused channels and respect the sheet kernel's event timing and plate share. The shell's crease counter accumulates the same work that drives its continuous texture. It cannot independently establish recoverable storage. The empirical filters supply neither a mechanical state nor a measurement of internal losses. Their remaining allowance cannot close a mechanical balance.

Fixture and fragment poles receive velocity jumps followed by free decay. For simultaneous jumps use the mean velocity across the combined jump for each input's signed impulse work. Integrate squared velocity through each decay interval and split total damping using the bank's radiation resistance when available. Check the sum of kinetic and elastic storage and integrated damping against work on each bank. Continue mechanical decay through the window even after a finite pressure kernel cuts off. Debit the supplying mechanism once for modal work plus any separate compact emission. A receiver's directional gain and interference between different emitters have no role in this comparison. The replay covers the supplied window only and cannot infer prior storage or validate the empirical calibration.

For porcelain, check each fragment's half of the reflected work at its delayed onset. The fixture shares the other half across its impact drives. Direct transmission at each physical location feeds one pending wave through the differentiated contact pulse. Overlapping releases at that location share its state before propagation. Check these internal allocations separately from the parent fracture supply. A fragment still in flight at the end of the window cannot fund an earlier strike.

## Contact geometry inference

The authored group path does not infer a contact shape from an object or family name. It uses the two endpoint ports and event data, and raises an explicit unsupported-capability error when the declared model cannot supply the required geometry or material response.

For existing telemetry mechanisms only, when an observation omits dimensions, `render/geometry_parts.py` infers volume from mass and material density:

\[
m=\rho V,
\]

with \(V=\frac43\pi r^3\) for a sphere, \(V=\pi r^2L\) for a cylinder or wire, \(V=LWH\) for a block, \(V=\pi(r^2+h^2)t\) for a thin shell, and \(V=\pi r_f^2t_f+2\pi rht_w\) for an open vessel. The vessel wall is solved from the observed mass,

\[
t_w=\frac{m/\rho-\pi r_f^2t_f}{2\pi rh},
\]

and clamped to a positive, physically plausible gauge. Thin ceramic stock uses the fixed gauge \(t=4.5\) mm and aspect ratio \(h/r=0.28\) as a prior when no dimensions are supplied.

## Granular beds

A grain chain is modelled as parallel Hertz contacts. For \(n_c\) chains over \(n_l\) layers the normal stiffness is

\[
k=\frac{4}{3}E^*\sqrt{R}\,\frac{n_c}{n_l^{3/2}},
\]

and the tangent stiffness at indentation \(\delta\) is \(k_t=\tfrac32k\sqrt{\delta}\). The grain impact pulse is shaped by the Hertz contact time and the receiver's radiation coherence; the bed modes are then rendered through the same modal bank as other bodies.

`grain_response` combines the Hertz contact time with the acoustic and grain transits,

\[
t_{\mathrm{transit}}=\frac{2\sqrt{Lh}}{c_0},\qquad
t_{\mathrm{grain}}=\frac{2r}{c_g},\qquad
f_{\mathrm{corner}}=\frac{1}{t_{\mathrm{transit}}+t_{\mathrm{grain}}+2\tau_c}.
\]

The receiver drive partitions energy across modal weights before applying each mode's finite damped-sine response. A common forcing can produce coherent cross terms among modes. The band filter uses its response to unit white excitation to set a fixed input coefficient. Neither coefficient depends on a rendered pressure trace.

The receiver's Kirchhoff plate frequency is \(f_p=\pi c_f/(2L^2)\). Modes are selected below \(0.45f_s\) and above \(1.5/t_{\mathrm{transit}}\), then reduced to four representative frequencies.

A block compressing a bed is a parallel Hertz chain. With \(n_c\) chains over \(n_l\) layers,

\[
k=\frac{4}{3}E^*\sqrt{r}\,\frac{n_c}{n_l^{3/2}},
\qquad
\delta=\left(\frac{2.5E}{k}\right)^{0.4},
\qquad
k_t=\frac32k\sqrt{\delta}.
\]

The bonded floor mode is

\[
\omega=\pi^2c_f\sqrt{\frac{16}{3}(L^{-4}+W^{-4})+\frac{32}{9L^2W^2}},
\]

with \(k_f=m_f\omega^2\), series stiffness \(k_s=k_tk_f/(k_t+k_f)\), and frequency \(f=\sqrt{k_s/(m_{\mathrm{block}}+m_{\mathrm{column}})}/(2\pi)\). The mass transfer is \(4mM/(m+M)^2\); the air loss is \(1-e^{-Z_0\tau_{\mathrm{dec}}/(\rho h)}\).

A scattered grain uses the retarded aperture \(u^2(3-2u)\) across one diameter and the direct pressure

\[
p_{\mathrm{direct}}=\frac{\rho r^3}{2c_0m\sqrt3\,\mathrm{RECEIVER\_DISTANCE\_M}}\frac{dF}{dt},
\qquad \mathrm{RECEIVER\_DISTANCE\_M}=1.
\]

A water slap bins cavity radii

\[
r_{\mathrm{cav}}=\min(r,r_c)\left(\mathrm{Fr}\frac{\rho_g}{\rho_\ell}\right)^{1/8},
\qquad
\mathrm{Fr}=\frac{v^2}{2gr},
\]

by semitones around \(r_c\), so nearby cavities share one Minnaert mode.

## Fixed point histories

The detached CPU trial starts at declared rest and defaults to constant measured wrenches without contact storage. An explicitly supplied admissible family can vary their common envelope while preserving impulse, support and boundary loads under the same contact claims. A contact-free interval accepts only unforced decay. Live playback remains independent.

```mermaid
flowchart LR
    Evidence[Bound points, frozen ports and measured loads] --> Candidate[Fresh projected drives]
    Candidate --> Joint[Joint native motion and work]
    Prior[Same opening state] --> Joint
    Joint --> Check{All work constraints pass?}
    Check -->|Retry another allowed envelope| Candidate
    Check -->|Accepted trial drives| Replay[Native readout per microphone]
    Check -->|Ordered prescribed motion| Direct[Read sample openings]
    Prior --> Replay
    Mics[Fixed world microphones] --> Gains[Surface arrival weights in group coordinates]
    Gains --> Replay
    Gains --> Direct
    Direct --> Mix
    Joint --> Match{Every terminal state agrees?}
    Replay --> Match
    Match -->|Yes| Mix[Accumulate arrivals]
    Opening[Pending pressure per microphone] --> Mix
    Mix --> Result[Current pressure and detached future arrivals]
    Match -->|No| Reject[Discard trial]
```

Each stationary microphone receives the coherent sum of its world's banks at its resolved world pose. Replay applies [stationary point arrivals](../physics/listener.md#stationary-point-arrivals) to the accepted trajectory. Each accepted step retains future pressure independently of terminal motion. Continue through quiet steps to receive both in-flight pressure and ongoing decay. A rejected step consumes neither history. Moving trials require resolved microphone positions, including any parent motion. Without microphones the trial returns diagnostic reference audio for that world. Listener readouts never feed the next mechanical state.

Stationary point pressure uses the listener clock starting at zero. Ordered observations expose the velocity and acceleration at each sample opening under the current force. The separate trial replay returns each interval's closing state, one sample after its opening. Recover the opening from the preceding closing state with acceleration corrected for the change in held force. At a span boundary use the transferred mechanical state directly. A force starting from rest at an exact integer travel distance therefore produces zero velocity at arrival and its first full interval response one sample later.

Each measured point acts on both members with opposite signs. The authored vector port supplies the reference elastic pickup. For physical rectangular plates and free-edge disks with point ports, evaluate bending at the measured position in the opening local frame. A disk uses the in-plane projection and rejects points beyond its rim. Its tilt and yaw coordinates measure rim travel, so angular pickup divides by the radius. Rigid coordinates receive the free couple and the moment of the contact offset from the port. Normal force and its moment remain separate from sliding force, rolling and spin. Several shape pairs can share one source row without sharing work credit.

```mermaid
flowchart LR
    Point[Measured point] --> Local[Local face projection]
    Local --> Shape[Change in bending from reference port]
    Point --> Arm[Moment about port]
    Shape --> Pickup[Assembled pickup]
    Arm --> Pickup
    Port[Reference pickup] --> Pickup
```

An unclaimed bilateral point uses only its measured compressive normal force and the corresponding moment arm. Its frozen assembly, point identity and current substep must agree with the port mapping. Classification may arrive later and has no path into the drive. Friction-owned points already include the normal component once. The trial requires vector traction on both members and cannot project a one-sided external support.

Every physical assembly advances once per interval, including undriven decay. A trial retains one frozen modal basis per world and member set. Missing or ambiguous ownership and changes of basis require a new physical mapping before the trial can continue.

### Moving point histories

Opt in from the first interval with measured source and microphone tracks in the same fixed group frame. Supply every component placement and every receiver position through the closing boundary of each completed substep. Adjacent intervals must agree at their shared boundary. Missing tracks and discontinuities reject the trial. The mechanical assembly remains fixed.

```mermaid
flowchart LR
    A[Accepted modal replay] --> E[New emissions]
    S[Component tracks] --> E
    E --> F[In-flight intervals]
    H[Prior verified intervals] --> F
    F --> G[Moving point arrivals]
    R[Current microphone tracks] --> G
    G --> P[Pressure]
    G -->|Trailing wave still pending| N[Next verified intervals]
```

Retain an interval only until its trailing wave has reached each receiver from every surface node. Continuous subsonic receivers cannot cross back through that wave. Rejection leaves the previous intervals available for retry. This readout changes neither force selection nor mechanical energy.

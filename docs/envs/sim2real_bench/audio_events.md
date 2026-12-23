# Bench Audio Events

The Bench audio-event boundary owns generic contact-derived impact and activity decisions for scripted collection and preview. The contact driver combines these decisions with measured work for physical rendering.

```mermaid
flowchart LR
  ENV["Bench environment<br/>pre-step body COM twists<br/>raw contact points and normals"] --> OBS["canonical contact-pair observer<br/>stable pair identity · causal evidence"]
  OBS --> STATE["shared pure causal state machine<br/>ARMED / APPROACH / LATCHED per pair"]
  STATE --> IMPACT["contact impact events<br/>time · energy · source · pair · closing · slip"]
  STATE --> ACTIVITY["relative motion diagnostics"]
  OBS --> DIAG["compatibility diagnostics<br/>force_n · speed_m_s"]
  COLLECT["Bench collector"] -->|"advance and capture"| ENV
  PREVIEW["Bench preview"] -->|"advance and capture"| ENV
  IMPACT --> COLLECT
  ACTIVITY --> COLLECT
  IMPACT --> PREVIEW
  ACTIVITY --> PREVIEW
  DIAG --> COLLECT
  DIAG --> PREVIEW
  IMPACT -. "optional export" .-> JSON["impact_events_json"]
```

## Responsibility And Authority

The canonical observer turns raw contact evidence into a stable, task-independent pair stream. Contact points belonging to the same canonical pair contribute evidence to one state lane; their ordering or multiplicity does not create independent impact identities. The observer introduces no held-object, grasp, character, finger-group or other task-semantic special cases.

The shared state machine is the sole authority for contact-derived impact and activity. It consumes only current and past observations, so a later sample cannot revise an earlier decision. Collection and preview adapt and persist its outputs but do not own detection logic. The existing `force_n` and `speed_m_s` channels remain available as compatibility diagnostics and do not decide impact or activity.

The mug-hanging, A02 pill counting, and A04 spatula scraping tasks use the shared physical contact path for contact audio. Task-authored events remain a separate explicit event source for other tasks.

## Incoming Connections

Current contacts and approach history share the same rigid-body motion calculation. The observer specializes cross products for individual three-dimensional vectors and reuses the first cross product within each quaternion rotation to reduce per-contact work while preserving the order of arithmetic.

The Bench observer samples pre-step body motion and contact geometry once per simulation step. In parallel the Newton recorder captures solved impulses and motion at every rigid solver step, including internal subdivisions. At the control boundary Bench checks the expected solver-step count and combines collider work by task pair and solver interval. An incomplete capture fails. The impact observer uses the simulation clock. Each sample uses the time context `context.time_s + sub * dt`. The observer evaluates relative motion at each contact point: the normal component supplies candidate closing speed, and the tangential component supplies slip activity. A positive contact is required before a closing candidate can produce an impact. The impact gate uses occupied positive-load contact and the closing candidate; the `0.25 N` contact-force threshold is not an impact gate and applies only to continuous slip activity.

A first positive-load contact can appear abruptly without a preceding zero-load contact row. The observer therefore retains each world's most recent `0.25 s` of pre-step body pose and twist history and evaluates that history at the current contact point and normal. For the first-touch candidate it considers only past samples strictly later than the previous positive-load sample, when one exists, and takes their maximum closing speed; with no history it uses the current closing speed. This lookup is current/past-only, never reads future samples and does not rely on force delta. When contact rows are absent, unoccupied/zero samples advance the approach-candidate expiry; missing arrays supply no sample.

After observer enablement, each world's first supplied sample is the episode initial baseline. That sample is not written to approach history, and its detector closing is forced to zero while slip and activity still use measured motion. Existing contact therefore establishes state silently and cannot emit an impact, even when measured closing is high. Normal causal history and detection resume with the second supplied sample; missing arrays still supply no sample.

Collection and preview drive the same environment advance and capture path and consume the same observer outputs. When requested, the optional impact-event export receives the already-authoritative impact records; it does not observe contacts or classify events independently.

## Outgoing Connections

The driver stores the collection audio seed or the fixed preview seed of 42. Replay requires this archive revision and uses its seed unless a caller requests a new realization. Training extracts causal features from the same mix.

```mermaid
flowchart LR
  N[Each rigid solver step] --> W[Pair work by solver interval] --> Driver
  O[Simulation-step impact observer] --> Driver
  Driver[Seed and pair evidence] --> I[Pair strikes]
  Driver --> F[Pair slip, rolling and spin work]
  I --> P[Independent PBR voices]
  F --> P
  P --> S[Impact and friction stems]
  S --> M[Linear sum] --> T[Training and preview]
```

Outside the [A04 graph](#a04-graph-binding), each pair and mechanism derives a reproducible seed from the archived realization, pair identity and mechanism. Each voice spans the episode so that gaps preserve decay. Strikes use measured positions. Continuous voices use the first active contact as a fixed radiation anchor, preserving causal placement without reconstructing an unobserved body trajectory. Rolling uses surface travel and spin uses equivalent tangential travel. Work remains measured in each case. The ceramic sweep models an open cup on a fixed hardwood support or the table. Where detailed geometry is unavailable the adapter estimates an equivalent solid from mass and material density and uses a representative wooden tabletop. Render metadata records these approximations.

On the simulation-step cadence, with sample time `context.time_s + sub * dt`, the boundary returns contact impact events with time, energy, source, pair identity, closing speed and slip, plus pair-relative tangential slip activity. Collection uses them in its existing driver and audio-synthesis path; preview uses them in its existing contact-driver and report path. The optional `impact_events_json` sidecar carries the same impact records for inspection and downstream analysis.

Compatibility force and speed diagnostics continue to their existing consumers. They are descriptive channels only: changing either channel cannot create, suppress or retime an impact, and cannot activate a stable silent contact.

## Causal Pair State

Each canonical pair owns one causal state lane. `ARMED` enters `APPROACH` after observing pair-relative closing speed of at least `0.05 m/s`, even before contact exists. `APPROACH` retains that candidate's peak closing speed and waits for the first positive contact. `LATCHED` records that the pair has emitted its impact for the current contact cycle.

```mermaid
stateDiagram-v2
  [*] --> ARMED
  ARMED --> ARMED: closing below 0.05 m/s
  ARMED --> APPROACH: pair-relative closing at least 0.05 m/s
  APPROACH --> APPROACH: awaiting first positive contact
  APPROACH --> ARMED: no positive contact and closing at most 0.02 m/s for 0.25 s / clear candidate
  APPROACH --> LATCHED: first positive contact and candidate peak at least 0.05 m/s / emit one impact
  LATCHED --> LATCHED: sustained contact or force spike
  LATCHED --> ARMED: relative normal speed at most 0.02 m/s for 0.08 s
```

Closing motion is tracked before contact; positive contact is the emission gate, not the start of approach tracking. The first positive contact observed in `APPROACH` emits one impact immediately when the candidate peak is at least `0.05 m/s`, then latches the pair. When that first contact appears abruptly, its candidate peak comes from the bounded per-world look-back, falling back to current closing when no history exists. While no positive contact has been observed, closing speed at or below `0.02 m/s` for `0.25 s` clears the candidate and returns the pair to `ARMED`, so a later low-speed contact cannot reuse a stale approach peak. A later force spike while latched cannot emit another impact. LATCHED rearm requires the pair-relative normal speed to remain at or below `0.02 m/s` for `0.08 s`; this `0.08 s` interval applies only to LATCHED rearm. Force does not need to return to zero, and contact loss alone does not rearm a latched pair.

There is no global `0.12 s` cooldown. Independent pairs retain independent state, so one pair cannot suppress another pair's qualifying impact. Multiple contact points on one pair still share the pair's single latch.

## Activity And Compatibility

Under positive contact, activity is the maximum of the pair-relative tangential slip score and the pair-relative angular speed score. The slip score keeps its `0.025 m/s` threshold and `0.15 m/s` scale. The rolling score uses a default relative angular speed threshold of `0.002 rad/s` and scale of `0.04 rad/s`, so `0.008 rad/s` maps to `0.2`. Pure rolling can therefore drive activity even when contact-point tangential slip is approximately zero. A stable contact with neither relative sliding nor relative angular motion remains silent even if global entity speed is nonzero; this is generic relative-motion behavior and introduces no held-object semantics.

The shared state machine owns activity diagnostics. Authored activity may amplify an existing motion score. It supplies no energy to contact synthesis.

The latch suppresses duplicate impacts while friction may continue through the same substep. With only simulation-step data, the observer estimates compression work from current normal force, the elapsed sampling interval and a linear stop from the approach speed. A first sample with no measured interval has no work estimate and contributes zero drive. Archived driver events retain their supplied energy. Send both kinds of evidence to the [PBR engine](../../sensors/audio/pbr_engine/README.md#contact-synthesis).

## Distributed contact

Approved A04 migration beyond the point binding below. Preserve surface geometry, frames, material estimates, texture realization, contact pairing and gaps in the drive. The [Newton constraints](../../sim/physics.md#contact-impulse-evidence) alone cannot identify local traction. Reconstruct the patch from geometry, constitutive properties and material history, marking inferred inputs. Keep physical width fixed through refinement and test structural convergence beyond the five- and twelve-mode baselines.

```mermaid
flowchart LR
    D[Pair history and surface motion] --> P[Moving patch]
    P --> L[Local compression, stick, slip and separation]
    L --> W[Impulse and work checks]
    W -->|Accepted| H[Committed material history]
    H --> P
    W -->|Incompatible| R[Restore and report residuals]
```

For traction $\mathbf t$ on A, integrate the two material velocities over the moving patch. Passive contact with stored energy $U_c$ and dissipation $Q_c$ satisfies

$$
\int_I\int_{\Omega_c(t)}\mathbf t\cdot(\mathbf v_A-\mathbf v_B)\,dA\,dt+\Delta U_c+Q_c=0.
$$

Audit independent couples separately if present. Check opposing slip with zero resultant and positive heat, partial sticking, edge release, grazing and multiple closures within one step. Track residual storage through separation and verify history transfer under remeshing, retry and chunk changes. Capture without reference pressure or Mel must support [independent replay](../../learning/visualization/README.md#offline-datasets).

## Committed drive baseline

Run `python -m sensetwin.envs.sim2real_bench.physical_capture aud_04_spatula_scrape episode.zip --seed 42` or substitute `aud_05_bimanual_ukulele_tuning`. Choose a fresh path. Use `--frames 2` for a short prefix and `--debug` for optional progress reports. A prefix carries no task success verdict.

```mermaid
flowchart LR
    S[Settled Newton scene] --> B[Opening and material estimates]
    S --> C[Scripted control]
    C --> N[Committed intervals]
    N --> D[Drive v1]
    B --> D
    C -->|State, command and outcome| D
    D --> R[Validated frame stream]
    R --> V[Offline dataset]
```

The headless baseline covers one independent world with a silent acoustic opening and empty contact history after settling. Complete runs report the native Bench task verdict. Dataset certification, including the collector's separate inter-arm mesh audit, remains with the collector. Preserve body geometry, mass centres, solver materials and scene estimates separately. Body poses use metres and xyzw quaternions. Contact impulses act on the first shape and moments refer to the world origin. Each accepted partition includes both endpoint poses and twists. For A05 retain the independent post-brake blade and shaft measurements as well. Model declarations and solver revision bind the archive to compatible software. No microphone, pressure, feature, or diagnostic stream is required. Coupled runs need additional acoustic initial conditions and joint publication before they can use independent replay.

## A04 graph binding

Use the [structural refinement check](../../sensors/audio/pbr_engine/physics/assembly_graph.md#basis-refinement) for the rectangular pieces and circular faces. The sensor sampling rate does not set the number of elastic coordinates. Hold the inferred contact extent fixed during structural refinement. Treat the surface sampling cells as estimates of the distributed loads they represent. Actual impact pressure distributions require separate contact evidence.

A04 binds read-only solver samples to the [physical graph](../../sensors/audio/pbr_engine/physics/assembly_graph.md). The two sides of each point retain their local positions and orientations. A single pair latch covers the steel heel and both tines on the source plate. The disc and target have an independent latch.

```mermaid
flowchart LR
    A[Asset dimensions and mass] --> B[Plate elements and mounts]
    B --> C[Compiled vector contact traces]
    N[Newton substeps including gaps] --> L[Pair onset detector]
    N --> F[Local texture paths and signed loads]
    N --> W[Independent signed work audit]
    L --> D[Accepted normal impulse]
    F --> R[Sliding fluctuations]
    C --> M[Prescribed modal response]
    D --> M
    R --> M
    D --> B[Combined source modal balance]
    R --> B
    M --> P[Receiver and causal Mel]
    O[Simulation observer] --> V[Independent event verification]
```

The spatula uses the authored rectangular dimensions of the wooden handle, upper tang, descending neck, heel and tines. Its 62 g mass is distributed by volume and material density, lumping rivets and lips into those parts. The neck is a folded section approximated by its developed length with common vertical motion at the joints. The beech disc uses the outer diameter and depth, authored 26 g mass and foot contact radius. The circular stoneware model flattens the rim into a uniform plate of outer radius and floor thickness. Density supplies its estimated mass. Kinematic plates can vibrate.

Joint springs, the assumed continuous grip and the four bearings per dish are empirical linearizations. The grip represents finger compliance, the joints a stiff bonded interface, the source bearings a compliant silicone foundation across the pad footprint, and the target bearings a harder tabletop. Their stiffness and dashpot values are uncalibrated engineering estimates, independent of sampled pad elevation. Steel, hardwood and ceramic loss and surface parameters come from the material catalogue. Keep [physical quarantine](penetration.md) independent of replay.

`tests/envs/test_benchmark_audio_ports.py` checks loaded points, body ownership, normal impulse and power under frame changes. The following additional checks remain acceptance gates. With fixed motion and identical friction excitation, compare pressure and final state with a [converged reference](aud05_validation.md#replacement-gates). Check recorded opening, closure, stick and slip events exactly by identity, count and order. Test roots between samples with synthetic trajectories of known crossing times. Compare port impulse (N·s) and signed work (J) to input precision. Report band energies across texture seeds separately. Keep [physical quarantine](penetration.md) independent of replay.

For the rigid evidence check, use one world frame. Let $F$ and $M$ be force and free couple on body A from B at the contact, and take relative point velocity and angular velocity as A minus B. For step duration $h$ (s), constant substep loads and midpoint velocities give

$$
J=hF,\qquad W_{pair}\simeq J\cdot(v_A-v_B)_{mid}+hM\cdot(\omega_A-\omega_B)_{mid}.
$$

Use m/s and rad/s with N and N·m. Positive work adds rigid energy. Use measured impulse directly when available. Include rotational point motion once. A compression estimate cannot replace this signed work or determine heat. Compare graph storage and loss separately under the [block balance](aud05_validation.md#replacement-gates).

## A04 solved contact drive

The graph adapter advances each pair detector through every solver substep, including silence. Only an accepted strike admits the compressing points' measured normal impulses. Each impulse is distributed uniformly over the remaining substep, rounded up to a whole number of audio samples with its integral preserved. A valid positive gap delays the drive by its traversal time and a gap that cannot close in the interval suppresses it. The estimated compression work integrates positive closing motion against the measured impulse and can include recoverable energy. The simulation observer never adds a second drive.

Sliding uses both collider-local paths with the archived seed, world and shape. A dissipating point excites a zero-mean fluctuation of the measured load from the unit-mean texture profile. This can overlap the normal strike without adding its impulse twice. Stationary paths have no variation. Pure spin texture and the acoustic effect of free couples remain unresolved. Signed work still includes the couple.

Offline graph rendering reports the sum of measured sliding, rolling and spin dissipation for the supplied friction rows. The rolling and spin subtotal identifies free couples with no direct modal drive. A stationary pure spin can dissipate energy in Newton and produce silence. Offline rendering and verified graph replay also report the [source balance](../../sensors/audio/pbr_engine/render/README.md#prescribed-moving-point-loads) by observation interval. The prescribed force model does not enforce equality between solver dissipation and modal input work. Replay without graph activation has no modal audit. Changes to the graph sources require a fresh capture for verified replay.

The adapter selects the heel or tine from the local blade footprint and interpolates planar surface traces with inverse fourth-power distance weights. It rotates opposite loads into the respective frames. A contact on a lip or rim uses the same planar approximation. Each point uses one compact path from its measured world position to the microphone. The [render session](../../sensors/audio/pbr_engine/render/README.md#prescribed-moving-point-loads) retains modal decay and pending arrivals through silence and publication retries. This is a one-way acoustic estimate. It does not solve the contact again or certify passivity.

Verified replay independently resolves the signed work of the observed task pairs from raw forces, couples and midpoint velocities in world zero. The report separates this work from the strike estimates and time-integrated squared microphone pressure. A fault marks the evidence incomplete. These measurements do not establish acoustic energy over all directions.

The legacy force and speed keys stay in existing driver artifacts for compatibility. They no longer participate in impact or activity decisions, and the removed global maximum-speed and per-pair force-scalar-difference rules are not fallback paths.

### Seed 42 graph replay

Run `python -m sensetwin.envs.sim2real_bench.run_one aud_04_spatula_scrape --seed 42 --tactile-type none --verify-a04-preview --out-dir OUTPUT` with rendering enabled. At `4120a707` the stock gripper completed the transfer in 42 s. The archive contained 4,515,328 solver points and five blade strikes. Replay matched all 2,016,000 pressure samples and the Mel observations exactly.

Reintegrate the [rigid work](#a04-graph-binding) over the 336,604 matching points in world zero and compare each component with `audio_render.json`. Normal, sliding and free-couple work were +0.006226016315 J, −0.037995099214 J and 0 J respectively. The largest discrepancy was 3.47 × 10⁻¹⁷ J. The separate sliding dissipation estimate was 0.038168901916 J. Summing the 970 modal blocks from activation through the tail gave 0.000107028083 J of input work with a maximum absolute block residual of 1.25 × 10⁻¹⁹ J.

The separate [Xense probe](penetration.md) still found 1.257 mm penetration on a 0.46 mm blade. Physical quarantine remains in force.

## Invariants

- One canonical pair has one state lane and at most one impact per armed-to-latched transition.
- Pair identity is independent of task semantics, contact-point order and contact-point count.
- Impact decisions use pre-step body COM motion and raw contact geometry, not global entity maximum speed.
- After observer enablement, each world's first supplied sample is a silent episode baseline: it does not enter approach history, detector closing is zero, and measured slip/activity still apply; normal history and detection resume with the second supplied sample.
- `ARMED` enters `APPROACH` on pair-relative closing speed of at least `0.05 m/s` without requiring contact; the first positive contact in `APPROACH` emits when the candidate peak is at least `0.05 m/s`.
- A latched pair ignores force spikes and rearms only after `0.08 s` at pair-relative normal speed at or below `0.02 m/s`.
- Rearming does not require zero force, and no global cooldown suppresses events.
- Under positive contact, activity is the maximum of the tangential slip and relative angular speed scores; pure rolling may be active at zero slip, while no relative sliding or rotation is silent, and authored `custom_activity` may only amplify above-threshold measured motion.
- `force_n` and `speed_m_s` remain compatibility diagnostics and cannot alter impact or activity.
- Collection and preview use the same observer and state-machine implementation.
- The optional impact sidecar reproduces authoritative events and cannot create a second event stream.
- Collection and preview preserve event identity when a friction interval overlaps an impact.

## Failure Modes

| Condition | Required behavior |
| --- | --- |
| An episode begins with existing contact and high measured closing | Treat each world's first supplied sample as a silent baseline: write no approach history, force detector closing to zero, keep measured slip/activity, and emit no impact; resume normal detection with the second supplied sample. |
| Multiple contact points belong to one pair | Merge their evidence into the canonical pair lane; do not emit once per point. |
| A later first positive-load contact has no preceding zero-load contact row | Reconstruct its candidate from bounded per-world history at the current contact geometry; use current closing when history is absent, never force delta. |
| Sustained contact produces a force spike | Keep the pair latched; emit no repeated impact. |
| An occupied positive-load contact has a qualifying closing candidate but force below `0.25 N` | Emit the impact; apply the `0.25 N` threshold only to continuous slip activity. |
| A stable contact moves with nonzero global speed but has neither pair-relative slip nor pair-relative angular motion | Keep activity silent. |
| Pure rolling has negligible slip and sustained relative angular speed | Report motion activity and allow friction excitation only from measured dissipation. |
| Authored `custom_activity` is positive but neither measured slip nor relative angular speed exceeds its activity threshold | Keep the authoritative activity unchanged; amplification requires above-threshold measured motion, and zero relative motion remains strict silence. |
| One pair impacts while another pair is latched or settling | Evaluate the pairs independently; apply no global cooldown. |
| A pair approaches at or above the closing threshold but has no positive contact | Remain in `APPROACH` with the candidate peak until first positive contact or candidate expiry; emit no impact while contact is absent. |
| An uncontacted `APPROACH` candidate stalls at or below the settling speed | After closing speed remains at or below `0.02 m/s` for `0.25 s`, clear the candidate and return to `ARMED`; a later low-speed contact must not reuse the stale peak. |
| Contact rows are absent while an `APPROACH` candidate is aging | Feed unoccupied/zero samples to advance expiry; missing arrays supply no sample. |
| A latched contact separates before the settling interval completes | Keep it latched until the defined normal-settling condition is met. |
| Motion or contact evidence is unavailable or invalid | Do not fabricate a qualifying event or fall back to global-speed/force-difference heuristics. |
| Compatibility force or speed diagnostics disagree with pair motion | Preserve the diagnostics for investigation without changing impact or activity. |
| Optional impact export is disabled or fails | Leave authoritative in-memory event generation unchanged; report the export failure through the existing artifact path. |
| Pair state survives an episode reset | Treat this as a lifecycle defect; pair state must not leak into the next episode. |

## Strict scripted runs

The [recording contract](README.md#recording-and-independent-replay) requires exact A04 and A05 comparisons on the same deterministic build. A05 strict replay uses the reconstructed pressure for digitization and compares the first differing sample or feature.

Preview and collection accept `--strict-audio module:factory` on `run_one`. The named local Python factory receives a settled context and returns the [liquid calibration](README.md), installed [instrument calibration](aud05.md#measured-string-audio) or [fill measurements](aud03.md#measured-fill-audio). Receiver zero must correspond to the fixed Bench microphone. Use the same factory with `strict_audio.configure` for programmatic runs. No calibration ships with the task. Omit the option for the original diagnostic workflow.

```mermaid
flowchart LR
    Preview --> Settlement
    Collection --> Settlement
    Settlement --> Bind{Supported measurement and observed receiver}
    Bind -->|Missing| Abort
    Bind -->|Available| Drive[Substep measurements]
    Drive --> Pressure[Receiver pressure]
    Pressure -->|Omnidirectional| ADC[Microphone and signed ADC]
    Pressure -->|Directional| Arrival{Single direct A05 path?}
    Arrival -->|No| Abort
    Arrival -->|Yes| Polar[Local directional pressure filter]
    Polar --> ADC
    ADC -->|Full-scale samples| Patch[Causal microphone features]
    Pressure --> Complete
    ADC --> Complete
    Patch --> Read[Read back each control interval]
    Drive -->|Archive or deep validation| Evidence[Lossless model and inputs]
    Read --> Complete[Complete successful attempt]
    Evidence --> Complete
    Complete -->|Production| Accepted[Accepted evidence]
    Complete -->|Deep validation| Replay[Fresh in-memory replay]
    Replay --> Check{Identity, timing and signal checks pass?}
    Check -->|Mismatch| Abort
    Check -->|Match| Accepted
    Accepted -->|Persistence enabled| Archive[Strict recording]
    Accepted -->|Dataset and features enabled| Dataset
```

Production checks calibration, physical constraints, timing, finite values and receiver coverage during capture. Use `--verify-strict-audio` to reconstruct physical pressure in memory and verify the microphone and features from the captured pressure before accepting the recording. Use `--no-save-strict-audio` independently to omit only the strict NPZ file. The corresponding `strict_audio.configure` options are `verify=True` and `persist=False`. Saving alone makes no replay claim.

Calibration must bind successfully before the first microphone publication. Every successful attempt checks source completion and receiver coverage. Only deep validation or a selected archive retains source trajectories. Signal histories follow the selected archive outputs and dataset features. Deep validation independently retains all signals for comparison. Online sensing continues with only the current interval and causal state when neither output nor validation needs a history. Fill replay accepts a transfer only in the control interval where its solver step ended.

The capture covers the actual completed control intervals, including headless runs. Every stored strict NPZ retains the original physical evidence. Version 2 adds four selectable outputs. Use `--strict-outputs pa adc features config` (all by default) or pass a subset as `outputs` to `strict_audio.configure`. An empty selection suppresses the archive. Omitting features also removes the microphone observation from HDF5. In-memory verification always has all four outputs.

The default microphone is `empirical_reference`. Set `--microphone-model`, `--microphone-overrides` (JSON object) and `--microphone-seed` to change the device, its settings and the repeatable noise sequence. The Python options are `microphone_model`, `microphone_overrides` and `microphone_seed`. For a directional microphone, A05 requires a single fixed direct exterior path with a known world source matching the first receiver distance. The empirical instrument supplies its equivalent piston center. Mixed arrivals and missing geometry fail before publication.

Select a first-order pattern through the device pressure fraction or pass a measured directional response as `microphone_polar` to `strict_audio.configure`. The microphone uses its local direction toward the source to select a causal filter before digitization. Filter history spans control intervals. The pressure export remains unweighted. Replay reconstructs the response from the archived source, receiver orientation and pattern and checks the path against the recorded instrument. The configuration records the resolved device, noise seed and feature dimensions.

For liquid and fill, only a complete version 2 archive supports `strict_recording.replay`. Partial exports and older direct-pressure features lack evidence for the full comparison. Physical replay tolerates floating-point roundoff. The digitizer uses the captured pressure to avoid turning a small solver difference at a quantization threshold into a different code. ADC codes, configuration identity and sample clocks must match exactly. Causal features allow floating-point roundoff.

Preview contact drivers remain diagnostics. Collection uses the observed patches directly. Each attempt starts with fresh state. The existing expert and audit determine task success independently of acoustic verification.

A liquid subscription can expose particle corrections but requires measured transfer losses, surface crossing and air entrainment evidence. A03 binds verified solver points and requires independent losses for the measured fill work. Both require independent source calibration plus propagation to the installed receiver. Unit-distance particle output cannot establish a microphone measurement. Rigid scenes require supported loaded ports, material and support response and verified work. The A04 rigid diagnostic remains quarantined. Unsupported scenes fail before strict publication.

## A04 distributed replay

Use `sensetwin.envs.sim2real_bench.aud04_continuous:build` with the offline dataset generator. This experimental one-way path starts at the settled origin. It can reject a mechanically successful drive before publishing any variant.

```mermaid
flowchart LR
    N[Accepted Newton partition] -->|Poses and twists| B[Body and collider frames]
    N -->|First settled pair wrenches| P[Static preload reconstruction]
    P -->|Initial stress and storage| C
    P -->|Balanced elastic displacement| G
    B -->|Relative material paths| C[Distributed contact]
    B -->|Moving apertures| A[Shared air on CPU or CUDA]
    C <-->|Impulse and displacement| G[Full structural graph]
    G <-->|Normal speed and reaction| A
    N -->|Signed pair impulses| T{Interval checks}
    C --> T
    G --> T
    A --> T
    T -->|Accepted| M[Passive field samples]
    T -->|Rejected| R[Discard private continuation]
```

The Newton poses prescribe the six rigid coordinates of the disc and the handle. The other tool pieces follow this reference plus their structural motion. The stationary bench fixes each dish's horizontal translation and yaw. The normal pad springs allow heave and tilt. Each plate is a thin immersed sheet with distributed gauges. The bent neck uses its developed length. The reduction omits sidewall scattering and airflow through the plate thickness.

Supported contacts are flat lower faces on dish floors and the handle on rack cradles. The foot chart uses its collision radius. Box footprints use the initial overlap in material coordinates. Contact stiffness is estimated from the series combination of the two solver stiffnesses per footprint, shear stiffness from an isotropic elastic estimate and friction from the two surface coefficients. These are estimates independent of the measured impulses.

At the settled origin each pair's measured mean force and world moment constrain a minimum elastic energy traction field over its footprint. Reject the initial estimate if tension or excess shear is required anywhere. A quasistatic loading path seeds normal and shear storage without exciting the air. The free structural coordinates balance the distributed reactions with the rigid carriers prescribed. This estimates incremental contact deflection about the captured configuration and omits independent gravitational sag. The first interval checks consistency with the opening estimate. Later intervals test the prediction independently. The same material reference and shear history persist until unloading. New contacts start from geometric overlap with zero prior shear. A loaded unsupported face, independent couple, missing chart continuation or incompatible impulse requires new evidence or a revised model. Keep the drive for diagnosis.

The offline solver compares independent time and space refinements before exposing pressure. Each physical partition retains its own impulse target, including when the acoustic time grid subdivides it. Receiver timing is relative to the first accepted opening. A failed physics trial cannot advance the stored continuation.

The default replay uses CPU air propagation. Select `sensetwin.envs.sim2real_bench.aud04_continuous:build_cuda` for CUDA air propagation across all independent trials, retries and delivery. The CPU retains adaptive contact integration and the structural solve. The [immersed sheets](../../sensors/audio/pbr_engine/physics/radiation.md#immersed-structural-sheets) exchange only the sampled nodes and reciprocal updates with the device. Both paths require the same work, impulse and convergence checks.

For each refinement direction, retain separate peak normalized differences for structural displacement, structural velocity, cumulative work and the shared air field. The largest of these determines convergence. The spatial comparison samples both solutions at the same interior quadrature points of the finer cells, including all three velocity components scaled by air impedance. This tests the whole field independently of microphone placement.

In a seed 42 capture, the three level-zero trials completed the first 1/960 s. Maximum linear and angular impulse residuals were about 6.92 × 10⁻⁸ N s and 3.49 × 10⁻⁸ N m s on the disc and 3.60 × 10⁻¹² N s and 1.73 × 10⁻¹² N m s on the front cradle. The normalized time error was 0.49 and the spatial error was about 1,101 against a limit of one. The finer trial reported 1.73 × 10⁻¹⁰ J of interface slip and a signed balance residual of 5.03 × 10⁻¹⁸ J. Spatial convergence and a compatible full episode remain unverified. This comparison alone cannot authorize microphone publication.

### Spatial diagnostic

Run `python -m tests.envs.benchmark_aud04_air DRIVE` on a current one-frame seed 42 scrape capture. The benchmark warms both backends, then replays the first partition with the increasing penalty on three grids. It compares structural motion, final fields, energy, work, impulse residuals and spatial decisions. Wall time includes model setup, preload, transfers, spatial checks and final field readback. Per-grid step times include the coupled solve. For first-use and repeated timings over one acoustic tick, run separate processes with `--startup cpu` and `--startup cuda:0`. The fixed time step isolates spatial refinement and cannot establish temporal convergence.

On one fresh seed 42 drive with Warp 1.20.0, an RTX 5070, single-threaded BLAS and concurrent verification work, the warm three-grid diagnostic took 345 s on CPU and 180 s with CUDA. The 25 mm grid accounted for most of the gain, with 194 s and 60 s spent integrating its 100 coupled steps. Both backends rejected the two refinements at normalized air errors of 1,101 and 1,410. Use the same archive to compare devices because separate captures can differ.

A second seed 42 capture used the same settled drive and 129 gauges for five trials over the first 1/960 s. Each trial took 100 equal steps and comparisons used all 50 acoustic ticks. Holding the step fixed isolates spatial differences from the production retry's additional time refinement. The [immersed sheet model](../../sensors/audio/pbr_engine/physics/radiation.md#immersed-structural-sheets) increases its slip penalty with refinement. The controls held it at twice the characteristic air impedance Z. All entries after the penalty are peak error ratios with a limit of one.

| Cell widths (mm) | Penalty | Displacement | Structural velocity | Work | Pressure | Vertical air velocity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 to 50 | 2Z to 4Z | 2.44 | 0.625 | 0.050 | 526 | 1085 |
| 50 to 25 | 4Z to 8Z | 3.10 | 1.163 | 0.103 | 788 | 1343 |
| 100 to 50 | 2Z | 0.86 | 0.261 | 0.018 | 419 | 1115 |
| 50 to 25 | 2Z | 1.58 | 0.648 | 0.053 | 656 | 1233 |

Vertical air velocity dominated every comparison. At 0.25 ms the 50 and 25 mm grids with increasing penalty predicted opposite signs at the same point near the disc. Impedance-scaled velocities were −0.0208 and +0.0206 Pa. Across all five trials the maximum linear and angular impulse residuals were below 6.26 × 10⁻⁸ N s and 3.16 × 10⁻⁸ N m s. Interface slip stayed below 1.28 × 10⁻¹⁰ J and the magnitude of each signed interval balance residual stayed below 1.32 × 10⁻¹⁶ J. These balances coexist with a spatially unresolved field.

In a repeat opening, all grids had identical structural displacement, gauge positions, areas, normals, traces and imposed speeds. The air mobility matrix at those gauges had numerical rank 74, 111 and 124 out of 129 as cell width halved. Each gauge deposits its impulse into the eight nodes of its containing cell. Refinement changes that physical footprint even with fixed gauge areas. The disc spans 44 mm and its closest gauges are 5.61 mm apart. The first uniform level finer than that spacing would use 3.125 mm cells and 6.25 GiB per double-precision four-component field before integration workspace. Gauge spacing alone cannot establish convergence. A surface integration that resolves the sheet footprint and its reciprocal reaction needs independent verification before publication.

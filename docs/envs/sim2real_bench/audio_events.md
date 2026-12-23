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

Each pair and mechanism derives a reproducible seed from the archived realization, pair identity and mechanism. Each voice spans the episode so that gaps preserve decay. Strikes use measured positions. Continuous voices use the first active contact as a fixed radiation anchor, preserving causal placement without reconstructing an unobserved body trajectory. Rolling uses surface travel and spin uses equivalent tangential travel. Work remains measured in each case. The ceramic sweep models an open cup on a fixed hardwood support or the table. Where detailed geometry is unavailable the adapter estimates an equivalent solid from mass and material density and uses a representative wooden tabletop. Render metadata records these approximations.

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

## A04 graph binding

For the [approved migration](README.md#a04-and-a05-graph-migration), assemble the two steel tines, bent neck and wooden handle under one spatula mass budget. Bind the beech disc and both ceramic plates to their own asset geometry and masses. Record the sources of estimates for grip, joints, pads, support stiffness and loss. Pad elevation alone cannot determine stiffness. Kinematic plates retain internal elastic motion.

```mermaid
flowchart LR
    N[Read-only Newton points and poses] --> S[Spatula against source plate]
    N --> T[Beech disc against target plate]
    S --> P[Timed contact ports on both surfaces]
    T --> P
    P --> L[Graph onset latch and impact]
    P --> F[Graph friction and two surface textures]
    L --> B[Elastic bodies and supports]
    F --> B
    B -->|One propagation delay from each actual contact| M[Receiver]
    N --> O[Independent observer audit]
```

Preserve every substep including empty intervals. Additional pairs require measured evidence first. The graph owns strike latching and simultaneous friction. The Bench observer remains an independent check without adding a second excitation. Preserve texture history across chunks and follow moving contacts instead of freezing the first radiation point.

Extend `tests/envs/test_benchmark_audio_ports.py` to check loaded points, body ownership and power under frame changes. With fixed motion and identical friction excitation, compare pressure and final state with a [converged reference](aud05_validation.md#replacement-gates). Check recorded opening, closure, stick and slip events exactly by identity, count and order. Test roots between samples with synthetic trajectories of known crossing times. Compare port impulse (N·s) and signed work (J) to input precision. Report band energies across texture seeds separately. Keep [physical quarantine](penetration.md) independent of replay.

For the rigid evidence check, use one world frame. Let $F$ and $M$ be force and free couple on body A from B at the contact, and take relative point velocity and angular velocity as A minus B. For step duration $h$ (s), constant substep loads and midpoint velocities give

$$
J=hF,\qquad W_{pair}\simeq J\cdot(v_A-v_B)_{mid}+hM\cdot(\omega_A-\omega_B)_{mid}.
$$

Use m/s and rad/s with N and N·m. Positive work adds rigid energy. Use measured impulse directly when available. Include rotational point motion once. A compression estimate cannot replace this signed work or determine heat. Compare graph storage and loss separately under the [block balance](aud05_validation.md#replacement-gates).

## A04 solved contact drive

The following describes the pre-migration solver evidence and preview.

```mermaid
flowchart LR
  S[Completed solver substep] --> M[Local anchors and boundary velocities]
  S --> I[Normal impulse and closing trajectory]
  I --> L[Shared latch at solver cadence]
  L --> H[One Hertz strike per accepted onset]
  M --> F[Seeded roughness of each contacting shape]
  S --> W[Signed point work]
  W --> F
  F --> R[Equivalent two-body response]
  H --> R
  R --> P[Pressure and causal Mel]
  W --> A[Independent work report]
  S --> A
```

When A04 has version 3 solver evidence, the solver clock replaces the coarser drive for both configured pairs. The original observer remains available for independent verification. Each completed substep supplies a single pair sample. The latch admits the first compressing load and estimates its incident compression work by integrating the positive closing portion of the linear pre-to-post velocity against the measured impulse. A valid positive gap delays onset by its traversal time. A gap that cannot close within the step contributes no impact. Compression work includes recoverable strain energy and cannot establish the dissipated loss.

Each loaded point traces opposing tangential motion on the two local surfaces. The varying part of its unit-mean contact profile drives the response in proportion to the square root of dissipated power. A stationary path has no texture variation. Spatial phase depends on the seed, world, collider and local position across control frames and contact gaps. The blade uses stainless steel and the patty uses a hardwood proxy for beech. Both plates use ceramic. The effective contact curvature uses the blade bevel or patty foot radius. The radiation geometry remains an equivalent solid with a fixed support and a fixed voice anchor. The model cannot resolve pure spin texture without translational slip, detailed blade modes or the actual plate mounting.

Each solved strike combines its direct and modal responses at the reference distance. Bench then applies one compact free-field path from that strike's measured position. Sliding uses one cached response from the first active contact of each pair to the fixed receiver. Both paths account for travel time before microphone features are computed.

Verified replay independently resolves the signed work of the observed task pairs from raw forces, couples and midpoint velocities in world zero. The report separates this work from the strike estimates and time-integrated squared microphone pressure. A fault marks the evidence incomplete. These measurements do not establish acoustic energy over all directions.

The legacy force and speed keys stay in existing driver artifacts for compatibility. They no longer participate in impact or activity decisions, and the removed global maximum-speed and per-pair force-scalar-difference rules are not fallback paths.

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

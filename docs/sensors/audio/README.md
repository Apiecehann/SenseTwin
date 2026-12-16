# Audio Tier (`sensetwin.sensors.audio`)

One-sentence responsibility: sample source telemetry into a causal `64`-bin online Log-Mel observation and turn contact/listener telemetry into offline `48 kHz` pressure at one or more true world poses through the entry's selected renderer strategy.

Optional vibration/audio source simulation belongs to `sensetwin.sim.audio`, not this tier. A caller may run that source stage on demand before sensor sampling. The existing `AudioSensor.ingest` path still owns force/speed sampling, its NumPy frame ring and Log-Mel conversion. The device path, `AudioMelSampler`, consumes only the source stage's `AudioSourceFrame.spectrum` and validity information; it owns a separate float32 Torch ring and Log-Mel conversion. The source frame's impulse, activity, energy, linear spectrum and pose remain source telemetry, not a pre-rendered observation. Neither path moves contact-driver recording or offline pressure rendering into the sampler. PBR implementation and documentation remain under `sensors/audio/pbr_engine/` for ownership and history, but conceptually belong to the rendering stage, separate from both source simulation and the online sensor patch.

The tier has two consumers and two synthesis paths. The online sensor (`audio_sensor.py`) builds a small, causal patch for a closed-loop policy. The offline engine (`pbr_engine/`) renders `48 kHz` pressure from recorded telemetry for SenseTwin-SonicBench, same-run Sonic Collide collection and WorldSonus conditioning, and can also render an authored assembly graph that is not a telemetry recording. They share telemetry, not an implementation: the online patch is not a resampled engine render. Full-episode rendering is not a public entry: production collection and replay enter through bounded render windows or the stateful render session, which alone preserve cross-window continuity.

## Audio renderer strategies

An audio entry's `renderer` selects how its offline product is produced. `worldsonus` is the default and preserves existing entries and the opt-in neural Foley path; `pbr` selects physical rendering from the acoustic observation and contact evidence. The strategy belongs to `kind: audio`, which remains the sole microphone registration mechanism. Multiple ordered entries still represent multiple microphones, not a new sensor kind.

Sonic Collide declares two ordered world-frame microphone entries, `left` and `right`, with `renderer: pbr`. The scene's acoustic observer derives `MicrophoneSpec` and `MicrophoneFrame` from those entries and their resolved runtime poses. It does not own a parallel microphone registry.

```mermaid
flowchart LR
    ENTRIES["task kind: audio entries<br/>renderer: worldsonus default · pbr"] --> OBS["online observation<br/>causal Log-Mel unchanged"]
    ENTRIES --> RESOLVE["audio entry resolution<br/>ordered microphone identity"]
    POSES["resolved runtime world poses"] --> OBSDATA["CausalSceneObservation<br/>specifications · poses · frames"]
    RESOLVE --> OBSDATA
    WS["WorldSonus<br/>explicit --dub-audio opt-in"] --> DUB["neural Foley product"]
    PHYS["physical reference audio<br/>physical.wav + peak controls"] --> WS
    SAME["same-run Sonic Collide sidecars<br/>observation + automatic contacts"] --> APPLY["apply automatic contacts"]
    OBSDATA --> APPLY
    APPLY --> PBR["PBRPhysicalRenderer"]
    PBR --> WAV["audio/rendered.wav"]
    PBR --> MP4["video_pbr.mp4"]
    OBS --> DATA["dataset / HDF5 audio<br/>Log-Mel only"]
    click ENTRIES href="#contracts"
    click RESOLVE href="#contracts"
    click OBSDATA href="pbr_engine/core/README.md"
    click SAME href="../../runtime/README.md#same-run-pbr-audio-collection"
    click PBR href="pbr_engine/render/README.md"
```

For collection, runtime owns capture, validation and finalization order; the receiving lifecycle is documented in [runtime](../../runtime/README.md#same-run-pbr-audio-collection), and the public flags are in the [CLI](../../runtime/cli.md#audio-renderer-selection). PBR consumes the same-run acoustic observation and automatic-contact evidence without WorldSonus or manual event/PCM edits. It currently supports only `SenseTwin-Sonic-Collide-v0`. The dataset/HDF5 online audio remains Log-Mel; PBR outputs are sidecars.

WorldSonus is a separate model-postprocessing boundary: `physical.wav` supplies the control residual and peak controls, and the model produces its final `rendered.wav`. The physical/reference-audio branch does not alter that chain. PBR's `audio/rendered.wav` is instead direct physical listener pressure; the shared filename does not make the two strategies interchangeable.

## Evaluation and per-step use

Evaluation currently consumes only the causal online audio features; it does not render PBR at every control step. The optional per-step PBR boundary renders a bounded current core through `RenderSession.render_core`, without pre-roll or future-tail waiting. A caller may submit that work asynchronously and continue control independently, while retaining one absolute cursor and modal state across calls. Compiled rigid bank templates use a bounded `ByteLRU`, so repeated control-step impacts can reuse preparation without sharing mutable acoustic state. The [render boundary](pbr_engine/render/README.md#per-step-rendering-boundary) owns scheduling and reuse; full-clip collection and replay still use the bounded streaming session.

```mermaid
flowchart LR
    STEP["control step"] --> FEATURES["online audio features<br/>eval default"]
    STEP --> OPT{"per-step PBR opt-in"}
    OPT -->|"no"| NEXT["next control step"]
    OPT -->|"yes"| CORE["render_core<br/>current core only"]
    CORE --> CACHE["bounded compiled-bank reuse"]
    CORE --> AUDIO["pressure result<br/>sync or async consumer"]
    click CORE href="pbr_engine/render/README.md#per-step-rendering-boundary"
```

The approved stage-3 listener architecture extends the existing `kind: audio` with `bind`, `pos` and `rot`, allowing multiple named microphone instances. The runtime records each microphone's true world pose, and offline PBR consumes microphone specifications, poses and frames through `CausalSceneObservation`. `render_spatial_48k` returns `(n_mics, n_samples)` in stable entry order; the existing mono renderer remains the static one-microphone path.

The offline engine can also receive raw Newton contact-force snapshots through `newton_contact.py`. The legacy adapter maps solver-substep contact manifolds onto the support ports declared by a PBR scene and produces measured static preload evidence. It preserves the solver's contact-midpoint torque reference rather than translating it to the centre of mass. The production automatic-contact path consumes control-step solved-contact snapshots plus separately sampled control-step end poses, maps shapes and bodies to acoustic members, external kinematic supports or ignored ground, and emits sustained-contact and preload evidence. It does not alter the online sensor, the causal Log-Mel patch, or the aggregate force used by task logic.

```mermaid
flowchart LR
  T["physics step: net contact force, end-effector speed"] --> SRC["optional sim.audio source<br/>on-demand pre-step · linear spectrum"]
  SRC -->|"source telemetry"| S["AudioSensor.ingest — force/speed sampling · NumPy ring · Log-Mel"]
  SRC -->|"AudioSourceFrame spectrum + validity"| DS["AudioMelSampler — Torch ring · Log-Mel"]
  T -->|"existing online inputs"| S
  S --> M["64-bin Log-Mel patch per control step"]
  DS --> DM["device-resident Log-Mel view"]
  T --> D["contact driver: times, force, speed, activity, fill, impulses, energy"]
  CFG["kind: audio instances<br/>bind · pos · rot · renderer"] --> RES["audio entry resolution"]
  SIM["runtime frame transforms"] --> POSE["true world MicrophonePose"]
  RES --> SPEC["MicrophoneSpec"]
  SPEC --> OBS["CausalSceneObservation<br/>microphone specs · poses · frames"]
  POSE --> OBS
  D --> OBS
    N["Newton control-step snapshots<br/>+ separate end-state pose samples"] --> A["automatic-contact runtime<br/>bounded state · versioned artifact"]
  A --> OFF["offline producer<br/>mapping · lifecycle · canonical pairs"]
  L["legacy solver-substep trace"] --> LA["legacy newton_contact adapter<br/>measured-preload bridge"]
  OFF --> OBS
  LA --> OBS
  OBS --> P["render_spatial_48k"]
  P --> AUTO["automatic pairwise<br/>object/modal-group energy ledger"]
  P --> OLD["legacy/statistical<br/>unchanged pressure budget"]
  AUTO --> MIC["microphone pressure<br/>pure readout"]
  OLD --> MIC
  MIC --> W["SonicBench renders and WorldSonus conditioning"]
  click SRC href="../../sim/audio/README.md"
  click S href="#contracts"
  click DS href="#contracts"
  click OBS href="pbr_engine/core/README.md"
  click P href="pbr_engine/render/README.md"
  click AUTO href="pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
```

## Source ownership

| Concern | Files |
|---|---|
| Optional device-resident vibration/audio source simulation; no ring or Log-Mel | `sensetwin/sim/audio/` |
| Device-resident source-frame ring and Log-Mel sampling; no excitation or spectrum synthesis | `sampler.py` |
| Device-only tensor access and placed-microphone pose resolution; no host tensor reads | `device.py`, `pose_device.py` |
| The `kind: audio` entry, its per-step observation, legacy sampling/ring/Log-Mel and driver export | `audio_sensor.py` |
| Offline physical acoustic synthesis and listener evaluation | `pbr_engine/` |
| Newton contact-to-PBR adaptation: legacy measured-preload bridge and automatic-contact runtime/producer | `newton_contact.py`, `automatic_contact_*.py` |
| Automatic-contact public records and their shared value validation | `automatic_contact_model.py`, `automatic_contact_model_validation.py` |
| Schema-v5 artifact constants, manifest serialization, numeric row codecs and cross-row validation; v4 remains readable without motion evidence | `automatic_contact_io_schema.py`, `automatic_contact_io_manifest.py`, `automatic_contact_io_rows.py`, `automatic_contact_io_validation.py`, `automatic_contact_io_validation_evidence.py`, `automatic_contact_io_validation_order.py` |
| Motion-first impact-run validation, shape-pair occupancy union, macro-local measured closing/impulse aggregation, explicit member-role motion confirmation, bounded onset/lookahead state and strike construction; no artifact IO or friction lifecycle state | `automatic_contact_impact_evidence.py`, `automatic_contact_impact_macro.py`, `automatic_contact_impact_motion.py`, `automatic_contact_impact_onset.py` |
| Lazy artifact readers, bounded contact windows, streaming apply and ordered event/friction sinks | `automatic_contact_io_reader.py`, `automatic_contact_stream.py`, `automatic_contact_stream_apply.py`, `automatic_contact_impact_stream.py`, `automatic_contact_friction_stream.py` |
| Offline ObjectFolder/AudioNet and modal oscillator voices | `audio_object.py`, `audio_modal.py` |
| Offline synthetic voices: impacts, pouring, bubbles | `acoustics.py`, `audio_pouring.py`, `audio_bubbles.py` |

## Contracts

**Audio entries are placed microphones with an offline strategy.** The existing `kind: audio` extends its declared fields with `bind`, `pos`, `rot` and `renderer`; multiple named instances may coexist. `worldsonus` is the default strategy, while `pbr` requests physical offline rendering. The audio tier resolves each entry to a microphone specification and records the bound frame's true runtime world pose. A static binding still has a measured world pose; it is not replaced by an assumed receiver location. Sonic Collide's ordered `left` and `right` entries are world-frame PBR microphones, and its acoustic observer derives specifications and frames from those entries rather than registering microphones separately.

**Offline listener data crosses the core observation.** `CausalSceneObservation` carries `MicrophoneSpec`, `MicrophonePose` and `MicrophoneFrame`. Specifications preserve stable microphone identity and order, poses supply time-stamped world geometry, and frames align every microphone channel to one sample interval. The [microphone contract](pbr_engine/core/microphone.md) owns these roles.

**Spatial pressure is calculated at the microphone.** Resolved modal surfaces recompute their complex Rayleigh projection directly at each microphone pose. Direct and compact sources use source strength and source-to-microphone geometry for \(1/r\) amplitude and \(r/c_0\) delay. Legacy/statistical paths retain an independent one-metre budget/regression reference, never a waveform intermediate. Automatic pairwise audio uses an object-level modal energy ledger and treats microphone pressure as pure readout. `render_spatial_48k` returns `(n_mics, n_samples)` in entry order.

**Listener evaluation has static and moving paths.** Static microphones use the scalar fast path. A moving microphone evaluates listener pressure at the audio sample rate through the generic native job ABI, `sdt_pbr_run_jobs`, which is the sole production native entry point. The [listener contract](pbr_engine/physics/listener.md) owns the split.

**Microphones are omnidirectional and free-field.** The listener architecture adds no room reverb, occlusion or absorption. Phase-free statistical sources keep the power-versus-coherence scheduler and require physical source anchors.

**The online observation is causal.** `AudioSensor.ingest` consumes force and speed up to and including the current step, and the patch is shifted forward one frame; no frame depends on a later sample. The device sampler applies the same causal shift to valid environments of an `AudioSourceFrame`. The offline engine has its own prefix-causal extraction, but it is not on the sensor path.

**Device sampling is ring/Log-Mel only.** `AudioMelSampler` performs no force sampling, impulse/activity calculation, energy decay or spectrum synthesis. It validates the source frame's device and shapes, converts `clip(2*log10(max(1e-8, spectrum)), -8, 0)`, shifts only valid environment rows and writes the newest frame. Repeating the latest `step_id` and source generation returns the same output view without advancing; a changed source generation is accepted as a new sample even at the same step id. The opt-in coordinator clears the ring itself whenever it observes a reset, so generation awareness is a stale-reference guard rather than a replacement for reset. Invalid environments retain their ring history. The float32 `(E, n_mels, n_frames, 1)` output is a view on the sampler device and is valid only until the next `sample` or `reset`. `reset(env_mask)` fills selected rows with `-8`, clears the duplicate-step guard and increments `generation`. `AudioSensor.ingest_device`, `frames_mel_device` and `reset_device` lazily create this sampler without changing the legacy `ingest`, `frames_mel` or `pose_w` contracts.

**The logged patch has one stated shape.** It is float32 `(E, n_mels, n_frames, 1)` of normalised Log-Mel, `64` bins over `60 Hz`–`16 kHz` by default. `n_mels` and `sample_rate` are entry fields; `n_frames` is currently fixed at `16` in `AudioSensorCfg`, not an entry field. `sample_rate` is recorded as metadata and does not change the mel filterbank.

**State is per environment.** Modal and contact state is isolated per environment, so a batch of episodes produces a batch of independent sound and never a mix of them.

**The online excitation comes from the step and has one formula authority.** `envs/sensed.py` passes net contact force and end-effector speed to the legacy `AudioSensor.ingest` path or to the opt-in [simulation source stage](../../sim/audio/README.md). Both paths use the pure functions in `sensetwin.sim.audio.excitation` for configuration, duration normalization, impulse, activity, energy and linear spectrum. The source stage may expose those values plus pose before device sampling; it owns neither the frame ring nor the online Log-Mel patch. Slip velocity, granular collisions and fluid fill level remain inputs of the offline engine or driver export, not of the online patch.

**Source simulation is optional and pre-step.** `AudioSourceSimulator.update` runs only when a caller requests source telemetry. It does not run implicitly from physics, alter environment/policy/recording behavior, or create a second sensor observation. Its latest frame remains valid until the next update or reset; the [source contract](../../sim/audio/README.md) defines that lifetime.

**The driver export is telemetry, not audio.** `contact_driver.npz` carries the episode's `times`, `force_n`, `speed_m_s`, `activity`, `fill_fraction`, impulse times and energies, plus the engine's metadata, so an offline renderer can re-render the episode at its own sample step (`256000` for WorldSonus) instead of resampling the online patch. Trace capture is off by default and requires explicit caller intent; a generic run with no driver consumer records no trace. `collect_loop` enables only environment 0 for the first wave when it will save that wave's driver, then disables intent after export; eval resets keep trace intent off. Episode and per-environment resets clear only selected lanes. Legacy NPZ exports remain available to collect/eval/bench.

**Long captures stream through injected artifact storage.** The audio and automatic-contact boundaries accept duck-typed diagnostic, chunk-spool, record-factory and framed-reader collaborators from runtime; sensors never import runtime implementations. Canonical policy, code and file provenance helpers are pure producer-owned functions. In streaming mode the spool is the complete scientific artifact and retained RAM stays bounded by one batch. Missing or altered chunks fail finalization instead of producing a trusted partial artifact. Diagnostic failures are counted by the collaborator and never change control; scientific-artifact failures propagate. Contact windows retain control-step indices; applied render windows and friction chunks are converted to the observation audio-sample clock, and the final core is clipped to the episode boundary. Group timelines compile on the absolute capture clock, then their events, holds, supports and preload windows are shifted and clipped into each observation window's local clock. The bounded NPZ writer remains the compatibility boundary for short collect/eval/bench products; schema-v4 writing exists only in bounded test fixtures, and offline application accepts one bounded window rather than an episode.

**Measured preload is required for sustained-contact groups.** The legacy Newton adapter emits `MeasuredContactPreload` only from a stable pre-impact solver-substep window. Evidence must cover every load-carrying support port in its group; missing or incomplete evidence rejects sustained-contact compilation, and analytic statics is removed. The automatic producer integrates coherent control-step windows using each following capture's duration and never redistributes Newton loads. Telemetry without sustained-contact evidence remains on the two-body path.

**Automatic contacts have a narrower scope than authored groups.** Automatic mode supports observed rigid point and area contacts only. Line/ring auto mapping, dynamic robot reaction, and soft/VBD contacts are explicitly unsupported. Transient collisions stay on the existing event path and never become static preload. Manual declarations are reserved for hardcoded glue, weld and bolt joints; an exact duplicate manual declaration wins with a diagnostic, while a conflict is an error. Telemetry holds and telemetry preloads are replaced by automatic evidence. The [automatic contact model](pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns these rules.

**Automatic capture is label-configured and opt-in.** `SensorsCfg.automatic_contacts` is `None` by default. An `AutomaticContactCfg` declares shape/body-to-member labels, external and ignored shapes, external curvature radii, body-to-member transforms, the optional world-to-group frame, and the entry/release, motion, capture-radius and preload-window thresholds. Model ids are resolved from those labels at capture time; missing or duplicate labels are errors.

**Automatic pose conversion is representation-safe.** Rotation matrices map to unit quaternions on every principal-axis branch, including 180° about Y; invalid quaternions are rejected rather than propagated to contact placement.

**Automatic capture keeps bounded append-only state.** The runtime exposes immutable tuple snapshots at save/observation boundaries while appending internally in constant time. Reset, close, and completed artifact finalization release retained batches; an injected sequential spool can stream each batch instead of retaining the episode. Repeated same-time reads still return the last batch without advancing the recorder. Benchmark and replay consumers open lazy readers and process bounded windows rather than materializing the episode.

**Automatic artifacts contain raw evidence, not a rendered timeline.** The `.npz` sidecar is a ZIP archive with `manifest.json` and `arrays.npz`. Schema v5 adds mandatory per-member start/end linear and angular motion to each batch; v4 remains readable with `member_motion=None`, and v5 impact detection rejects missing motion rather than synthesizing it. The manifest records configuration, policy, units, control-end time semantics, world/static-id semantics, per-batch identity maps and clocks, pair-summary and impact-run counts and units, endpoint indices/sequences, and missing-capture diagnostics. Numeric arrays hold contacts, contact-associated pre-step poses, event-time end poses, exact pair summaries and positive impact runs. Every summary carries packed per-substep occupancy; representative impulse, closing speed and geometry belong to impact runs rather than the aggregate summary. Each impact row also carries mandatory measured rise normal impulse in N.s and measured peak normal force in N. The automatic-contact runtime owns control-frame identity: it binds every drained impact run to its enclosing batch's `sample_index` while constructing the audio record, and the artifact retains that mandatory sample column. The device accumulator retains 256 occupancy bits per canonical pair; a capture beyond that bound is rejected explicitly rather than silently truncating the mask. Loading is pickle-free and validates the versioned schema, widths, finite values, quaternion norms, identity maps, worlds, evidence joins and ordering. Offline application selects one world from a mixed-world artifact, filters acoustic membership before requiring member poses, and ignores external-external-only worlds while preserving capture cadence. Captures with pair evidence require complete version-matched summaries and runs; captures without pair evidence use the raw-contact hold/preload path rather than a compatibility conversion.

**Two synthesis paths, two clocks.** The online sensor produces a Log-Mel patch at the control rate and never a `48 kHz` waveform. The offline path renders `48 kHz` listener pressure from the driver and microphone telemetry; the seeded modal stream, impact synthesiser and fluid voices are sample-clocked with their own default rate. Stage 3 makes no online Log-Mel algorithm change.

## Connections

**Incoming.** `envs` states the audio entries, placements, renderer strategies and update period; the tactile tier's Newton coupling publishes the contact state the audio tier reads, so the two tiers hear and feel the same contact rather than each computing one. Simulation publishes raw solver-substep contact snapshots for the legacy Newton adapter, control-step solved-contact snapshots plus separately sampled control-step end poses for the automatic runtime, the bound frames' true world poses for microphone evaluation, and an optional on-demand acoustic source frame. `AudioSensor.ingest` remains the legacy force/speed sampling boundary; `AudioSensor.ingest_device` accepts the source frame for device-resident ring/Log-Mel sampling. For same-run Sonic Collide collection, runtime supplies the saved acoustic observation and automatic-contact evidence to the offline PBR finalization boundary after environment close; the [runtime collection contract](../../runtime/README.md#same-run-pbr-audio-collection) owns that lifecycle. Runtime may inject a duck-typed diagnostic telemetry collaborator and strict per-environment artifact-spool collaborators; sensors never import runtime implementations. Diagnostic failures are isolated from control, while incomplete scientific artifacts fail finalization. The receiving behavior is owned here and the producer boundary is linked from [runtime telemetry](../../runtime/telemetry/README.md).

**Outgoing.** The tier publishes the spectrogram to `envs` for observation and recording, exposes the device sampler's current Log-Mel view to device consumers, and writes the driver and microphone telemetry as run artefacts. Streaming automatic application publishes a scalar apply manifest and ordered event/friction/motion records to the injected telemetry collaborator; the render session returns ordered PCM16 plus fixed metrics and a state checksum bound to that manifest. For same-run PBR collection it also supplies listener pressure for the final WAV and presentation video; [runtime](../../runtime/README.md#same-run-pbr-audio-collection) owns saving and finalizing those sidecar products. Under the explicit environment opt-in, policy reads the cached Torch view through the native audio group and recording converts that same view at the separate host boundary defined by the [source coordinator](../../sim/audio/README.md#bounded-step-coordinator). Offline spatial rendering returns `(n_mics, n_samples)` listener pressure. The acoustic engine's own contracts are documented at [pbr_engine](pbr_engine/README.md) and are not restated here.

## Extending

A new online material is a row in `MATERIAL_PROFILES` in [`sensetwin/sim/audio/materials.py`](../../../sensetwin/sim/audio/materials.py); an unknown `audio_material` currently falls back to `plastic_hard_2`, so a study that needs a distinct timbre must add the row. `audio_driver` re-exports these shared profiles for compatibility rather than owning a second table. The offline engine is separate: it resolves `SI_MATERIALS` and refuses an unknown name rather than guessing.

A new offline contact mechanism is a new extraction branch and, if it radiates differently, a new voice in the renderer — the engine's dependency direction is enforced by test, so a voice may read the observation payload and the material priors and nothing above them.

A new observation shape is an entry field for `n_mels` and `sample_rate`; the frame window is not yet an entry field and would need one before a study could state it.

## Automatic pairwise modal energy ledger

Automatic acoustic production combines sustained holds/preloads with an independent impact-and-friction lifecycle. The offline producer validates and joins version-matched pair impact runs to their canonical shape-pair evidence, maps measured pairs to acoustic ports and materials, classifies first impact, micro-contact dropout and macro separation, and preserves candidate-period friction work. Schema v5 impact classification is motion-first: directed measured closing evidence and a measured passive-member velocity change are required, and sustained pushing without that transient witness emits `push_onset`. Within one macro contact, the first-positive run retains authority for rise/peak strength, event time and geometry, while a later positive run of the same shape pair in that macro may supply measured closing evidence. Post-peak separation velocity, unrelated runs and other macro contacts cannot supply that evidence. The first first-positive onset of each canonical pair and macro-run is consumed even when strength or motion qualification fails, so a later stronger candidate in the same macro-run cannot upgrade it. Motion lookahead retains at most one capture: a deferred onset either confirms one impact or falls back to a push backdated to its original onset when the window expires. Stationary body-state samples fall back to the separately captured event poses, so coupled proxy motion is not lost. It suppresses force-jitter events only when exactly one sustained pair is attributable; ambiguous matches are retained for diagnosis. The existing hold/preload producer remains responsible for group modes and measured-load evidence.

The approved automatic pairwise render path tracks vibration, radiated energy and physical loss for each independent radiating modal owner. Bilateral sides receive signed port work; contacts sharing a group share one ledger, and a shared bench owns one ledger. Switching groups preserves the old bank's decay and starts the new bank at zero modal state, while cumulative radiation and loss stay with stable physical member identity across switches and recontacts. Metadata reports `modal_energy` per object/modal owner. Microphones only read the resulting pressure: they receive no energy credit and do not gate the path through the legacy shared pressure budget. The uncalibrated `friction_direct` opt-in is rejected; default structural friction remains supported, while impact direct radiation keeps its separate existing event-cluster allowance.

Measured impacts use the captured event-time `GroupObject` sequence. Exact samples retain the captured frame; an event between samples uses linear position and shortest-arc SLERP over matching members, at \(O(\log F)+O(B)\) per event for \(F\) frames and \(B\) members. This placement step does not alter pre-step contact evidence or explicit friction pose tracks. The [render physics](pbr_engine/render/physics.md#automatic-contact-observations) owns the interpolation contract.

Native forced SI drive, object-owned streaming energy summaries and cumulative-work checkpoints are implemented. Without friction sources, only all-measured impact-only automatic observations route to the forced object ledger; sustained group evidence keeps legacy mono/spatial group rendering, and a mixture of measured and authored impact-only events is rejected explicitly. Final full-suite and real-render acceptance metrics are recorded separately from this implementation status. The [engine architecture](pbr_engine/README.md#automatic-pairwise-and-legacy-accounting), [physics ownership contract](pbr_engine/physics/README.md#modal-group-energy-ownership) and [render boundary](pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) own the detailed design.

Schema v5 separates motion-first impact classification from sustained-load evidence. `pair_impact_runs` identifies the first positive representative substep, its measured rise impulse through the peak, and a later peak classification witness for each shape pair; aggregate pair summaries retain occupancy and friction evidence. The producer joins runs to matching shape-pair summaries, validates their identities and clocks, and unions exact occupancy before deriving maximal occupied runs. Aggregation remains local to each canonical port pair. Rise impulses from shape pairs at the same representative substep are summed before gating, and the longest rise duration wins. Conflicting geometry at that substep is rejected, while the largest rise contributor supplies representative geometry with a lexicographic shape-pair tie-break. Event impulse and duration use the aggregated measured rise impulse and longest rise duration. Event time, position, normal and ports remain those of the first-positive representative. Directed measured closing evidence may be shared by positive runs of the same shape pair inside one macro contact, but strength never comes from a later run and post-peak separation is excluded. For a single macro contact, representative shape pairs' measured cumulative normal impulse is retained separately for passive momentum consistency; it never replaces event rise impulse or energy. A peak alone never becomes event time, impulse or geometry. V5 impact qualification additionally requires known member start/end motion and passive-member change; directed sustained velocity alone remains a push and never supplies impact momentum. V4 rows remain readable without motion, while older schemas, optional occupancy and compatibility markers are not accepted or synthesized.

Historical version-4 impact qualification used finite positive representative and rise impulses, finite positive measured peak normal force, members that are not both static, and at least one of: representative closing speed at or above policy, measured rise impulse at or above the normal-impulse policy, or measured peak normal force at or above the peak-force policy. Its configurable peak-force policy defaulted to `10 N`, and peak-force-only left-censored runs required prior entry evidence. That rule does not qualify current v5 impacts. V4 rows remain readable, but current production applies the motion-first and actuation-specific rules above.

Impact semantics follow the event's actuation rather than a single velocity rule. Member roles are explicit passive, static or actuated roles, and all motion projections use the canonical row normal directed from port A to port B. A free-free primary collision is confirmed by first-positive rise strength and an event-local passive momentum jump consistent with the same macro contact's measured cumulative normal impulse; it does not require post-peak tangential velocity to align with the contact normal. An actuated hand-object collision requires the passive object's velocity change and compares it with that macro impulse divided by `m_passive`; the hand's mass and external hand work do not enter that expected scale. A static-passive collision uses the same macro-impulse scale with the static-member `+0.5` residual allowance. The event's own impulse and energy still use first-positive rise impulse. These witnesses distinguish an impact from sustained actuated pushing, not one artifact timestamp from another. The [contact-group contract](pbr_engine/physics/contact_groups.md#automatic-production-contact-model) owns classification and evidence joins.

Friction evidence is grouped into bounded chunks by canonical pair and stable producer segment. Each chunk owns the half-open interval of its current applied window; the producer's stable pair identity survives window boundaries and recontacts. A chunk split is a transport boundary, not a new contact or a reset of work, activity or impact-latch state. The [render boundary](pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger) consumes those intervals without recreating producer history.

Measured impacts compile direct radiation from the physical body/contact model and reserve modal radiation before synthesizing direct transients. Each owner's `impact_cap_j` is the sum of its measured event energies; reserved modal energy plus coherent direct self-energy must fit that owner's cap. Direct radiation is not scaled to a fixed efficiency, and \(\eta\) is only a diagnostic ratio. Benchmark acceptance requires at least one owner's direct radiation to exceed the numerical noise floor relative to its cap and requires every owner to satisfy its own cap, so physically low but positive direct radiation remains valid. Reports expose bounded scalar modal radiation, reserved modal energy, direct radiation, event energy, cap and actual efficiency, never event lists. A scene with no impacts reports radiation acceptance as not applicable; positive impacts without a valid ledger fail closed. See the [render acceptance boundary](pbr_engine/render/README.md#sonic-collide-setup-and-full-render-benchmark).

## Device acceleration and production authority

Native forced-ZOH dynamics and current-state readout remain the production authority for automatic pairwise audio. The opt-in `device=True` friction accelerator keeps the public renderer signatures unchanged and adds no device parameter to `PBRPhysicalRenderer`. It shares the CPU active/decay host window, runs supported bank windows on independent streams, and merges them in source order with one synchronization and one merged D2H. Moving retarded geometry and fused mode-by-sample component gain stay on CUDA.

The FP64 device chain uses representative-delay readout for moving banks, so nonzero-delay output is an approximation rather than native parity. The standalone FP32 radiation experiment has no production dispatch. The [render device boundary](pbr_engine/render/README.md#opt-in-forced-device-friction-audio) owns scheduling and commit, and the [physics authority boundary](pbr_engine/physics/README.md#execution-authority-and-approximation-boundaries) owns the numerical distinction.

```mermaid
flowchart LR
    NATIVE["native forced audio<br/>current-state authority"] --> AUDIO["automatic pairwise pressure"]
    DEVICE["FP64 device accelerator<br/>representative-delay approximation"] --> AUDIO
    FP32["isolated FP32 experiment"] -. "no production dispatch" .-> AUDIO
    click NATIVE href="pbr_engine/render/README.md#automatic-pairwise-modal-energy-ledger"
    click DEVICE href="pbr_engine/render/README.md#opt-in-forced-device-friction-audio"
    click FP32 href="pbr_engine/physics/README.md#experimental-fp32-opt-in"
```

## Offline replay audio

A physics-only `run_task` recording of the Sonic Collide acceptance scene carries a pickle-free `audio_observation.npz` sidecar containing the causal acoustic observation, group graph, microphones and clip metadata, alongside `automatic_contacts.npz`, saved before episode reset. `python -m sensetwin.learning.visualization.replay_audio --recording <run> --task-config <config> --out <audio.wav>` loads the recording and sidecars without stepping physics, applies automatic contact evidence, renders 48 kHz stereo pressure, and writes a finite PCM16 WAV. Its result metadata is printed as JSON to stdout; it does not write a JSON metadata file or invoke FFmpeg. Scalar force diagnostics alone are insufficient to reconstruct contact geometry; the observation sidecar is the explicit producer contract. Combining the replay presentation video and WAV into the final H.264/AAC MP4 is a separate FFmpeg step.

Replay uses lazy artifact readers and the same bounded streaming apply/render session as collection and the v6 benchmark. Observation artifact format v3 stores event, droplet, group-frame and microphone-frame rows in ordered streams and reads them through a forward-only cursor with fixed overlap retention; older formats fail explicitly rather than being materialized as a compatibility shortcut. The incremental writer accepts single-pass record and audio-block iterables, writes the fixed scene first, and atomically publishes the completed archive without retaining episode history. Render output is strictly the observation's declared sample count; any final decay tail beyond that clip is discarded. Absolute sample position and modal state cross window boundaries, while per-window PCM and scalar metrics stream to the ordered writer. Detailed event and friction records remain in telemetry, and artifact/policy/input identities remain bound to the rendered product.

Replay summaries report applied automatic-contact work and onsets rather than inferring them from the unapplied base scene. Captured friction work and its allowance come from scalar apply metrics, while the base observation remains the fallback for older or non-automatic renders. Impact counts retain their existing meaning; additive contact-impact and push-onset counts distinguish generated contact activity without changing rendered event semantics.

Same-run `collect.py --audio-renderer pbr` uses the equivalent capture lifecycle directly and finalizes after environment close, as described in [runtime](../../runtime/README.md#same-run-pbr-audio-collection). It does not create an RRD or load a recording through the replay API. Collection, recorded replay and the benchmark converge on the shared `finalize_observation_render` boundary for contact application, bounded listener rendering and atomic PCM publication; runtime retains same-run sidecar ownership while the [visualization module](../../learning/visualization/README.md#streaming-finalization-contract) owns finalization.

## Failure modes

Silence is a correct output. A step with no contact activity yields no excitation, and the tier does not fabricate a sound to keep a spectrogram populated — a dataset whose audio is uniformly quiet is a dataset of quiet manipulation, which is information rather than a defect. An unknown online material sounds like plastic because the profile table falls back; an unknown engine material is refused. The driver export exists only for a run that carries the sensor, so a run that needs offline dubbing must record it.

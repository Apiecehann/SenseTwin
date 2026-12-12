# Pressure rendering

One-sentence responsibility: render `48 kHz` listener pressure directly at true microphone poses from an observation and compiled plans, while keeping source-domain passivity accounting and the legacy scalar path independent.

`render_spatial_48k` returns `(n_mics, n_samples)` in stable microphone order. The legacy per-channel path uses `sdt_pbr_render_principled_impacts_quad_listener`: static microphones pass one fixed complex gain per mode with stride `0`, while moving microphones pass per-sample gain tracks with stride equal to the sample count. Prepared observations reuse read-only source plans and the additive bank export. The legacy no-listener impact exports remain unchanged.

```mermaid
flowchart TD
    OBS["CausalSceneObservation<br/>microphone specs · poses · frame"] --> DISP["renderer dispatch + listener validation"]
    DISP --> PLAN{"supported source plan?"}
    PLAN -->|"yes"| PREP["one per-observation compile<br/>read-only pulses + direct fragments"]
    PLAN -->|"no"| OLD["legacy per-channel dispatch"]
    PREP --> REF
    PREP --> CHAN["fresh listener gain + audio + budget"]
    OLD --> DISP_OLD["legacy mechanism render"]
    OLD --> RIGID[rigid/]
    OLD --> SLIDE[slide/]
    OLD --> JOINT[joint/]
    OLD --> SOFT[soft]
    OLD --> FLUID[fluid/]
    OLD --> GRAN[granular]
    OLD --> ASM[assembly]
    OLD --> PRE[group preload validation]
    PRE --> GRP[group]
    KERN[kernels/] --> RIGID
    KERN --> SLIDE
    KERN --> JOINT
    KERN --> SOFT
    KERN --> FLUID
    KERN --> GRP
    NATIVE["legacy no-listener exports + native listener export"] --> RIGID
    NATIVE --> JOINT
    NATIVE --> FLUID
    NATIVE --> GRP
    CHAN --> OUT["listener pressure<br/>n_mics × n_samples"]
    DISP_OLD --> OUT
    RIGID --> OUT["listener pressure<br/>n_mics × n_samples"]
    SLIDE --> OUT
    JOINT --> OUT
    SOFT --> OUT
    FLUID --> OUT
    GRAN --> OUT
    ASM --> OUT
    GRP --> OUT
    OBS --> ACTIVE{"active listener?"}
    ACTIVE -->|"yes"| LISTEN["native listener export<br/>static gains stride 0 · moving tracks stride n"]
    ACTIVE -->|"no"| LEGACY["legacy no-listener exports<br/>unchanged"]
    LISTEN --> OUT
    LEGACY --> LEGACY_OUT["legacy scalar pressure"]
    OUT --> LIMIT["per-channel listener energy/credit<br/>geometry-corrected limiter"]
    SOURCES["source-domain radiated power"] --> REF["one independent no-listener<br/>1m reference render"]
    REF --> BUDGET["source-domain passivity accounting"]
    BUDGET --> META["source reference metadata"]
    LIMIT --> META
```

## Source ownership

| File group | Owns |
|---|---|
| `renderer.py` | `PBRPhysicalRenderer`: construction, native ABI binding, validation, scalar/spatial dispatch and listener-frame output. |
| `coordinates.py` | Acoustic-frame identity detection and world-to-group microphone point and quaternion transforms. |
| `listener.py` | Listener validation, native gain retargeting and sample-aligned listener contexts. |
| `spatial.py` | Ordered channel dispatch, the one-time world-event observation view, per-observation source-plan lifetime, direct group-space source propagation and geometry-corrected listener credit. |
| `prepared.py`, `group_prepared.py` | Supported-mechanism selection, read-only source-plan lifetime, prepared authored group/timeline rendering and legacy fallback. |
| Listener evaluation | Fixed gain retargeting for static microphones and per-sample gain tracks for moving microphones through `sdt_pbr_render_principled_impacts_quad_listener`; the export directly outputs listener pressure. |
| `rigid/`, `slide/`, `joint/`, `fluid/` | One mechanism per subpackage: mixin, stages and family helpers. Inside `rigid/`, `contact.py` resolves contact inputs, `slide.py` builds the slide fields and their render, `finalize.py` closes the seam, rolling share, surfaces and rail, `modal.py` owns the pure Python modal fallback, `pulse.py` drives native pulse preparation and additive bank calls, `prepared.py` owns reusable primary/landing/rail plans, and `radiation.py` owns listener-independent direct source fragments. |
| `soft.py`, `granular.py` | Deformation/fracture and granular-bed mechanisms. |
| `assembly.py` | The authored `assembly_impact` entry: the single-group case of the group renderer, one object with no sustained contact. |
| `group.py` | The `group_impact` entry point for authored N-object timelines: validates group identities, required measured preload coverage for sustained contacts and posed contacts at the render boundary, prepares shared contact pulses once, renders each interval group's bank additively in plan order, routes boundary events to the new interval, sums old and new group clips, and evaluates direct radiation once for the clip. |
| `kernels/` | Modal, patch, friction, fluid, grain and deformation radiation kernels. |
| `geometry.py`, `geometry_parts.py` | Contact geometry for the authored group path comes from endpoint ports and event data; existing telemetry mechanisms retain their declared geometry handling. |
| `container_contact.py` | The rigid contact a body makes with its container, rendered for the liquid and grain voices that cannot own it. |
| `pressure_budget.py`, `group_timeline.py` | The shared public group/assembly/timeline finalizer: credited work, full-space pressure budget, microphone gain, float32 conversion, finite-value rejection and final PCM clipping. |
| `native_buffer.py` | The float64 buffer address a native export reads. |
| `constants.py` | Microphone gain and captive relaxation constants. |

## Contracts

- `render_spatial_48k` returns float32 listener pressure with shape `(n_mics, n_samples)` plus metadata. Microphone order is the resolved entry order. `render_mono_48k` remains the legacy static one-microphone path.
- Microphone pressure is calculated directly. Resolved modal surfaces recompute complex Rayleigh gains at each microphone pose, including per-sample retargeting for motion. Direct and compact sources use source strength, instantaneous source-to-microphone \(1/r\) amplitude and \(r/c_0\) delay. No one-metre or reference waveform is scaled, delayed or converted into listener audio.
- The render entry applies the observation's rigid world-to-group frame once. It creates an observation view whose world event positions are group points, while the listener boundary independently transforms microphone positions as points and composes orientations as `q_group = q_frame * q_world`. Group objects, ports, apertures and the source/anchor APIs remain in group coordinates, so spatial propagation and credit do not transform them again. Point translation never applies to vectors. An absent or identity frame preserves the existing arithmetic, and the no-listener reference keeps its independent source-domain coordinates.
- The legacy per-channel path uses `sdt_pbr_render_principled_impacts_quad_listener`. Static microphones pass fixed retargeted gains with stride `0`; moving microphones pass per-sample gain tracks with stride equal to the sample count. Prepared plans use `sdt_pbr_render_principled_bank_from_pulses` with the same gain layout. The legacy no-listener exports remain unchanged. The [listener contract](../physics/listener.md) owns the gain contract.
- A supported spatial observation prepares one source-domain plan for its independent reference and every microphone. Rigid primary, rail and landing plans keep separate pulse tables; each authored timeline interval likewise keeps its own table. Modal banks, pulse/derivative tables and direct source fragments are read-only and live only for that `render_spatial_48k` call. Listener gains, output audio, source-anchor registries and pressure budgets are per channel. Reference and listener outputs retain separate finalizers.
- Prepared rendering currently covers rigid impact observations without positive slide power or sustained rail friction, plus authored assembly, group and group-timeline observations. Other mechanisms, unsupported rigid continuations and libraries without the additive bank export use the legacy per-channel entry. A missing additive export never changes the no-microphone legacy path.
- Phase-free statistical sources retain the power-versus-coherence scheduler and require physical anchors. Independent random-event processes add expected power; branches linked by one stable shared-event identity stay coherent, while equal timestamps or roles do not imply sharing. A missing anchor is rejected.
- Source-domain radiated power and pressure-budget metadata remain independent of listener audio. A spatial render performs one additional no-listener render at the conventional one-metre reference; its top-level metadata reports source-domain credited work and reference energy. Each microphone channel instead reports its own full-space-equivalent listener energy and geometry-corrected listener credit. The two domains are never compared as though they were the same quantity, and the one-metre waveform is never converted into listener audio.
- Microphones are omnidirectional. The spatial path adds no room reverb, occlusion or absorption, no online Log-Mel change and no sounding `RobotSourceSlot`.
- Render validates authored `group_objects`, `group_holds`, `group_loads` and optional `group_preloads` before dispatch: escaped identities, unique non-self-referential `contact_ports`, endpoint identities, preload payload types, half-open intervals, posed contact geometry and immutable cached `port_rows`. Physics validates measured support-port coverage. Local port coordinates continue to drive modal sampling; derived group-frame coordinates drive contact geometry, load placement and face radiation. The telemetry adapter explicitly retains its historical abstract port pairing because it states no relative placement; authored timelines do not receive that exception. Core declares these inputs and does not import physics. `RobotSourceSlot` is provenance only and produces no sound this round.
- Render forwards measured preload evidence unchanged to physics. It does not infer missing loads or turn force/moment residuals into corrected preloads. Sustained-contact groups require complete measured evidence; analytic statics and load redistribution are removed. Group metadata exposes sliding groups, unevaluated-statics groups and the evaluated force/moment residual summaries; an unevaluated zero residual is not a balance claim.
- `ModalBank.radiation_gain` is a native complex value. The render kernels read `Re(g)` on the velocity channel and `Im(g)` on the acceleration/omega channel; a real gain is the legacy velocity-only readout. `_render_modal_impacts` and the native kernel use the same formula.
- The pluck sums its two radiation paths before reading them: the bank's gain plus the mount's aperture phase, read as `Re(g)` on the sine channel and `Im(g)` on the cosine channel. A stochastic slide or joint texture weights its modes by `|g|`, because a random process has no phase to carry and only its power spectrum matters. The source scheduler combines expected powers only for independent random-event processes; shared-event tracks stay coherent, and per-sample RSS is not an independence rule.
- `mechanism_kind` selects exactly one entry point; unsupported mechanisms raise.
- `assembly_impact` requires an authored single-object assembly and endpoint contact identities. It is the no-sustained-contact special case of the group plan with direct terms off. `group_impact` supports authored N-object groups and is the entry for multi-object contact.
- A group plan prepares one shared pulse and derivative table through the unchanged double-empty-bank quadrature export, then performs one additive `sdt_pbr_render_principled_bank_from_pulses` call per compiled group in plan order. Each bank call reads the shared read-only pulses and adds into caller-cleared audio; fixed/per-sample listener gains follow the listener export contract. Hold boundaries partition time into half-open intervals; an event on a boundary belongs to the new interval. Each group renders a complete clip, and old and new group clips are summed sample by sample so old decay tails are preserved.
- A strike between two members of one group drives their pair row. A strike whose ends are in different groups drives each side in its own group, and the two pressures still sum coherently because they come from the same event. Each event's collision law is derived from its endpoint materials, dimensions, `GroupObject` mass, curvature and static flag; unsupported capabilities raise instead of guessing a shape.
- Direct radiation (volume, dipole, patch) runs once for all clip events rather than once per group, because it is a property of the contact. A silent group bank suppresses only that group's modal contribution and never suppresses its direct radiation.
- A group is a connected component, so a member belongs to one group in an interval. Shared members such as a bench occur once in that assembly and render once; no shared-member fold is needed.
- A group whose bank has no audio-band mode has an empty modal sum. Its events still appear in diagnostics and still contribute direct radiation; an empty bank is computed silence, not a reason to discard the contact.
- A summary-free strike is legal when both endpoint identities are present; event energy may come from `DiscreteStrikeEvent` when the contact has no all-or-none measurement summary.
- The group switch keeps old and new modal states separate, but both complete-clip renders remain in the sum. The approximation is no cross-group state transfer, not a truncated old tail.
- Every public group/assembly/timeline render shares source-domain accounting after all contributions are summed. For each discrete impact \(E_j\) and continuous track power \(P_i\), reference sample credit is \(Z_0/(4\pi)P_i+Z_0f_s/(4\pi)\sum_jE_j\delta_{ij}\), and metadata reports `credited_work_j = sum(P)/f_s + sum(E)`. Reference energy uses \(4\pi\sum p_{1m}^2/(Z_0f_s)\), is reported as `source_reference_energy_j`, and must not exceed input. Spatial listener audio is calculated directly and finalized per microphone from `listener_energy_j` and `listener_credit_work_j`; event credit is granted only when the propagated arrival lies inside the clip. The reference waveform is not an intermediate. Both paths apply `GLOBAL_MIC_GAIN`, float32 conversion, finite-value rejection and final PCM clipping to their own outputs.
- The graph is the model interface for new scenes; scene templates calibrate generic graphs to objects. Group rendering never selects a shape by family name.
- The native principled impact kernel is mandatory; a library without it is rejected at construction.
- Render depends on physics for plans, evidence for contact-pair data, material for priors and core for the observation.

## Continuous friction rendering

Pairwise friction uses a prepared source plan shared by the independent reference and every listener channel. Structural branches drive both acoustic graphs from the same traction realization with equal-and-opposite generalized forces. Pose-aware radiation evaluates each moving member at the listener's true pose; a local direct-texture branch uses the measured contact-position track and retarded compact propagation. Same-source branches retain phase, while independent sources add by power.

Each source's measured work is credited once. Structural and direct branches divide that source's budget rather than adding new energy, and per-source propagation credit is summed before the shared gain, float32, finite and PCM finalizer. The continuous native bank export is SDT-free and additive; existing impact ABIs remain unchanged. Legacy slides without pair sources keep their previous path.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` renderer constructors and WorldSonus scripts. Outgoing: core, material, evidence, physics, native.

## Documents

- [Engine architecture](../README.md)
- [Rendering physics](physics.md)
- [Contact groups](../physics/contact_groups.md)
- [Regression baseline](../regression.md)

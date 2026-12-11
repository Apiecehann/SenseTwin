# Pressure rendering

One-sentence responsibility: render 48 kHz mono contact pressure per mechanism from an observation and compiled plans, using Python radiation kernels and the native principled impact kernel.

```mermaid
flowchart TD
    OBS[observation] --> DISP[renderer dispatch]
    DISP --> RIGID[rigid/]
    DISP --> SLIDE[slide/]
    DISP --> JOINT[joint/]
    DISP --> SOFT[soft]
    DISP --> FLUID[fluid/]
    DISP --> GRAN[granular]
    DISP --> ASM[assembly]
    DISP --> PRE[group preload validation]
    PRE --> GRP[group]
    KERN[kernels/] --> RIGID
    KERN --> SLIDE
    KERN --> JOINT
    KERN --> SOFT
    KERN --> FLUID
    KERN --> GRP
    NATIVE[native C ABI] --> RIGID
    NATIVE --> JOINT
    NATIVE --> FLUID
    NATIVE --> GRP
    RIGID --> OUT[float32 pressure + metadata]
    SLIDE --> OUT
    JOINT --> OUT
    SOFT --> OUT
    FLUID --> OUT
    GRAN --> OUT
    ASM --> OUT
    GRP --> OUT
```

## Source ownership

| File group | Owns |
|---|---|
| `renderer.py` | `PBRPhysicalRenderer`: construction, native ABI binding, validation and mechanism dispatch. |
| `rigid/`, `slide/`, `joint/`, `fluid/` | One mechanism per subpackage: mixin, stages and family helpers. Inside `rigid/`, `contact.py` resolves contact inputs, `slide.py` builds the slide fields and their render, `finalize.py` closes the seam, rolling share, surfaces and rail, and `pulse.py` drives the native kernel. |
| `soft.py`, `granular.py` | Deformation/fracture and granular-bed mechanisms. |
| `assembly.py` | The authored `assembly_impact` entry: the single-group case of the group renderer, one object with no sustained contact. |
| `group.py` | The `group_impact` entry point for authored N-object timelines: validates group identities, required measured preload coverage for sustained contacts and posed contacts at the render boundary, renders each interval group's complete clip with one native call, routes boundary events to the new interval, sums old and new group clips, and evaluates direct radiation once for the clip. |
| `kernels/` | Modal, patch, friction, fluid, grain and deformation radiation kernels. |
| `geometry.py`, `geometry_parts.py` | Contact geometry for the authored group path comes from endpoint ports and event data; existing telemetry mechanisms retain their declared geometry handling. |
| `container_contact.py` | The rigid contact a body makes with its container, rendered for the liquid and grain voices that cannot own it. |
| `pressure_budget.py`, `group_timeline.py` | The shared public group/assembly/timeline finalizer: credited work, full-space pressure budget, microphone gain, float32 conversion, finite-value rejection and final PCM clipping. |
| `native_buffer.py` | The float64 buffer address a native export reads. |
| `constants.py` | Microphone gain and captive relaxation constants. |

## Contracts

- `render_mono_48k(observation)` returns a float32 pressure buffer plus a metadata mapping.
- Render validates authored `group_objects`, `group_holds`, `group_loads` and optional `group_preloads` before dispatch: escaped identities, unique non-self-referential `contact_ports`, endpoint identities, preload payload types, half-open intervals, posed contact geometry and immutable cached `port_rows`. Physics validates measured support-port coverage. Local port coordinates continue to drive modal sampling; derived group-frame coordinates drive contact geometry, load placement and face radiation. The telemetry adapter explicitly retains its historical abstract port pairing because it states no relative placement; authored timelines do not receive that exception. Core declares these inputs and does not import physics. `RobotSourceSlot` is provenance only and produces no sound this round.
- Render forwards measured preload evidence unchanged to physics. It does not infer missing loads or turn force/moment residuals into corrected preloads. Sustained-contact groups require complete measured evidence; analytic statics and load redistribution are removed.
- `ModalBank.radiation_gain` is a native complex value. The render kernels read `Re(g)` on the velocity channel and `Im(g)` on the acceleration/omega channel; a real gain is the legacy velocity-only readout. `_render_modal_impacts` and the native kernel use the same formula.
- The pluck sums its two radiation paths before reading them: the bank's gain plus the mount's aperture phase, read as `Re(g)` on the sine channel and `Im(g)` on the cosine channel. A stochastic slide or joint texture weights its modes by `|g|`, because a random process has no phase to carry and only its power spectrum matters. The source scheduler combines expected powers only for independent random-event processes; shared-event tracks stay coherent, and per-sample RSS is not an independence rule.
- `mechanism_kind` selects exactly one entry point; unsupported mechanisms raise.
- `assembly_impact` requires an authored single-object assembly and endpoint contact identities. It is the no-sustained-contact special case of the group plan with direct terms off. `group_impact` supports authored N-object groups and is the entry for multi-object contact.
- `group_impact` renders each distinct interval group with one native call whose first bank is the group's assembled bank and whose second is the empty bank, keeping the kernel ABI unchanged. Hold boundaries partition time into half-open intervals; an event on a boundary belongs to the new interval. Each group renders a complete clip, and old and new group clips are summed sample by sample so old decay tails are preserved.
- A strike between two members of one group drives their pair row. A strike whose ends are in different groups drives each side in its own group, and the two pressures still sum coherently because they come from the same event. Each event's collision law is derived from its endpoint materials, dimensions, `GroupObject` mass, curvature and static flag; unsupported capabilities raise instead of guessing a shape.
- Direct radiation (volume, dipole, patch) runs once for all clip events rather than once per group, because it is a property of the contact. A silent group bank suppresses only that group's modal contribution and never suppresses its direct radiation.
- A group is a connected component, so a member belongs to one group in an interval. Shared members such as a bench occur once in that assembly and render once; no shared-member fold is needed.
- A group whose bank has no audio-band mode has an empty modal sum. Its events still appear in diagnostics and still contribute direct radiation; an empty bank is computed silence, not a reason to discard the contact.
- A summary-free strike is legal when both endpoint identities are present; event energy may come from `DiscreteStrikeEvent` when the contact has no all-or-none measurement summary.
- The group switch keeps old and new modal states separate, but both complete-clip renders remain in the sum. The approximation is no cross-group state transfer, not a truncated old tail.
- Every public group/assembly/timeline render shares one finalizer after all contributions are summed. For each discrete impact \(E_j\) and continuous track power \(P_i\), sample credit is \(Z_0/(4\pi)P_i+Z_0f_s/(4\pi)\sum_jE_j\delta_{ij}\), and metadata reports `credited_work_j = sum(P)/f_s + sum(E)`. Radiated energy uses \(4\pi\sum p^2/(Z_0f_s)\) and must not exceed input. The same path then applies `GLOBAL_MIC_GAIN`, converts to float32, rejects non-finite samples and clips absolute normalized PCM to one; direct `group_impact` does not bypass it.
- The graph is the model interface for new scenes; scene templates calibrate generic graphs to objects. Group rendering never selects a shape by family name.
- The native principled impact kernel is mandatory; a library without it is rejected at construction.
- Render depends on physics for plans, evidence for contact-pair data, material for priors and core for the observation.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` renderer constructors and WorldSonus scripts. Outgoing: core, material, evidence, physics, native.

## Documents

- [Engine architecture](../README.md)
- [Rendering physics](physics.md)
- [Contact groups](../physics/contact_groups.md)
- [Regression baseline](../regression.md)

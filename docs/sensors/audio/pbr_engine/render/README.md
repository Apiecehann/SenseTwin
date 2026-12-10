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
    DISP --> GRP[group]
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
| `group.py` | The `group_impact` entry point: renders each compiled contact group with one native call whose first bank is the group's assembled bank and whose second is the empty bank, routes each event to the group and ports that own it at its time, and runs direct radiation once for all events. A group is a connected component, so a member belongs to exactly one group and its surface renders once without any fold. |
| `kernels/` | Modal, patch, friction, fluid, grain and deformation radiation kernels. |
| `geometry.py`, `geometry_parts.py` | Contact geometry resolution for declared and undeclared shapes. |
| `container_contact.py` | The rigid contact a body makes with its container, rendered for the liquid and grain voices that cannot own it. |
| `pressure_budget.py` | The passivity limit: a rendered pressure may not exceed the work the observation credits. |
| `native_buffer.py` | The float64 buffer address a native export reads. |
| `constants.py` | Microphone gain and captive relaxation constants. |

## Contracts

- `render_mono_48k(observation)` returns a float32 pressure buffer plus a metadata mapping.
- `ModalBank.radiation_gain` is a native complex value. The render kernels read `Re(g)` on the velocity channel and `Im(g)` on the acceleration/omega channel; a real gain is the legacy velocity-only readout. `_render_modal_impacts` and the native kernel use the same formula.
- The pluck sums its two radiation paths before reading them: the bank's gain plus the mount's aperture phase, read as `Re(g)` on the sine channel and `Im(g)` on the cosine channel. A stochastic slide or joint texture instead weights its modes by `|g|`, because a random process has no phase to carry and only its power spectrum matters.
- `mechanism_kind` selects exactly one entry point; unsupported mechanisms raise.
- `assembly_impact` requires an authored assembly spec, and every event must carry a contact record naming a known port and the direction it drives it. It does not read the legacy shape fields and does not need a native library change. It is the single-group case of the group plan with the direct terms off, which is the pressure it has always stated: an authored assembly names one body's faces, so its direct terms have no second contact to stay coherent with. The group entry is the one that states them.
- `group_impact` renders a compiled group plan: one native call per group, whose first bank is the group's assembled bank and whose second is the empty bank, so the kernel and its ABI stay as they are. Direct radiation (volume, dipole, patch) runs once for all events rather than once per group, because it is one fact about the contact, not about the group that carries it.
- A strike between two members of one group drives their pair row. A strike whose ends are in different groups drives each side in its own group, and the two pressures still sum coherently because they come from the same event.
- A group is a connected component, so a member belongs to one group in an interval: two blocks resting on one bench are one group and the bench renders once because it exists once, with no shared-member fold. A member that moves between contact sets over time is the group switch, not a shared member.
- A group whose bank has no audio-band mode renders silence: its one native call has no mode to drive and its pickups are one empty row per event. Because a silent group irradiates nothing, the once-per-clip direct radiation skips a contact that only silent groups carry, and the event still appears in the plan's diagnostics.
- The group path states one bank per group, so a measured-load actuator tail acts on the bank whose group owns the event's ported face. The plan states that bank per event, and an event whose face owns no group is refused rather than rendered without its tail.
- The group render carries the group-switch limit: a group that loses its contact set keeps ringing with the modes it was compiled with, the new group starts from rest, and no energy crosses between them. The render test pins that behaviour instead of leaving it implicit.
- The graph is the model interface for new scenes; a scene template may calibrate a generic graph to a legacy object, while the legacy `shape` path remains the fallback during migration.
- The native principled impact kernel is mandatory; a library without it is rejected at construction.
- Render depends on physics for plans, evidence for contact-pair data, material for priors and core for the observation.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` renderer constructors and WorldSonus scripts. Outgoing: core, material, evidence, physics, native.

## Documents

- [Engine architecture](../README.md)
- [Rendering physics](physics.md)
- [Contact groups](../physics/contact_groups.md)
- [Regression baseline](../regression.md)

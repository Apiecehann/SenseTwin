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
    KERN[kernels/] --> RIGID
    KERN --> SLIDE
    KERN --> JOINT
    KERN --> SOFT
    KERN --> FLUID
    NATIVE[native C ABI] --> RIGID
    NATIVE --> JOINT
    NATIVE --> FLUID
    RIGID --> OUT[float32 pressure + metadata]
    SLIDE --> OUT
    JOINT --> OUT
    SOFT --> OUT
    FLUID --> OUT
    GRAN --> OUT
    ASM --> OUT
```

## Source ownership

| File group | Owns |
|---|---|
| `renderer.py` | `PBRPhysicalRenderer`: construction, native ABI binding, validation and mechanism dispatch. |
| `rigid/`, `slide/`, `joint/`, `fluid/` | One mechanism per subpackage: mixin, stages and family helpers. Inside `rigid/`, `contact.py` resolves contact inputs, `slide.py` builds the slide fields and their render, `finalize.py` closes the seam, rolling share, surfaces and rail, and `pulse.py` drives the native kernel. |
| `soft.py`, `granular.py` | Deformation/fracture and granular-bed mechanisms. |
| `assembly.py` | The `assembly_impact` entry point: resolves each event's contact record to a port row and drive sign, maps it onto one compiled modal bank, then reuses the modal impulse kernel. |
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
- `assembly_impact` requires an authored assembly spec, and every event must carry a contact record naming a known port and the direction it drives it. It does not read the legacy shape fields and does not need a native library change.
- The graph is the model interface for new scenes; a scene template may calibrate a generic graph to a legacy object, while the legacy `shape` path remains the fallback during migration.
- The native principled impact kernel is mandatory; a library without it is rejected at construction.
- Render depends on physics for plans, evidence for contact-pair data, material for priors and core for the observation.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` renderer constructors and WorldSonus scripts. Outgoing: core, material, evidence, physics, native.

## Documents

- [Engine architecture](../README.md)
- [Rendering physics](physics.md)
- [Regression baseline](../regression.md)

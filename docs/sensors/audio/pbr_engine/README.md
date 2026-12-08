# Principled Physical Acoustic Engine

One-sentence responsibility: turn authored simulation telemetry, USD/config geometry and SI material priors into 48 kHz mono contact-acoustic pressure, with no task identifiers and no variant-letter branches in the physics.

The engine is a strictly layered physical solver. Every layer consumes only the conceptual payload of the layer below it, and every legacy module path (`layer1_extractor`, `layer2_principled`, `layer3_renderer`, `evidence_geometry`, `distributed_contact`, `presets`, `si_materials`, `usd_geometry`, `loaded_contact`, `granular_evidence`) is a facade over a package, so importers never need to know the internal file layout.

```mermaid
flowchart TD
    subgraph L0["L0 SI materials and presets"]
        SI["si/ knobs, prior, catalog"]
        PR["preset/ record, entries, library"]
    end
    subgraph L1["L1 causal observation"]
        EV["evidence/ authored geometry join"]
        USD["usd/ ASCII scene reading"]
        PIPE["layer1/ setup, scene_join, branch_a-g"]
        OBS["layer1/observation.py observation record"]
    end
    subgraph L2["L2 modal and contact physics"]
        IMP["layer2/ impact and slide plans"]
        BODY["layer2/ body and rail resonators"]
        DC["contact/ distributed contact kernels"]
        LOAD["loaded/ held receiver"]
    end
    subgraph L3["L3 renderer"]
        MECH["layer3/ rigid, joint, slide, fluid, granular mixins"]
        STAGE["layer3/ rigid_contact*, joint_render*, fluid_basin"]
    end
    NATIVE["native/ SDT-free principled kernel"]
    GW["geometry_warnings.py fallback and audit reports"]

    SI --> PR
    PR --> PIPE
    USD --> EV
    EV --> PIPE
    PIPE --> OBS
    GW --> EV
    OBS --> IMP
    OBS --> MECH
    IMP --> MECH
    BODY --> IMP
    DC --> MECH
    LOAD --> MECH
    NATIVE --> MECH
    STAGE --> MECH
    MECH --> OUT["48 kHz pressure and render metadata"]
```

## Layers

| Layer | Packages | Responsibility |
|---|---|---|
| **L0** | `si/`, `preset/` | SI material priors with knob projection, authored material presets, and the acoustic library that caches measured strip samples. |
| **L1** | `evidence/`, `usd/`, `layer1/` | Join authored body geometry, materials and sidecar telemetry into one causal observation, branch by branch, strictly from information available up to each sample. |
| **L2** | `layer2/`, `contact/`, `loaded/` | Compile observations into modal banks and contact plans, then provide the radiation kernels those plans need. |
| **L3** | `layer3/`, `native/` | Render pressure per mechanism. Mechanism entry points live in `layer3/renderer.py`; each mechanism body is staged into `layer3/` modules that share a state object. |

## Contracts

`layer1/observation.py` defines the payload that crosses from L1 into L2 and L3. It is the only object those layers read, and it carries the geometry provenance fields (`primary_shape_source`, `secondary_shape_source`, `audit_geometry`, `geometry_audit`) that `geometry_warnings.py` documents.

`flow.py` carries the `StageFinished` signal. A staged render or plan function raises it instead of returning early, so a coordinator can turn the tail of a computation back into a normal return without threading a sentinel through every stage.

`native/principled_exports.cpp` is the single C ABI of the principled impact kernel. `native/principled_kernel.cpp` holds the SDT-free implementation, `native/sdt_bridge.cpp` holds the optional SDT-backed fluid, friction and coupled-impact voices, and `native/CMakeLists.txt` builds the kernel as `pbr_principled`. `scripts/build_native.py` drives CMake on MSVC and gcc.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` constructors (`PBRAcousticLibrary`, `PBRPhysicalRenderer`, `extract_scene_observation`) and the WorldSonus conditioning scripts (`scripts/render_sonic_bench_pbr.py`, which builds the native library and renders the 364-slot release).

Outgoing: 48 kHz float32 pressure plus a render metadata mapping to the audio sensor layer and to WorldSonus peak controls. The engine never writes datasets or videos itself.

## Shaping the shape evidence

Declared shapes are authoritative: the engine uses whatever the scene declares. Two reports cover the weaker cases, and both derive from `GeometryEvidenceWarning`:

| Warning | When | Default |
|---|---|---|
| `GeometryFallbackWarning` | A contact body declares no shape and the engine assumes one. | Emitted. |
| `GeometryAuditWarning` | `audit_geometry=True` and a declared shape is outside the engine registry. | Silent until audit is requested. |

`scripts/audit_acoustic_geometry.py` scans a release tree for both cases and exits `2` when `SENSETWIN_SONIC_BENCH_ROOT` is unset.

## Documents

- [Regression baseline](regression.md) — the pinned PCM baseline, tolerance policy and dependency pins.

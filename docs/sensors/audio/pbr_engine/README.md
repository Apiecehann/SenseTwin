# Principled Physical Acoustic Engine

One-sentence responsibility: turn authored simulation telemetry, USD/config geometry and SI material priors into 48 kHz mono contact-acoustic pressure, with no task identifiers and no variant-letter branches in the physics.

The engine is organized by domain, not by historical layer number. Each domain may import only the domains below it; the module-level import graph is enforced by `tests/sensors/pbr_engine/test_architecture.py`.

```mermaid
flowchart TD
    subgraph CORE["core/ — contracts"]
        C1[constants · shapes · flow]
        C2[observation payload]
        C3[contact law]
        C4[calibration]
    end
    subgraph MAT["material/ — data"]
        M1[si prior · knobs]
        M2[preset · library]
    end
    subgraph EV["evidence/ — scene evidence"]
        E1[usd parser]
        E2[assets · bodies · scaling]
        E3[apply · projection]
        E4[warnings · deformation · release]
    end
    subgraph PHY["physics/ — compilation"]
        P1[bodies · bank]
        P2[modal]
        P3[body · impact · slide]
        P4[loaded · strike]
    end
    subgraph EXT["extraction/ — observation"]
        X1[branches a–g]
        X2[granular]
        X3[pipeline · dsp]
    end
    subgraph REN["render/ — pressure"]
        R1[dispatch]
        R2[rigid · slide · joint · soft · fluid · granular]
        R3[kernels]
    end
    NATIVE["native/ C ABI"]
    SUP["supplement.py"]

    MAT --> CORE
    EV --> CORE
    EV --> MAT
    PHY --> CORE
    PHY --> MAT
    EXT --> CORE
    EXT --> MAT
    EXT --> EV
    REN --> CORE
    REN --> MAT
    REN --> EV
    REN --> PHY
    REN --> NATIVE
    SUP --> CORE

    click CORE "core/README.md" "core module"
    click MAT "material/README.md" "material module"
    click EV "evidence/README.md" "evidence module"
    click PHY "physics/README.md" "physics module"
    click EXT "extraction/README.md" "extraction module"
    click REN "render/README.md" "render module"
```

## Modules

| Module | Responsibility | Documents |
|---|---|---|
| `core/` | Shared contracts: constants, shape vocabulary, staged signal, observation payload, contact law and calibration. | [core](core/README.md) |
| `material/` | SI material priors, knobs, authored presets and the measured-strip library. | [material](material/README.md) |
| `evidence/` | USD parsing, asset inventory, geometry/material join and shape warnings. | [evidence](evidence/README.md) |
| `physics/` | Modal banks, contact laws, impact/slide plans, held receiver and strike completion. | [physics](physics/README.md) |
| `extraction/` | Prefix-causal observation extraction, including granular scheduling. | [extraction](extraction/README.md) |
| `render/` | Per-mechanism 48 kHz pressure, radiation kernels and native binding. | [render](render/README.md) |
| `supplement.py` | Controlled WorldSonus neural fluid texture blended onto a physical track. | This page |
| `native/` | The single C ABI of the principled impact kernel and the optional SDT voices. | This page |

The formulas behind the physical models are recorded next to the code that owns them: [contact and modal formulas](core/physics.md), [physics models](physics/physics.md), [rendering physics](render/physics.md) and [extraction physics](extraction/physics.md).

## Dependency direction

| From \ To | core | material | evidence | physics | extraction | render |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| **core** | — | ✗ | ✗ | ✗ | ✗ | ✗ |
| **material** | ✓ | — | ✗ | ✗ | ✗ | ✗ |
| **evidence** | ✓ | ✓ | — | ✗ | ✗ | ✗ |
| **physics** | ✓ | ✓ | ✗ | — | ✗ | ✗ |
| **extraction** | ✓ | ✓ | ✓ | ✗ | — | ✗ |
| **render** | ✓ | ✓ | ✓ | ✓ | ✗ | — |

A few function-local imports remain for lazy registry lookups and optional heavy dependencies; the architecture test allows them only when they follow the same matrix.

## Contracts

`core/observation.py` defines the payload crossing from extraction into physics and render. It is the only object those modules read, and it carries the geometry provenance fields (`primary_shape_source`, `secondary_shape_source`, `audit_geometry`, `geometry_audit`) that `evidence/warnings.py` documents.

`core/flow.py` carries `StageFinished`. A staged computation raises it instead of returning early, so a coordinator can turn the tail of a computation back into a normal return without threading a sentinel through every stage.

`native/principled_exports.cpp` is the single C ABI of the principled impact kernel. `native/principled_kernel.cpp` holds the SDT-free implementation, `native/sdt_bridge.cpp` holds the optional SDT-backed fluid, friction and coupled-impact voices, and `native/CMakeLists.txt` builds the kernel as `pbr_principled`. `scripts/build_native.py` drives CMake on MSVC and gcc.

## Compatibility facades

The root modules `layer1_extractor.py`, `layer2_principled.py`, `layer3_renderer.py`, `evidence_geometry.py`, `distributed_contact.py`, `presets.py`, `si_materials.py`, `usd_geometry.py`, `loaded_contact.py`, `granular_evidence.py`, `deformation_evidence.py`, `release_materials.py`, `geometry_warnings.py`, `sim_bridge.py`, `flow.py` and `layer4_supplement.py` remain importable for external callers. They are the only compatibility layer: engine subpackages must import concrete modules, never these facades.

## Incoming and outgoing connections

Incoming: `sensetwin.sensors.audio` constructors (`PBRAcousticLibrary`, `PBRPhysicalRenderer`, `extract_scene_observation`) and the WorldSonus conditioning scripts (`scripts/render_sonic_bench_pbr.py`, which builds the native library and renders the 364-slot release).

Outgoing: 48 kHz float32 pressure plus a render metadata mapping to the audio sensor layer and to WorldSonus peak controls. The engine never writes datasets or videos itself.

## Verification

```bash
pytest -q tests/sensors/pbr_engine/
```

`tests/sensors/pbr_engine/test_architecture.py` enforces the dependency matrix, the absence of wildcard imports and eager domain initializers, the import-breadth budget and the 300-line file limit. The regression baseline and its pinned environment are documented in [regression.md](regression.md). Three fluid-native tests skip when the externally distributed SDT binary is absent.

## Documents

- [Core](core/README.md) · [Material](material/README.md) · [Evidence](evidence/README.md)
- [Physics](physics/README.md) · [Extraction](extraction/README.md) · [Render](render/README.md)
- [Regression baseline](regression.md)

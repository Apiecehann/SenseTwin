# Principled Physical Acoustic Engine (`sensetwin.sensors.audio.pbr_engine`)

First-principles SI-unit physical contact-acoustic synthesis engine powering **SenseTwin-SonicBench** (91 scenes, 364 controlled A/B/C/D variants across rigid impact, sliding/rolling/scraping, mechanical joints & seals, soft deformation & fracture, fluids, and granular beds) and **WorldSonus** (`peaks/final.pt`, 19-ch causal Bands+Peaks) neural rendering.

## Architecture

| Layer | Module(s) | Role |
|---|---|---|
| **Layer 0: SI Materials & Presets** | `si_materials.py`, `presets.py`, `data/sim_calibration_tables.json` | Exact SI elastic moduli, density, wave speeds, roughness, viscosity, surface tension, and porosity — zero task IDs or variant branches. |
| **Layer 1: Causal Observation Extraction** | `layer1_extractor.py`, `evidence_geometry.py`, `usd_geometry.py`, `deformation_evidence.py`, `granular_evidence.py`, `release_materials.py` | Strictly prefix-causal extraction of contact forces, slip speeds, discrete impulse energies, fluid flow/fill state, granular arrivals, and real 3D USD/config body geometry. |
| **Layer 2: Modal & Contact Physics** | `layer2_principled.py`, `loaded_contact.py`, `distributed_contact.py` | Kirchhoff plate/shell/beam/block eigenmodes, Hunt-Crossley contact duration, LuGre friction, Minnaert fluid bubbles & viscosity jets, Biot porous foam, Hertz bed-floor series compression, and Koss-Alfredson grain scatter. |
| **Layer 3: Native C++ / SDT Renderer** | `layer3_renderer.py`, `sim_bridge.py`, `native/sdt_fluid_stream.cpp` | 48 kHz mono pressure rendering with native C++ SDT LuGre, fluid stir, and coupled/principled impact kernels (`5` C ABI exports) plus strict energy passivity and headroom control. |
| **WorldSonus Conditioning Bridge** | `scripts/render_sonic_bench_pbr.py`, `scripts/dub_sonic_bench_worldsonus.py` | Lossless 48 kHz physics rendering, zero-cheating AST invariant audit, and 19-ch causal Bands+Peaks conditioning into WorldSonus with SHA-256 incremental provenance. |

## Verification

```bash
# Full physical-acoustic regression suite
pytest -q tests/sensors/pbr_engine/
```

The regression baseline and its pinned environment are documented in
`docs/sensors/audio/pbr_engine/regression.md`. Three fluid-native tests skip
when the externally distributed SDT binary is absent.

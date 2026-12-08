# Principled Physical Acoustic Engine (`sensetwin.sensors.audio.pbr_engine`)

First-principles SI-unit physical contact-acoustic synthesis engine powering **SenseTwin-SonicBench** (91 scenes, 364 controlled A/B/C/D variants across rigid impact, sliding/rolling/scraping, mechanical joints & seals, soft deformation & fracture, fluids, and granular beds) and **WorldSonus** (`peaks/final.pt`, 19-ch causal Bands+Peaks) neural rendering.

## Architecture

| Layer | Packages | Role |
|---|---|---|
| **Layer 0: SI materials & presets** | `si/`, `preset/` | Exact SI elastic moduli, density, wave speeds, roughness, viscosity, surface tension and porosity; authored material presets and the acoustic library. |
| **Layer 1: Causal observation** | `evidence/`, `usd/`, `layer1/` | Strictly prefix-causal join of contact forces, slip speeds, discrete impulse energies, fluid flow/fill state, granular arrivals and authored body geometry. |
| **Layer 2: Modal & contact physics** | `layer2/`, `contact/`, `loaded/` | Kirchhoff plate/shell/beam/block eigenmodes, Hunt-Crossley contact duration, LuGre friction, Minnaert bubbles, Biot foam, Hertz bed compression and Koss-Alfredson grain scatter. |
| **Layer 3: Renderer** | `layer3/`, `native/` | 48 kHz mono pressure rendering; each mechanism body is staged into context-passing modules, and the principled impact kernel is a single SDT-free C++ target. |
| **WorldSonus conditioning** | `scripts/render_sonic_bench_pbr.py` | Lossless 48 kHz rendering, zero-cheating AST invariant audit and 19-ch causal Bands+Peaks conditioning. |

Every legacy module path (`layer1_extractor`, `layer2_principled`, `layer3_renderer`, `evidence_geometry`, `distributed_contact`, `presets`, `si_materials`, `usd_geometry`, `loaded_contact`, `granular_evidence`) remains importable as a facade over its package.

See [docs/sensors/audio/pbr_engine/README.md](../../../../docs/sensors/audio/pbr_engine/README.md) for the layer diagram and provenance contracts.

## Verification

```bash
# Full physical-acoustic regression suite
pytest -q tests/sensors/pbr_engine/
```

The regression baseline and its pinned environment are documented in
[docs/sensors/audio/pbr_engine/regression.md](../../../../docs/sensors/audio/pbr_engine/regression.md).
Three fluid-native tests skip when the externally distributed SDT binary is
absent.

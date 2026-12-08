# Principled Physical Acoustic Engine (`sensetwin.sensors.audio.pbr_engine`)

First-principles SI-unit physical contact-acoustic synthesis engine powering **SenseTwin-SonicBench** (91 scenes with 348 catalogued A/B/C/D variant records; the release manifest fills 364 A–D slots across rigid impact, sliding/rolling/scraping, mechanical joints & seals, soft deformation & fracture, fluids, and granular beds) and **WorldSonus** (`peaks/final.pt`, 19-ch causal Bands+Peaks) neural rendering.

## Architecture

The engine is organized by domain, not by historical layer number:

| Module | Role |
|---|---|
| `core/` | Constants, shape vocabulary, staged signal, causal observation payload, contact-law primitives and pinned calibration. |
| `material/` | SI material priors and knobs (`si/`), authored presets and the measured-strip library (`preset/`). |
| `evidence/` | USD parsing, asset inventory, geometry/material join and shape warnings. |
| `physics/` | Modal banks, contact laws, impact/slide plans, held receiver and strike completion. |
| `extraction/` | Prefix-causal observation extraction, including granular event scheduling. |
| `render/` | 48 kHz mono pressure per mechanism, radiation kernels and the native binding. |

Each domain may import only the domains below it. The dependency matrix, import-breadth budget and 300-line file limit are enforced by `tests/sensors/pbr_engine/test_architecture.py`.

Every compatibility module path (`evidence_geometry`, `distributed_contact`, `presets`, `si_materials`, `usd_geometry`, `loaded_contact`, `granular_evidence`, `deformation_evidence`, `release_materials`, `geometry_warnings`, `sim_bridge`, `flow`) remains importable as a root facade. The extraction, physics and render surfaces are reached through their domain packages. Engine subpackages import concrete modules, never these facades.

See [docs/sensors/audio/pbr_engine/README.md](../../../../docs/sensors/audio/pbr_engine/README.md) for the architecture diagram, dependency table and module documentation.

## Verification

```bash
# Full physical-acoustic regression suite
pytest -q tests/sensors/pbr_engine/
```

The regression baseline and its pinned environment are documented in
[docs/sensors/audio/pbr_engine/regression.md](../../../../docs/sensors/audio/pbr_engine/regression.md).
Three fluid comparisons and the native-fluid ordering check skip when the
externally distributed SDT binary is absent.

# SenseTwin Documentation

Welcome to the SenseTwin technical documentation:

1. **[Installation & Verification (`installation.md`)](installation.md)** — System prerequisites, Vulkan vs. headless Warp setup, USD model-converter environment, and SHA-256 asset management.
2. **[Usage, Python API & Dataset Schema (`usage_and_data.md`)](usage_and_data.md)** — Python `env.reset()/step()` quickstart, complete `scripts/collect.py` options, HDF5/Zarr tensor layout, and multimodal policy YAML configuration.
3. **[Multisensory Physics & Calibration (`sensors_and_calibration.md`)](sensors_and_calibration.md)** — Two-way 85 kPa Newton VBD soft-body mechanics, real-vs-sim GelSight Mini (`640x480`) and OpenViTac XenseWS (`400x700`) calibration, multi-view 3D fusion, and contact audio.
4. **[System Architecture (`architecture.md`)](architecture.md)** — Five-layer package organization (`sim`, `robots`, `sensors`, `envs`, `learning`).
5. **[Sim-to-Real Deployment (`../real_world/README.md`)](../real_world/README.md)** — Hardware driver protocols, `SenseTwinObservationAligner`, and 30 Hz closed-loop physical robot execution.

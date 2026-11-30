# SenseTwin

Official implementation of **SenseTwin** — a modular real-to-sim embodied simulation, multimodal data-collection, and imitation-learning framework built on **Isaac Lab**, **Newton 1.6** (Featherstone + VBD soft-body coupling), **NVIDIA Warp**, and **OVRTX**.

SenseTwin enables systematic scaling and transfer across visual, 3D geometric, calibrated optical tactile (**GelSight Mini** & **OpenViTac XenseWS**), contact-force, and acoustic modalities on contact-rich manipulation benchmarks.

---

## Key Capabilities

| Modality / Subsystem | Implementation Highlights |
| :--- | :--- |
| **Multi-View RGB-D Vision** | Calibrated Intel RealSense **D435i** scene cameras and eye-in-hand **D405** wrist cameras; supports fast `newton_warp` raycasting and photorealistic `ovrtx` path tracing with domain-randomized HDRIs and PBR tabletops. |
| **3D Geometry (Point Cloud & Voxels)** | Metric depth unprojection, multi-view fused point clouds with farthest-point sampling (`(T, N, 6)` for DP3), and sparse/dense 3D volumetric voxel grids. |
| **2-Way Soft-Body + GPU-Taxim Tactile** | `85 kPa` Neo-Hookean tetrahedral finite-element finger pads in Newton VBD with two-way rigid-soft penalty reaction forces (`deps/newton_reaction.py`), coupled to a pure-PyTorch CUDA **GPU-Taxim** photometric renderer (`hardware/sensors/taxim_optical.py`) calibrated against real **GelSight Mini (`640x480` L/R)** and **OpenViTac XenseWS (`400x700` `OG000846`/`OG001512`)** hardware. |
| **Contact Force & Causal Audio** | Named 6D per-jaw contact resultants plus online 30 Hz causal 64-bin Log-Mel contact audio (`hardware/sensors/audio_sensor.py`) and optional 48 kHz neural audio dubbing (`tools/worldsonus_dub.py`). |
| **Manipulation Tasks & Policies** | Precision insertion (`PegInsert`), articulated manipulation (`DrawerCycle`, `HingeDoorArc`), daily manipulation (`MoveCup`, `CubePlate`, `HangMug`, `ObstaclePickPlace`), and end-to-end **ACT** & **Diffusion Policy** training/evaluation. |

---

## Repository Layout

```text
SenseTwin/
├── assets/          # Asset fetcher, SHA-256 manifest, robot composite USD builders, and calibrated tactile packs
│   ├── franka_fr3/  # Tracked official Franka Research 3 (FR3) URDF, hand-eye extrinsics, and meshes
│   ├── tactile/     # Tracked GelSight Mini (640x480 L/R) & XenseWS (OG000846/OG001512 400x700) calibration LUTs
│   └── sources/     # Pinned remote asset declarations (Franka Panda, Robotiq 2F-85, room & PBR materials)
├── control/         # Scripted task experts, cuRobo/differential IK controllers, and policy wrappers
├── deps/            # Dependency verifier, Newton 1.6 + VBD two-way soft-rigid coupling, and USD model converters
├── export/          # Synchronized multimodal dataset writers (HDF5, Zarr, LeRobot)
├── hardware/        # Robot profiles, kinematics, cameras, 3D point clouds, VBD tactile pads, GPU-Taxim, and audio
├── logger/          # Structured console & JSONL run telemetry
├── policy/          # Multimodal encoders (ViT, ResNet, PointNet/DP3, tactile, audio) + ACT & Diffusion Policy heads
├── recording/       # Step-aligned episode recorder (`policy` + `privileged` blocks & `spec_hash` provenance)
├── runtime/         # Vectorized rollout loop, environment lifecycle, and seed management
├── tasks/           # Gymnasium/IsaacLab task registries, MDP terms, and `Lab-Real2Sim` benchmark tasks
├── visualization/   # Multi-panel synchronized video compositors (RGB + Tactile RGB + Marker Shear + 3D views)
├── tools/           # Reusable CLI entry points (every tool supports `--help`; see `examples/` for invocations)
├── experiments/     # Standalone paper scaling-law probes, SVD/AUROC audits, and figure scripts
├── examples/        # Canonical single-command `run.sh` specifications and YAML configs
├── docs/            # Numbered architectural design documents (`01-dependencies` through `11-runtime`)
└── tests/           # Unit tests, regression checks, and repository-hygiene scanners
```

---

## Supported Robot Profiles (`hardware/robots/profiles.py`)

| `--robot` Profile | Arm + Gripper | Tactile Configuration |
| :--- | :--- | :--- |
| `franka_panda` | Franka Emika Panda + Panda Hand | Standard / optional gel pad |
| `franka_robotiq` | Franka Research 3 (FR3) + Robotiq 2F-85 | Rigid / optional pad |
| `franka_robotiq_gelsight` | Franka Research 3 (FR3) + Robotiq 2F-85 | Dual **GelSight Mini** (`640x480` calibrated L/R backgrounds, LEDs, `7x9` black dots) |
| `franka_robotiq_xense` | Franka Research 3 (FR3) + Robotiq 2F-85 | Dual **OpenViTac XenseWS** (`400x700` `OG000846` L / `OG001512` R + FOTS shear markers) |
| `aloha_vx300s` | ViperX-300S (ALOHA 2 CAD) | Standard fingers |
| `aloha_vx300s_gelsight` | ViperX-300S (ALOHA 2 CAD) | Dual **GelSight Mini** (`640x480`) |

> **Note:** Composite `.usdc` robot assemblies under `assets/models/` are Git-ignored and automatically built on first launch from `assets/franka_fr3/`, `assets/menagerie_robotiq/`, and `assets/tactile/`. See [`docs/04-hardware/lab-real2sim.md`](docs/04-hardware/lab-real2sim.md) (`docs/04-hardware §18`).

---

## Quickstart

### Prerequisites
- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8 on RTX 4090 / L40S)
- **Python**: `3.12` managed via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU**: NVIDIA RTX GPU with recent Vulkan + CUDA drivers

### 1. Clone and Create Environment

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

uv venv --python 3.12 .venv
```

### 2. Install & Verify Stack Dependencies

`tools/deps.py` provisions Isaac Lab, cuRobo, PyTorch, Warp `1.17.0`, Newton `1.6.0` (from [`deps/overrides.txt`](deps/overrides.txt)), and an isolated `.venv/model-converters` USD conversion helper:

```bash
uv run python tools/deps.py --renderers ovrtx
uv run python tools/deps.py --check --renderers ovrtx
```

*(For headless Warp-only machines without Vulkan raytracing, pass `--renderers none`.)*

### 3. Fetch & Verify External Asset Packs

Calibrated tactile LUTs (`assets/tactile/`), FR3 meshes (`assets/franka_fr3/`), and studio HDRIs (`assets/indoor-backgrounds/`) are tracked directly in Git. Fetch the remaining external robot/scene packs once:

```bash
uv run python -m assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
uv run python -m assets verify franka_panda menagerie_robotiq embodied_room workbench_materials --digest
```

---

## Common Workflows

### 1. Minimal Physics & Factory Smoke Check

```bash
# Camera-free Warp physics smoke check
uv run python tools/run_task.py --task OSL-MoveCup-Franka-Warp-v0 --mode smoke --controller zero --num-envs 1 --episodes 1 --deps check

# Scripted MoveCup rollout with OVRTX cameras
uv run python tools/run_task.py --mode eval --controller scripted --num-envs 1 --episodes 1 --seed 7 --video --deps check
```

### 2. Lab-Real2Sim Multimodal Collection (`tools/osl_run.py`)

Collect synchronized RGB-D, fused 3D FPS point clouds, 2-way VBD + GPU-Taxim optical tactile (`GelSight Mini` or `XenseWS`), 6D contact forces, and causal audio on `Lab-Real2Sim`:

```bash
# Parallel GPU collection (16 successful demos with GelSight Mini on PegInsert / CubePlate / DrawerCycle / AudioHinge)
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_run.py   --task OSL-CubePlate-Franka-Warp-v0   --robot franka_robotiq_gelsight   --renderer newton_warp --width 160 --height 120 --no-second-scene   --num-envs 8 --episodes 16 --max-steps 300 --only-success --fps-points 1024   --out outputs/cubeplate_gelsight_16demos

# Swap `--robot franka_robotiq_xense` for calibrated dual XenseWS (400x700) tactile sensing,
# or `--renderer ovrtx --width 400 --height 300` for raytraced visual quality.
```

### 3. Multimodal Policy Training & Closed-Loop Evaluation

```bash
# Train ACT or Diffusion Policy from recorded HDF5/run directories (inspect all flags via --help)
.venv/bin/python tools/train_task.py --help

# Evaluate a trained multimodal checkpoint closed-loop on Lab-Real2Sim and export rollout MP4
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_eval.py   --checkpoint outputs/train_rgb_tactile/checkpoint.pt   --task OSL-CubePlate-Franka-Warp-v0   --robot franka_robotiq_gelsight   --renderer newton_warp --width 160 --height 120 --no-second-scene   --episodes 8 --num-envs 4 --seed 1000   --out outputs/eval_rgb_tactile
```

---

## Testing & Verification

Run the fast repository-hygiene, contract, citation, CLI `--help`, and tactile/coupling unit tests before opening a pull request:

```bash
# Fast static hygiene + CLI --help checks (~15s, no GPU simulation required)
.venv/bin/pytest   tests/test_contracts.py   tests/test_docs_citations.py   tests/test_module_boundaries.py   tests/test_repository_files.py   tests/test_run_paths.py   tests/test_test_module_names.py   tests/test_tool_help.py

# Newton 2-way soft-body reaction & Lab-Real2Sim tactile calibration regression suite
PYTHONPATH=. .venv/bin/pytest   tests/deps/test_newton_reaction.py   tests/hardware/test_real2sim_codex_regressions.py
```

---

## Documentation & Team Collaboration

- **Architecture & Module Design**: [`docs/README.md`](docs/README.md)
- **Lab-Real2Sim Hardware & Tactile Calibration**: [`docs/04-hardware/lab-real2sim.md`](docs/04-hardware/lab-real2sim.md)
- **Canonical Tool Invocations**: [`examples/`](examples/)
- **Paper Scaling-Law Experiments**: [`experiments/README.md`](experiments/README.md)
- **Historical Validation & Phase-One Logs**: [`VALIDATION.md`](VALIDATION.md)
- **Team Collaboration & PR Guide**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Engineering Rules & Invariants**: [`AGENTS.md`](AGENTS.md)

## License

Licensed under the [Apache License 2.0](LICENSE).

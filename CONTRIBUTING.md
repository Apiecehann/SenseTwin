# Contributing & Team Collaboration Guide

Welcome to **SenseTwin: Learning Real-World Manipulation from Multisensory Simulation**!

## 1. Fresh-Clone Onboarding

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

uv venv --python 3.12 .venv
uv run python scripts/setup_env.py --renderers ovrtx
uv run python scripts/setup_env.py --check --renderers ovrtx
uv pip install --python .venv/bin/python --no-deps -e .

.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
```

## 2. Package Ownership & Where New Code Belongs

| Directory | Responsibility |
| :--- | :--- |
| `sensetwin/config/` | Typed loading and validation of YAML settings |
| `sensetwin/math/` | Batched numerical primitives shared by sensors and robots |
| `sensetwin/runs/` | Run identity, run artefacts, and episode metrics |
| `sensetwin/assets/` | Asset manifests, cache state, and path resolution |
| `sensetwin/sim/` | Physics backends, Newton 1.6 VBD two-way soft-body coupling, USD conversion & rollout loop |
| `sensetwin/content/` | Procedural USD, scene decoration, object appearance, and geometry generation |
| `sensetwin/robots/` | Calibrated robot profiles (FR3, Robotiq, ALOHA 2), kinematics, cuRobo & gripper composites |
| `sensetwin/sensors/` | `vision/` (RealSense), `geometry/` (3D PC & voxels), `tactile/` (VBD + GPU-Taxim), `audio/` |
| `sensetwin/envs/` | `SenseTwin-*-v0` manipulation environments, MDP terms & `controllers/` |
| `sensetwin/runtime/` | CLI adaptation, run plans, environment lifecycle, recording adapters, and run logs |
| `sensetwin/learning/` | `recording/`, `export/` (HDF5/Zarr/LeRobot), training, policies, and `visualization/` |
| `real_world/` | Physical robot driver protocols, `SenseTwinObservationAligner` & 30 Hz deployment loop |
| `scripts/` & `configs/` | Clean CLI entry points (`--help` required) and declarative YAML sheets |

## 3. Git & Storage Rules

- **Tracked in Git**: Python source (`sensetwin/`, `scripts/`, `real_world/`, `tests/`), YAML `configs/`, `docs/` (including `docs/media/`), and lightweight hardware calibration packs (`assets/tactile/`, `assets/franka_fr3/`, `assets/pads/`, `assets/wrappers/`, `assets/sources/`).
- **Never commit (`.gitignore`)**: `runs/`, `outputs/`, `videos/`, `models/`, `data/`, `temp/`, `.venv/`, `assets/models/`, `assets/franka_panda/`, `assets/menagerie_robotiq/`. Share large `.h5` datasets and `.pt` checkpoints via shared storage or HuggingFace.

## 4. Pre-PR Verification

Before opening a Pull Request (`feat/<topic>`, `fix/<topic>`, `sim2real/<topic>`):

```bash
.venv/bin/pytest tests/ -q
git status
```

- **Tests describe behaviour.** A test must fail only where a run would raise, lose data, or replay wrong. Dependency direction and module ownership are contracts in `docs/architecture.md`, held by review.

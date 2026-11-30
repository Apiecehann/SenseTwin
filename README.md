<div align="center">

# SenseTwin: Learning Real-World Manipulation from Multisensory Simulation

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Simulation](https://img.shields.io/badge/Simulation-Isaac%20Lab%20%2B%20Warp-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Docs](https://img.shields.io/badge/Docs-Guide%20%26%20API-00B4D8)](docs/README.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Highlights**](#highlights) · [**Installation**](#installation) · [**Quickstart**](#quickstart) · [**Benchmarks & Embodiments**](#benchmarks--embodiments) · [**Codebase & Docs**](#codebase--documentation) · [**Citation**](#citation)

<br>

![SenseTwin Overview](docs/media/figures/sensetwin_hero_banner.png)

</div>

**SenseTwin** is a unified multisensory simulation and imitation-learning framework designed to bridge the sim-to-real gap in contact-rich robotic manipulation. Within a single GPU-accelerated environment, SenseTwin synchronizes hardware-calibrated **2D multi-view vision**, **3D spatial geometry** (point clouds & voxels), **visuotactile touch**, and **contact-driven audio**—enabling systematic multisensory policy training, modality scaling analysis, and direct transfer to physical robot hardware.
---

## Highlights

- **Two-Way Soft-Body Tactile Physics** — Tetrahedral finite-element elastomer pads in Newton 1.6 VBD coupled bidirectionally with articulated rigid-body dynamics for compliant, penetration-free grasping and shear.
- **Hardware-Calibrated Multisensory Suite** — Synchronized RealSense RGB-D (`D435i` / `D405`), fused workspace 3D point clouds & voxels, GPU-Taxim optical tactile (**GelSight Mini** & **OpenViTac XenseWS**), 6D jaw wrenches, and causal contact audio.
- **Contact-Rich Manipulation Suite** — 18 tasks spanning precision insertion, articulated mechanisms, deformable objects, and tabletop manipulation across **Franka FR3 (Robotiq 2F-85)** and **ALOHA 2 (ViperX-300S)**.
- **Unified Policy Learning & Sim-to-Real** — Out-of-the-box **ACT** and **Diffusion Policy** training across arbitrary modality combinations, paired with a matched `real_world/` observation aligner and 30 Hz deployment runner.

---

## Installation

Requires **Linux** (Ubuntu 22.04+), **Python 3.12**, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), and an **NVIDIA RTX GPU** (see [`docs/installation.md`](docs/installation.md) for driver details and headless server options).

```bash
# 1. Clone repository and create Python 3.12 virtual environment
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin
uv venv --python 3.12 .venv

# 2. Provision Isaac Lab, cuRobo, Newton 1.6 & Warp, then install sensetwin
uv run python scripts/setup_env.py --renderers ovrtx
uv pip install --python .venv/bin/python --no-deps -e .

# 3. Download SHA-256-verified robot and scene assets (FR3 & tactile calibration LUTs are included in Git)
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
```

---

## Quickstart

### 1. Collect Multisensory Demonstrations
Collect parallel GPU demonstrations (RGB-D, fused 3D point clouds, calibrated optical tactile, 6D force, and audio) into HDF5:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-PegInsert-v0 --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --num-envs 8 --episodes 32 --only-success --no-zarr \
  --out outputs/peginsert_gelsight
```

### 2. Train a Multisensory Policy
Train an **ACT** or **Diffusion Policy** checkpoint using any modality configuration under [`configs/policies/`](configs/policies/):

```bash
.venv/bin/python scripts/train.py \
  --dataset outputs/peginsert_gelsight/dataset/franka_robotiq_gelsight.h5 \
  --model-config configs/policies/visuo_tactile_act.yaml \
  --steps 10000 --batch-size 32 --device cuda:0 \
  --run-root outputs/policies --tag peginsert_visuo_tactile
```

### 3. Evaluate Closed-Loop in Simulation
Run batched held-out rollouts and export synchronized evaluation metrics and video:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/eval.py \
  --checkpoint outputs/policies/<run-dir>/checkpoint.pt \
  --task SenseTwin-PegInsert-v0 --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --episodes 16 --num-envs 4 --seed 1000 --out outputs/eval_peginsert
```

> For the Python `env.reset() / env.step()` API, full CLI flags, and HDF5 dataset schema, see **[Usage & Dataset Guide (`docs/usage_and_data.md`)](docs/usage_and_data.md)**.

---

## Benchmarks & Embodiments

| Sensor Embodiment | `SenseTwin-PegInsert-v0` | `SenseTwin-DrawerCycle-v0` | `SenseTwin-HingeDoor-v0` |
| :---: | :---: | :---: | :---: |
| **Franka FR3 +<br>GelSight Mini** | ![Peg GelSight](docs/media/demos/peg_gelsight.gif) | ![Drawer GelSight](docs/media/demos/drawer_gelsight.gif) | ![Hinge GelSight](docs/media/demos/hinge_gelsight.gif) |
| **Franka FR3 +<br>OpenViTac XenseWS** | ![Peg XenseWS](docs/media/demos/peg_xense.gif) | ![Drawer XenseWS](docs/media/demos/drawer_xense.gif) | ![Hinge XenseWS](docs/media/demos/hinge_xense.gif) |

- **Supported Robots (`--robot`)**: `franka_robotiq_gelsight`, `franka_robotiq_xense`, `aloha_vx300s_gelsight`, `aloha_vx300s`, `franka_robotiq`, `franka_panda`.
- **Task Suite (`--task`)**: Run `.venv/bin/python scripts/collect.py --list-tasks` to inspect all 18 tasks across precision assembly (`PegInsert`, `ThreadCycle`, `Bulb`, `IkeaTable`), articulated mechanisms (`DrawerCycle`, `HingeDoor`, `SpringButton`), tabletop skills (`CubePlate`, `MoveCup`, `HangMug`, `ObstaclePickPlace`, `PushBlock`), and deformable/delicate manipulation (`SliceFruit`, `EggCarton`, `ClothFold`).

---

## Codebase & Documentation

```text
SenseTwin/
├── sensetwin/          # Core library: sim/ | robots/ | sensors/ | envs/ | learning/ | assets/
├── scripts/            # CLI entry points: setup_env.py, collect.py, train.py, eval.py, dub_audio.py
├── configs/            # Policy (ACT / DP), sensor, and task YAML configurations
├── assets/             # Calibrated FR3 hand-eye/meshes & GelSight Mini / XenseWS optical LUTs
├── real_world/         # Physical robot protocols, observation aligner & 30 Hz deployment runner
├── docs/               # Detailed guides & showcase media
└── tests/              # Unit, CLI & soft-body tactile regression suite (`.venv/bin/pytest tests/ -q`)
```

- **[Installation & Environment Guide](docs/installation.md)** — Driver requirements, headless setup (`--renderers none`), and asset verification.
- **[Usage, Python API & Dataset Format](docs/usage_and_data.md)** — Python environment API, CLI options, HDF5/Zarr layout, and multimodal policy configs.
- **[Sensors & Real-to-Sim Calibration](docs/sensors_and_calibration.md)** — 2-Way VBD soft-body coupling, GelSight Mini & XenseWS calibration, 3D point clouds/voxels, and contact audio.
- **[Real-World Deployment Guide](real_world/README.md)** — Wrapping physical robot hardware and deploying trained checkpoints at 30 Hz.
- **[Contributing Guide](CONTRIBUTING.md)** — Repository conventions, asset hygiene, and pull-request workflow.

---

## Acknowledgements

SenseTwin builds upon [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton), [NVIDIA Warp](https://github.com/NVIDIA/warp), [cuRobo](https://github.com/NVlabs/curobo), [Taxim](https://github.com/RoboTouch/Taxim), [ACT](https://github.com/tonyzhaozh/act), and [Diffusion Policy](https://github.com/real-stanford/diffusion_policy). We thank the authors for open-sourcing their work.

## Citation

If you find SenseTwin useful in your research, please consider citing:

```bibtex
@misc{sensetwin2026,
  title   = {SenseTwin: Learning Real-World Manipulation from Multisensory Simulation},
  author  = {SenseTwin Team},
  year    = {2026},
  url     = {https://github.com/Apiecehann/SenseTwin}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).

<div align="center">

# SenseTwin: Learning Real-World Manipulation from Multisensory Simulation

**Official Implementation of SenseTwin**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Physics](https://img.shields.io/badge/Physics-Newton%201.6%20%2B%202--Way%20VBD-76B900)](https://github.com/newton-physics/newton)
[![Simulation](https://img.shields.io/badge/Framework-Isaac%20Lab%20%2B%20Warp%201.17-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Rendering](https://img.shields.io/badge/Renderer-OVRTX%20%26%20Newton--Warp-00B4D8)](#32-calibrated-vision-3d-geometry--causal-contact-audio)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Overview**](#1-overview) ·
[**Live Demos**](#2-live-multisensory-manipulation-demos) ·
[**Calibration & Architecture**](#3-real-to-sim-calibration--system-architecture) ·
[**Installation**](#4-installation--quick-verification) ·
[**Python API & CLI Guide**](#5-complete-usage-guide) ·
[**Dataset Schema**](#6-multisensory-dataset-schema-hdf5--zarr) ·
[**Policy Learning & Sim-to-Real**](#7-multisensory-policy-learning--sim-to-real-deployment) ·
[**Extending SenseTwin**](#8-extending-sensetwin)

<br>

![SenseTwin Multisensory Overview](docs/media/figures/sensetwin_hero_banner.png)

</div>

---

## 1. Overview

**SenseTwin** is an end-to-end multisensory simulation, demonstration-collection, imitation-learning, and Sim-to-Real transfer framework for contact-rich robotic manipulation.

Learning manipulation policies in simulation that transfer reliably to physical robots requires more than photorealistic RGB: contact-rich tasks such as tight-clearance peg insertion, articulated drawer/door manipulation, and delicate grasping depend on **compliant soft-body contact mechanics**, **hardware-calibrated optical tactile feedback**, **metric 3D geometry**, and **contact acoustics**. SenseTwin unifies all five sensory and physical layers inside a single GPU-batched simulation loop:

| Core Pillar | What SenseTwin Provides | Key Module |
| :--- | :--- | :--- |
| **2-Way Soft-Body Elastomer Physics** | `85 kPa` Neo-Hookean tetrahedral finite-element finger pads in **Newton 1.6 VBD** coupled bidirectionally (`two_way=True`) with Featherstone rigid-body dynamics—capturing millimeter-scale silicone compression and tangential shear without rigid interpenetration. | [`sensetwin/sim/`](sensetwin/sim/) |
| **Calibrated GPU-Taxim Optical Tactile** | Pure-PyTorch CUDA polynomial photometric stereo & multi-scale MTF renderer (~1–2 ms/batch) calibrated against real **GelSight Mini (`640×480` L/R)** and **OpenViTac XenseWS (`400×700`, `OG000846` / `OG001512`)** units, with elastic `7×9` & FOTS marker shear fields. | [`sensetwin/sensors/tactile/`](sensetwin/sensors/tactile/) |
| **Hand-Eye Calibrated Vision & 3D** | Calibrated **Intel RealSense D435i** scene + eye-in-hand **D405** wrist RGB-D (`newton_warp` raycasting or `ovrtx` Vulkan path tracing), fused into workspace-cropped `(T, N, 6)` FPS point clouds and `10 mm` / `8 mm` 3D voxel grids. | [`sensetwin/sensors/vision/`](sensetwin/sensors/vision/)<br>[`sensetwin/sensors/geometry/`](sensetwin/sensors/geometry/) |
| **6D Contact Force & Causal Audio** | Per-jaw 6D Newton contact wrenches alongside online 30 Hz causal 64-bin Log-Mel spectrograms and optional offline **48 kHz WorldSonus** neural contact-audio dubbing. | [`sensetwin/sensors/audio/`](sensetwin/sensors/audio/) |
| **End-to-End Learning & Sim-to-Real** | Synchronized HDF5 / Zarr / LeRobot dataset export, modular multisensory **ACT** & **Diffusion Policy** training, batched GPU evaluation, and a shared `real_world/` observation aligner & 30 Hz deployment runner. | [`sensetwin/learning/`](sensetwin/learning/)<br>[`real_world/`](real_world/) |

---

## 2. Live Multisensory Manipulation Demos

Every rollout below runs SenseTwin's **2-Way 85 kPa VBD Soft-Body + Calibrated GPU-Taxim** pipeline, displaying synchronized **RealSense D435i Scene RGB**, **D405 Wrist RGB**, **Grip Force & Silicone Indentation Curves**, **Left/Right Optical Tactile RGB**, and **FEM Depth + Tangential Marker Shear Vectors**:

| Manipulation Benchmark | **Franka FR3 + Dual GelSight Mini (`640×480`)** | **Franka FR3 + Dual OpenViTac XenseWS (`400×700`)** |
| :---: | :---: | :---: |
| **Precision Peg Insertion**<br>`SenseTwin-PegInsert-v0`<br>*(Sub-millimeter hole alignment & contact-guided insertion)* | ![PegInsert GelSight](docs/media/demos/peg_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/peg_gelsight.mp4) | ![PegInsert XenseWS](docs/media/demos/peg_xense.gif)<br>[Full H.264 MP4](docs/media/videos/peg_xense.mp4) |
| **Articulated Drawer Pull & Push**<br>`SenseTwin-DrawerCycle-v0`<br>*(Prismatic handle grasp, pull-out & push-close shear)* | ![DrawerCycle GelSight](docs/media/demos/drawer_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/drawer_gelsight.mp4) | ![DrawerCycle XenseWS](docs/media/demos/drawer_xense.gif)<br>[Full H.264 MP4](docs/media/videos/drawer_xense.mp4) |
| **Revolute Door Arc Manipulation**<br>`SenseTwin-HingeDoor-v0`<br>*(Arc trajectory tracking with rotational handle torque)* | ![HingeDoor GelSight](docs/media/demos/hinge_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/hinge_gelsight.mp4) | ![HingeDoor XenseWS](docs/media/demos/hinge_xense.gif)<br>[Full H.264 MP4](docs/media/videos/hinge_xense.mp4) |

---

## 3. Real-to-Sim Calibration & System Architecture

### 3.1 Optical Tactile Calibration: GelSight Mini & OpenViTac XenseWS

SenseTwin tracks real-hardware optical calibration LUTs directly under [`assets/tactile/`](assets/tactile/):

- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Verified against physical Franka laboratory recordings (`insert_usb_real`), reproducing separate Left (`0_clean.png`, warm-pink + emerald) and Right (`0_clean_right.png`, cool-cyan + emerald) resting illumination, tricolor LED directional azimuths (cyan-green left rim, magenta-pink right rim, blue-cyan top, orange-red bottom), `7×9` black ink dot geometry, and `|ΔRGB|` dynamic range (`p99 ≈ 99–125`, `max ≈ 172–181`).
- **OpenViTac XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Separate left (`OG000846`) and right (`OG001512`) polynomial LUTs with dome elastomer thickness maps (`gelmap.npy`) and coupled FOTS marker displacement.

| Real Franka vs. SenseTwin GelSight Mini (`640×480`) | XenseWS (`400×700`) Optical RGB + Marker Shear Diff |
| :---: | :---: |
| ![GelSight Calibration](docs/media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](docs/media/figures/calib_xense_rgb_and_shear.png) |

### 3.2 Calibrated Vision, 3D Geometry & Causal Contact Audio

Tracked hand-eye extrinsics (`assets/franka_fr3/handeye/`) fuse third-person **RealSense D435i** and wrist **RealSense D405** depth into metric ~30k-point workspace clouds, FPS `(T, N, 6)` tensors, and `10 mm` / `8 mm` 3D voxel grids, synchronized step-for-step with 6D jaw wrenches and contact spectrograms:

| Synchronized 3×3 Multi-View RGB + PointCloud + Voxel Rollout | 6D Contact Wrench + 48 kHz Audio & 64-Bin Log-Mel |
| :---: | :---: |
| ![3D Rollout](docs/media/demos/multimodal_3d_rollout.gif)<br>[High-Res Static Figure](docs/media/figures/multimodal_3d_pointcloud_voxel.png) · [Full MP4](docs/media/videos/multimodal_3d_rollout.mp4) | ![Contact Force & Audio](docs/media/figures/contact_force_audio_mel.png)<br>![FR3 Xense Embodiment](docs/media/figures/fr3_xense_embodiment.png) |

### 3.3 Five-Layer Package Architecture

```mermaid
flowchart LR
    subgraph Twin["Multisensory Digital Twin"]
        R["sensetwin.robots (FR3 / ALOHA 2)"] --> F["sensetwin.sim (Newton 1.6 Rigid)"]
        F <-->|"2-Way Penalty Reaction"| V["Newton VBD Soft Pad (85 kPa FEM)"]
        F --> Vis["sensors.vision & geometry (RGB-D / PC / Voxel)"]
        V --> Tac["sensors.tactile (GPU-Taxim & Shear)"]
        F --> Aud["sensors.audio (6D Wrench & Log-Mel)"]
    end

    Twin --> Envs["sensetwin.envs (18 Manipulation Tasks & Experts)"]
    Envs --> Learn["sensetwin.learning (HDF5/Zarr + ACT & Diffusion Policy)"]
    Learn --> Real["real_world/ (ObservationAligner & 30 Hz Runner)"]
```

```text
SenseTwin/
├── sensetwin/                # Installable core Python package (`uv pip install --no-deps -e .`)
│   ├── sim/                  # [Layer 1] Isaac Lab, Newton 1.6 + 2-Way VBD coupling, runtime loop & telemetry
│   ├── robots/               # [Layer 2] FR3 + Robotiq, ALOHA 2 ViperX-300S, kinematics, cuRobo & USD builders
│   ├── sensors/              # [Layer 3] Calibrated multisensory simulation suite
│   │   ├── vision/           #   RealSense D435i / D405 cameras, lenses, depth noise & PBR/HDRI appearance
│   │   ├── geometry/         #   Multi-view metric depth unprojection, FPS 3D point clouds & voxel grids
│   │   ├── tactile/          #   VBD soft pads, calibrated GPU-Taxim (GelSight Mini & XenseWS) & 6D force
│   │   └── audio/            #   Contact event extraction, causal 64-bin Log-Mel & modal acoustics
│   ├── envs/                 # [Layer 4] 18 `SenseTwin-*-v0` manipulation environments, MDP & controllers
│   ├── learning/             # [Layer 5] EpisodeRecorder, HDF5/Zarr/LeRobot export, encoders, ACT/DP & video
│   └── assets/               # SHA-256 asset fetcher, cache & composite robot USD builders
├── scripts/                  # Unified CLI entry points (`setup_env.py`, `collect.py`, `train.py`, `eval.py`, ...)
├── configs/                  # Declarative YAML sheets (`policies/`, `sensors/`, `tasks/`)
├── assets/                   # Tracked digital-twin data (`franka_fr3/` hand-eye & meshes, `tactile/` LUTs)
├── real_world/               # Physical robot protocols, RGB-D/tactile observation aligner & 30 Hz runner
├── docs/                     # Architecture & calibration notes + `docs/media/` visuals
├── tests/                    # Unit, CLI, Sim-to-Real aligner & soft-body tactile regression suite
└── pyproject.toml            # Package metadata, console scripts (`sensetwin-*`) & pytest configuration
```

---

## 4. Installation & Quick Verification

### System Requirements
- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8+ on NVIDIA RTX 4090 & L40S)
- **Python**: `3.12` managed via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU**: NVIDIA RTX GPU with CUDA & Vulkan drivers (pass `--renderers none` on headless Vulkan-free compute nodes)

### Step 1 — Clone & Create Virtual Environment

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

uv venv --python 3.12 .venv
```

### Step 2 — Install Simulation Stack & Editable `sensetwin` Package

`scripts/setup_env.py` provisions checksum-pinned **Isaac Lab** and **cuRobo**, installs PyTorch + **Warp 1.17.0** + **Newton 1.6.0** (with an isolated `.venv/model-converters` environment for URDF/MJCF conversion), and verifies GPU simulation in a fresh subprocess:

```bash
uv run python scripts/setup_env.py --renderers ovrtx
uv run python scripts/setup_env.py --check --renderers ovrtx
uv pip install --python .venv/bin/python --no-deps -e .
```

### Step 3 — Fetch External Robot & Scene Assets

Calibrated tactile packs (`assets/tactile/`), Franka FR3 URDF/meshes/hand-eye (`assets/franka_fr3/`), and studio HDRIs (`assets/indoor-backgrounds/`) are already in Git. Download the remaining SHA-256-verified external packs once:

```bash
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
.venv/bin/python -m sensetwin.assets verify franka_panda menagerie_robotiq embodied_room workbench_materials --digest
```

### Step 4 — 60-Second Setup Verification

```bash
# Run fast CLI, registry, Sim-to-Real aligner, and tactile unit checks
.venv/bin/pytest tests/ -q
```

---

## 5. Complete Usage Guide

### 5.1 Python Environment API Quickstart

Use `sensetwin` directly as a standard Python library to launch batched GPU multisensory environments:

```python
import torch
from sensetwin.envs.registry import load_cfg, load_env, register_all
from sensetwin.envs.sensed import read_sensed, sensed_specs
from sensetwin.sensors.presets import lab_real2sim_entries

register_all()

# 1. Configure task, calibrated robot embodiment, and multisensory preset
task_id = "SenseTwin-PegInsert-v0"
cfg = load_cfg(task_id)()
cfg.scene.num_envs = 4
cfg.sim.render_interval = cfg.decimation
cfg.robot = "franka_robotiq_gelsight"       # or "franka_robotiq_xense", "aloha_vx300s_gelsight"
cfg.scenery = ""                            # use "lab-real2sim" when renderer="ovrtx"
cfg.sensors.renderer = "newton_warp"        # or "ovrtx" for Vulkan path tracing
cfg.sensors.entries = lab_real2sim_entries(
    robot=cfg.robot,
    renderer="newton_warp",
    width=160,
    height=120,
    include_second_scene=False,
)

# 2. Instantiate GPU environment (Newton 1.6 Featherstone + 2-Way 85 kPa VBD Soft Pads)
env = load_env(task_id)(cfg=cfg)
obs, info = env.reset()

# 3. Step closed-loop actions at 30 Hz and read synchronized multisensory streams
actions = torch.zeros((cfg.scene.num_envs, env.action_manager.total_action_dim), device=env.device)
obs, reward, terminated, truncated, info = env.step(actions)
specs = sensed_specs(env, modalities=("rgb", "depth"))
streams = read_sensed(env, specs)  # camera:scene, camera:wrist, tactile:pad_left/right, audio:mic
env.close()
```

---

### 5.2 Switching Robot Embodiments (`--robot`) & Tasks (`--task`)

#### Calibrated Robot Profiles (`sensetwin/robots/profiles.py`)

| `--robot` Profile | Arm + Gripper | Optical Tactile Pads | Default Tactile Resolution |
| :--- | :--- | :--- | :--- |
| `franka_robotiq_gelsight` | Franka FR3 + Robotiq 2F-85 | Dual **GelSight Mini** (`640×480` L/R LUT) | `160×120` (up to `640×480`) |
| `franka_robotiq_xense` | Franka FR3 + Robotiq 2F-85 | Dual **OpenViTac XenseWS** (`OG000846` L / `OG001512` R) | `120×210` (up to `400×700`) |
| `aloha_vx300s_gelsight` | ViperX-300S (ALOHA 2 CAD) | Dual **GelSight Mini** (`640×480` L/R LUT) | `160×120` |
| `aloha_vx300s` | ViperX-300S (ALOHA 2 CAD) | Standard rigid fingers | — |
| `franka_robotiq` | Franka FR3 + Robotiq 2F-85 | Standard Robotiq pads | — |
| `franka_panda` | Franka Emika Panda + Hand | Standard Panda fingers | — |

> **Note:** Derived `.usdc` assemblies under `assets/models/` are Git-ignored and built automatically on first launch.

#### Registered Manipulation Benchmark Tasks (`.venv/bin/python scripts/collect.py --list-tasks`)

| Benchmark Family | Registered `--task` IDs | Manipulation Objective |
| :--- | :--- | :--- |
| **Tactile Precision & Assembly** | `SenseTwin-PegInsert-v0`, `SenseTwin-ThreadCycle-v0`, `SenseTwin-Bulb-v0`, `SenseTwin-IkeaTable-v0` | Tight-clearance peg-in-hole insertion, threaded mating, bulb seating, and multi-leg table assembly. |
| **Articulated Mechanisms** | `SenseTwin-DrawerCycle-v0`, `SenseTwin-HingeDoor-v0`, `SenseTwin-SpringButton-v0` | Prismatic drawer pull/push, revolute door arc manipulation, and spring-loaded button press. |
| **Tabletop & Daily Manipulation** | `SenseTwin-CubePlate-v0`, `SenseTwin-MoveCup-v0`, `SenseTwin-HangMug-v0`, `SenseTwin-ObstaclePickPlace-v0`, `SenseTwin-PushBlock-v0` | Pick-and-place, mug-handle hanging on a rack, obstacle-avoiding transport, and planar pushing. |
| **Deformable & Delicate Objects** | `SenseTwin-SliceFruit-v0`, `SenseTwin-EggCarton-v0`, `SenseTwin-ClothFold-v0` | Compliant grasping, delicate egg carton packing, cutting, and cloth folding. |

---

### 5.3 Multisensory Data Collection & Rendering (`scripts/collect.py`)

`scripts/collect.py` (also installed as console command `sensetwin-collect`) runs batched expert rollouts, filters successful episodes, and exports synchronized datasets + 3D/tactile/audio visuals.

#### Recipe 1 — High-Throughput Parallel GPU Dataset Collection
Collects 32 successful demonstrations across 8 parallel environments using `newton_warp` and writes compressed HDF5:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-PegInsert-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --num-envs 8 --episodes 32 --max-steps 300 --only-success \
  --fps-points 1024 --hdf5-compression lzf --no-zarr \
  --out outputs/peginsert_gelsight_32demos
```

#### Recipe 2 — Switch to OpenViTac XenseWS (`400×700`) or ALOHA 2 (`vx300s`)
Changing `--robot` automatically switches gripper USD geometry, tactile aspect ratio (`4:7` for XenseWS), and optical calibration LUTs:

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-DrawerCycle-v0 \
  --robot franka_robotiq_xense \
  --renderer ovrtx --width 400 --height 300 --episodes 1 --max-steps 320 \
  --out outputs/drawer_xense_demo
```

#### Recipe 3 — Path-Traced Visuals + 3D PointCloud/Voxel Video + 48 kHz Neural Audio Dubbing

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-CubePlate-v0 \
  --robot franka_robotiq_gelsight \
  --renderer ovrtx --width 480 --height 360 \
  --tactile-width 320 --tactile-height 240 \
  --depth-profile realsense_completed \
  --episodes 1 --max-steps 280 \
  --save-3d-video --dub-audio \
  --out outputs/cubeplate_full_showcase
```

#### Complete `scripts/collect.py` Parameter Reference

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--task` | `SenseTwin-PegInsert-v0` | Any registered `SenseTwin-*-v0` task ID (`--list-tasks` to list all). |
| `--robot` | `franka_robotiq_gelsight` | Robot embodiment profile (see Section 5.2). |
| `--renderer {ovrtx,newton_warp}` | `ovrtx` | `newton_warp` for fast batched collection; `ovrtx` for path-traced PBR lighting. |
| `--num-envs` / `--episodes` | `1` / `1` | Parallel GPU environments per wave and total demonstrations to export. |
| `--only-success` | `False` | Discard failed rollouts and run extra waves until `--episodes` successes are saved. |
| `--width`, `--height` | `400`, `300` | Scene & wrist RGB-D camera resolution `[px]`. |
| `--tactile-width`, `--tactile-height` | `160`, `120` | Tactile resolution (auto-adapts to `120×210` for XenseWS when left at defaults). |
| `--depth-profile` | `clean` | `clean` (metric GT), `realsense` (raw D435i/D405 stereo artifacts), or `realsense_completed`. |
| `--no-wrist` / `--no-second-scene` | `False` | Disable wrist D405 camera or secondary side tripod D455 camera. |
| `--no-tactile` / `--no-audio` | `False` | Disable optical tactile pads or causal audio stream for modality ablations. |
| `--fps-points` | `1024` | Fixed point count `N` per frame in exported `(T, N, 6)` point clouds. |
| `--voxel-size-mm` / `--voxel-fine-mm` | `10` / `8` | Voxel resolution `[mm]` for exported `.ply`/`.npz` volumetric grids. |
| `--export-dense-voxel-h5` | `False` | Embed dense `(T, Vx, Vy, Vz, 4)` occupancy+RGB voxel tensors inside HDF5. |
| `--save-3d-video` / `--dub-audio` | `False` | Render 3D PointCloud+Voxel MP4 and/or 48 kHz WorldSonus neural audio for episode 0. |

#### Generated Output Directory Layout (`--out <dir>/`)

```text
<out>/
├── dataset/
│   ├── <robot>.h5                     # Synchronized multisensory HDF5 dataset (e.g. franka_robotiq_gelsight.h5)
│   └── zarr/                          # Optional Zarr store (omit with --no-zarr)
├── geometry_3d/
│   ├── fused_pointcloud.ply / .npz    # Dense workspace XYZRGB point cloud
│   ├── fused_pointcloud_fps.ply       # FPS-downsampled N-point cloud
│   └── voxels_10mm.ply / .npz         # True-cube 3D voxel mesh (ready for MeshLab / Open3D)
├── visuals/
│   ├── realsense_3d_showcase.png      # Multi-view RGB + fused PC + 3D voxel composite figure
│   └── rollout_3d_pc_voxel.mp4        # Synchronized 3D rollout video (with --save-3d-video)
├── audio/
│   └── contact_driver.npz             # Contact impulse telemetry (+ rendered.wav & video_dubbed.mp4 with --dub-audio)
└── summary.json                       # Per-episode success flags, force peaks, 3D stats & spec_hash
```

---

## 6. Multisensory Dataset Schema (HDF5 & Zarr)

Each `<out>/dataset/<robot>.h5` stores one HDF5 group per episode with contiguous, memory-mappable arrays:

```text
<robot>.h5
├── attrs["manifest"]                                    # JSON: task_id, robot, spec_hash, 30 Hz rate
└── episode_0000/                                        # One group per demonstration (episode_0001, ...)
    ├── attrs["meta"]                                    # JSON: seed, length T, success flag
    ├── observation.state                                # (T, D_state) float32 — joint pos/vel, gripper
    ├── action                                           # (T, D_act)   float32 — resolved joint/gripper command
    ├── timestamp                                        # (T,)         float64 — simulation time [s]
    ├── observation.images.scene                         # (T, H, W, 3) uint8   — RealSense D435i RGB
    ├── observation.images.wrist                         # (T, H, W, 3) uint8   — RealSense D405 wrist RGB
    └── observation.sensors/                             # Synchronized multisensory streams
        ├── pointcloud_fused:workspace/values            # (T, N, 6)      float32 — metric XYZ [m] + RGB [0, 1]
        ├── tactile:pad_left/values                      # (T, Ht, Wt, 3) uint8   — Left GelSight / XenseWS RGB
        ├── tactile:pad_right/values                     # (T, Ht, Wt, 3) uint8   — Right GelSight / XenseWS RGB
        ├── force:jaw_6d/values                          # (T, 6)         float32 — 6D jaw contact wrench [N]
        ├── audio:mic/values                             # (T, 64, F)     float32 — Causal 64-bin Log-Mel spectrogram
        └── voxels:workspace/values                      # (T, Vx, Vy, Vz, 4) float32 — (with --export-dense-voxel-h5)
```

**Python `h5py` Loader Example**:

```python
import json
import h5py

with h5py.File("outputs/peginsert_gelsight_32demos/dataset/franka_robotiq_gelsight.h5", "r") as f:
    manifest = json.loads(f.attrs["manifest"])
    ep = f["episode_0000"]
    state = ep["observation.state"][:]                                           # (T, D_state) float32
    action = ep["action"][:]                                                     # (T, D_act)   float32
    scene_rgb = ep["observation.images.scene"][:]                                # (T, H, W, 3) uint8
    pc_xyzrgb = ep["observation.sensors/pointcloud_fused:workspace/values"][:]   # (T, 1024, 6) float32
    tac_left = ep["observation.sensors/tactile:pad_left/values"][:]              # (T, Ht, Wt, 3) uint8
    jaw_force = ep["observation.sensors/force:jaw_6d/values"][:]                 # (T, 6)       float32
```

---

## 7. Multisensory Policy Learning & Sim-to-Real Deployment

### 7.1 Declarative Multisensory Policy Configs (`configs/policies/`)

SenseTwin includes a controlled progression of YAML policy configurations under [`configs/policies/`](configs/policies/) so you can ablate or combine sensory modalities under identical optimizer step budgets (`--steps`):

| Modality Combination | YAML Config | Active Encoders & Action Head |
| :--- | :--- | :--- |
| **State Only** | [`configs/policies/state_act.yaml`](configs/policies/state_act.yaml) | Joint & gripper state MLP + ACT |
| **Multi-View Vision** | [`configs/policies/vision_act.yaml`](configs/policies/vision_act.yaml) | ResNet-18 (`scene` + `wrist`) + ACT |
| **Vision + 3D Point Cloud** | [`configs/policies/vision_3d_act.yaml`](configs/policies/vision_3d_act.yaml) | ResNet-18 + `pointnet` (`(N, 6)` XYZRGB) + ACT |
| **Visuo-Tactile (RGB + Dual Pads)** | [`configs/policies/visuo_tactile_act.yaml`](configs/policies/visuo_tactile_act.yaml) | ResNet-18 + dual `tactile_cnn` (`pad_left`, `pad_right`) + ACT |
| **Full Multisensory (V + 3D + T + A)** | [`configs/policies/full_multisensory_act.yaml`](configs/policies/full_multisensory_act.yaml) | ResNet-18 + `pointnet` + `tactile_cnn` + `audio_mel` + ACT |
| **Diffusion Policy (1D U-Net / ViT)** | [`configs/policies/diffusion_unet.yaml`](configs/policies/diffusion_unet.yaml) | Denoising diffusion over action horizon (`unet` or `vit`) |

To customize encoders, edit the `sensors:` block in any policy YAML:

```yaml
model: act
chunk_size: 20
hidden_dim: 128
sensors:
  cameras: [scene, wrist]
  backbone: resnet18
  encoders:
    - {source: workspace, group: pointcloud_fused, name: pointnet, in_chans: 6, resize: false}
    - {source: pad_left,  group: tactile,          name: tactile_cnn, in_chans: 3, resize: true}
    - {source: pad_right, group: tactile,          name: tactile_cnn, in_chans: 3, resize: true}
    - {source: mic,       group: audio,            name: audio_mel,   in_chans: 1, resize: false}
```

### 7.2 Train (`scripts/train.py`) & Closed-Loop Simulation Eval (`scripts/eval.py`)

```bash
# 1. Train a Visuo-Tactile ACT policy for 10,000 optimizer updates
.venv/bin/python scripts/train.py \
  --dataset outputs/peginsert_gelsight_32demos/dataset/franka_robotiq_gelsight.h5 \
  --model-config configs/policies/visuo_tactile_act.yaml \
  --steps 10000 --batch-size 32 --validation-fraction 0.1 \
  --learning-rate 1e-4 --weight-decay 1e-4 \
  --device cuda:0 --seed 42 \
  --run-root outputs/policies --tag peginsert_visuo_tactile

# 2. Run batched closed-loop evaluation on held-out seeds and export rollout MP4
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/eval.py \
  --checkpoint outputs/policies/<run-dir>/checkpoint.pt \
  --task SenseTwin-PegInsert-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --episodes 16 --num-envs 4 --max-steps 320 --seed 1000 \
  --out outputs/eval_peginsert_visuo_tactile
```

### 7.3 Real-World Robot Deployment (`real_world/`)

To transfer a trained SenseTwin checkpoint onto physical hardware (e.g., **Franka FR3 + Robotiq 2F-85 + RealSense D435i/D405 + Dual GelSight Mini / OpenViTac XenseWS**), implement the three lightweight driver protocols in [`real_world/interfaces.py`](real_world/interfaces.py) and run `RealWorldPolicyRunner`:

```python
from real_world import (
    CameraCalibration,
    RealWorldPolicyRunner,
    SenseTwinObservationAligner,
)

# 1. Reuse SenseTwin's exact workspace bounds, FPS point-cloud fusion & image sizing
aligner = SenseTwinObservationAligner(
    image_size_wh=(160, 120),
    tactile_size_wh=(160, 120),
    fps_points=1024,
)
handeye = aligner.load_franka_handeye_defaults()  # loads assets/franka_fr3/handeye/*.npy

# 2. Wrap your physical robot arm, RealSense RGB-D nodes, and GelSight / XenseWS readers
runner = RealWorldPolicyRunner(
    checkpoint_path="outputs/policies/<run-dir>/checkpoint.pt",
    arm=my_franka_arm,                                      # implements RealRobotArm
    cameras={"scene": d435i_cam, "wrist": d405_cam},        # implements RealRGBDCamera
    tactile_pads={"pad_left": gs_left, "pad_right": gs_right},  # implements RealTactileSensor
    aligner=aligner,
    hz=30.0,
)

# 3. Execute 30 Hz closed-loop action-chunking control
for _ in range(300):
    action = runner.step_once(calibrations=my_camera_calibrations)
```

See [`real_world/README.md`](real_world/README.md) for full coordinate-frame conventions and driver details.

---

## 8. Extending SenseTwin

1. **Add a Custom Optical Tactile Sensor**:
   Place your calibration files (`polycalib.npz`, `dataPack.npz`, `gelmap.npy`, `params.json`, and zero-load `0_clean.png`) under `assets/tactile/<sensor_name>/calibs/<WxH>/` and pass `calib_dir` to `TaximOpticalModel` in [`sensetwin/sensors/tactile/taxim_optical.py`](sensetwin/sensors/tactile/taxim_optical.py).
2. **Add a New Robot / Gripper Assembly**:
   Add a USD assembly builder in [`sensetwin/assets/robot_composites.py`](sensetwin/assets/robot_composites.py) and register joint expressions, finger pad prims, and camera mounts in [`sensetwin/robots/profiles.py`](sensetwin/robots/profiles.py).
3. **Add a New Manipulation Task**:
   Create a task package under [`sensetwin/envs/`](sensetwin/envs/) (following [`sensetwin/envs/peg/`](sensetwin/envs/peg/)), add an optional scripted controller in [`sensetwin/envs/controllers/`](sensetwin/envs/controllers/), and register its `SenseTwin-<Task>-v0` ID in [`sensetwin/envs/registry.py`](sensetwin/envs/registry.py).

---

## Documentation & Collaboration

- **Team Collaboration & PR Guide**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Architecture & Sensor Calibration Docs**: [`docs/README.md`](docs/README.md)
- **Sim-to-Real Deployment Guide**: [`real_world/README.md`](real_world/README.md)

## License

This project is licensed under the [Apache License 2.0](LICENSE).

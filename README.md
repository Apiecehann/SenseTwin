<div align="center">

# SenseTwin: Learning Real-World Manipulation from Multisensory Simulation

**Official Implementation of SenseTwin**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Physics](https://img.shields.io/badge/Physics-Newton%201.6%20%2B%202--Way%20VBD-76B900)](https://github.com/newton-physics/newton)
[![Simulation](https://img.shields.io/badge/Framework-Isaac%20Lab%20%2B%20Warp%201.17-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Rendering](https://img.shields.io/badge/Renderer-OVRTX%20%26%20Newton--Warp-00B4D8)](#32-hand-eye-calibrated-vision-3d-point-clouds--volumetric-voxels)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Overview**](#1-overview--architecture) 路
[**Live Multisensory Demos**](#2-live-multisensory-rollout-demos) 路
[**Real-to-Sim Calibration**](#3-real-to-sim-multisensory-calibration) 路
[**Installation**](#4-installation--asset-setup) 路
[**Usage Guide**](#5-usage-guide-simulation--data-collection) 路
[**Dataset Schema**](#6-multisensory-dataset-schema-hdf5--zarr) 路
[**Policy Learning & Sim-to-Real**](#7-multisensory-policy-learning--sim-to-real-transfer) 路
[**Extending SenseTwin**](#8-extending-sensetwin)

</div>

---

## 1. Overview & Architecture

**SenseTwin** is a calibrated real-to-sim multisensory simulation and policy-learning framework for contact-rich robotic manipulation. Built on **Isaac Lab**, **Newton 1.6** (Featherstone articulated rigid dynamics + **VBD** tetrahedral finite-element soft bodies), **NVIDIA Warp**, and **OVRTX**, SenseTwin bridges the sensory and physical gap between simulation and real-world robot rigs.

### Five Physically Coupled Pillars
1. **Two-Way Coupled Soft-Body Elastomer Mechanics (`sensetwin.sim.deps.newton_reaction`)**:
   Each tactile finger pad is simulated as an `85 kPa` Neo-Hookean tetrahedral finite-element body in Newton VBD (`pad_grid=(6, 6, 2)`, `substeps=8`) with bidirectional rigid-soft penalty reaction forces (`two_way=True`), capturing realistic millimeter-scale silicone indentation and tangential shear without rigid interpenetration.
2. **Hardware-Calibrated GPU-Taxim Optical Tactile (`sensetwin.sensors.tactile`)**:
   Pure-PyTorch CUDA polynomial photometric stereo & multi-scale MTF rendering (~1鈥? ms/batch) calibrated directly against physical **GelSight Mini (`640脳480` L/R)** and **OpenViTac XenseWS (`400脳700`, `OG000846` L / `OG001512` R)** hardware, including unit-specific zero-load illumination, aligned tricolor LED azimuths, and elastic marker shear fields.
3. **Hand-Eye Calibrated Multi-View RGB-D (`sensetwin.sensors.vision`)**:
   Calibrated **Intel RealSense D435i** third-person scene cameras and eye-in-hand **RealSense D405** wrist cameras supporting fast `newton_warp` GPU raycasting and photorealistic `ovrtx` Vulkan path tracing.
4. **Metric Multi-View 3D Point Clouds & Volumetric Voxels (`sensetwin.sensors.geometry`)**:
   Workspace-cropped multi-camera metric depth unprojection, farthest-point-sampled `(T, N, 6)` XYZ+RGB point clouds (ready for PointNet / DP3), and `10 mm` / `8 mm` 3D voxel grids.
5. **6D Contact Wrenches, Causal Audio & Sim-to-Real Alignment (`sensetwin.sensors.audio`, `real_world/`)**:
   Per-jaw 6D contact resultants, online 30 Hz causal 64-bin Log-Mel spectrograms (+ optional 48 kHz WorldSonus neural audio dubbing), and a shared `real_world/` observation aligner for zero-friction deployment on physical robots.

```mermaid
flowchart LR
    subgraph Twin["Multisensory Digital Twin (sensetwin.sim + robots + sensors)"]
        R["Calibrated Robots\nFR3 + Robotiq / ALOHA 2"] --> F["Newton 1.6 Featherstone\nRigid Articulation"]
        F <-->|"2-Way Penalty\nReaction Force"| V["Newton VBD Soft Pad\n85 kPa Tetrahedral FEM"]
        F --> C["RealSense D435i + D405\nRGB-D & 3D PointCloud/Voxels"]
        V --> T["GPU-Taxim Optical Tactile\nGelSight Mini & XenseWS + Shear"]
        F --> A["6D Jaw Wrench +\nCausal Contact Audio"]
    end

    Twin --> E["Manipulation Envs (sensetwin.envs)\n18 SenseTwin-*-v0 Tasks\n+ Scripted / IK Experts"]
    E --> L["Multisensory Learning (sensetwin.learning)\nHDF5 / Zarr / LeRobot\nACT & Diffusion Policy"]
    L --> RW["Real-World Transfer (real_world/)\nSenseTwinObservationAligner\n+ 30 Hz PolicyRunner"]
```

### Clean Repository Layout

```text
SenseTwin/
鈹溾攢鈹€ sensetwin/                # Core installable Python package (`uv pip install --no-deps -e .`)
鈹?  鈹溾攢鈹€ sim/                  # [Layer 1] Isaac Lab, Newton 1.6 + 2-Way VBD coupling, runtime loop & telemetry
鈹?  鈹溾攢鈹€ robots/               # [Layer 2] FR3 + Robotiq, ALOHA 2 ViperX-300S, kinematics, cuRobo & USD builders
鈹?  鈹溾攢鈹€ sensors/              # [Layer 3] Calibrated multisensory suite
鈹?  鈹?  鈹溾攢鈹€ vision/           #   RealSense D435i / D405 cameras, lenses, depth noise & PBR/HDRI appearance
鈹?  鈹?  鈹溾攢鈹€ geometry/         #   Multi-view metric depth unprojection, FPS 3D point clouds & voxel grids
鈹?  鈹?  鈹溾攢鈹€ tactile/          #   VBD soft pads, calibrated GPU-Taxim (GelSight Mini & XenseWS) & 6D force
鈹?  鈹?  鈹斺攢鈹€ audio/            #   Contact event extraction, causal 64-bin Log-Mel & modal acoustics
鈹?  鈹溾攢鈹€ envs/                 # [Layer 4] 18 `SenseTwin-*-v0` manipulation environments, MDP & controllers
鈹?  鈹溾攢鈹€ learning/             # [Layer 5] EpisodeRecorder, HDF5/Zarr/LeRobot export, encoders, ACT/DP & video
鈹?  鈹斺攢鈹€ assets/               # SHA-256 asset fetcher, cache & composite robot USD builders
鈹溾攢鈹€ scripts/                  # Unified CLI entry points (`setup_env.py`, `collect.py`, `train.py`, `eval.py`, ...)
鈹溾攢鈹€ configs/                  # Structured YAML sheets (`policies/`, `sensors/`, `tasks/`)
鈹溾攢鈹€ assets/                   # Tracked digital-twin data (`franka_fr3/` hand-eye & meshes, `tactile/` LUTs)
鈹溾攢鈹€ real_world/               # Physical robot protocols, RGB-D/tactile observation aligner & 30 Hz runner
鈹溾攢鈹€ docs/                     # Architecture & calibration notes + `docs/media/` showcase visuals
鈹溾攢鈹€ tests/                    # Unit, CLI, Sim-to-Real aligner & soft-body tactile regression suite
鈹斺攢鈹€ pyproject.toml            # Package metadata, console scripts & pytest configuration
```

---

## 2. Live Multisensory Rollout Demos

Synchronized rollouts from SenseTwin's **2-Way 85 kPa VBD Soft-Body + Calibrated GPU-Taxim** pipeline, displaying **RealSense D435i Scene RGB**, **D405 Wrist RGB**, **Grip Force & Silicone Indentation Curves**, **Left/Right Optical Tactile RGB**, and **FEM Depth + Tangential Marker Shear Vectors**:

| Manipulation Benchmark | **Franka FR3 + Dual GelSight Mini (`640脳480`)** | **Franka FR3 + Dual OpenViTac XenseWS (`400脳700`)** |
| :---: | :---: | :---: |
| **Precision Peg Insertion**<br>`SenseTwin-PegInsert-v0`<br>*(Sub-millimeter hole alignment & contact-guided insertion)* | ![PegInsert GelSight](docs/media/demos/peg_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/peg_gelsight.mp4) | ![PegInsert XenseWS](docs/media/demos/peg_xense.gif)<br>[Full H.264 MP4](docs/media/videos/peg_xense.mp4) |
| **Articulated Drawer Pull & Push**<br>`SenseTwin-DrawerCycle-v0`<br>*(Prismatic handle grasp, pull-out & push-close shear)* | ![DrawerCycle GelSight](docs/media/demos/drawer_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/drawer_gelsight.mp4) | ![DrawerCycle XenseWS](docs/media/demos/drawer_xense.gif)<br>[Full H.264 MP4](docs/media/videos/drawer_xense.mp4) |
| **Revolute Door Arc Manipulation**<br>`SenseTwin-HingeDoor-v0`<br>*(Arc trajectory tracking with rotational handle torque)* | ![HingeDoor GelSight](docs/media/demos/hinge_gelsight.gif)<br>[Full H.264 MP4](docs/media/videos/hinge_gelsight.mp4) | ![HingeDoor XenseWS](docs/media/demos/hinge_xense.gif)<br>[Full H.264 MP4](docs/media/videos/hinge_xense.mp4) |

---

## 3. Real-to-Sim Multisensory Calibration

### 3.1 Optical Tactile Calibration: GelSight Mini & OpenViTac XenseWS

Real-hardware calibration packs ship directly in [`assets/tactile/`](assets/tactile/):

- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Aligned against physical Franka laboratory recordings (`insert_usb_real`), matching Left (`0_clean.png`, warm-pink + emerald) and Right (`0_clean_right.png`, cool-cyan + emerald) zero-load frames, tricolor LED directional azimuths, `7脳9` black ink dot geometry, and `|螖RGB|` contact contrast (`p99 鈮?99鈥?25`, `max 鈮?172鈥?81`).
- **OpenViTac XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Dual-unit polynomial LUTs for serials `OG000846` (Left) and `OG001512` (Right) with dome elastomer thickness maps (`gelmap.npy`) and coupled FOTS tangential marker displacement.

| Real Franka vs. SenseTwin GelSight Mini (`640脳480`) | XenseWS (`400脳700`) Optical RGB + Marker Shear Diff |
| :---: | :---: |
| ![GelSight Calibration](docs/media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](docs/media/figures/calib_xense_rgb_and_shear.png) |

### 3.2 Hand-Eye Calibrated Vision, 3D Point Clouds & Volumetric Voxels

Tracked hand-eye extrinsics (`assets/franka_fr3/handeye/`) fuse third-person **RealSense D435i** and wrist **RealSense D405** depth streams into dense ~30k-point workspace clouds, FPS `(T, N, 6)` tensors, and `10 mm` / `8 mm` 3D voxel grids:

| Synchronized 3脳3 Multi-View RGB + PointCloud + Voxel Rollout | FR3 + Robotiq 2F-85 + Dual XenseWS Embodiment |
| :---: | :---: |
| ![3D Rollout](docs/media/demos/multimodal_3d_rollout.gif)<br>[Static High-Res Figure](docs/media/figures/multimodal_3d_pointcloud_voxel.png) 路 [Full MP4](docs/media/videos/multimodal_3d_rollout.mp4) | ![FR3 Xense Embodiment](docs/media/figures/fr3_xense_embodiment.png) |

---

## 4. Installation & Asset Setup

### System Requirements
- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8+ on NVIDIA RTX 4090 & L40S)
- **Python**: `3.12` via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU**: NVIDIA RTX GPU with CUDA & Vulkan drivers (`--renderers none` available on headless Vulkan-free servers)

### Step 1 鈥?Clone & Install `sensetwin` Package

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

uv venv --python 3.12 .venv
```

### Step 2 鈥?Provision Simulation Stack (`scripts/setup_env.py`)

`scripts/setup_env.py` installs checksum-verified **Isaac Lab**, **cuRobo**, PyTorch, **Warp 1.17.0**, **Newton 1.6.0**, and an isolated `.venv/model-converters` USD converter environment, then verifies GPU physics & raytracing:

```bash
uv run python scripts/setup_env.py --renderers ovrtx
uv run python scripts/setup_env.py --check --renderers ovrtx
uv pip install --python .venv/bin/python --no-deps -e .
```

### Step 3 鈥?Fetch External Robot & Scene Assets

Calibrated tactile LUTs (`assets/tactile/`), official Franka FR3 URDF/meshes/hand-eye (`assets/franka_fr3/`), and studio HDRIs (`assets/indoor-backgrounds/`) are tracked in Git. Fetch the remaining SHA-256-verified external packs once:

```bash
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
.venv/bin/python -m sensetwin.assets verify franka_panda menagerie_robotiq embodied_room workbench_materials --digest
```

---

## 5. Usage Guide: Simulation & Data Collection

### 5.1 Supported Robot Embodiments (`--robot`)

| `--robot` Profile | Arm + Gripper | Optical Tactile Pads | Default Tactile Resolution |
| :--- | :--- | :--- | :--- |
| `franka_robotiq_gelsight` | Franka FR3 + Robotiq 2F-85 | Dual **GelSight Mini** (`640脳480` L/R LUT) | `160脳120` (up to `640脳480`) |
| `franka_robotiq_xense` | Franka FR3 + Robotiq 2F-85 | Dual **OpenViTac XenseWS** (`OG000846` L / `OG001512` R) | `120脳210` (up to `400脳700`) |
| `aloha_vx300s_gelsight` | ViperX-300S (ALOHA 2 CAD) | Dual **GelSight Mini** (`640脳480` L/R LUT) | `160脳120` |
| `aloha_vx300s` | ViperX-300S (ALOHA 2 CAD) | Standard rigid fingers | 鈥?|
| `franka_robotiq` | Franka FR3 + Robotiq 2F-85 | Standard Robotiq pads | 鈥?|
| `franka_panda` | Franka Emika Panda + Hand | Standard Panda fingers | 鈥?|

### 5.2 Registered Manipulation Benchmark Tasks (`--task`)

Inspect all registered tasks anytime with `.venv/bin/python scripts/collect.py --list-tasks`:

| Category | Registered `--task` IDs | Task Goal |
| :--- | :--- | :--- |
| **Tactile Precision & Assembly** | `SenseTwin-PegInsert-v0`, `SenseTwin-ThreadCycle-v0`, `SenseTwin-Bulb-v0`, `SenseTwin-IkeaTable-v0` | Tight-clearance peg insertion, threaded mating, bulb seating, and multi-leg table assembly. |
| **Articulated Mechanisms** | `SenseTwin-DrawerCycle-v0`, `SenseTwin-HingeDoor-v0`, `SenseTwin-SpringButton-v0` | Prismatic drawer pull/push, revolute door arc manipulation, and spring-loaded button press. |
| **Tabletop & Daily Manipulation** | `SenseTwin-CubePlate-v0`, `SenseTwin-MoveCup-v0`, `SenseTwin-HangMug-v0`, `SenseTwin-ObstaclePickPlace-v0`, `SenseTwin-PushBlock-v0` | Pick-and-place, mug-handle hanging on a rack, obstacle-avoiding transport, and planar pushing. |
| **Deformable & Delicate Objects** | `SenseTwin-SliceFruit-v0`, `SenseTwin-EggCarton-v0`, `SenseTwin-ClothFold-v0` | Compliant grasping, delicate egg carton packing, cutting, and cloth folding. |

---

### 5.3 Multisensory Collection Recipes (`scripts/collect.py`)

#### Recipe A 鈥?High-Throughput Parallel GPU Dataset Collection
Collects 32 successful demonstrations across 8 parallel environments using `newton_warp` and exports compressed HDF5 (`<out>/dataset/<robot>.h5`):

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-PegInsert-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --num-envs 8 --episodes 32 --max-steps 300 --only-success \
  --fps-points 1024 --hdf5-compression lzf --no-zarr \
  --out outputs/peginsert_gelsight_32demos
```

#### Recipe B 鈥?Switch to Calibrated OpenViTac XenseWS (`400脳700`) or ALOHA 2 (`vx300s`)

```bash
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-DrawerCycle-v0 \
  --robot franka_robotiq_xense \
  --renderer ovrtx --width 400 --height 300 --episodes 1 --max-steps 320 \
  --out outputs/drawer_xense_demo
```

#### Recipe C 鈥?Raytraced Visuals + 3D PointCloud/Voxel Video + 48 kHz Neural Audio Dubbing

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

#### Key Sensor & Export Flags (`scripts/collect.py --help`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--renderer {newton_warp,ovrtx}` | `ovrtx` | `newton_warp` for fast batched collection; `ovrtx` for path-traced PBR lighting. |
| `--width`, `--height` | `400`, `300` | Scene & wrist RGB-D camera resolution `[px]`. |
| `--tactile-width`, `--tactile-height` | `160`, `120` | Tactile resolution (auto-adapts to `120脳210` `4:7` aspect ratio for XenseWS). |
| `--depth-profile` | `clean` | `clean` (metric GT), `realsense` (raw D435i/D405 stereo noise), or `realsense_completed`. |
| `--no-wrist` / `--no-second-scene` | `False` | Toggle eye-in-hand D405 camera or secondary side D455 camera. |
| `--no-tactile` / `--no-audio` | `False` | Disable optical tactile pads or causal audio stream for modality ablations. |
| `--fps-points` | `1024` | Fixed point count `N` per frame in exported `(T, N, 6)` point clouds. |
| `--export-dense-voxel-h5` | `False` | Also store dense `(T, Vx, Vy, Vz, 4)` occupancy+RGB voxel grids in HDF5. |
| `--only-success` | `False` | Automatically retry episodes until `--episodes` successful trajectories are collected. |

---

## 6. Multisensory Dataset Schema (HDF5 & Zarr)

`scripts/collect.py` writes `<out>/dataset/<robot>.h5` (e.g. `franka_robotiq_gelsight.h5`) with one group per episode and contiguous per-modality datasets:

```text
<robot>.h5
鈹溾攢鈹€ attrs["manifest"]                                    # JSON: task_id, robot, spec_hash, 30 Hz rate
鈹斺攢鈹€ episode_0000/                                        # One HDF5 group per demonstration
    鈹溾攢鈹€ attrs["meta"]                                    # JSON: seed, episode length T, success flag
    鈹溾攢鈹€ observation.state                                # (T, D_state) float32 鈥?joint pos/vel, gripper
    鈹溾攢鈹€ action                                           # (T, D_act)   float32 鈥?resolved joint/gripper target
    鈹溾攢鈹€ timestamp                                        # (T,)         float64 鈥?simulation time [s]
    鈹溾攢鈹€ observation.images.scene                         # (T, H, W, 3) uint8   鈥?RealSense D435i RGB
    鈹溾攢鈹€ observation.images.wrist                         # (T, H, W, 3) uint8   鈥?RealSense D405 wrist RGB
    鈹斺攢鈹€ observation.sensors/                             # Synchronized multisensory streams
        鈹溾攢鈹€ pointcloud_fused:workspace/values            # (T, N, 6)    float32 鈥?metric XYZ [m] + RGB [0, 1]
        鈹溾攢鈹€ tactile:pad_left/values                      # (T, Ht, Wt, 3) uint8 鈥?Left GelSight / XenseWS RGB
        鈹溾攢鈹€ tactile:pad_right/values                     # (T, Ht, Wt, 3) uint8 鈥?Right GelSight / XenseWS RGB
        鈹溾攢鈹€ force:jaw_6d/values                          # (T, 6)       float32 鈥?6D jaw contact wrench [N]
        鈹斺攢鈹€ audio:mic/values                             # (T, 64, F)   float32 鈥?Causal 64-bin Log-Mel spectrogram
```

**Minimal Python Reader (`h5py`)**:

```python
import h5py, json

with h5py.File("outputs/peginsert_gelsight_32demos/dataset/franka_robotiq_gelsight.h5", "r") as f:
    manifest = json.loads(f.attrs["manifest"])
    ep = f["episode_0000"]
    state = ep["observation.state"][:]                                           # (T, D_state) float32
    action = ep["action"][:]                                                     # (T, D_act)   float32
    scene_rgb = ep["observation.images.scene"][:]                                # (T, H, W, 3) uint8
    pc_xyzrgb = ep["observation.sensors/pointcloud_fused:workspace/values"][:]   # (T, 1024, 6) float32
    tac_left = ep["observation.sensors/tactile:pad_left/values"][:]              # (T, Ht, Wt, 3) uint8
```

---

## 7. Multisensory Policy Learning & Sim-to-Real Transfer

### 7.1 Ready-to-Run Policy Configurations (`configs/policies/`)

| Modality Suite | Config Sheet | Active Encoders & Head |
| :--- | :--- | :--- |
| **State Only** | [`configs/policies/state_act.yaml`](configs/policies/state_act.yaml) | Joint & gripper state MLP + ACT |
| **Multi-View Vision** | [`configs/policies/vision_act.yaml`](configs/policies/vision_act.yaml) | ResNet-18 (`scene` + `wrist`) + ACT |
| **Vision + 3D Point Cloud** | [`configs/policies/vision_3d_act.yaml`](configs/policies/vision_3d_act.yaml) | ResNet-18 + `pointnet` (`(N, 6)` XYZRGB) + ACT |
| **Visuo-Tactile (RGB + Dual Pads)** | [`configs/policies/visuo_tactile_act.yaml`](configs/policies/visuo_tactile_act.yaml) | ResNet-18 + dual `tactile_cnn` + ACT |
| **Full Multisensory (V + 3D + T + A)** | [`configs/policies/full_multisensory_act.yaml`](configs/policies/full_multisensory_act.yaml) | ResNet-18 + `pointnet` + `tactile_cnn` + `audio_mel` + ACT |
| **Diffusion Policy (1D U-Net)** | [`configs/policies/diffusion_unet.yaml`](configs/policies/diffusion_unet.yaml) | Denoising diffusion over action chunks |

### 7.2 Train (`scripts/train.py`) & Closed-Loop Simulation Eval (`scripts/eval.py`)

```bash
# 1. Train a Visuo-Tactile ACT policy for 10,000 optimizer steps
.venv/bin/python scripts/train.py \
  --dataset outputs/peginsert_gelsight_32demos/dataset/franka_robotiq_gelsight.h5 \
  --model-config configs/policies/visuo_tactile_act.yaml \
  --steps 10000 --batch-size 32 --validation-fraction 0.1 \
  --learning-rate 1e-4 --weight-decay 1e-4 \
  --device cuda:0 --seed 42 \
  --run-root outputs/policies --tag peginsert_visuo_tactile

# 2. Evaluate the trained checkpoint closed-loop on held-out seeds and export rollout MP4
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/eval.py \
  --checkpoint outputs/policies/<run-dir>/checkpoint.pt \
  --task SenseTwin-PegInsert-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --episodes 16 --num-envs 4 --max-steps 320 --seed 1000 \
  --out outputs/eval_peginsert_visuo_tactile
```

### 7.3 Real-World Deployment (`real_world/`)

[`real_world/`](real_world/README.md) provides hardware driver protocols (`RealRobotArm`, `RealRGBDCamera`, `RealTactileSensor`), `SenseTwinObservationAligner` (which unprojects physical RealSense RGB-D with `assets/franka_fr3/handeye/` extrinsics into identical workspace-cropped `(1024, 6)` FPS point clouds and resizes GelSight/XenseWS frames), and a 30 Hz action-chunking `RealWorldPolicyRunner` for physical robot execution.

---

## 8. Extending SenseTwin

- **Custom Optical Tactile Calibration**: Drop `polycalib.npz`, `dataPack.npz`, `gelmap.npy`, `params.json`, and `0_clean.png` under `assets/tactile/<sensor>/calibs/<WxH>/` and instantiate `TaximOpticalModel` in [`sensetwin/sensors/tactile/taxim_optical.py`](sensetwin/sensors/tactile/taxim_optical.py).
- **Custom Robot Embodiment**: Add a composite USD builder in [`sensetwin/assets/robot_composites.py`](sensetwin/assets/robot_composites.py) and register joint/pad bindings in [`sensetwin/robots/profiles.py`](sensetwin/robots/profiles.py).
- **Custom Manipulation Benchmark**: Follow [`sensetwin/envs/peg/`](sensetwin/envs/peg/) to define scene entities, termination predicates, and an optional scripted expert in [`sensetwin/envs/controllers/`](sensetwin/envs/controllers/), then add the family to [`sensetwin/envs/registry.py`](sensetwin/envs/registry.py).

---

## Testing & Team Collaboration

```bash
# Run full unit, CLI, Sim-to-Real aligner, and 2-way soft-body tactile regression suite
.venv/bin/pytest tests/ -q
```

- **Collaboration & PR Guide**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Architecture & Calibration Docs**: [`docs/README.md`](docs/README.md)
- **Sim-to-Real Interface Guide**: [`real_world/README.md`](real_world/README.md)

## License

Licensed under the [Apache License 2.0](LICENSE).

<div align="center">

# SenseTwin

**Official Implementation of SenseTwin: A Real-to-Sim Calibrated Multimodal Manipulation, Soft-Body Optical Tactile, 3D Geometry & Contact-Audio Simulation Framework**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Physics](https://img.shields.io/badge/Physics-Newton%201.6%20%2B%202--Way%20VBD-76B900)](https://github.com/newton-physics/newton)
[![Simulation](https://img.shields.io/badge/Framework-Isaac%20Lab%20%2B%20Warp%201.17-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Rendering](https://img.shields.io/badge/Renderer-OVRTX%20%26%20Newton--Warp-00B4D8)](#32-camera--depth-profiles)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Overview**](#1-what-is-sensetwin) ·
[**Live Tactile & Manipulation Demos**](#2-live-multimodal-rollout-demos) ·
[**Real-to-Sim Calibration**](#3-real-to-sim-sensor-calibration--3d-geometry) ·
[**Installation**](#4-installation--asset-setup) ·
[**Complete Usage Guide**](#5-complete-usage-guide) ·
[**HDF5 Dataset Schema**](#6-exported-multimodal-dataset-schema-hdf5--zarr) ·
[**Policy Training & Evaluation**](#7-multimodal-policy-training--closed-loop-evaluation) ·
[**Extending SenseTwin**](#8-extending-sensetwin-custom-sensors-robots--tasks)

</div>

---

## 1. What is SenseTwin?

**SenseTwin** is an end-to-end embodied simulation, synchronized multimodal dataset-collection, and imitation-learning platform designed to study **how heterogeneous sensory modalities scale contact-rich robotic manipulation** and transfer cleanly between real hardware and simulation.

Most existing manipulation simulators treat tactile sensors as rigid depth cameras with zero elastomer compliance, rely on uncalibrated synthetic lighting, or isolate vision, 3D point clouds, touch, and audio into incompatible pipelines. **SenseTwin** unifies **five physically coupled sensory streams** inside a single GPU-batched simulation loop:

1. **Two-Way Coupled Soft-Body Elastomer Physics (`deps/newton_reaction.py`)**:
   Each finger pad is modeled as an `85 kPa` Neo-Hookean tetrahedral finite-element body in **Newton 1.6 VBD** (`pad_grid=(6, 6, 2)`, `substeps=8`) coupled **bidirectionally** (`two_way=True`) with Featherstone articulated rigid-body dynamics. Grasped objects experience authentic silicone pad compression (~0.5–1.3 mm) and tangential shear without rigid interpenetration.
2. **Hardware-Calibrated GPU-Taxim Optical Tactile Rendering (`hardware/sensors/taxim_optical.py`)**:
   A pure-PyTorch CUDA polynomial photometric-stereo & multi-scale MTF renderer (~1–2 ms/batch) calibrated directly against real laboratory **GelSight Mini (`640×480` L/R)** and **OpenViTac XenseWS (`400×700`, `OG000846` L / `OG001512` R)** hardware—including separate left/right resting illumination frames, tricolor LED azimuth alignment, and elastic `7×9` / FOTS marker shear fields.
3. **Hand-Eye Calibrated Multi-View RGB-D (`hardware/sensors/presets.py`)**:
   Calibrated **Intel RealSense D435i** third-person scene cameras and eye-in-hand **RealSense D405** wrist cameras, supporting both ultra-fast `newton_warp` GPU raycasting (for high-throughput data collection) and photorealistic `ovrtx` Vulkan path tracing with domain-randomized HDRIs and PBR tabletops.
4. **Metric Multi-View Fused 3D Point Clouds & Volumetric Voxels (`hardware/sensors/geometry_3d.py`)**:
   Real-time metric depth unprojection (with optional RealSense stereo noise profiles), workspace-cropped multi-camera point cloud fusion with farthest-point sampling (`(T, N, 6)` XYZ+RGB ready for 3D policies such as DP3/PointNet), and multi-resolution 3D voxel grids (`10 mm` / `8 mm`).
5. **6D Contact Resultants & Causal Contact Audio (`hardware/sensors/audio_sensor.py`)**:
   Per-jaw 6D Newton contact wrenches alongside online 30 Hz causal 64-bin Log-Mel spectrograms and optional offline **48 kHz WorldSonus** neural contact-audio synthesis (`tools/worldsonus_dub.py`).

```mermaid
flowchart LR
    subgraph Sim["GPU Batched Simulation (Isaac Lab + Newton 1.6)"]
        R["Calibrated Robot\nFR3 + Robotiq / ALOHA 2"]
        F["Featherstone Rigid Solver"]
        V["Newton VBD Soft Pad\n(85 kPa Tetrahedral FEM)"]
        F <-->|"2-Way Penalty\nReaction Force"| V
        R --> F
    end

    subgraph Sense["5 Synchronized Sensory Modalities (30 Hz)"]
        C["Multi-View RGB-D\nRealSense D435i + D405"]
        G["3D Geometry\nFused FPS PointCloud & Voxels"]
        T["GPU-Taxim Optical Tactile\nGelSight Mini & XenseWS + Shear"]
        W["6D Jaw Contact Wrench"]
        A["Causal 64-Bin Log-Mel\n+ 48 kHz WorldSonus Audio"]
        C --> G
    end

    Sim --> Sense
    Sense --> D["EpisodeRecorder\nHDF5 / Zarr / LeRobot\n+ MP4 & PLY Visuals"]
    D --> P["Multimodal Policy Learning\nACT & Diffusion Policy\n(Closed-Loop GPU Eval)"]
```

---

## 2. Live Multimodal Rollout Demos

Every panel below is rendered directly from SenseTwin's **2-Way 85 kPa VBD Soft-Body + Calibrated GPU-Taxim** pipeline, showing synchronized **RealSense D435i Scene RGB**, **D405 Wrist RGB**, **Grip Force & Pad Indentation Curves**, **Left/Right Optical Tactile RGB**, and **FEM Depth + Tangential Marker Shear Vectors**.

| Manipulation Task | **Franka FR3 + Dual GelSight Mini (`640×480`)** | **Franka FR3 + Dual OpenViTac XenseWS (`400×700`)** |
| :---: | :---: | :---: |
| **Precision Peg Insertion**<br>`OSL-PegInsert-Warp-v0`<br>*(Sub-millimeter hole alignment & contact-guided insertion)* | ![PegInsert GelSight](media/demos/peg_gelsight.gif)<br>[Full H.264 MP4](media/videos/peg_gelsight.mp4) | ![PegInsert XenseWS](media/demos/peg_xense.gif)<br>[Full H.264 MP4](media/videos/peg_xense.mp4) |
| **Articulated Drawer Pull & Push**<br>`OSL-DrawerCycle-Warp-v0`<br>*(Prismatic handle grasp, pull-out & push-close shear)* | ![DrawerCycle GelSight](media/demos/drawer_gelsight.gif)<br>[Full H.264 MP4](media/videos/drawer_gelsight.mp4) | ![DrawerCycle XenseWS](media/demos/drawer_xense.gif)<br>[Full H.264 MP4](media/videos/drawer_xense.mp4) |
| **Revolute Door Arc Manipulation**<br>`OSL-AudioHinge-Warp-v0`<br>*(Arc trajectory tracking with rotational handle torque)* | ![HingeDoorArc GelSight](media/demos/hinge_gelsight.gif)<br>[Full H.264 MP4](media/videos/hinge_gelsight.mp4) | ![HingeDoorArc XenseWS](media/demos/hinge_xense.gif)<br>[Full H.264 MP4](media/videos/hinge_xense.mp4) |

---

## 3. Real-to-Sim Sensor Calibration & 3D Geometry

### 3.1 Optical Tactile Calibration: GelSight Mini & OpenViTac XenseWS

SenseTwin ships tracked real-hardware calibration packs in [`assets/tactile/`](assets/tactile/)—never generic uncalibrated RGB shaders:

- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Audited and aligned against real Franka laboratory recordings (`insert_usb_real`), matching Left (`0_clean.png`, warm-pink + emerald) and Right (`0_clean_right.png`, cool-cyan + emerald) zero-load illumination, tricolor LED directional azimuths (cyan-green left rim, magenta-pink right rim, blue-cyan top, orange-red bottom), `7×9` black ink dot geometry, and `|ΔRGB|` contact contrast (`p99 ≈ 99–125`, `max ≈ 172–181`).
- **OpenViTac XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Dual-unit hardware polynomial LUTs for serials `OG000846` (Left) and `OG001512` (Right) with curved-dome elastomer thickness maps (`gelmap.npy`) and coupled FOTS tangential marker displacement.

| Real Franka vs. SenseTwin GelSight Mini (`640×480`) | XenseWS (`400×700`) Optical RGB + Marker Shear Diff |
| :---: | :---: |
| ![GelSight Calibration](media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](media/figures/calib_xense_rgb_and_shear.png) |

### 3.2 Multi-View Calibrated RGB-D, Fused 3D Point Clouds & Volumetric Voxels

Hand-eye extrinsics (`assets/franka_fr3/handeye/`) align the third-person **RealSense D435i** and wrist **RealSense D405** into a shared metric workspace frame, producing dense ~30k-point fused point clouds, FPS-downsampled `(T, N, 6)` tensors, and `10 mm` / `8 mm` 3D voxel grids:

| Synchronized 3×3 Multi-View RGB + PointCloud + Voxel Rollout | FR3 + Robotiq 2F-85 + Dual XenseWS Embodiment |
| :---: | :---: |
| ![3D Rollout](media/demos/multimodal_3d_rollout.gif)<br>[Static High-Res Figure](media/figures/multimodal_3d_pointcloud_voxel.png) · [Full MP4](media/videos/multimodal_3d_rollout.mp4) | ![FR3 Xense Embodiment](media/figures/fr3_xense_embodiment.png) |

---

## 4. Installation & Asset Setup

### System Requirements
- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8 on NVIDIA RTX 4090 & L40S)
- **Python**: `3.12` via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU**: NVIDIA RTX GPU with recent CUDA & Vulkan drivers (`--renderers none` available for headless Warp-only servers without Vulkan)

### Step 1 — Clone Repository & Create Virtual Environment

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

uv venv --python 3.12 .venv
```

### Step 2 — Install & Verify Simulation Stack (`tools/deps.py`)

`tools/deps.py` automatically downloads checksum-pinned **Isaac Lab** and **cuRobo** sources, installs PyTorch + **Warp 1.17.0** + **Newton 1.6.0** (from [`deps/overrides.txt`](deps/overrides.txt)), creates an isolated `.venv/model-converters` environment for URDF/MJCF-to-USD conversion, and verifies GPU physics & raytracing in a clean subprocess:

```bash
# Full install including OVRTX photorealistic raytracer (use `--renderers none` on Vulkan-free headless nodes)
uv run python tools/deps.py --renderers ovrtx

# Independent post-install health check (must exit with code 0)
uv run python tools/deps.py --check --renderers ovrtx
```

### Step 3 — Fetch External Robot & Scene Assets (`python -m assets`)

Calibrated tactile LUTs (`assets/tactile/`), official Franka FR3 URDF/meshes/hand-eye (`assets/franka_fr3/`), and studio HDRIs (`assets/indoor-backgrounds/`) are **already included in Git**. Fetch the remaining SHA-256-verified external packs once:

```bash
uv run python -m assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
uv run python -m assets verify franka_panda menagerie_robotiq embodied_room workbench_materials --digest
```

*(Optional object packs such as `cups`, `vase`, or `tabletop_*` can be fetched anytime via `uv run python -m assets fetch <name>`. Composite `.usdc` robots under `assets/models/` are built automatically on first run.)*

---

## 5. Complete Usage Guide

All commands below are run from the **repository root**. Every CLI tool in [`tools/`](tools/) supports `--help` to inspect its complete argument list.

### 5.1 Choose a Robot Embodiment (`--robot`)

Pass any of the six calibrated robot profiles to `tools/osl_run.py` or `tools/osl_eval.py`:

| `--robot` Profile | Arm + Gripper | Optical Tactile Pads | Default Tactile Stream Shape |
| :--- | :--- | :--- | :--- |
| `franka_robotiq_gelsight` | Franka FR3 + Robotiq 2F-85 | Dual **GelSight Mini** (`640×480` L/R LUT) | `(120, 160, 3)` (configurable up to `480×640`) |
| `franka_robotiq_xense` | Franka FR3 + Robotiq 2F-85 | Dual **OpenViTac XenseWS** (`OG000846` L / `OG001512` R) | `(210, 120, 3)` (configurable up to `700×400`) |
| `aloha_vx300s_gelsight` | ViperX-300S (ALOHA 2 CAD) | Dual **GelSight Mini** (`640×480` L/R LUT) | `(120, 160, 3)` |
| `aloha_vx300s` | ViperX-300S (ALOHA 2 CAD) | Standard rigid fingers | — |
| `franka_robotiq` | Franka FR3 + Robotiq 2F-85 | Standard Robotiq pads | — |
| `franka_panda` | Franka Emika Panda + Hand | Standard Panda fingers | — |

### 5.2 Choose a Manipulation Task (`--task`)

List all 46 registered task IDs anytime:

```bash
.venv/bin/python tools/osl_run.py --list-tasks
```

| Task Family | Representative `--task` IDs | Description |
| :--- | :--- | :--- |
| **Tactile Precision & Assembly** | `OSL-PegInsert-Warp-v0`, `OSL-ThreadCycle-Warp-v0`, `OSL-Bulb-Warp-v0`, `OSL-IkeaTable-Warp-v0` | Tight-clearance peg-in-hole insertion, threaded mating, bulb seating, and multi-part assembly. |
| **Articulated Mechanisms** | `OSL-DrawerCycle-Warp-v0`, `OSL-AudioHinge-Warp-v0`, `OSL-SpringButton-Warp-v0`, `OSL-AudioLatch-Warp-v0` | Prismatic drawer open/close, revolute door arc manipulation, spring-loaded button press, and latching. |
| **Tabletop & Daily Manipulation** | `OSL-CubePlate-Franka-Warp-v0`, `OSL-MoveCup-Franka-Warp-v0`, `OSL-HangMug-Warp-v0`, `OSL-ObstaclePickPlace-Warp-v0`, `OSL-PushBlock-Warp-v0` | Pick-and-place, mug-handle hanging on a rack, obstacle-avoiding transport, and planar pushing. |
| **Deformable & Soft-Object** | `OSL-SliceFruit-Warp-v0`, `OSL-EggCarton-Warp-v0`, `OSL-ClothQuarterFold-Warp-v0` | Compliant grasping, egg packing, cutting, and cloth folding. |
| **Physical Acoustic Interactions** | `OSL-AudioTap-Warp-v0`, `OSL-AudioScrape-Warp-v0`, `OSL-AudioPour-Warp-v0`, `OSL-AudioRoll-Warp-v0`, `OSL-AudioCollide-Warp-v0` (+20 more) | Controlled impact, scraping, rolling, and pouring benchmarks for physical audio-visual learning. |

---

### 5.3 Multimodal Rollout & Dataset Collection (`tools/osl_run.py`)

`tools/osl_run.py` is the unified one-command collector and visual exporter for `Lab-Real2Sim`.

#### Recipe A — Fast GPU-Parallel Dataset Collection (e.g., 32 Successful Demos)
Uses `newton_warp` raycasting across 8 parallel environments and automatically retries until 32 successful trajectories are recorded into compressed HDF5:

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_run.py \
  --task OSL-PegInsert-Warp-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --num-envs 8 --episodes 32 --max-steps 300 --only-success \
  --fps-points 1024 --hdf5-compression lzf --no-zarr \
  --out outputs/peginsert_gelsight_32demos
```

#### Recipe B — Switch to OpenViTac XenseWS (`400×700`) or ALOHA 2 (`vx300s`)
Simply change `--robot` (tactile aspect ratio & calibration LUTs switch automatically!):

```bash
# Dual OpenViTac XenseWS (OG000846 Left + OG001512 Right) on Articulated DrawerCycle
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_run.py \
  --task OSL-DrawerCycle-Warp-v0 \
  --robot franka_robotiq_xense \
  --renderer ovrtx --width 400 --height 300 --episodes 1 --max-steps 320 \
  --out outputs/drawer_xense_demo
```

#### Recipe C — Photorealistic Showcase + 3D PointCloud/Voxel Video + 48 kHz Audio Dubbing
Exports synchronized multi-camera MP4, `.ply`/`.npz` 3D point clouds & voxel meshes, a 2×3 3D rollout video (`--save-3d-video`), and neural 48 kHz contact audio (`--dub-audio`):

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_run.py \
  --task OSL-CubePlate-Franka-Warp-v0 \
  --robot franka_robotiq_gelsight \
  --renderer ovrtx --width 480 --height 360 \
  --tactile-width 320 --tactile-height 240 \
  --depth-profile realsense_completed \
  --episodes 1 --max-steps 280 \
  --save-3d-video --dub-audio \
  --audio-material plastic_hard_2 --audio-mechanism impact \
  --out outputs/cubeplate_full_showcase
```

#### Key `tools/osl_run.py` Flags Reference

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--renderer {newton_warp,ovrtx}` | `ovrtx` | `newton_warp` for fast batched collection; `ovrtx` for raytraced lighting/reflections. |
| `--width`, `--height` | `400`, `300` | Scene & wrist RGB-D camera resolution `[px]`. |
| `--tactile-width`, `--tactile-height` | `160`, `120` | Tactile RGB/depth resolution (auto-adapts to `120×210` `4:7` aspect ratio for XenseWS). |
| `--depth-profile` | `clean` | `clean` (metric GT), `realsense` (simulated D435i/D405 stereo artifacts), or `realsense_completed`. |
| `--no-wrist` / `--no-second-scene` | `False` | Toggle eye-in-hand D405 camera or secondary side tripod D455 camera. |
| `--no-tactile` / `--no-audio` | `False` | Disable optical tactile pads or causal audio sensor for modality-ablation runs. |
| `--fps-points` | `1024` | Number of points `N` in each FPS-sampled point cloud frame `(T, N, 6)`. |
| `--voxel-size-mm` / `--voxel-fine-mm` | `10` / `8` | Voxel grid resolution `[mm]` for exported `.ply`/`.npz` volumetric grids. |
| `--export-dense-voxel-h5` | `False` | Embed dense `(T, Vx, Vy, Vz, 4)` occupancy+RGB voxel tensors inside HDF5. |
| `--skip-depth-h5` | `False` | Omit dense per-pixel depth arrays from HDF5 to keep datasets lightweight. |
| `--only-success` | `False` | Discard failed rollouts and run additional waves until `--episodes` successes are saved. |

#### Output Directory Contents (`--out <dir>/`)
Each `osl_run.py` invocation produces a self-contained artifact directory:
- `dataset/dataset.h5` — Synchronized multimodal training dataset (see Section 6 below)
- `geometry/fused_pointcloud.ply` & `voxels_10mm.ply` — MeshLab/Open3D-ready 3D point clouds and true-cube voxel meshes
- `visuals/` — Multi-panel keyframe PNGs (`realsense_3d_showcase.png`, `pc_white_studio.png`, tactile 4-panel) + `rollout_3d_pc_voxel.mp4`
- `audio/` — `contact_driver.npz` + (when `--dub-audio` is enabled) `rendered.wav` and `video_dubbed.mp4`
- `summary.json` — Per-episode success outcomes, geometry point/voxel counts, peak contact forces, and `spec_hash`

---

## 6. Exported Multimodal Dataset Schema (HDF5 & Zarr)

Datasets written to `<out>/dataset/dataset.h5` follow a clean, memory-mappable per-episode layout compatible directly with `tools/train_task.py` as well as external PyTorch / RoboMimic / DP3 pipelines:

```text
dataset.h5
├── attrs["manifest"]                                    # JSON: task_id, robot, spec_hash, frame rate (30 Hz)
└── episode_0000/                                        # One HDF5 group per demonstration (episode_0001, ...)
    ├── attrs["meta"]                                    # JSON: seed, episode length T, success flag
    ├── observation.state                                # (T, D_state) float32 — joint pos/vel, gripper, EE pose
    ├── action                                           # (T, D_act)   float32 — resolved joint/gripper command
    ├── timestamp                                        # (T,)         float64 — simulation time [s]
    ├── observation.images.scene                         # (T, H, W, 3) uint8   — RealSense D435i RGB
    ├── observation.images.wrist                         # (T, H, W, 3) uint8   — RealSense D405 wrist RGB
    └── observation.sensors/                             # Synchronized multimodal streams (each with values/timing/pose)
        ├── pointcloud_fused:workspace/values            # (T, N, 6)    float32 — metric XYZ [m] + RGB [0, 1]
        ├── tactile:pad_left/values                      # (T, Ht, Wt, 3) uint8 — Left GelSight Mini / XenseWS RGB
        ├── tactile:pad_right/values                     # (T, Ht, Wt, 3) uint8 — Right GelSight Mini / XenseWS RGB
        ├── force:jaw_6d/values                          # (T, 6)       float32 — 6D jaw contact wrench [N]
        ├── audio:mic/values                             # (T, 64, F)   float32 — Causal 64-bin Log-Mel spectrogram
        └── voxels:workspace/values                      # (T, Vx, Vy, Vz, 4) float32 — (when --export-dense-voxel-h5)
```

**Minimal Python Reader Snippet (`h5py`)**:

```python
import h5py, json

with h5py.File("outputs/peginsert_gelsight_32demos/dataset/dataset.h5", "r") as f:
    manifest = json.loads(f.attrs["manifest"])
    ep = f["episode_0000"]
    state = ep["observation.state"][:]                              # (T, D_state) float32
    action = ep["action"][:]                                        # (T, D_act)   float32
    scene_rgb = ep["observation.images.scene"][:]                   # (T, H, W, 3) uint8
    pc_xyzrgb = ep["observation.sensors/pointcloud_fused:workspace/values"][:]  # (T, 1024, 6)
    tac_left = ep["observation.sensors/tactile:pad_left/values"][:] # (T, Ht, Wt, 3) uint8
    jaw_force = ep["observation.sensors/force:jaw_6d/values"][:]    # (T, 6) float32
```

---

## 7. Multimodal Policy Training & Closed-Loop Evaluation

SenseTwin provides ready-to-run **Observation-Scaling-Law model configurations** under [`examples/train-multimodal/`](examples/train-multimodal/) so you can compare modality combinations under identical optimizer budgets (`--steps`):

| Modality Combination | Ready-Made Model Config YAML | Active Encoders |
| :--- | :--- | :--- |
| **Proprioceptive State Only** | [`examples/train-multimodal/state.yml`](examples/train-multimodal/state.yml) | Joint & EE state MLP |
| **Multi-View RGB** | [`examples/train-multimodal/lab-rgb.yml`](examples/train-multimodal/lab-rgb.yml) | ResNet-18 / ViT (`scene` + `wrist`) |
| **RGB + 3D Point Cloud** | [`examples/train-multimodal/lab-rgb-pc.yml`](examples/train-multimodal/lab-rgb-pc.yml) | ResNet-18 + `pointnet` (`(N, 6)` XYZRGB) |
| **RGB + Dual Optical Tactile** | [`examples/train-multimodal/lab-rgb-tactile.yml`](examples/train-multimodal/lab-rgb-tactile.yml) | ResNet-18 + dual `tactile_cnn` (`pad_left`, `pad_right`) |
| **Full Multimodal (V + 3D + T + A)** | [`examples/train-multimodal/lab-full-multimodal.yml`](examples/train-multimodal/lab-full-multimodal.yml) | ResNet-18 + `pointnet` + `tactile_cnn` + `audio_mel` |

*(For **Diffusion Policy** with convolutional U-Net or Transformer denoiser, see [`examples/train-dp/model.yml`](examples/train-dp/model.yml) or set `model: dp` in your YAML.)*

### 7.1 Train a Policy (`tools/train_task.py`)

```bash
# Example: Train Visuo-Tactile ACT policy for 10,000 optimizer steps on a collected HDF5 dataset
.venv/bin/python tools/train_task.py \
  --dataset outputs/peginsert_gelsight_32demos/dataset/dataset.h5 \
  --model-config examples/train-multimodal/lab-rgb-tactile.yml \
  --steps 10000 --batch-size 32 --validation-fraction 0.1 \
  --learning-rate 1e-4 --weight-decay 1e-4 \
  --device cuda:0 --seed 42 \
  --run-root outputs/policies --tag peginsert_rgb_tactile
```

### 7.2 Closed-Loop GPU Evaluation (`tools/osl_eval.py`)

`tools/osl_eval.py` reads the trained `.pt` checkpoint, automatically reconstructs the exact modality encoders, runs batched closed-loop rollouts on held-out seeds (`--seed 1000`), and exports both `eval_summary.json` and a synchronized rollout video:

```bash
PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=. .venv/bin/python tools/osl_eval.py \
  --checkpoint outputs/policies/<run-dir>/checkpoint.pt \
  --task OSL-PegInsert-Warp-v0 \
  --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --episodes 16 --num-envs 4 --max-steps 320 --seed 1000 \
  --out outputs/eval_peginsert_rgb_tactile
```

---

## 8. Extending SenseTwin (Custom Sensors, Robots & Tasks)

1. **Plug In a Custom Optical Tactile Sensor**:
   Place your Taxim calibration pack (`polycalib.npz`, `dataPack.npz`, `gelmap.npy`, `params.json`, and resting frame `0_clean.png`) under `assets/tactile/<sensor_name>/calibs/<WxH>/`, then pass `calib_dir` to `TaximOpticalModel` in [`hardware/sensors/taxim_optical.py`](hardware/sensors/taxim_optical.py).
2. **Register a New Robot / Gripper Assembly**:
   Add a USD builder in [`assets/robot_composites.py`](assets/robot_composites.py) and declare joint expressions, finger pad prim paths, and wrist mount frames in [`hardware/robots/profiles.py`](hardware/robots/profiles.py) (`docs/04-hardware §18`).
3. **Create a New Manipulation Task**:
   Follow [`tasks/peg/`](tasks/peg/) or [`tasks/drawer/`](tasks/drawer/) to define your scene entities, Warp termination predicate, and optional scripted expert in [`control/`](control/).

---

## 9. Repository Structure & Verification

```text
SenseTwin/
├── assets/          # Asset fetcher, SHA-256 manifests, robot USD builders & calibrated tactile LUTs
│   ├── franka_fr3/  # Official Franka FR3 URDF, meshes, and RealSense hand-eye extrinsics
│   └── tactile/     # Calibrated GelSight Mini (640x480 L/R) & XenseWS (OG000846/OG001512 400x700) packs
├── control/         # Scripted manipulation experts, cuRobo/diff-IK controllers & policy wrappers
├── deps/            # Stack installer/checker & Newton 1.6 VBD two-way soft-rigid reaction coupling
├── export/          # Synchronized HDF5, Zarr & LeRobot dataset writers
├── hardware/        # Robot profiles, RealSense cameras, 3D point clouds/voxels, GPU-Taxim & audio
├── policy/          # Multimodal encoders (ResNet, ViT, PointNet, Tactile CNN, Audio) + ACT & DP heads
├── recording/       # Step-aligned episode recorder with `spec_hash` provenance
├── runtime/         # Batched GPU environment rollout loop
├── tasks/           # 46 registered manipulation & physical-interaction tasks
├── visualization/   # Multi-panel synchronized video & 3D studio renderers
├── tools/           # Reusable CLI entry points (`osl_run.py`, `train_task.py`, `osl_eval.py`, `run_task.py`, ...)
├── experiments/     # Paper scaling-law probes, SVD/AUROC analyses & figure scripts
├── examples/        # Canonical single-command `run.sh` invocations & multimodal model YAMLs
├── media/           # Showcase rollout GIFs, H.264 MP4s & real-to-sim calibration figures
├── docs/            # Architectural design notes (`01-dependencies` through `11-runtime`)
└── tests/           # Contract, hygiene, CLI `--help`, soft-body coupling & calibration regression tests
```

### Run Pre-PR & Regression Tests

```bash
# 1. Fast static contracts, citations, module boundaries & CLI --help (~15s, no GPU physics required)
.venv/bin/pytest \
  tests/test_contracts.py \
  tests/test_docs_citations.py \
  tests/test_module_boundaries.py \
  tests/test_repository_files.py \
  tests/test_run_paths.py \
  tests/test_test_module_names.py \
  tests/test_tool_help.py

# 2. Newton 2-way soft-body reaction & Lab-Real2Sim tactile calibration regression suite
PYTHONPATH=. .venv/bin/pytest \
  tests/deps/test_newton_reaction.py \
  tests/hardware/test_real2sim_codex_regressions.py
```

---

## Documentation & Collaboration Links

- **Team Collaboration & PR Guide**: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Architectural Design Index**: [`docs/README.md`](docs/README.md) & [`docs/04-hardware/lab-real2sim.md`](docs/04-hardware/lab-real2sim.md)
- **Paper Scaling-Law Experiment Scripts**: [`experiments/README.md`](experiments/README.md)
- **Historical Phase-One Validation Notes**: [`VALIDATION.md`](VALIDATION.md)

## License

This project is licensed under the [Apache License 2.0](LICENSE).

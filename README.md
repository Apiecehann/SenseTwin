<div align="center">

# SenseTwin: Learning Real-World Manipulation from Multisensory Simulation

[![Paper](https://img.shields.io/badge/Paper-Coming%20Soon-B31B1B?logo=arxiv&logoColor=white)](#citation)
[![Project Page](https://img.shields.io/badge/Project-Website-0F172A?logo=googlechrome&logoColor=white)](https://github.com/Apiecehann/SenseTwin)
[![Dataset](https://img.shields.io/badge/Dataset-SenseTwin--Bench-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Apiecehann/SenseTwin)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Simulation](https://img.shields.io/badge/Simulation-Isaac%20Lab%20%2B%20Warp-76B900)](https://isaac-sim.github.io/IsaacLab/)
[![Docs](https://img.shields.io/badge/Docs-Guide%20%26%20API-00B4D8)](docs/README.md)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[**Highlights**](#highlights) · [**Installation**](#installation) · [**Quickstart**](#quickstart) · [**Twin26**](#twin26-experiments) · [**Sensor Capabilities**](#sensor-capabilities--modality-exports) · [**Encoder Analysis**](#multimodal-encoder--representation-analysis) · [**Benchmarks & Embodiments**](#benchmarks--embodiments) · [**Codebase & Docs**](#codebase--documentation) · [**Citation**](#citation)

<br>

![SenseTwin Overview](docs/media/figures/sensetwin_hero_banner.png)

</div>

**SenseTwin** is a multisensory simulation platform for robotic manipulation supporting **vision**, **3D geometry**, **touch**, and **audio**. It provides hardware-aligned visual, 3D, visuotactile, and real-time physics-driven audio simulation, together with **SenseTwin-Bench** across geometric, tactile, acoustic, and omni-modal tasks. On top of this platform, SenseTwin supports training, evaluating, and transferring multisensory manipulation policies to real-world robots.

---

## Highlights

- **Multi-Sensor Visuo-Tactile Simulation** — Soft-body visuo-tactile simulation supporting multiple tactile sensors, including **GelSight Mini** and our calibrated **XenseWS**.
- **Real-Time Physics-Driven Audio** — Streaming contact audio generated in real time from physical interactions across rigid bodies, deformable objects, fluids, and cloth.
- **SenseTwin-Bench** — A full manipulation benchmark organized by modality into **Geometric**, **Tactile**, **Acoustic**, and **Omni-Modal** tracks.
- **Multimodal Policy Learning** - Covers **ACT**, **DP**, remote **Pi0.5**, **DP3**, **ODE-Policy**, and practical code for **VLA** and **WAM** models.
- **Real-World Sim-to-Real Deployment** — Ready-to-use deployment code supporting Sim-to-Real transfer on **Franka**, **Flexiv**, and **bimanual ALOHA 2** robots.

---

## Installation

Requires **Linux** (Ubuntu 22.04+), **Python 3.12**, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), and an **NVIDIA RTX GPU** (see [`docs/installation.md`](docs/installation.md) for driver details and headless server options).

```bash
# 1. Clone repository and create Python 3.12 virtual environment
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin
uv venv --python 3.12 .venv

# 2. Provision Isaac Lab, cuRobo, Newton 1.6 & Warp (`uv run` also installs `sensetwin` editable)
uv run python scripts/setup_env.py --renderers ovrtx

# 3. Download external robot & scene USD sets (FR3, ALOHA 2, tactile LUTs & SonicBench drivers are included in Git)
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_robots embodied_room workbench_materials
```

---

## Quickstart

### Twin26 experiments

Use the [Twin26 CLI](scripts/twin26.py) for formal comparisons across the 26 manipulation tasks. From the repository root, inspect the policies and check the model sources on the machine that will run the experiment.

```bash
python scripts/twin26.py list-policies
python scripts/twin26.py audit-models
```

Formal runs require a verified upstream implementation, official weights and a reviewed training and inference setup. Check `official_ready` and `blockers` for each method. Local ports and the general training examples below are for development. The [Twin26 guide](docs/learning/twin26.md) explains the [source lock](configs/twin26/sources.lock.json), debug runs and independent tests.

### 1. Run `SenseTwin-Bench`, `SenseTwin-SonicBench` & Collect Demonstrations

List or run **SenseTwin-Bench** (`--suite manip`, 26 manipulation tasks) and **SenseTwin-SonicBench** (`--suite sonic`, 91 physical-acoustic scenes / 348 variants), or launch GPU collection:

```bash
# Inspect all 26 SenseTwin-Bench manipulation tasks or all 91 SenseTwin-SonicBench scenes
.venv/bin/python scripts/bench.py --list
.venv/bin/python scripts/bench.py --suite sonic --list

# Evaluate physical-acoustic causality & variant contrast across all 91 SonicBench scenes (348 variants)
.venv/bin/python scripts/bench.py --suite sonic eval --out-dir outputs/sonic_bench

# Collect multisensory demonstrations on a SenseTwin-Bench task (XenseWS or GelSight Mini)
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/bench.py collect omni_01_power_drill_screw \
  --tactile-type xense --episodes 20 --out-dir outputs/power_drill_screw

# Or run batched GPU collection on core manipulation tasks (pass --num-envs 1 for single-instance Sonic tasks)
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/collect.py \
  --task SenseTwin-CubePlate-v0 --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --num-envs 8 --episodes 16 --only-success --no-zarr \
  --out outputs/cubeplate_gelsight
```

### 2. Train Multimodal Policies (`ACT` · `DP` · `DP3` · `ODE-Policy` · `VLA / WAM`)

Train any policy family using YAML presets under [`configs/policies/`](configs/policies/) (`visuo_tactile_act.yaml`, `diffusion_unet.yaml`, `dp3_pointcloud.yaml`, `multimodal_ode.yaml`, `vla_wam_multirate.yaml`):

```bash
.venv/bin/python scripts/train.py \
  --dataset outputs/cubeplate_gelsight/dataset/franka_robotiq_gelsight.h5 \
  --model-config configs/policies/multimodal_ode.yaml \
  --steps 10000 --batch-size 32 --device cuda:0 \
  --run-root outputs/policies --tag cubeplate_multimodal_ode
```

### 3. Evaluate in Simulation & Deploy to Real Robots

Run closed-loop simulation rollouts or launch the 30 Hz Sim-to-Real deployment runner for **Franka**, **Flexiv**, or **bimanual ALOHA 2**:

```bash
CKPT=$(ls -t outputs/policies/*/*/policy.pt | head -n 1)

# Closed-loop GPU simulation evaluation
PXR_WORK_THREAD_LIMIT=1 .venv/bin/python scripts/eval.py \
  --checkpoint "$CKPT" \
  --task SenseTwin-CubePlate-v0 --robot franka_robotiq_gelsight \
  --renderer newton_warp --width 160 --height 120 --no-second-scene \
  --episodes 16 --num-envs 4 --seed 1000 --out outputs/eval_cubeplate

# 30 Hz Sim-to-Real deployment (supports --embodiment franka | flexiv | aloha2)
.venv/bin/python scripts/deploy_real.py \
  --checkpoint "$CKPT" \
  --embodiment franka --tactile gelsight --hz 30 --dry-run

# Remote OpenPI Pi0.5 evaluation (server must already be running)
.venv/bin/python scripts/eval.py \
  --policy-config configs/policies/pi05_vision.yaml \
  --task SenseTwin-PegInsert-v0 --episodes 8

# Remote Pi0.5 real-world dry run
.venv/bin/python scripts/deploy_real.py \
  --policy-config configs/policies/pi05_vision.yaml \
  --embodiment franka --dry-run
```

> For the Python `env.reset() / env.step()` API, the dataset at a glance, and pre-rendered benchmark rollouts / `.h5` datasets on **[Hugging Face (`Apiecehann/SenseTwin`)](https://huggingface.co/datasets/Apiecehann/SenseTwin)**, see the **[Usage & Dataset Guide](docs/usage_and_data.md)**; the full flag surface is in the [CLI reference](docs/runtime/cli.md) and the file layout in the [archive schema](docs/learning/recording/schema.md).

---

## Sensor Capabilities & Modality Exports

### 1. Vision: 2D Multi-Lens & Wide-Angle Fisheye Optics

Native support for rectilinear `perspective`, wide-angle `fisheye_equidistant` (UMI / GoPro-style eye-in-hand wrist optics), circular `fisheye_equisolid` / `fisheye_stereographic`, Kannala-Brandt radial distortion, and `panoramic` camera projections:

![2D Multi-Lens Camera Optics](docs/media/demos/capability_2d_lenses.gif)

### 2. 3D Geometry: Stereo Depth, Point Clouds & Voxel Grids

Synchronized 3D geometry simulation and export across physics-grounded **Intel RealSense Stereo IR Depth** (`D435i` / `D405` stereo baseline shadows & `z16` quantization), multi-view **Fused 3D Point Clouds** (`XYZ+RGB` in `.ply` / `.npz` / HDF5), and **3D Volumetric Voxel Grids** (`10 mm` RGB & height occupancy):

![3D Multi-Representation Geometry Exports](docs/media/demos/capability_3d_exports.gif)

### 3. Touch: Pure-RGB Multi-Sensor Visuo-Tactile (`GelSight Mini` & `XenseWS`)

Hardware-calibrated pure optical **Visuo-Tactile RGB** simulation for both **GelSight Mini** (`7×9` marker array) and **XenseWS** (`20×11` FOTS wedge marker array) across single-arm **Franka FR3** (`omni_01_scarlett_xlr`) and **bimanual ALOHA 2** (`tac_07_bimanual_bottle_cap`):

![Franka Scarlett XLR Visuo-Tactile RGB](docs/media/demos/tactile_franka_scarlett.gif)

![Bimanual ALOHA 2 Bottle Cap Visuo-Tactile RGB](docs/media/demos/tactile_aloha2_bottle_cap.gif)

### 4. Audio: Real-Time Physics-Driven Contact Waveforms & Log-Mel Spectrograms

Streaming `48 kHz` contact audio and causal `64-bin` Log-Mel spectrograms synthesized in real time from physical forces, impulses, friction, granular impacts, and fluid cavity resonance (`aud_01_blind_pouring` & `omni_04_bimanual_air_shake_sort`), backed by our first-principles SI-unit physical acoustic engine ([`sensetwin/sensors/audio/pbr_engine/`](sensetwin/sensors/audio/pbr_engine/README.md)) and WorldSonus 19-ch Bands+Peaks conditioning bridge (`scripts/render_sonic_bench_pbr.py`, `scripts/dub_sonic_bench_worldsonus.py`):

![Real-Time Physics-Driven Audio Streaming](docs/media/demos/capability_audio_streaming.gif)

> **Audible `48 kHz` Demo Reel** (`18 s`, `1.5 MB` — Blind Fluid Pouring · Ratchet Click Dial · Bimanual Zipper · Granular Rattle): **[`sensetwin_audio_highlights.mp4`](docs/media/videos/sensetwin_audio_highlights.mp4)**

---

## Multimodal Encoder & Representation Analysis

SenseTwin provides clean ground-truth physical states alongside aligned multisensory streams to benchmark foundation encoders across **2D Vision** (`DINOv3`, `SigLIP2`), **3D Geometry** (`Point-MAE`, `Uni3D-S`), **Visuo-Tactile** (`Sparsh-DINO`, `Sparsh-MAE`, `AnyTouch`), and **Contact Audio** (`AST`, `Whisper`):

### Dynamic 2D Vision & Visuo-Tactile Encoder Responses

Spatiotemporal representation responses `||x(t) - x(0)||` and cross-frame tracking during contact-rich manipulation (`omni_01_scarlett_xlr`), contrasting spatially grounded self-supervised encoders (`DINOv3`, `Sparsh-DINO`) against semantic VLM encoders (`SigLIP2`) across scene RGB, **GelSight Mini**, and **XenseWS**:

![2D Vision Encoder Dynamics](docs/media/demos/encoder_vision_dynamics.gif)

![Visuo-Tactile Encoder Dynamics](docs/media/demos/encoder_tactile_dynamics.gif)

### 3D, Acoustic & Cross-Modal Subspace Scaling

Subspace SVD probing, cross-sensor (`GelSight Mini ↔ XenseWS`) Linear CKA & Mutual $k$-NN alignment, and AJIVE cumulative modality scaling (`1. RGB → 2. +3D PC → 3. +Tactile → 4. +Audio`), reproducible via `sensetwin.learning.scaling` and `scripts/eval_scaling.py`:

```bash
# Run on pre-extracted foundation-encoder embeddings (.npz) or episode-split HDF5 statistical baseline
.venv/bin/python scripts/eval_scaling.py \
  --dataset outputs/cubeplate_gelsight/dataset/franka_robotiq_gelsight.h5 --out outputs/scaling_report
```

![Multimodal Encoder Subspace & Scaling Law](docs/media/figures/encoder_multimodal_subspace.png)

---

## Benchmarks & Embodiments

### `SenseTwin-SonicBench`: 91 Physical-Acoustic Scenes (`348` Variants Across `P1–P7`)

**SenseTwin-SonicBench** (`sensetwin.envs.sonic_bench`, `assets/sonic_bench/`, plus 26 batched GPU `SenseTwin-Sonic-*-v0` simulation environments) benchmarks physical-acoustic causality and controlled `A / B / C / D` material, force, geometry, and fill-state contrast across **91 scenes (`348` verified solver drivers)**: **P1** impacts & cascades (`15`), **P2** sliding, rolling & articulated furniture (`22`), **P3** compliant mechanisms & snaps (`8`), **P4** cloth, origami & elastomers (`17`), **P5** adhesive peeling, fracture & cutting (`8`), **P6** free-surface fluids & cavities (`11`), and **P7** DEM granular & multiphase media (`10`):

![SenseTwin-SonicBench P1-P3: Rigid, Articulated & Mechanisms](docs/media/demos/omnisense_91_rigid_mechanisms.gif)

![SenseTwin-SonicBench P4-P7: Cloth, Fracture, Fluids & Granular](docs/media/demos/omnisense_91_continuum_multiphase.gif)

### `SenseTwin-Bench`: All 26 Tasks Across Four Modality Tracks

#### Geometric Track (8 Tasks: `3d_01`–`3d_08`)

`3d_01_stack_blocks_three` · `3d_02_hang_mug` · `3d_03_roofed_bookshelf` · `3d_04_cabinet_door_place` · `3d_05_tulip_vase` · `3d_06_bimanual_pen_capping` · `3d_07_bimanual_fold_glasses` · `3d_08_bimanual_hang_frame`

![Geometric Track — 8 Tasks](docs/media/demos/bench_track1_geometric.gif)

#### Tactile Track (8 Tasks: `tac_01`–`tac_08`)

`tac_01_fragile_chip` · `tac_02_automotive_connector` · `tac_03_tilt_whiteboard_wipe` · `tac_04_lightbulb_screw` · `tac_05_card_swipe` · `tac_06_bimanual_zipper` · `tac_07_bimanual_damped_box` · `tac_08_bimanual_bottle_cap`

![Tactile Track — 8 Tasks](docs/media/demos/bench_track2_tactile.gif)

#### Acoustic Track (5 Tasks: `aud_01`–`aud_05`)

`aud_01_blind_pouring` · `aud_02_pill_counting` · `aud_03_shake_classify_canister` · `aud_04_spatula_scrape` · `aud_05_bimanual_ukulele_tuning`

![Acoustic Track — 5 Tasks](docs/media/demos/bench_track3_acoustic.gif)

#### Omni-Modal Track (5 Tasks: `omni_01`–`omni_05`)

`omni_01_power_drill_screw` · `omni_02_board_slot_insertion` · `omni_03_snap_lock_lunchbox` · `omni_04_bimanual_stapler` · `omni_05_bimanual_slot_battery`

![Omni-Modal Track — 5 Tasks](docs/media/demos/bench_track4_omni.gif)

### Supported Robot Embodiments

- **Robot Embodiments**: **Franka** (`franka_robotiq_gelsight`, `franka_robotiq_xense`, `franka_panda`), **Flexiv** (`flexiv_rizon4_gelsight`, `flexiv_rizon4_xense`), and **Bimanual ALOHA 2** (`aloha_vx300s_gelsight`, `aloha_vx300s_xense`, `aloha_vx300s`).
- **Task Inspection**: Run `.venv/bin/python scripts/bench.py --list` for all 26 `SenseTwin-Bench` manipulation tasks, `.venv/bin/python scripts/bench.py --suite sonic --list` for all 91 `SenseTwin-SonicBench` scenes (`348` variants), or `.venv/bin/python scripts/collect.py --list-tasks` for all 44 batched GPU environments (`18` manipulation + `26` `SenseTwin-Sonic-*-v0`).

---

## Codebase & Documentation

```text
SenseTwin/
├── sensetwin/          # Core library: runtime/ | sim/ | content/ | robots/ | sensors/ | envs/ | learning/ | config/ | assets/ | runs/ | math/
├── scripts/            # CLI: setup_env.py, bench.py, twin26.py, collect.py, train.py, eval.py, eval_scaling.py, deploy_real.py
├── configs/            # Policy (ACT / DP / DP3 / ODE / VLA-WAM), sensor, and task YAML presets
├── assets/             # FR3 & ALOHA 2 meshes, tactile optical LUTs, and SonicBench 91-scene solver drivers
├── real_world/         # Sim-to-Real aligner, 30 Hz runner & Franka / Flexiv / ALOHA 2 adapters
├── docs/               # Guides, architecture notes & media
└── tests/              # Unit & integration tests (physics, tactile, SonicBench, scaling laws, policies & CLI)
```

- **[Installation Guide](docs/installation.md)** — Driver prerequisites, `uv` environment setup, and asset fetching.
- **[Multisensory Physics & Calibration](docs/sensors_and_calibration.md)** — 2D multi-lens optics, RealSense 3D point clouds & voxels, GelSight Mini & XenseWS optical LUTs, and streaming contact audio; the [sensors module docs](docs/sensors/README.md) carry the tier-level contracts, extension points and failure modes.
- **[Multimodal Encoder Analysis](docs/encoder_analysis.md)** — Representation probing, CKA / Mutual $k$-NN alignment, and AJIVE modality scaling across vision, 3D, tactile, and audio encoders.
- **[System Architecture](docs/architecture.md)** - Module ownership, dependency direction, and execution flow.
- **[Usage & Dataset Schema](docs/usage_and_data.md)** — Python `env` API, three CLI recipes, the dataset at a glance and the policy presets; the [CLI reference](docs/runtime/cli.md), [archive schema](docs/learning/recording/schema.md) and [preset contract](docs/learning/policies/configs.md) hold the details.
- **[Adding Custom Tasks & Robots](docs/extending.md)** — Registering new tasks, robot profiles, and policy encoders, plus **[Sim-to-Real Deployment](real_world/README.md)**.
- **[Policy Models](docs/learning/policies/README.md)** - Local policy families and the remote OpenPI Pi0.5 contract.

---

## Acknowledgements

SenseTwin builds upon open-source foundations from [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Newton](https://github.com/newton-physics/newton), [NVIDIA Warp](https://github.com/NVIDIA/warp), [cuRobo](https://github.com/NVlabs/curobo), [Taxim](https://github.com/RoboTouch/Taxim), [ACT](https://github.com/tonyzhaozh/act), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), [OpenPI](https://github.com/Physical-Intelligence/openpi), and [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy). We thank the authors for open-sourcing their work.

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

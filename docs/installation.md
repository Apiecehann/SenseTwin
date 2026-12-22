# Installation & Environment Setup

## 1. Prerequisites

- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8+ on NVIDIA RTX 4090 & L40S)
- **Python**: `3.12` via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU Drivers**: NVIDIA driver with CUDA and Vulkan support (required for `--renderers ovrtx` raytracing; headless compute nodes without Vulkan can install with `--renderers none` and run `--renderer newton_warp`).
- **Native acoustic build**: CMake 3.20+, a C++17 compiler (`g++` or MSVC) and auto-discovered oneTBB; Python packages do not provide oneTBB. The optional SDT bridge additionally requires externally supplied SDT headers and objects/libraries.

## 2. Step-by-Step Installation

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

# Create virtual environment
uv venv --python 3.12 .venv

# Install Isaac Lab 3.0.0, cuRobo, PyTorch, Warp, Newton 1.6.1 & isolated USD converter
uv run python scripts/setup_env.py --renderers ovrtx

# Run independent post-install health check (must exit 0)
uv run python scripts/setup_env.py --check --renderers ovrtx
```

> **Note on USD Conversion**: `scripts/setup_env.py` automatically creates an isolated converter environment inside `.venv/model-converters` so `usd-exchange` never conflicts with `usd-core` in the main simulation environment.

The standard simulation path is kitless: the main environment uses `usd-core`, Newton and Warp and does not install or start Isaac Sim.

The optional RTX runtime pairs OVRTX 0.6 with OVStage 0.3. The installer resolves this pair together so the two runtime packages remain version-compatible.

IsaacLab PPISP 0.3.1 is installed from the same vendored source tree. It is the optional camera ISP stage used to turn HDR scene radiance into the LDR RGB signal a calibrated camera provides.

Multi-view OVRTX rendering uses IsaacLab 3.0.0's native per-camera render data, RGB-D products and `render_batch()` submission. SenseTwin bounds synchronous steps, serializes RTX context creation and destruction across processes, and provides the config-to-renderer lookup needed for scene reload.

Every environment build first validates its physics, renderer, visualizer, PPISP capability and kitless module boundary without starting a GPU runtime. The preflight uses a copy of the task config, so automatic launcher placeholders are resolved for validation without changing the config the run subsequently builds.

## Native Acoustic Libraries

The current checkout builds the SDT-free `pbr_principled` library through CMake:

```bash
python scripts/build_native.py
```

The helper configures `sensetwin/sensors/audio/pbr_engine/native/CMakeLists.txt`, builds `build/native`, and verifies the current required exports. Use `--build-dir` and `--config` to select another build location or configuration. The optional combined SDT bridge is built with externally supplied SDT inputs:

```bash
python scripts/build_native.py --sdt --sdt-include /path/to/SDT/src --sdt-objects /path/to/SDT/objects.a
```

CMake finds Eigen 3.4.0 or fetches the pinned source. Eigen internal threading is disabled. On Windows x64 it also fetches the hash-checked scipy-openblas32 0.3.34.237.2 wheel for single-threaded graph mode and singular value solves. Other targets use Eigen for these operations.

For Windows x64 distribution keep `libscipy_openblas.dll`, `OpenBLAS-LICENSE.txt` and `tbb12.dll` beside the main library. CMake stages the OpenBLAS runtime and notice after linking. Verify the complete directory before deployment.

The default CMake build auto-discovers and requires oneTBB. Production `pbr_principled` and the optional `pbr_sdt` bridge export exactly `sdt_pbr_run_jobs`; the 13 legacy production exports are removed. Instrumented test builds expose separate test-only entry points. `scripts/render_sonic_bench_pbr.py` builds the release library through CMake. Release SDT inputs remain external to this repository. See the [native execution contract](sensors/audio/pbr_engine/README.md#native-execution-architecture) and [current verification criteria](sensors/audio/pbr_engine/regression.md#verification-layers).

## 3. Asset Setup

Calibrated tactile LUTs (`assets/tactile/`), Franka FR3 & bimanual ALOHA 2 meshes (`assets/franka_fr3/`, `assets/aloha2/`), `SenseTwin-SonicBench` 91-scene solver drivers (`assets/sonic_bench/`), daily-manipulation & audio surface maps (`assets/models/`), and studio HDRIs (`assets/indoor-backgrounds/`) ship directly in Git.

Fetch external robot & scene sets once:

```bash
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_robots embodied_room workbench_materials
.venv/bin/python -m sensetwin.assets verify franka_panda menagerie_robotiq embodied_robots embodied_room workbench_materials --digest
```

`franka_panda` is upstream's flat Franka Panda asset from the Isaac 6.2 asset root: a 2 KB root layer over 12 payload files (7.35 MB total — bodies, instances, the shared geometry library, materials, and one physics layer per backend). The whole tree is required, because which physics layer a run reads is a spawn variant and not a different file: `sensetwin.robots.franka.FRANKA_SPAWN_VARIANTS` selects `Physics: mujoco`, the layer that carries the gripper's mimic constraint (see [physics.md](sim/physics.md)).

Task-specific object sets (`cups`, `vase`, `embodied_bulb`, `embodied_eggs`, `embodied_fruit`, `embodied_table`, `tabletop_*`) can also be fetched on demand via `.venv/bin/python -m sensetwin.assets fetch <name>`.

For a two-view RTX check, select `ovrtx` and the `lab-real2sim` scenery, then read both scene and wrist cameras. The process remains kitless: `omni`, `carb`, and `isaacsim` must not enter `sys.modules`.

> **Offline / Firewall Mirror (Hugging Face)**: If NVIDIA S3 or AmbientCG is unreachable from your network, pull the digest-verified external USD bundle directly from [`Apiecehann/SenseTwin`](https://huggingface.co/datasets/Apiecehann/SenseTwin):
> ```bash
> uvx --from huggingface_hub hf download Apiecehann/SenseTwin --repo-type dataset --include "sim_assets/*" --local-dir /tmp/sensetwin_hf
> tar -xzf /tmp/sensetwin_hf/sim_assets/external_usd_assets.tar.gz -C assets/
> .venv/bin/python -m sensetwin.assets verify franka_panda menagerie_robotiq embodied_robots embodied_room workbench_materials --digest
> ```

Composite `.usdc` robot and benchmark object assemblies under `assets/models/` are built automatically on first launch.

## 4. Verify Setup

```bash
.venv/bin/pytest tests/test_cli_and_registry.py tests/test_sonic_and_scaling.py tests/sensors/ tests/learning/ tests/real_world/ -q
.venv/bin/python scripts/bench.py --list
.venv/bin/python scripts/bench.py --suite sonic --list
```

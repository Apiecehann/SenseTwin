# Installation & Environment Setup

## 1. Prerequisites

- **OS**: Linux (Ubuntu 22.04+ recommended; validated with CUDA 12.8+ on NVIDIA RTX 4090 & L40S)
- **Python**: `3.12` via [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **GPU Drivers**: NVIDIA driver with CUDA and Vulkan support (required for `--renderers ovrtx` raytracing; headless compute nodes without Vulkan can install with `--renderers none` and run `--renderer newton_warp`).

## 2. Step-by-Step Installation

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

# Create virtual environment
uv venv --python 3.12 .venv

# Install Isaac Lab, cuRobo, PyTorch, Warp 1.17.0, Newton 1.6.0 & converter helper
uv run python scripts/setup_env.py --renderers ovrtx

# Run independent post-install health check (must exit 0)
uv run python scripts/setup_env.py --check --renderers ovrtx

# Install sensetwin in editable mode
uv pip install --python .venv/bin/python --no-deps -e .
```

> **Note on USD Conversion**: `scripts/setup_env.py` automatically creates an isolated converter environment inside `.venv/model-converters` so `usd-exchange` never conflicts with `usd-core` in the main simulation environment.

## 3. Asset Setup

Calibrated tactile LUTs (`assets/tactile/`), Franka FR3 URDF/meshes/hand-eye (`assets/franka_fr3/`), and studio HDRIs (`assets/indoor-backgrounds/`) ship directly in Git. Fetch external robot & scene sets once:

```bash
.venv/bin/python -m sensetwin.assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
.venv/bin/python -m sensetwin.assets verify franka_panda menagerie_robotiq embodied_room workbench_materials --digest
```

Optional object sets (`cups`, `vase`, `tabletop_*`) can be fetched on demand via `.venv/bin/python -m sensetwin.assets fetch <name>`. Composite `.usdc` robot assemblies under `assets/models/` are built automatically on first launch.

## 4. Verify Setup

```bash
.venv/bin/pytest tests/ -q
```

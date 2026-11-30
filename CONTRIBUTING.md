# Contributing & Team Collaboration Guide

Welcome to **SenseTwin**! This guide summarizes how teammates set up the repository, where new code belongs, what stays out of Git, and which checks to run before opening a Pull Request.

---

## 1. Fresh-Clone Onboarding Checklist

```bash
git clone https://github.com/Apiecehann/SenseTwin.git
cd SenseTwin

# 1. Create Python 3.12 virtualenv & install pinned simulation + converter stack
uv venv --python 3.12 .venv
uv run python tools/deps.py --renderers ovrtx
uv run python tools/deps.py --check --renderers ovrtx

# 2. Download checksum-verified external robot & room assets
uv run python -m assets fetch franka_panda menagerie_robotiq embodied_room workbench_materials
```

- **Cross-platform line endings**: `.gitattributes` enforces `LF` on all `.py`, `.sh`, `.md`, `.yaml`, and `.urdf` files and marks `.npz`/`.usdc`/`.png` as `binary`, so Windows, macOS, and Linux teammates can collaborate without CRLF diffs or broken shell scripts.

---

## 2. Where Code Belongs (`tools/` vs `experiments/` vs Core Packages)

OSL enforces strict module boundaries (checked automatically by `tests/test_module_boundaries.py` and `tests/test_tool_help.py`):

1. **Core Framework Packages** (`assets/`, `control/`, `deps/`, `export/`, `hardware/`, `logger/`, `policy/`, `recording/`, `runtime/`, `tasks/`, `visualization/`):
   - Check [`docs/README.md`](docs/README.md) ("What each module owns") before adding cross-package imports.
   - In particular, `visualization/` never imports physics/renderers (`newton`, `warp`, `torch`, `pxr`, `isaaclab*`), and `hardware/` never imports `visualization/`.
2. **Reusable CLI Entry Points (`tools/`)**:
   - Every executable script in `tools/*.py` (with `if __name__ == "__main__":`) **must** put the repo root on `sys.path`, parse arguments with `argparse`, and exit `0` cleanly on `--help` without launching GPU physics (`tests/test_tool_help.py`).
3. **Paper Probes & One-Off Analysis (`experiments/`)**:
   - Put paper figure generators, representation scaling sweeps, SVD/AUROC probes, and diagnostic notebooks/scripts in [`experiments/`](experiments/README.md) — **not** in `tools/`.
   - Always resolve paths relative to `REPO_ROOT = Path(__file__).resolve().parents[1]` (never hardcode machine-specific paths like `/root/...` or `/home/...`).

---

## 3. What Belongs in Git vs Local Storage

Never force-add (`git add -f`) large generated directories. `.gitignore` keeps the repository lightweight (~110 MB total):

| Path | Tracked in Git? | Purpose & How Teammates Obtain It |
| :--- | :---: | :--- |
| `assets/tactile/`, `assets/franka_fr3/`, `assets/pads/`, `assets/wrappers/`, `assets/sources/` | **Yes** | Calibrated GelSight Mini & XenseWS optical LUTs, FR3 URDF/meshes, soft-pad configs, and asset manifests. |
| `assets/franka_panda/`, `assets/menagerie_robotiq/`, `assets/embodied_*/`, `assets/tabletop_*/` | **No** | Reproducibly fetched via `uv run python -m assets fetch <name>`. |
| `assets/models/`, `assets/aloha_mjcf*/` | **No** | Derived `.usdc` / `.usda` caches; built automatically on first task launch. |
| `runs/`, `outputs/`, `videos/`, `data/`, `temp/` | **No** | Local experiment recordings, evaluation rollouts, MP4s, and scratch probes. Share large datasets/checkpoints via shared lab storage, HuggingFace, or S3 rather than Git. |
| `models/` | **No** | Downloaded pretrained foundation checkpoints (Sparsh, AnyTouch, DINOv3, etc.). |

---

## 4. Coding & Documentation Standards

- **File Length**: Keep new Python modules concise (**<= 500 lines**, enforced for new files by `tests/test_file_length.py`) and design docs under `docs/` **<= 200 lines** (`AGENTS.md`). Split growing modules by responsibility rather than appending monoliths.
- **Stable Doc Citations**: When referencing design docs in docstrings or comments, cite stable section numbers (e.g. `docs/04-hardware §18`). Never renumber existing `§` headings in `docs/` (`tests/test_docs_citations.py`).
- **No Untracked `runs/` Citations**: In docstrings and `.md` files, use placeholders such as `` `runs/<task>/<run>` `` rather than personal untracked run paths (`tests/test_run_paths.py`).

---

## 5. Branching & Pull Request Workflow

1. **Create a focused topic branch** from `main`:
   - `feat/<short-name>` — new robot, task, sensor, or policy feature
   - `fix/<short-name>` — bug or calibration fix
   - `exp/<short-name>` — scaling-law analysis scripts under `experiments/`
   - `docs/<short-name>` — documentation improvements
2. **Run Pre-PR Checks**:
   ```bash
   # 1. Static repository contracts, boundaries, citations & CLI --help (~15s)
   .venv/bin/pytest      tests/test_contracts.py      tests/test_docs_citations.py      tests/test_module_boundaries.py      tests/test_repository_files.py      tests/test_run_paths.py      tests/test_test_module_names.py      tests/test_tool_help.py

   # 2. Tactile & soft-body regression tests (when touching hardware/ or deps/)
   PYTHONPATH=. .venv/bin/pytest      tests/deps/test_newton_reaction.py      tests/hardware/test_real2sim_codex_regressions.py
   ```
3. **Verify `git status`** before committing to confirm no stray binaries or scratch files are staged, then open a PR with a concise summary and test output.

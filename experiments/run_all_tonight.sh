#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Cleanly stop previous 300-step movecup run if still alive
pkill -f "osl_movecup_taxim_8demos" || true
sleep 2

export LD_LIBRARY_PATH=$(printf "%s:" .venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export PXR_WORK_THREAD_LIMIT=1
export PYTHONPATH=.

echo "=== STAGE 1: Collecting 6 High-Res Taxim MoveCup Trajectories (160x120 Tactile, Curved Cup Rim) ==="
.venv/bin/python -u tools/osl_run.py \
  --task OSL-MoveCup-Franka-Warp-v0 \
  --robot franka_robotiq_gelsight \
  --renderer ovrtx \
  --width 240 --height 180 \
  --tactile-width 160 --tactile-height 120 \
  --no-second-scene \
  --num-envs 6 --episodes 6 --max-steps 460 \
  --fps-points 512 --skip-depth-h5 \
  --out outputs/osl_movecup_taxim_6demos

echo "=== STAGE 2: Running Single-Modality SVD Suite (Figures 1..4 + Embedding Cache) ==="
.venv/bin/python -u experiments/osl_part1_single_modality.py \
  --h5 outputs/osl_movecup_taxim_6demos/dataset/franka_robotiq_gelsight.h5 \
  --out outputs/modality_svd_v2 \
  --stride 2

echo "=== STAGE 3: Running Multimodal Complementarity Suite (Figures 5..7: CKA, mNN, CCA, AJIVE) ==="
.venv/bin/python -u experiments/osl_part2_multimodal_complementarity.py \
  --cache outputs/modality_svd_v2/cached_multimodal_embeddings.npz \
  --out outputs/modality_svd_v2

echo "=== ALL_7_FIGURES_COMPLETE ==="

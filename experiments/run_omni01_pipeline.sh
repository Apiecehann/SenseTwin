#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pkill -f "collect_omni01_scarlett_xlr_h5" || true
sleep 2

export LD_LIBRARY_PATH=$(printf "%s:" .venv/lib/python3.12/site-packages/nvidia/*/lib)${LD_LIBRARY_PATH:-}
export PXR_WORK_THREAD_LIMIT=1
export PYTHONPATH=.

echo "=== STAGE 1: Collecting 8 Randomized Scarlett XLR Blind-Docking Episodes (128x128 GelSight + 48kHz Metal Audio) ==="
.venv/bin/python -u experiments/collect_omni01_scarlett_xlr_h5.py

echo "=== STAGE 2: Running Single-Modality SVD Suite (Figures 1..4) ==="
.venv/bin/python -u experiments/osl_part1_single_modality.py \
  --h5 outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr.h5 \
  --out outputs/modality_svd_omni01 \
  --stride 2 \
  --cam-eye 1.16 -0.44 0.52 \
  --cam-lookat 0.48 0.0 0.06 \
  --cam-up 0.0 0.0 1.0 \
  --cam-fov 50.0

echo "=== STAGE 3: Running Cross-Modal Complementarity Suite (Figures 5..7: CKA, mNN, CCA, AJIVE) ==="
.venv/bin/python -u experiments/osl_part2_multimodal_complementarity.py \
  --cache outputs/modality_svd_omni01/cached_multimodal_embeddings.npz \
  --out outputs/modality_svd_omni01

echo "=== OMNI01_ALL_7_FIGURES_DONE ==="

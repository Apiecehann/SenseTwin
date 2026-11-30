#!/usr/bin/env bash
# Run from the repository root.
HF_HOME="$PWD/models/huggingface" HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=0 \
TORCH_CUDNN_V8_API_DISABLED=1 \
LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH" \
.venv/bin/python tools/cache_charger_features.py \
  --config examples/charger-action-heads/dinov3-ode.yml --device cuda:0

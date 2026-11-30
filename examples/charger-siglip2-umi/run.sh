#!/bin/sh
set -eu
export OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=1 TORCH_CUDNN_V8_API_DISABLED=1
export HF_HOME=/root/gpufree-data/dzh/models/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
.venv/bin/python -u tools/train_umi_dp.py --config examples/charger-siglip2-umi/training.yml --output '' --dataset '' --expected-episodes 0 --epochs 0 --max-updates 0

#!/bin/bash
set -euo pipefail
cd /root/gpufree-data/dzh
export TORCH_CUDNN_V8_API_DISABLED=1 OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=1
export HF_HOME=/root/gpufree-data/dzh/models/huggingface HF_ENDPOINT=https://hf-mirror.com
.venv/bin/python -u tools/train_task.py --dataset runs/charger-siglip2/attempts/000/runs/OSL-ChargerSocket-Warp-v0/20261114-155722_expert/datasets/joint-absolute/hdf5/franka_panda.h5 --model-config examples/charger-siglip2-single/model.yml --observation policy --steps 20000 --batch-size 16 --validation-fraction 0 --learning-rate 0.0001 --weight-decay 0.0001 --device cuda:0 --seed 1 --run-root runs/charger-siglip2-single/training --tag single-trajectory --print-every 1

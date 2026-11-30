#!/bin/sh
set -eu
# Run from the repository root; physical GPU 1 is logical cuda:0.
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1 \
  .venv/bin/python -u tools/charger_ddim.py --config examples/charger-ddim/pipeline.yml

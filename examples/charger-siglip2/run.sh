#!/bin/sh
set -eu
OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=1 .venv/bin/python -u tools/charger_ddim.py --config examples/charger-siglip2/pipeline.yml

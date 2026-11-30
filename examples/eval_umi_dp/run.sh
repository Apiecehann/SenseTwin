#!/bin/sh
set -eu
.venv/bin/python -u tools/eval_umi_dp.py --config examples/charger-siglip2-umi/training.yml --checkpoint runs/charger-siglip2-umi/policy.pt --output runs/charger-siglip2-umi/test --episodes 5 --seed 20362114 --max-steps 3000 --device cuda:0 --task-config ''

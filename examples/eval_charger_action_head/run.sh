#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
.venv/bin/python tools/eval_charger_action_head.py \
  --model-run runs/charger-action-heads/ode-corrected \
  --tests runs/charger-action-heads/corrected-layouts \
  --test-output runs/charger-action-heads/ode-corrected/test \
  --device cuda:0 --max-steps 3000 --image-transport checkpoint --no-read-layouts --first-seed 20363114 --episodes 5
# --replan-steps, --expert-reference, --checkpoint, --task, --output and --seed default unset.
# --ode-discrete-gripper, --child and --expert default false.

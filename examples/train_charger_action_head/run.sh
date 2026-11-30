#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
.venv/bin/python tools/train_charger_action_head.py \
  --config examples/charger-action-heads/ode-stable.yml \
  --archive temp/charger-action-heads/ode-policy-official.zip \
  --output runs/charger-action-heads/ode-corrected \
  --head ode --device cuda:0
# --smoke defaults false. --continue-from, --resume and --additional-updates default unset.

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."

export OMP_NUM_THREADS=4
run=runs/charger-action-heads/ode-corrected-continuation
.venv/bin/python -u tools/train_charger_action_head.py \
    --head ode --device cuda:0 --output "$run" \
    --config examples/charger-action-heads/ode-continuation.yml \
    --archive temp/charger-action-heads/ode-policy-official.zip \
    --continue-from runs/charger-action-heads/ode-stable/policy.pt --additional-updates 40000
.venv/bin/python -u tools/plot_charger_action_loss.py "$run"

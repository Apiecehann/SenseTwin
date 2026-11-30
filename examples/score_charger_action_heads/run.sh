#!/usr/bin/env bash
# Run from the repository root.
.venv/bin/python tools/score_charger_action_heads.py \
  --evaluations runs/charger-action-heads/ode-corrected/test runs/charger-action-heads/dinov3-ode/test \
  --output runs/charger-action-heads/dinov3-ode/physical-comparison.json

#!/usr/bin/env bash
python tools/collect_charger_recovery.py --seed 20381002 --kind probe --output runs/charger-recovery-example --base examples/charger-action-heads/task-seating.yml --model-run runs/charger-action-heads/dinov3-ode-v2 --device cuda:0 --max-steps 3000 --no-physics-only

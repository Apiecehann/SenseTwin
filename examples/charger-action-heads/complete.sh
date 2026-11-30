#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
cd "$ROOT"
head="$1"
trainer="$2"
run="runs/charger-action-heads/$head"
while [[ ! -s "$run/policy.pt" ]]; do
    if ! kill -0 "$trainer" 2>/dev/null || [[ "$(ps -o stat= -p "$trainer")" == Z* ]]; then
        echo "Trainer exited before a final checkpoint was published. See runs/charger-action-heads/$head-train.log."
        exit 1
    fi
    sleep 30
done
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
.venv/bin/python -u tools/plot_charger_action_loss.py "$run"
# Two policies share test layouts and expert recordings. Serialize the simulator runs.
layouts=runs/charger-action-heads/test-layouts
legacy_layouts="$layouts"$(printf '\r')
if [[ -d "$legacy_layouts" ]]; then
    layouts="$legacy_layouts"
fi
flock runs/charger-action-heads/test.lock .venv/bin/python -u tools/eval_charger_action_head.py \
    --model-run "$run" --tests "$layouts"

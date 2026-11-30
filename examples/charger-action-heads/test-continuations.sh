#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."

export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
base=runs/charger-action-heads
references="$base/test-layouts"$(printf '\r')
if [[ ! -d "$references" ]]; then
    references="$base/test-layouts"
fi

drivers=()
for head in ode fm; do
    run="runs/charger-${head}20261118"
    drivers+=("$(cat "$run-trainer.pid")")
done
for pid in "${drivers[@]}"; do
    while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do
        sleep 15
    done
done

failed=0
for head in ode fm; do
    run="runs/charger-${head}20261118"
    if [[ ! -s "$run/policy.pt" ]]; then
        echo "$run has no final checkpoint. See $run-train.log."
        failed=1
        continue
    fi
    if ! flock "$base/test.lock" .venv/bin/python -u tools/eval_charger_action_head.py \
        --model-run "$run" --tests "$base/test-layouts-seating" --expert-reference "$references" \
        > "$run/eval.log" 2>&1; then
        echo "$run evaluation exited with an error. See $run/eval.log."
        failed=1
    fi
done
exit "$failed"

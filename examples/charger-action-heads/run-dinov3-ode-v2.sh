#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
work=temp/dinov3/training-v2
run=runs/charger-action-heads/dinov3-ode-v2
mkdir -p "$work"
exec 9>"$work/job.lock"
flock -n 9 || exit 1
export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=1 TORCH_CUDNN_V8_API_DISABLED=1
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
py=.venv/bin/python
stage=starting
status() { printf '%s\n' "$1" >"$work/stage.partial"; mv "$work/stage.partial" "$work/stage"; }
trap 'rc=$?; if (( rc )); then status "failed $stage $rc"; fi' EXIT
stage=training
status "$stage"
"$py" -u tools/train_charger_action_head.py --config examples/charger-action-heads/dinov3-ode-v2.yml --head ode --archive temp/charger-action-heads/ode-policy-official.zip --output "$run" --device cuda:0 >"$work/training.log" 2>&1
"$py" - "$run" <<'PY'
from pathlib import Path
import sys,torch
ck = torch.load(Path(sys.argv[1])/'policy.pt',map_location='cpu',weights_only=True)
assert ck['updates']==376800 and ck['epoch']==400 and ck['training']['complete']
assert all(torch.isfinite(v).all() for v in ck['model'].values())
PY
stage=plotting
status "$stage"
"$py" tools/plot_charger_action_loss.py "$run"
stage=evaluation
status "$stage"
"$py" -u tools/eval_charger_action_head.py --model-run "$run" --tests runs/charger-action-heads/dinov3-layouts --test-output "$run/test" --expert-reference runs/charger-action-heads/test-layouts --device cuda:0 --max-steps 3000 --image-transport checkpoint >"$work/eval.log" 2>&1
stage=scoring
status "$stage"
"$py" -u tools/score_charger_action_heads.py --evaluations runs/charger-action-heads/ode-corrected/test runs/charger-action-heads/dinov3-ode-800epochs/test "$run/test" --output "$run/physical-comparison.json" >"$work/scores.log" 2>&1
stage=report
status "$stage"
"$py" tools/report_charger_action_heads.py --comparison "$run/physical-comparison.json" --output "$run/report"
status complete

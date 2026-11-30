#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=temp/charger-v3
data=runs/charger-experts-diverse-100
run=runs/charger-action-heads/dinov3-ode-v3
mkdir -p "$work"
exec 9>"$work/pipeline.lock"
flock -n 9 || exit 1
export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1 TORCH_CUDNN_V8_API_DISABLED=1
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
py=.venv/bin/python
stage=pilot
status() { echo "$1" > "$work/stage.tmp"; mv "$work/stage.tmp" "$work/stage"; }
trap 'rc=$?; if (( rc )); then status "failed $stage ($rc)"; fi' EXIT
status "$stage"
test -s "$work/regression.ok" && test -f "$work/physics.ok"
if [[ -e "$work/pilot.pid" ]]; then
  while kill -0 "$(cat "$work/pilot.pid")" 2>/dev/null; do sleep 15; done
fi
stage=collection
status "$stage"
if [[ ! -f "$data/audit.json" ]]; then
  "$py" -u tools/charger_recovery_dataset.py --output "$data" --workers 3
fi
stage=config
status "$stage"
"$py" - "$data" "$work" <<'PY'
from pathlib import Path
import sys,json,yaml,h5py,numpy as np
root,work=map(Path,sys.argv[1:])
cfg=yaml.safe_load(Path('examples/charger-action-heads/dinov3-ode-v3.yml').read_text())
audit=json.loads((root/'audit.json').read_text())
assert len(audit['episodes'])==100
cfg['expected_frames']=audit['total_frames']
with h5py.File(root/'dataset/franka_panda.h5') as h:
    window_count=sum(int(np.lib.stride_tricks.sliding_window_view(np.asarray(h[f'episode_{i:04d}']['supervised_action']),cfg['execute_steps']).any(axis=1).sum()) for i in range(100))
cfg['total_updates']=cfg['minimum_epochs']*((window_count+cfg['batch_size']-1)//cfg['batch_size'])
(work/'training.yml').write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
stage=cache
status "$stage"
"$py" -u tools/cache_charger_features.py --config "$work/training.yml" --device cuda:0
train=(tools/train_charger_action_head.py --config "$work/training.yml" --head ode --archive temp/charger-action-heads/ode-policy-official.zip --device cuda:0)
stage=smoke
status "$stage"
if [[ ! -f "$work/smoke/smoke.pt" ]]; then "$py" -u "${train[@]}" --output "$work/smoke" --smoke; fi
stage=training
status "$stage"
if [[ ! -f "$run/policy.pt" ]]; then
  resume=()
  if [[ -f "$run/latest.pt" ]]; then resume=(--resume "$run/latest.pt"); fi
  "$py" -u "${train[@]}" --output "$run" "${resume[@]}"
fi
"$py" - "$run/policy.pt" <<'PY'
import sys,torch
p=torch.load(sys.argv[1],weights_only=True,map_location='cpu')
assert p['epoch']==500 and p['updates']==p['config']['total_updates'] and p['training']['complete']
PY
"$py" tools/plot_charger_action_loss.py "$run"
stage=evaluation-A
status "$stage"
eval=(tools/eval_charger_action_head.py --model-run "$run" --read-layouts --device cuda:0 --max-steps 3000 --image-transport checkpoint)
"$py" -u "${eval[@]}" --tests runs/charger-action-heads/dinov3-layouts --test-output "$run/test" --expert-reference runs/charger-action-heads/test-layouts --first-seed 20363114 --episodes 5
stage=evaluation-B
status "$stage"
"$py" - "$run" <<'PY'
from pathlib import Path
import sys,yaml
from tools.collect_charger_recovery import layout
for seed in range(20373100,20373110):
    folder=Path(sys.argv[1])/'layouts-B'/f'seed-{seed}';folder.mkdir(exist_ok=True,parents=True)
    task,_=layout(seed,Path('examples/charger-action-heads/task-seating.yml'));task.pop('grasp_offset_x')
    sheet=folder/'task.yml';value=yaml.safe_dump(task,sort_keys=False)
    if sheet.exists():assert sheet.read_text()==value
    else:sheet.write_text(value)
PY
"$py" -u "${eval[@]}" --tests "$run/layouts-B" --test-output "$run/test-B" --first-seed 20373100 --episodes 10
stage=report
status "$stage"
if [[ ! -f "$run/scores-A.json" ]]; then
  "$py" tools/score_charger_action_heads.py --evaluations runs/charger-action-heads/ode-corrected/test runs/charger-action-heads/dinov3-ode-800epochs/test runs/charger-action-heads/dinov3-ode-v2/test "$run/test" --output "$run/scores-A.json"
fi
if [[ ! -f "$run/scores-B.json" ]]; then
  "$py" tools/score_charger_action_heads.py --evaluations "$run/test-B" --output "$run/scores-B.json"
fi
for group in A B; do
  "$py" tools/report_charger_action_heads.py --comparison "$run/scores-$group.json" --output "$run/report-$group"
done
"$py" tools/report_charger_recovery.py "$run"
status complete

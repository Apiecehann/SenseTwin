#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=temp/charger-v7
base=runs/charger-action-heads
run="$base/dinov3-ode-v7"
v6_run="$base/dinov3-ode-v6"
prior="$base/dinov3-ode-v3"
cfg=examples/charger-action-heads/dinov3-ode-v7.yml
py=.venv/bin/python
mkdir -p "$work"
exec 9>"$work/pipeline.lock"
flock -n 9 || exit 1
export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1 TORCH_CUDNN_V8_API_DISABLED=1
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
status() { stage="$1"; echo "$stage" > "$work/stage.partial"; mv "$work/stage.partial" "$work/stage"; }
trap 'rc=$?; if ((rc)); then status "failed $stage ($rc)"; fi' EXIT

evict_h5_caches() {
    "$py" - <<'PY'
import os
from pathlib import Path
for p in ('runs/charger-experts-diverse-100/dataset/franka_panda.h5',
          'runs/charger-experts-funnel-60/dataset/franka_panda.h5'):
    path = Path(p)
    if path.is_file() and hasattr(os, 'posix_fadvise'):
        with path.open('rb') as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
}

status smoke
train=(tools/train_charger_action_head.py --config "$cfg" --head ode --archive temp/charger-action-heads/ode-policy-official.zip --device cuda:0)
if [[ ! -f "$work/smoke/smoke.pt" ]]; then
    rm -rf "$work/smoke"
    "$py" -u "${train[@]}" --output "$work/smoke" --smoke
fi
"$py" - "$work/smoke/smoke.pt" "$cfg" <<'PY'
from pathlib import Path
import sys, torch, yaml
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
cfg = yaml.safe_load(Path(sys.argv[2]).read_text())
assert ck['format'] == 'charger-action-head-v2-e2e' and ck['updates'] == 3
assert all(v.isfinite().all() for v in ck['model'].values())
smoke = Path(sys.argv[1]).parent
sys.path.insert(0, str((smoke / ('ODE-POLICY-' + cfg['upstream_commit'])).resolve()))
from policy.charger_action_heads import ChargerActionController
from policy.charger_masked_ode import MaskedODEImagePolicy
controller = ChargerActionController(smoke / 'smoke.pt', 'cuda:0', cfg['heads']['ode']['seed'],
                                     grip_hold_latch=True, replan_steps=4)
net = controller.model
assert type(net) is MaskedODEImagePolicy and net.side_k == 12 and net.grip_ode and not net.field_use_s
assert controller.e2e_vision and controller.grip_hold_latch and controller.replan_steps == 4
print('Smoke v7 E2E EMA loaded cleanly: unfrozen DINOv3 hybrid + hidden_dim=1732 + grip_hold_latch.', flush=True)
PY
evict_h5_caches

status stage0-v6-latch
v6_latch="$v6_run/test-replan4-latch"
if [[ ! -f "$v6_latch/summary.json" ]]; then
    "$py" -u tools/eval_charger_action_head.py --model-run "$v6_run" --read-layouts --device cuda:0 \
        --max-steps 3000 --image-transport checkpoint --tests "$base/dinov3-layouts" \
        --expert-reference "$base/test-layouts" --test-output "$v6_latch" \
        --replan-steps 4 --grip-hold-latch --first-seed 20363114 --episodes 5
fi
if [[ ! -f "$work/v6-latch-scores-A.json" ]]; then
    "$py" tools/score_charger_action_heads.py \
        --evaluations "$base/dinov3-ode-v5/test-replan4" "$v6_run/test-replan4" "$v6_latch" \
        --output "$work/v6-latch-scores-A.json"
fi

status training
if [[ ! -f "$run/policy.pt" ]]; then
    if [[ -f "$run/latest.pt" ]]; then
        "$py" -u "${train[@]}" --output "$run" --resume "$run/latest.pt"
    else
        rm -rf "$run"
        "$py" -u "${train[@]}" --output "$run"
    fi
fi
evict_h5_caches

status plotting
"$py" tools/plot_charger_action_loss.py "$run"

eval=(tools/eval_charger_action_head.py --model-run "$run" --read-layouts --device cuda:0 --max-steps 3000 --image-transport checkpoint --grip-hold-latch)
for steps in 4 8; do
    test="$run/test"
    if ((steps==4)); then test="$run/test-replan4"; fi
    status "evaluation-A-$steps"
    "$py" -u "${eval[@]}" --tests "$base/dinov3-layouts" --expert-reference "$base/test-layouts" \
        --test-output "$test" --replan-steps "$steps" --first-seed 20363114 --episodes 5
done

status scoring-A
if [[ ! -f "$run/scores-A.json" ]]; then
    "$py" tools/score_charger_action_heads.py \
        --evaluations "$base/dinov3-ode-v5/test-replan4" "$v6_run/test-replan4" "$v6_latch" "$run/test" "$run/test-replan4" \
        --output "$run/scores-A.json"
fi
steps=$("$py" - "$run" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
scores = {Path(r['evaluation']): r for r in json.loads((run / 'scores-A.json').read_text())}
from tools.score_charger_action_heads import select_replan
decision = select_replan({k: scores[run / folder]['results'] for k, folder in [(4, 'test-replan4'), (8, 'test')]})
(run / 'benchmark-selection.json').write_text(json.dumps(decision, indent=2))
print(decision['replan_steps_B'])
PY
)

status evaluation-B
"$py" - "$prior" "$work/reference-B" <<'PY'
import sys
from pathlib import Path
prior, ref = map(Path, sys.argv[1:])
for seed in range(20373100, 20373110):
    name = f'seed-{seed}'
    dest = ref / name
    dest.mkdir(parents=True, exist_ok=True)
    for key, source in [('task.yml', prior / 'layouts-B' / name / 'task.yml'), ('expert', prior / 'test-B' / name / 'expert')]:
        source = source.resolve(strict=True)
        link = dest / key
        if not link.is_symlink(): link.symlink_to(source)
        if link.resolve(strict=True) != source: raise ValueError(link)
PY
"$py" -u "${eval[@]}" --tests "$prior/layouts-B" --expert-reference "$work/reference-B" \
    --test-output "$run/test-B" --replan-steps "$steps" --first-seed 20373100 --episodes 10

status reporting
if [[ ! -f "$run/scores-B.json" ]]; then
    "$py" tools/score_charger_action_heads.py \
        --evaluations "$base/dinov3-ode-v5/test-B" "$v6_run/test-B" "$run/test-B" \
        --output "$run/scores-B.json"
fi
for group in A B; do
    "$py" tools/report_charger_action_heads.py --comparison "$run/scores-$group.json" --output "$run/report-$group"
done
"$py" tools/report_charger_recovery.py "$run"
status complete

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=temp/charger-v6
base=runs/charger-action-heads
run="$base/dinov3-ode-v6"
prior="$base/dinov3-ode-v3"
cfg=examples/charger-action-heads/dinov3-ode-v6.yml
py=.venv/bin/python
mkdir -p "$work"
exec 9>"$work/pipeline.lock"
flock -n 9 || exit 1
export HF_HOME="$PWD/models/huggingface" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=1 TORCH_CUDNN_V8_API_DISABLED=1
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
status() { stage="$1"; echo "$stage" > "$work/stage.partial"; mv "$work/stage.partial" "$work/stage"; }
trap 'rc=$?; if ((rc)); then status "failed $stage ($rc)"; fi' EXIT
status collecting
dataset=runs/charger-experts-funnel-60
if [[ ! -f "$dataset/mask-audit.json" ]]; then
    "$py" -u tools/charger_funnel_dataset.py --output "$dataset"
fi
status configuration
cfg_template="$cfg"
cfg="$work/training.yml"
additional=$("$py" - "$cfg_template" "$dataset" "$cfg" <<'CONFIG'
import json,sys,yaml
from pathlib import Path
template, dataset, dest = map(Path, sys.argv[1:])
cfg=yaml.safe_load(template.read_text())
audit=json.loads((dataset/'audit.json').read_text())
mask=json.loads((dataset/'mask-audit.json').read_text())
assert len(audit['episodes'])==60 and mask['frames']==audit['total_frames']
updates=(mask['windows']+cfg['batch_size']-1)//cfg['batch_size']
assert updates==mask['updates_per_epoch'] and updates>0
cfg.update(expected_frames=mask['frames'],total_updates=updates*cfg['minimum_epochs'])
dest.write_text(yaml.safe_dump(cfg,sort_keys=False))
print(cfg['total_updates'])
CONFIG
)
status caching
"$py" -u tools/cache_charger_features.py --config "$cfg" --device cuda:0
status smoke
train=(tools/train_charger_action_head.py --config "$cfg" --head ode --archive temp/charger-action-heads/ode-policy-official.zip --device cuda:0)
if [[ ! -f "$work/smoke/smoke.pt" ]]; then "$py" -u "${train[@]}" --output "$work/smoke" --smoke; fi
"$py" - "$work/smoke/smoke.pt" "$cfg" <<'PY'
from pathlib import Path
import sys,torch,yaml
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
assert ck['updates']==3 and ck['config']==yaml.safe_load(Path(sys.argv[2]).read_text())
assert all(v.isfinite().all() for v in ck['model'].values())
smoke=Path(sys.argv[1]).parent
cfg=ck['config']
import json
updates=json.loads((smoke/'initialization.json').read_text())['updates_per_epoch']
assert updates*cfg['minimum_epochs']==cfg['total_updates']
sys.path.insert(0,str((smoke/('ODE-POLICY-'+cfg['upstream_commit'])).resolve()))
from policy.charger_action_heads import ChargerActionController
from policy.charger_masked_ode import MaskedODEImagePolicy
controller=ChargerActionController(smoke/'smoke.pt','cuda:0',cfg['heads']['ode']['seed'],replan_steps=4)
net=controller.model
assert type(net) is MaskedODEImagePolicy and net.side_k==12 and net.grip_ode and not net.field_use_s
assert net.cond_use_s and cfg['state_dim']==23 and controller.replan_steps==4
print('Smoke EMA loaded through controller: masked official ODE, 12 components, integrated gripper, 4-step replan.',flush=True)
PY
status training
if [[ ! -f "$run/policy.pt" ]]; then
    "$py" -u "${train[@]}" --output "$run" --continue-from "$base/dinov3-ode-v5/policy.pt" --additional-updates "$additional"
fi
"$py" - "$run/policy.pt" "$cfg" <<'PY'
from pathlib import Path
import sys,torch,yaml
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
cfg=yaml.safe_load(Path(sys.argv[2]).read_text())
phase=ck['training']
assert ck['config']==cfg and ck['updates']-phase['phase_start']==cfg['total_updates']
assert ck['epoch']==cfg['minimum_epochs']==200 and phase['epoch_origin']==phase['phase_start']==658800
parent=torch.load('runs/charger-action-heads/dinov3-ode-v5/policy.pt',map_location='cpu',weights_only=True)
for weights in ('raw_model','model'):
    normalizer={k:v for k,v in parent[weights].items() if k.startswith('normalizer.')}
    assert normalizer and all(torch.equal(ck[weights][k],v) for k,v in normalizer.items())
assert ck['training']['complete'] and all(v.isfinite().all() for v in ck['model'].values())
PY
status plotting
"$py" tools/plot_charger_action_loss.py "$run"

# Release this trainer's feature shards after its mappings have closed, before RTX starts.
"$py" - "$cfg" <<'PY'
import json,os,sys,yaml
from pathlib import Path
config=yaml.safe_load(Path(sys.argv[1]).read_text())
cache=Path(config['feature_cache'])
for row in json.loads((cache/'cache.json').read_text())['episodes']:
    with (cache/row['feature_file']).open('rb') as stream:
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
eval=(tools/eval_charger_action_head.py --model-run "$run" --read-layouts --device cuda:0 --max-steps 3000 --image-transport checkpoint)
for steps in 4 8; do
    test="$run/test"
    if ((steps==4)); then test="$run/test-replan4"; fi
    status "evaluation-A-$steps"
    "$py" -u "${eval[@]}" --tests "$base/dinov3-layouts" --expert-reference "$base/test-layouts" --test-output "$test" --replan-steps "$steps" --first-seed 20363114 --episodes 5
done
status scoring-A
if [[ ! -f "$run/scores-A.json" ]]; then
    "$py" tools/score_charger_action_heads.py --evaluations "$base/dinov3-ode-v5/test-replan4" "$base/dinov3-ode-v5/test" "$run/test" "$run/test-replan4" --output "$run/scores-A.json"
fi
steps=$("$py" - "$run" <<'PY'
import json,sys
from pathlib import Path
run=Path(sys.argv[1])
scores={Path(r['evaluation']):r for r in json.loads((run/'scores-A.json').read_text())}
from tools.score_charger_action_heads import select_replan
decision=select_replan({k:scores[run/folder]['results'] for k,folder in [(4,'test-replan4'),(8,'test')]})
(run/'benchmark-selection.json').write_text(json.dumps(decision,indent=2))
print(decision['replan_steps_B'])
PY
)
status evaluation-B
# The existing benchmark stores the layout sheets and their recordings in two separate trees.
"$py" - "$prior" "$work/reference-B" <<'PY'
import sys
from pathlib import Path
prior,ref=map(Path,sys.argv[1:])
for seed in range(20373100,20373110):
    name=f'seed-{seed}'
    dest=ref/name
    dest.mkdir(parents=True,exist_ok=True)
    for key,source in [('task.yml',prior/'layouts-B'/name/'task.yml'),('expert',prior/'test-B'/name/'expert')]:
        source=source.resolve(strict=True)
        link=dest/key
        if not link.is_symlink(): link.symlink_to(source)
        if link.resolve(strict=True)!=source: raise ValueError(link)
PY
"$py" -u "${eval[@]}" --tests "$prior/layouts-B" --expert-reference "$work/reference-B" --test-output "$run/test-B" --replan-steps "$steps" --first-seed 20373100 --episodes 10
status reporting
if [[ ! -f "$run/scores-B.json" ]]; then
    "$py" tools/score_charger_action_heads.py --evaluations "$base/dinov3-ode-v5/test-B" "$run/test-B" --output "$run/scores-B.json"
fi
for group in A B; do "$py" tools/report_charger_action_heads.py --comparison "$run/scores-$group.json" --output "$run/report-$group"; done
"$py" tools/report_charger_recovery.py "$run"
"$py" - "$run" <<'PY'
import csv,json,sys
from pathlib import Path
run=Path(sys.argv[1])
for name,first,n in [('test',20363114,5),('test-replan4',20363114,5),('test-B',20373100,10)]:
    report=json.loads((run/name/'summary.json').read_text())
    assert report['charger_success_by_seating'] and report['episodes']==n
    assert [r['seed'] for r in report['results']]==list(range(first,first+n))
for name in ('training-loss.png','scores-A.json','scores-B.json','recovery-B.json','recovery-B.csv','report-A/index.html','report-B/index.html'):
    assert (run/name).stat().st_size>0, name
with (run/'recovery-B.csv').open() as f:
    assert len(list(csv.DictReader(f)))==10
PY
status complete

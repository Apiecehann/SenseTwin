#!/bin/bash
set -euo pipefail
cd /root/gpufree-data/dzh
export PATH=/root/gpufree-data/dzh/.venv/bin:$PATH
export UV_CACHE_DIR=/root/gpufree-data/dzh/temp/uv-cache
export UV_LINK_MODE=copy
export HF_HOME=/root/gpufree-data/dzh/models/huggingface
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=4 PXR_WORK_THREAD_LIMIT=1
stage() { printf '{"stage":"%s"}\n' "$1" > temp/setup/status.json; }
trap 'stage failed' ERR
stage waiting-for-dependencies
installer=$(cat temp/setup/dependencies.pid)
while [ -r /proc/$installer/stat ] && [ "$(awk '{print $3}' /proc/$installer/stat)" != Z ]; do sleep 10; done
stage checking-environment
.venv/bin/python tools/deps.py --check --renderers ovrtx > temp/setup/dependency-check.log 2>&1
.venv/bin/python tools/check_siglip2.py --model-config examples/charger-siglip2/model.yml --out temp/setup/freeze-audit.json --device cuda:0 > temp/setup/freeze-audit.log 2>&1
stage checking-assets
.venv/bin/python -m assets fetch franka_panda > temp/setup/robot-assets.log 2>&1
stage validating-expert
.venv/bin/python tools/run_task.py --task-config examples/charger-siglip2/task.yml --controller charger_insertion --mode collect --num-envs 1 --episodes 1 --max-steps 3000 --seed 31 --device cuda:0 --physics-preset precise --camera --video --video-env all --view none --deps off --diagnostics force,daily --tag siglip2-office-validation --run-root runs/siglip2-validation > temp/setup/expert-validation.log 2>&1
.venv/bin/python - <<'PY'
import json
from pathlib import Path
files=list(Path('runs/siglip2-validation').rglob('summary.json'))
assert files, 'No expert summary was written'
latest=max(files,key=lambda p:p.stat().st_mtime_ns)
assert json.loads(latest.read_text()).get('successes')==1, f'Expert did not physically succeed: {latest}'
PY
stage collecting-and-training
.venv/bin/python tools/charger_ddim.py --config examples/charger-siglip2/pipeline.yml > temp/setup/pipeline.log 2>&1
stage complete

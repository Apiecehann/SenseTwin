#!/usr/bin/env bash
# Lightweight, read-only gates in independent interpreter processes.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/.."
python3.12 -B "$here/lock.py" --quick
(
    source "$here/activate.sh" D
    python -B - <<'PY'
from scripts.d_series_eval import GeometryEnv,resolve_task
from sensetwin.envs.sim2real_bench.current import bundle_root,group,verify
codes=[resolve_task(f"D0{i}").code for i in range(1,9)]
verify(bundle_root(),{group(k) for k in codes}|{"geometry"})
print("D",codes)
PY
)
for k in T0{1..8}; do
    (
        source "$here/activate.sh" "$k"
        python -B - "$k" <<'PY'
from contextlib import ExitStack
import sys, json
import series_plan as sp
import t_eval_v2 as t
from physical_env import Plant
from layout_regression import LOCK
code=sys.argv[1]
assert t.sha(t.ROOT/"layouts.json")==LOCK
row,=[r for r in json.loads((t.ROOT/"layouts.json").read_bytes())["rows"] if r["task"]==code and r["seed"]==0]
assert row["split"]=="train" and sp.fingerprint(row)==sp.fingerprint(sp.layout(code,0))
with ExitStack() as stack:
    env=Plant(stack,t.ROOT,code,0,row["scene"],policy_eval=True,render=False)
    print(code,t.PROTOCOL,t.revision(),env.state().shape)
PY
    )
done
(
    source "$here/activate.sh" A
    python -B - <<'PY'
from sensetwin.learning.twin26.evaluation.audio import LiveAudioAdapter
from sensetwin.learning.twin26.goals import AUDIO_IDS
from audio40 import Microphone
from sensetwin.learning.twin26.audio_protocol import horizon
from sensetwin.learning.twin26.goals import audio_goal
from a02_index import instruction
assert horizon(AUDIO_IDS['A02'])==784
for count in (1,2,3):
    goal=audio_goal('A02',count)
    assert goal['instruction']==instruction(str(count)) and goal['goal_onehot'][3]==0
for bad in (0,4,True,1.5):
    try:
        LiveAudioAdapter(AUDIO_IDS['A02'],target_count=bad)
    except ValueError:
        continue
    raise RuntimeError('Invalid A02 target accepted')
for code in ["A01","A02","A03","A04","A05"]:
    print(code,LiveAudioAdapter(AUDIO_IDS[code]).code)
m=Microphone("A04",945)
try:
    assert m.observe(dict(on=False)).shape==(1600,)
finally:
    m.proc.stdin.close()
    assert m.proc.wait(timeout=30)==0
PY
)
for tier in primary reserve; do
    (
        source "$here/activate.sh" O "$tier"
        python -B -c 'from adapter6 import LiveOmniAdapter; from sensetwin.envs.sim2real_bench import resolve_task;print([resolve_task(f"O0{i}").code for i in range(1,6)])'
        for k in 1 2 3 4 5; do
            (cd "$SENSETWIN_OMNI7"; source env5.sh "$k"; test -s "$H/online_mini.py")
        done
    )
done

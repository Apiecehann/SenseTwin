#!/usr/bin/env bash
set -eo pipefail
here2=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
here=$(dirname "$here2")
base=${OMNI_ROOT:?Omni bundle missing}
source "$TWIN26_HOME/code/sim.sh"
dt=$base/align-dt-1219
a=$base/bench-inputs
o=$a/team/tasks
om=$dt/src/sensetwin/envs/sim2real_bench/multimodal
scripts=$dt/src/scripts/twin26_omni
export BASE=$base SENSETWIN_TASK_ROOT=$a TEAM=$a/team
export dm=$dt/d/sensetwin/envs/sim2real_bench/multimodal D_TRAIN=$base/calibration
export MUJOCO_EGL_DEVICE_ID=${DT_DEVICE:-0} CUDA_VISIBLE_DEVICES=${DT_DEVICE:-0}
case "$1" in
1) p=$o/O01/approach-v2;;
2) p=$o/O02/depth-v4-1:$a/mj337:$o/O02/dimm-v2;;
4) export TEAM=$here/team; p=$TEAM/piper;;
5) export SENSETWIN_TASK_ROOT=$base/foundation/swap-1219/tasks; p=$SENSETWIN_TASK_ROOT/team/tasks/O05/retry-v1;;
*) return 2;;
esac
export PHYSICAL_MAPPER_ROOT=$base/sound/physical-mapper WORLDSONUS_ROOT=$base/sound
export PYTHONPATH="$here2:$here:$base/sound:$here/overrides:$a/libs:$p:$om:$scripts:$dt:$MINI_TRACK_ROOT/src:$MINI_TRACK_ROOT/deps"
cd "$here2"

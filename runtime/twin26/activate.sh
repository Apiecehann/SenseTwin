#!/usr/bin/env bash
# Source in a fresh shell for each track. Keep the two Python ABIs isolated.
set -eo pipefail
export TWIN26_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export TWIN26_VENV=${TWIN26_VENV:-$TWIN26_HOME/assets/python/train}
export TWIN26_SIM_VENV=${TWIN26_SIM_VENV:-$TWIN26_HOME/assets/python/sim}
export TWIN26_DATA=${TWIN26_DATA:-$TWIN26_HOME/data}
export TWIN26_WORK=${TWIN26_WORK:-$TWIN26_HOME/work}
export TWIN26_CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
assets="$TWIN26_HOME/assets"
export SENSETWIN_THIRD_PARTY="$assets/third_party"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DT_DEVICE=${DT_DEVICE:-${CUDA_VISIBLE_DEVICES:-0}}
export CUDA_VISIBLE_DEVICES="$DT_DEVICE"
export PYTHONPATH="$TWIN26_CODE:$assets/reader"
track=${1:-encoder}
native="$assets/tracks/${track:0:1}"
case "$track" in
    encoder|O*|D*)
        reader=$(python3.12 -B "$TWIN26_CODE/a02_reader.py")
        export PYTHONPATH="$TWIN26_CODE:$reader"
        test -x "$TWIN26_VENV/bin/python" || { echo 'Set TWIN26_VENV' >&2; return 1; }
        export PATH="$TWIN26_VENV/bin:$PATH" VIRTUAL_ENV="$TWIN26_VENV" ;;
    T*|A*) source "$TWIN26_CODE/sim.sh" ;;
    *) echo 'Choose encoder, D, T, A, O' >&2; return 2 ;;
esac
case "$track" in
    O*)
        case "${2:-primary}" in primary) tier=omni7;; reserve) tier=reserve;; *) return 2;; esac
        export SENSETWIN_OMNI7="$native/benchmark/$tier"
        export PYTHONPATH="$native/api:$SENSETWIN_OMNI7:$PYTHONPATH" ;;
    A*)
        native=$(python -B "$TWIN26_CODE/a02_native.py")
        export A48_GPU="$DT_DEVICE" TWIN26_AUDIO48_ROOT="$native/work/Audio48_ProdRC3"
        export R="$TWIN26_AUDIO48_ROOT"
        export PYTHONPATH="$native/api:$TWIN26_CODE:$R/main:$R/deps:$R:$R/scripts:$native/code"
        export LD_LIBRARY_PATH="$native/lib:$LD_LIBRARY_PATH"
        export WORLDSONUS_ROOT="$native/code/third-party/worldsonus-physics" PHYSICAL_MAPPER_ROOT="$native/code/third-party/physical-mapper" ;;
    D*)
        export PYTHONPATH="$native:$PYTHONPATH" SENSETWIN_TASK_ROOT="$native/tasks"
        export SENSETWIN_SIM_PYTHON="$TWIN26_CODE/sim-python.sh" ;;
    T*)
        export ROOT="$native" SENSETWIN_TASK_ROOT="$native/tasks"
        case "$track" in T07|T) export T_POLICY_PROTOCOL=v44;; T08) export T_POLICY_PROTOCOL=v43;; *) export T_POLICY_PROTOCOL=v42;; esac
        export H="$ROOT/v44/src/scripts/twin26_native/tactile"
        export PYTHONPATH="$H:$ROOT/v44/src:$MINI_TRACK_ROOT/deps:$ROOT:$TWIN26_CODE"
        export M="$ROOT/v44/src/sensetwin/envs/sim2real_bench/multimodal"
        export WORLDSONUS_ROOT="$MINI_TRACK_ROOT/refs/worldsonus-physics" PHYSICAL_MAPPER_ROOT="$MINI_TRACK_ROOT/refs/physical-mapper"
        if [[ "$track" != T ]]; then
            ver=$(python -c 'import sys; from sensetwin.envs.sim2real_bench import current; print(current.resolve_task(sys.argv[1]).version)' "$track")
            task="$ROOT/tasks/team/tasks/$track/$ver"
            ext=""
            if [[ $track == T02 || $track == T03 ]]; then ext=.linkage; fi
            if [[ $track == T03 ]]; then export PYTHONPATH="$ROOT/tasks/mj340:$PYTHONPATH"; fi
            export PYTHONPATH="$M:$ROOT/tasks/libs:$task:$PYTHONPATH"
            export SENSETWIN_TACTILE_ASSET="$ROOT/tasks/team/visuals/$track$ext.mesh.gz"
            export MUJOCO_EGL_DEVICE_ID="$DT_DEVICE"
            cd "$task"
        fi ;;
esac
